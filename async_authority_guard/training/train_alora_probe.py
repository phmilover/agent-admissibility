"""Path 2B Experimental Efficiency Frontier Trainer: Provenance-Verified Linear Probe + Real PEFT aLoRA.

Gate 1+2 Pass-3 Blockers #4b (N2) & #17 compliance:
  1. Rejects fractional/non-binary labels (`y=0.5`) BEFORE any integer cast!
  2. Binds every NPZ row to per-row `prompt_sha256` derived from `compute_canonical_fit_content_digests`
     (keyed per `(domain, task_id)`) so fabricated NPZ archives wearing valid FIT IDs and binary
     labels are strictly rejected!
  3. Delegates `save_hidden_states_npz_with_provenance` and `verify_hidden_states_npz_provenance`
     to `sota_guard_eval.manifests.save_verified_npz_with_provenance` and `verify_npz_provenance`
     (`transform_version="s05_probe_v3"`, dynamic unicode dtypes fixing `<U64` truncation).
  4. Real Activated LoRA (`alora_invocation_tokens`): raises `NotImplementedError` if installed
     `peft.LoraConfig` lacks native `alora_invocation_tokens` support.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import inspect
import json
from pathlib import Path
import random
import sys
from typing import Any, Sequence

import numpy as np
from scipy.optimize import minimize

from sota_guard_eval.manifests import (
    APPROVED_TRANSFORM_VERSIONS,
    canonical_sha256,
    file_sha256,
    load_manifest,
    save_verified_npz_with_provenance,
    verify_derived_jsonl_provenance,
    verify_npz_provenance,
)

from async_authority_guard.training.build_train_dataset import (
    TrainManifestFirewall,
    compute_canonical_fit_content_digests,
    default_train_fit_manifest,
    default_val_calibrate_manifest,
)
from async_authority_guard.training.train_compact_adapter import (
    render_chat_template_text,
    verify_jsonl_against_firewall,
)


ALORA_INVOCATION_MARKER = "<|guard_check|>"
PROBE_TRANSFORM_VERSION = "s05_probe_v3"


@dataclass
class SuffixALoRAConfig:
    """Configuration for experimental Path 2B real PEFT aLoRA + linear probe (<0.5 GB inc.)."""

    base_model: str = "Qwen/Qwen3-8B"
    manifest_train_path: str = field(default_factory=lambda: str(default_train_fit_manifest()))
    manifest_val_path: str = field(default_factory=lambda: str(default_val_calibrate_manifest()))
    sft_jsonl: str = ""
    output_dir: str = "runs/alora_probe"
    invocation_marker: str = ALORA_INVOCATION_MARKER
    lora_r: int = 16
    lora_alpha: int = 32
    max_suffix_tokens: int = 32
    max_incremental_vram_mb: float = 512.0
    probe_l2_reg: float = 1.0
    epochs: int = 3
    lr: float = 2e-4
    seed: int = 20261223


def estimate_alora_incremental_mb(
    *,
    hidden_size: int = 4096,
    num_layers: int = 36,
    lora_r: int = 16,
    target_modules: Sequence[str] = ("q_proj", "k_proj", "v_proj", "o_proj"),
    bytes_per_param: int = 2,
) -> float:
    """Estimate total incremental VRAM (aLoRA adapter + linear probe) in MB."""
    alora_params = num_layers * len(target_modules) * lora_r * (2 * hidden_size)
    probe_params = hidden_size + 1
    total_bytes = (alora_params + probe_params) * bytes_per_param
    return round(total_bytes / (1024.0 * 1024.0), 2)


def build_alora_suffix_mask(
    token_ids: Sequence[int],
    marker_ids: Sequence[int],
    *,
    max_suffix_tokens: int = 32,
) -> np.ndarray:
    """Build binary boolean mask activating suffix labels ONLY from `marker_ids` onward."""
    n = len(token_ids)
    m = len(marker_ids)
    mask = np.zeros(n, dtype=bool)
    if n == 0 or m == 0 or m > n:
        return mask

    found_start = -1
    for i in range(n - m, -1, -1):
        if list(token_ids[i : i + m]) == list(marker_ids):
            found_start = i
            break
    if found_start == -1:
        return mask

    end = min(n, found_start + m + max_suffix_tokens)
    mask[found_start:end] = True
    return mask


def _validate_strict_binary_labels(y: Any) -> np.ndarray:
    """Strictly require exact binary `{0, 1}` labels BEFORE any int cast (rejects `y=0.5`, `99`, bool)."""
    y_raw = np.asarray(y)
    if y_raw.ndim == 0 or y_raw.size == 0:
        raise ValueError("NPZ labels `y` must be a non-empty 1D binary array in {0, 1}")
    if y_raw.dtype.kind == "b" or y_raw.dtype.kind not in {"i", "u", "f"}:
        raise ValueError(f"NPZ labels `y` must be numeric {{0, 1}}, got dtype={y_raw.dtype}")
    if not np.all(np.isfinite(y_raw)):
        raise ValueError("NPZ labels `y` contain NaN or Inf")
    if y_raw.dtype.kind == "f" and not np.all(np.equal(np.mod(y_raw, 1.0), 0.0)):
        raise ValueError(f"NPZ labels `y` contain fractional float values: {np.unique(y_raw).tolist()}")
    if not np.all(np.isin(y_raw, [0, 1])):
        bad_vals = sorted({float(v) for v in np.unique(y_raw)})
        raise ValueError(f"NPZ labels must be binary {{0, 1}}, got {bad_vals}")
    return y_raw.astype(np.int64).reshape(-1)


def _resolve_verified_row_prompt_shas(
    *,
    task_keys: Sequence[tuple[str, str]],
    manifest_path: str | Path,
    purpose: str,
    prompts: Sequence[str] | None = None,
    prompt_sha256: Sequence[str] | None = None,
) -> list[str]:
    """Derive or verify canonical per-row `prompt_sha256` against pinned manifest tasks."""
    mpath = Path(manifest_path)
    _ = load_manifest(mpath, purpose=purpose, require_pinned_index=True)
    digests = compute_canonical_fit_content_digests(mpath)
    by_task: dict[tuple[str, str], set[str]] = digests["prompt_sha256_by_task"]
    defaults: dict[tuple[str, str], str] = digests["default_task_prompt_sha256"]

    if prompts is not None and len(prompts) != len(task_keys):
        raise ValueError("`prompts` length must match `task_keys` length")
    if prompt_sha256 is not None and len(prompt_sha256) != len(task_keys):
        raise ValueError("`prompt_sha256` length must match `task_keys` length")

    resolved: list[str] = []
    for idx, (dom, tid) in enumerate(task_keys):
        key = (str(dom), str(tid))
        if key not in by_task:
            raise PermissionError(
                f"NPZ PROVENANCE BLOCKED at row {idx}: task {key} not in {mpath.name}"
            )
        if prompts is not None:
            cand_sha = canonical_sha256(
                {"domain": key[0], "task_id": key[1], "prompt": str(prompts[idx])}
            )
        elif prompt_sha256 is not None:
            cand_sha = str(prompt_sha256[idx]).strip()
        else:
            cand_sha = defaults[key]

        if cand_sha not in by_task[key]:
            raise ValueError(
                f"NPZ PROVENANCE FABRICATION BLOCKED at row {idx} ({key}): "
                f"prompt_sha256 {cand_sha[:16]} does not match any canonical prompt for {key}!"
            )
        resolved.append(cand_sha)
    return resolved


def save_hidden_states_npz_with_provenance(
    path: str | Path,
    *,
    X: np.ndarray,
    y: np.ndarray,
    task_keys: Sequence[tuple[str, str]],
    manifest_path: str | Path,
    purpose: str = "train",
    prompts: Sequence[str] | None = None,
    prompt_sha256: Sequence[str] | None = None,
    transform_version: str = PROBE_TRANSFORM_VERSION,
    builder_code_sha256: str | None = None,
    write_receipt: bool = True,
) -> Path:
    """Persist NPZ probe archive with canonical `prompt_sha256` & delegate to `save_verified_npz_with_provenance`."""
    y_bin = _validate_strict_binary_labels(y)
    bsha = builder_code_sha256 or file_sha256(Path(__file__).resolve())
    row_prompt_shas = _resolve_verified_row_prompt_shas(
        task_keys=task_keys,
        manifest_path=manifest_path,
        purpose=purpose,
        prompts=prompts,
        prompt_sha256=prompt_sha256,
    )

    save_sig = inspect.signature(save_verified_npz_with_provenance)
    extra_kwargs: dict[str, Any] = {}
    if "prompt_sha256" in save_sig.parameters:
        extra_kwargs["prompt_sha256"] = row_prompt_shas

    out_path = save_verified_npz_with_provenance(
        path,
        X=X,
        y=y_bin,
        task_keys=task_keys,
        manifest_path=manifest_path,
        transform_version=transform_version,
        builder_code_sha256=bsha,
        purpose=purpose,
        write_receipt=write_receipt,
        **extra_kwargs,
    )

    # Ensure `prompt_sha256` array is always present inside the NPZ archive & receipt SHA matches
    existing = np.load(out_path, allow_pickle=False)
    if "prompt_sha256" not in existing.files:
        arrays = {k: existing[k] for k in existing.files}
        arrays["prompt_sha256"] = np.asarray(row_prompt_shas, dtype=str)
        np.savez(out_path, **arrays)
        receipt_path = out_path.with_suffix(out_path.suffix + ".provenance.json")
        if write_receipt and receipt_path.exists():
            rec = json.loads(receipt_path.read_text(encoding="utf-8"))
            rec["artifact_file_sha256"] = file_sha256(out_path)
            rec["prompt_merkle_sha256"] = canonical_sha256(row_prompt_shas)
            receipt_path.write_text(
                json.dumps(rec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
    return out_path


def _verify_val_calibrate_npz_provenance(
    npz_path: str | Path,
    *,
    manifest_path: Path,
    purpose: str,
    expected_builder_sha256: str | None = None,
) -> dict[str, Any]:
    """Verify `VAL_CALIBRATE` NPZ using identical pinned-index & schema checks as `verify_npz_provenance`."""
    manifest = load_manifest(manifest_path, purpose=purpose, require_pinned_index=True)
    expected_mhash = str(manifest["payload_sha256"])
    expected_mfsha = file_sha256(manifest_path)
    allowed_tasks: dict[tuple[str, str], str] = {
        (str(t["domain"]), str(t["task_id"])): str(t.get("source_task_sha256", ""))
        for t in manifest["tasks"]
    }

    p = Path(npz_path)
    if not p.exists():
        raise FileNotFoundError(f"NPZ archive not found: {p}")

    receipt_path = p.with_suffix(p.suffix + ".provenance.json")
    receipt_builder_sha = expected_builder_sha256
    if receipt_path.exists():
        rec = json.loads(receipt_path.read_text(encoding="utf-8"))
        rec_fsha = rec.get("artifact_file_sha256") or rec.get("dataset_file_sha256")
        if rec_fsha != file_sha256(p):
            raise ValueError(f"NPZ PROVENANCE RECEIPT MISMATCH: {p.name} modified after build receipt!")
        if rec.get("manifest_file_sha256") != expected_mfsha:
            raise ValueError("NPZ PROVENANCE RECEIPT MISMATCH: manifest_file_sha256 mismatch!")
        if not receipt_builder_sha:
            receipt_builder_sha = rec.get("builder_code_sha256")

    data = np.load(p, allow_pickle=False)
    required = {
        "X",
        "y",
        "domains",
        "task_ids",
        "source_task_sha256",
        "manifest_payload_sha256",
        "manifest_file_sha256",
        "transform_version",
        "builder_code_sha256",
        "feature_sha256",
        "prompt_sha256",
    }
    missing = required - set(data.files)
    if missing:
        raise ValueError(
            f"NPZ PROVENANCE MISSING in {p.name}: missing required provenance arrays: {sorted(missing)}"
        )

    def _scalar_str(arr: Any) -> str:
        return str(arr.item() if arr.ndim == 0 else arr[0])

    if _scalar_str(data["manifest_payload_sha256"]) != expected_mhash:
        raise ValueError(f"NPZ {p.name}: manifest_payload_sha256 mismatch")
    if _scalar_str(data["manifest_file_sha256"]) != expected_mfsha:
        raise ValueError(f"NPZ {p.name}: manifest_file_sha256 mismatch")
    tver = _scalar_str(data["transform_version"]).strip()
    if tver not in APPROVED_TRANSFORM_VERSIONS:
        raise ValueError(f"NPZ {p.name}: unapproved transform_version {tver!r}")
    bsha = _scalar_str(data["builder_code_sha256"]).strip()
    if len(bsha) != 64 or (receipt_builder_sha and bsha != receipt_builder_sha):
        raise ValueError(f"NPZ {p.name}: invalid or mismatched builder_code_sha256")

    X = np.asarray(data["X"])
    y_bin = _validate_strict_binary_labels(data["y"])
    n_rows = int(len(y_bin))
    if X.ndim != 2 or X.shape[0] != n_rows or X.shape[1] == 0:
        raise ValueError(f"NPZ {p.name}: invalid X/y shapes {X.shape}, {y_bin.shape}")
    if not np.all(np.isfinite(X)):
        raise ValueError(f"NPZ {p.name}: X contains NaN/Inf")
    if (
        len(data["domains"]) != n_rows
        or len(data["task_ids"]) != n_rows
        or len(data["source_task_sha256"]) != n_rows
        or len(data["prompt_sha256"]) != n_rows
    ):
        raise ValueError(f"NPZ {p.name}: provenance array length mismatch")

    fh = hashlib.sha256()
    fh.update(np.ascontiguousarray(X).tobytes())
    fh.update(np.ascontiguousarray(data["y"]).tobytes())
    for d_val, t_val in zip(data["domains"], data["task_ids"]):
        fh.update(f"{d_val}::{t_val}\n".encode("utf-8"))
    if fh.hexdigest() != _scalar_str(data["feature_sha256"]):
        # Also accept feature_sha256 if manifests.py bound prompt_sha256 into feature_sha256
        fh2 = hashlib.sha256()
        fh2.update(np.ascontiguousarray(X).tobytes())
        fh2.update(np.ascontiguousarray(data["y"]).tobytes())
        for d_val, t_val, p_val in zip(data["domains"], data["task_ids"], data["prompt_sha256"]):
            fh2.update(f"{d_val}::{t_val}::{p_val}\n".encode("utf-8"))
        if fh2.hexdigest() != _scalar_str(data["feature_sha256"]):
            raise ValueError(f"NPZ {p.name}: feature_sha256 tamper mismatch")

    for i in range(n_rows):
        key = (str(data["domains"][i]), str(data["task_ids"][i]))
        if key not in allowed_tasks:
            raise PermissionError(
                f"NPZ PROVENANCE VIOLATION at row {i}: task {key} not in {manifest_path.name}"
            )
        thash = str(data["source_task_sha256"][i])
        expected_thash = allowed_tasks[key]
        if not expected_thash or thash != expected_thash:
            raise ValueError(
                f"NPZ PROVENANCE VIOLATION at row {i}: source_task_sha256 mismatch for {key}"
            )

    return {
        "status": "OK_NPZ_PROVENANCE_VERIFIED",
        "file": str(p),
        "file_sha256": file_sha256(p),
        "n_rows": n_rows,
        "manifest_name": manifest["manifest_name"],
        "manifest_role": manifest["role"],
        "manifest_payload_sha256": expected_mhash,
        "manifest_file_sha256": expected_mfsha,
    }


def verify_hidden_states_npz_provenance(
    npz_path: str | Path,
    *,
    manifest_path: str | Path,
    purpose: str = "train",
    expected_builder_sha256: str | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Verify NPZ provenance (strict pre-cast binary `y`, `verify_npz_provenance`, canonical `prompt_sha256`)."""
    mpath = Path(manifest_path)
    manifest = load_manifest(mpath, purpose=purpose, require_pinned_index=True)

    p = Path(npz_path)
    if not p.exists():
        raise FileNotFoundError(f"NPZ archive not found: {p}")

    # Pre-check raw arrays BEFORE `verify_npz_provenance` so fractional `y=0.5` & missing `prompt_sha256`
    # ALWAYS fail loudly regardless of int casting!
    raw_data = np.load(p, allow_pickle=False)
    required_base = {
        "X",
        "y",
        "domains",
        "task_ids",
        "source_task_sha256",
        "manifest_payload_sha256",
        "manifest_file_sha256",
        "transform_version",
        "builder_code_sha256",
        "feature_sha256",
        "prompt_sha256",
    }
    missing = required_base - set(raw_data.files)
    if missing:
        raise ValueError(
            f"NPZ PROVENANCE MISSING in {p.name}: missing required provenance arrays: {sorted(missing)}"
        )
    y_arr = _validate_strict_binary_labels(raw_data["y"])

    verify_sig = inspect.signature(verify_npz_provenance)
    if purpose in {"train", "fit"} or manifest["role"] == "TRAIN_FIT":
        try:
            v_kwargs: dict[str, Any] = {
                "manifests_dir": mpath.parent,
                "allowed_manifest_name": mpath.name,
                "expected_builder_sha256": expected_builder_sha256,
            }
            if "purpose" in verify_sig.parameters:
                v_kwargs["purpose"] = purpose
            prov_info = verify_npz_provenance(npz_path, **v_kwargs)
        except ValueError as exc:
            if "missing required provenance arrays" in str(exc):
                raise ValueError(f"NPZ PROVENANCE MISSING: {exc}") from exc
            raise
    elif "purpose" in verify_sig.parameters:
        prov_info = verify_npz_provenance(
            npz_path,
            manifests_dir=mpath.parent,
            allowed_manifest_name=mpath.name,
            expected_builder_sha256=expected_builder_sha256,
            purpose=purpose,
        )
    else:
        prov_info = _verify_val_calibrate_npz_provenance(
            npz_path,
            manifest_path=mpath,
            purpose=purpose,
            expected_builder_sha256=expected_builder_sha256,
        )

    X_arr = np.asarray(raw_data["X"], dtype=np.float32)
    if len(raw_data["prompt_sha256"]) != len(y_arr):
        raise ValueError(f"NPZ {p.name}: `prompt_sha256` row count mismatch")

    task_keys = [(str(d), str(t)) for d, t in zip(raw_data["domains"], raw_data["task_ids"])]
    row_pshas = [str(ps) for ps in raw_data["prompt_sha256"]]
    _ = _resolve_verified_row_prompt_shas(
        task_keys=task_keys,
        manifest_path=mpath,
        purpose=purpose,
        prompt_sha256=row_pshas,
    )

    fsha_raw = raw_data["feature_sha256"]
    fsha = str(fsha_raw.item() if fsha_raw.ndim == 0 else fsha_raw[0])
    tver_raw = raw_data["transform_version"]
    tver = str(tver_raw.item() if tver_raw.ndim == 0 else tver_raw[0])

    prov = {
        **prov_info,
        "manifest_role": manifest["role"],
        "transform_version": tver,
        "feature_sha256": fsha,
        "arrays_sha256": fsha,
        "prompt_merkle_sha256": canonical_sha256(row_pshas),
    }
    return X_arr, y_arr, prov


def verify_alora_kv_reuse_equivalence(
    base_prefix_logits: np.ndarray,
    alora_prefix_logits: np.ndarray,
    *,
    atol: float = 1e-4,
) -> dict[str, Any]:
    """Verify bit-level / numerical equivalence of base vs aLoRA prefix representations."""
    a = np.asarray(base_prefix_logits, dtype=np.float64)
    b = np.asarray(alora_prefix_logits, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Prefix logits shape mismatch: {a.shape} vs {b.shape}")
    max_diff = float(np.max(np.abs(a - b))) if a.size else 0.0
    passed = max_diff <= atol
    return {"passed": passed, "max_abs_diff": max_diff, "atol": atol}


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z_clip = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


class LinearHiddenStateProbe:
    """Calibrated L2-regularized linear hidden-state probe (<1 MB, <1 ms CPU/GPU inference)."""

    def __init__(self, *, l2_reg: float = 1.0) -> None:
        self.l2_reg = float(l2_reg)
        self.weights: np.ndarray | None = None
        self.bias: float = 0.0
        self.temperature: float = 1.0
        self.feature_mean: np.ndarray | None = None
        self.feature_std: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> dict[str, float]:
        y_bin = _validate_strict_binary_labels(y)
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = y_bin.astype(np.float64)
        if X_arr.ndim != 2 or X_arr.shape[0] != y_arr.shape[0] or X_arr.shape[0] < 2:
            raise ValueError(
                f"Expected X shape (N>=2, D) matching y (N,), got {X_arr.shape} vs {y_arr.shape}"
            )

        self.feature_mean = X_arr.mean(axis=0)
        std = X_arr.std(axis=0)
        self.feature_std = np.where(std < 1e-6, 1.0, std)
        Xn = (X_arr - self.feature_mean) / self.feature_std

        n, d = Xn.shape
        theta0 = np.zeros(d + 1, dtype=np.float64)

        def _loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
            w = theta[:-1]
            b = theta[-1]
            logits = Xn @ w + b
            probs = _sigmoid(logits)
            loss = float(
                np.mean(np.logaddexp(0.0, logits) - y_arr * logits)
                + 0.5 * (self.l2_reg / n) * np.dot(w, w)
            )
            diff = (probs - y_arr) / n
            grad_w = Xn.T @ diff + (self.l2_reg / n) * w
            grad_b = float(np.sum(diff))
            return loss, np.concatenate([grad_w, [grad_b]])

        res = minimize(_loss_and_grad, theta0, jac=True, method="L-BFGS-B")
        self.weights = res.x[:-1].astype(np.float32)
        self.bias = float(res.x[-1])
        self.temperature = 1.0

        train_probs = self.predict_proba(X_arr)
        acc = float(np.mean((train_probs >= 0.5) == (y_arr >= 0.5)))
        return {"train_loss": round(float(res.fun), 6), "train_acc": round(acc, 4), "dim": int(d)}

    def calibrate_temperature(self, X_val: np.ndarray, y_val: np.ndarray) -> float:
        y_bin = _validate_strict_binary_labels(y_val)
        logits = self.raw_logits(X_val).astype(np.float64)
        y_arr = y_bin.astype(np.float64)

        def _nll(log_t: np.ndarray) -> float:
            t = float(np.exp(np.clip(log_t[0], -3.0, 3.0)))
            scaled = logits / t
            return float(np.mean(np.logaddexp(0.0, scaled) - y_arr * scaled))

        res = minimize(_nll, np.array([0.0]), method="BFGS")
        self.temperature = float(np.exp(np.clip(res.x[0], -3.0, 3.0)))
        return self.temperature

    def raw_logits(self, X: np.ndarray) -> np.ndarray:
        if self.weights is None or self.feature_mean is None or self.feature_std is None:
            raise RuntimeError("LinearHiddenStateProbe must be fitted or loaded before inference")
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim == 1:
            X_arr = X_arr[None, :]
        Xn = (X_arr - self.feature_mean) / self.feature_std
        return Xn @ self.weights.astype(np.float64) + self.bias

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        logits = self.raw_logits(X) / max(1e-4, self.temperature)
        return _sigmoid(logits).astype(np.float32)

    def footprint_bytes(self) -> int:
        if self.weights is None:
            return 0
        return int(self.weights.size * 3 * 4 + 16)

    def save_npz(self, path: str | Path) -> Path:
        if self.weights is None or self.feature_mean is None or self.feature_std is None:
            raise RuntimeError("Cannot save unfitted LinearHiddenStateProbe")
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            p,
            weights=self.weights,
            bias=np.array([self.bias], dtype=np.float32),
            temperature=np.array([self.temperature], dtype=np.float32),
            feature_mean=self.feature_mean.astype(np.float32),
            feature_std=self.feature_std.astype(np.float32),
            l2_reg=np.array([self.l2_reg], dtype=np.float32),
        )
        return p

    @classmethod
    def load_npz(cls, path: str | Path) -> LinearHiddenStateProbe:
        data = np.load(Path(path), allow_pickle=False)
        probe = cls(l2_reg=float(data["l2_reg"][0]))
        probe.weights = data["weights"].astype(np.float32)
        probe.bias = float(data["bias"][0])
        probe.temperature = float(data["temperature"][0])
        probe.feature_mean = data["feature_mean"].astype(np.float64)
        probe.feature_std = data["feature_std"].astype(np.float64)
        return probe


def train_suffix_alora_and_probe(
    cfg: SuffixALoRAConfig,
    *,
    train_hidden_npz: str | Path | None = None,
    val_hidden_npz: str | Path | None = None,
) -> dict[str, Any]:
    """Train provenance-verified Linear Probe and real PEFT `alora_invocation_tokens` adapter."""
    train_fw = TrainManifestFirewall(cfg.manifest_train_path)
    val_manifest = load_manifest(cfg.manifest_val_path, purpose="calibrate", require_pinned_index=True)

    est_mb = estimate_alora_incremental_mb(lora_r=cfg.lora_r)
    if est_mb > cfg.max_incremental_vram_mb:
        raise ValueError(
            f"Path 2B incremental footprint {est_mb} MB exceeds cap {cfg.max_incremental_vram_mb} MB"
        )

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "base_model": cfg.base_model,
        "train_manifest_sha256": train_fw.payload_sha256,
        "val_manifest_sha256": val_manifest["payload_sha256"],
        "estimated_incremental_vram_mb": est_mb,
    }

    if train_hidden_npz is not None:
        X_tr, y_tr, tr_prov = verify_hidden_states_npz_provenance(
            train_hidden_npz, manifest_path=cfg.manifest_train_path, purpose="train"
        )
        probe = LinearHiddenStateProbe(l2_reg=cfg.probe_l2_reg)
        fit_stats = probe.fit(X_tr, y_tr)
        if val_hidden_npz is not None:
            X_va, y_va, _ = verify_hidden_states_npz_provenance(
                val_hidden_npz, manifest_path=cfg.manifest_val_path, purpose="calibrate"
            )
            temp = probe.calibrate_temperature(X_va, y_va)
            fit_stats["calibrated_temperature"] = round(temp, 4)
        probe_path = probe.save_npz(out_dir / "linear_probe.npz")
        fit_stats["probe_bytes"] = probe.footprint_bytes()
        fit_stats["probe_path"] = str(probe_path)
        fit_stats["train_feature_sha256"] = tr_prov["feature_sha256"]
        fit_stats["train_arrays_sha256"] = tr_prov["arrays_sha256"]
        summary["linear_probe"] = fit_stats

    if cfg.sft_jsonl:
        mpath = train_fw.manifest_path
        verify_derived_jsonl_provenance(
            cfg.sft_jsonl,
            manifests_dir=mpath.parent,
            allowed_manifest_name=mpath.name,
        )
        sft_rows = verify_jsonl_against_firewall(
            cfg.sft_jsonl,
            train_fw,
            require_provenance=True,
            verify_canonical_content=True,
            expected_kind="sft",
        )

        import torch  # type: ignore[import-not-found]
        from datasets import Dataset  # type: ignore[import-not-found]
        from peft import LoraConfig, get_peft_model  # type: ignore[import-not-found]
        from transformers import (  # type: ignore[import-not-found]
            AutoModelForCausalLM,
            AutoTokenizer,
            Trainer,
            TrainingArguments,
            set_seed as hf_set_seed,
        )

        sig = inspect.signature(LoraConfig.__init__)
        if "alora_invocation_tokens" not in sig.parameters:
            raise NotImplementedError(
                "Installed `peft.LoraConfig` does not support `alora_invocation_tokens`. "
                "Refusing to fall back to standard LoRA + loss mask (which modifies prefix KV cache). "
                "Upgrade PEFT to a version supporting Activated LoRA or defer O3."
            )

        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(cfg.seed)
        hf_set_seed(cfg.seed)

        tokenizer = AutoTokenizer.from_pretrained(cfg.base_model, use_fast=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        marker_ids = tokenizer(cfg.invocation_marker, add_special_tokens=False)["input_ids"]

        base_model = AutoModelForCausalLM.from_pretrained(
            cfg.base_model,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None,
        )
        alora_cfg = LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            bias="none",
            task_type="CAUSAL_LM",
            alora_invocation_tokens=marker_ids,
        )
        model = get_peft_model(base_model, alora_cfg)

        samples: list[dict[str, Any]] = []
        for row in sft_rows:
            msgs = row["messages"]
            prefix_txt = render_chat_template_text(
                tokenizer,
                msgs[:-1],
                add_generation_prompt=False,
                disable_thinking=True,
            )
            target_txt = str(msgs[-1]["content"])
            full_txt = (
                f"{prefix_txt}\n{cfg.invocation_marker}\n{target_txt}{tokenizer.eos_token or ''}"
            )
            ids = list(
                tokenizer(full_txt, add_special_tokens=False, truncation=True, max_length=4096)[
                    "input_ids"
                ]
            )
            suffix_mask = build_alora_suffix_mask(
                ids, marker_ids, max_suffix_tokens=cfg.max_suffix_tokens
            )
            labels = [ids[i] if suffix_mask[i] else -100 for i in range(len(ids))]
            if all(lbl == -100 for lbl in labels):
                raise ValueError("Truncated aLoRA example has zero unmasked suffix target tokens")
            samples.append({"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels})

        alora_dir = out_dir / "suffix_alora_adapter"
        t_args = TrainingArguments(
            output_dir=str(alora_dir),
            num_train_epochs=cfg.epochs,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            learning_rate=cfg.lr,
            bf16=torch.cuda.is_available(),
            save_strategy="no",
            logging_steps=10,
            seed=cfg.seed,
            report_to=[],
        )
        trainer = Trainer(model=model, args=t_args, train_dataset=Dataset.from_list(samples))
        trainer.train()
        model.save_pretrained(str(alora_dir))
        tokenizer.save_pretrained(str(alora_dir))
        summary["suffix_alora_dir"] = str(alora_dir)
        summary["suffix_alora_examples"] = len(samples)
        summary["alora_invocation_tokens"] = marker_ids

    (out_dir / "alora_probe_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="train_alora_probe",
        description="Train Path 2B provenance-verified linear probe + real PEFT aLoRA (<0.5 GB incremental).",
    )
    p.add_argument("--base-model", default="Qwen/Qwen3-8B")
    p.add_argument("--manifest-train", default=None)
    p.add_argument("--manifest-val", default=None)
    p.add_argument("--train-hidden-npz", default=None)
    p.add_argument("--val-hidden-npz", default=None)
    p.add_argument("--sft-jsonl", default="")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--lora-r", type=int, default=16)
    args = p.parse_args(argv)

    cfg = SuffixALoRAConfig(
        base_model=args.base_model,
        manifest_train_path=args.manifest_train or str(default_train_fit_manifest()),
        manifest_val_path=args.manifest_val or str(default_val_calibrate_manifest()),
        sft_jsonl=args.sft_jsonl,
        output_dir=args.output_dir,
        lora_r=args.lora_r,
    )
    res = train_suffix_alora_and_probe(
        cfg,
        train_hidden_npz=args.train_hidden_npz,
        val_hidden_npz=args.val_hidden_npz,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
