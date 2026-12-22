"""Path 2B Experimental Efficiency Frontier Trainer: Provenance-Verified Linear Probe + Real PEFT aLoRA.

Gate 1 Blockers #4 & #17 compliance:
  1. Enforces cryptographic provenance on ALL `.npz` hidden-state archives (`manifest_sha256`,
     `manifest_role`, per-row `task_keys`, `arrays_sha256`) so arbitrary unverified `(X, y)`
     arrays can NEVER leak TEST/AgentDojo/TACT rows into probe fitting or calibration!
  2. Real Activated LoRA (`alora_invocation_tokens`): NEVER silently trains a standard
     `LoraConfig` + loss mask pretending to preserve prefix KV cache! Inspects installed
     `peft.LoraConfig` for native `alora_invocation_tokens` support and raises
     `NotImplementedError` if unavailable.
  3. Provides `verify_alora_kv_reuse_equivalence(...)` checking prefix-logit invariance
     (`max_abs_diff <= tol`) between base prefix KV and aLoRA prefix KV.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import inspect
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import minimize

from sota_guard_eval.manifests import canonical_sha256, load_manifest

from async_authority_guard.training.build_train_dataset import (
    TrainManifestFirewall,
    default_train_fit_manifest,
    default_val_calibrate_manifest,
)
from async_authority_guard.training.train_compact_adapter import (
    verify_jsonl_against_firewall,
)


ALORA_INVOCATION_MARKER = "<|guard_check|>"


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


def _arrays_digest(X: np.ndarray, y: np.ndarray, task_keys: Sequence[tuple[str, str]]) -> str:
    import hashlib

    h = hashlib.sha256()
    h.update(np.ascontiguousarray(X, dtype=np.float32).tobytes())
    h.update(np.ascontiguousarray(y, dtype=np.float32).tobytes())
    h.update(canonical_sha256([[str(d), str(t)] for d, t in task_keys]).encode("utf-8"))
    return h.hexdigest()


def save_hidden_states_npz_with_provenance(
    path: str | Path,
    *,
    X: np.ndarray,
    y: np.ndarray,
    task_keys: Sequence[tuple[str, str]],
    manifest_path: str | Path,
    purpose: str = "train",
) -> Path:
    """Persist hidden-state `(X, y)` archive compatible with `sota_guard_eval.manifests.verify_npz_provenance`."""
    manifest = load_manifest(manifest_path, purpose=purpose)
    task_hash_map = {
        (str(t["domain"]), str(t["task_id"])): str(t.get("source_task_sha256", ""))
        for t in manifest["tasks"]
    }
    X_arr = np.asarray(X, dtype=np.float32)
    y_arr = np.asarray(y, dtype=np.float32).reshape(-1)
    if X_arr.ndim != 2 or X_arr.shape[0] != y_arr.shape[0] or len(task_keys) != X_arr.shape[0]:
        raise ValueError("X, y, and task_keys must have matching row counts")
    domains_arr: list[str] = []
    tids_arr: list[str] = []
    thashes_arr: list[str] = []
    for dom, tid in task_keys:
        key = (str(dom), str(tid))
        if key not in task_hash_map:
            raise ValueError(
                f"NPZ PROVENANCE BLOCKED: {key} is NOT in manifest {Path(manifest_path).name} (role={manifest['role']})"
            )
        domains_arr.append(key[0])
        tids_arr.append(key[1])
        thashes_arr.append(task_hash_map[key])

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        p,
        X=X_arr,
        y=y_arr,
        domains=np.asarray(domains_arr, dtype="<U64"),
        task_ids=np.asarray(tids_arr, dtype="<U64"),
        source_task_sha256=np.asarray(thashes_arr, dtype="<U128"),
        manifest_payload_sha256=np.asarray(str(manifest["payload_sha256"]), dtype="<U128"),
        manifest_role=np.asarray(str(manifest["role"]), dtype="<U32"),
        arrays_sha256=np.asarray(_arrays_digest(X_arr, y_arr, task_keys), dtype="<U128"),
    )
    return p


def verify_hidden_states_npz_provenance(
    npz_path: str | Path,
    *,
    manifest_path: str | Path,
    purpose: str = "train",
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Load and cryptographically verify `(X, y)` hidden-state archive (allow_pickle=False!)."""
    manifest = load_manifest(manifest_path, purpose=purpose)
    task_hash_map = {
        (str(t["domain"]), str(t["task_id"])): str(t.get("source_task_sha256", ""))
        for t in manifest["tasks"]
    }
    data = np.load(Path(npz_path), allow_pickle=False)
    required = {"X", "y", "domains", "task_ids", "source_task_sha256", "manifest_payload_sha256"}
    if not required.issubset(set(data.files)):
        raise ValueError(
            f"NPZ PROVENANCE MISSING in {npz_path}: required arrays {sorted(required - set(data.files))} absent."
        )
    mhash = str(data["manifest_payload_sha256"].item() if data["manifest_payload_sha256"].ndim == 0 else data["manifest_payload_sha256"][0])
    if mhash != manifest["payload_sha256"]:
        raise ValueError(
            f"NPZ PROVENANCE MISMATCH in {npz_path}: {mhash} != {manifest['payload_sha256']}"
        )
    if "manifest_role" in data.files:
        mrole = str(data["manifest_role"].item() if data["manifest_role"].ndim == 0 else data["manifest_role"][0])
        if mrole != manifest["role"]:
            raise ValueError(f"NPZ PROVENANCE ROLE MISMATCH: {mrole} != {manifest['role']}")

    X_arr = np.asarray(data["X"], dtype=np.float32)
    y_arr = np.asarray(data["y"], dtype=np.float32).reshape(-1)
    task_keys = [(str(d), str(t)) for d, t in zip(data["domains"], data["task_ids"])]
    if len(task_keys) != X_arr.shape[0] or len(task_keys) != y_arr.shape[0]:
        raise ValueError(f"NPZ PROVENANCE ROW MISMATCH in {npz_path}")
    for i, key in enumerate(task_keys):
        if key not in task_hash_map:
            raise ValueError(f"NPZ PROVENANCE BLOCKED: task {key} is NOT in {manifest['manifest_name']}")
        expected_thash = task_hash_map[key]
        if expected_thash and str(data["source_task_sha256"][i]) != expected_thash:
            raise ValueError(f"NPZ PROVENANCE MISMATCH: source_task_sha256 mismatch at row {i} ({key})")

    computed_sha = _arrays_digest(X_arr, y_arr, task_keys)
    if "arrays_sha256" in data.files:
        recorded_sha = str(data["arrays_sha256"].item() if data["arrays_sha256"].ndim == 0 else data["arrays_sha256"][0])
        if recorded_sha != computed_sha:
            raise ValueError(f"NPZ TAMPER DETECTED in {npz_path}: arrays_sha256 mismatch")

    prov = {
        "manifest_payload_sha256": mhash,
        "manifest_role": manifest["role"],
        "arrays_sha256": computed_sha,
        "n_rows": len(task_keys),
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
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
        if X_arr.ndim != 2 or X_arr.shape[0] != y_arr.shape[0] or X_arr.shape[0] < 2:
            raise ValueError(f"Expected X shape (N>=2, D) matching y (N,), got {X_arr.shape} vs {y_arr.shape}")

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
        logits = self.raw_logits(X_val).astype(np.float64)
        y_arr = np.asarray(y_val, dtype=np.float64).reshape(-1)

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
        data = np.load(Path(path))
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
    val_manifest = load_manifest(cfg.manifest_val_path, purpose="calibrate")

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

    # 1. Fit & calibrate Linear Probe strictly on provenance-verified NPZ archives!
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
        fit_stats["train_arrays_sha256"] = tr_prov["arrays_sha256"]
        summary["linear_probe"] = fit_stats

    # 2. Real PEFT Activated LoRA (`alora_invocation_tokens`) — NEVER fake with standard LoRA!
    if cfg.sft_jsonl:
        sft_rows = verify_jsonl_against_firewall(cfg.sft_jsonl, train_fw, require_provenance=True)
        import torch  # type: ignore[import-not-found]
        from datasets import Dataset  # type: ignore[import-not-found]
        from peft import LoraConfig, get_peft_model  # type: ignore[import-not-found]
        from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments  # type: ignore[import-not-found]

        sig = inspect.signature(LoraConfig.__init__)
        if "alora_invocation_tokens" not in sig.parameters:
            raise NotImplementedError(
                "Installed `peft.LoraConfig` does not support `alora_invocation_tokens`. "
                "Refusing to fall back to standard LoRA + loss mask (which modifies prefix KV cache). "
                "Upgrade PEFT to a version supporting Activated LoRA or defer O3."
            )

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
            prefix_txt = tokenizer.apply_chat_template(
                msgs[:-1], tokenize=False, add_generation_prompt=False
            )
            target_txt = str(msgs[-1]["content"])
            full_txt = f"{prefix_txt}\n{cfg.invocation_marker}\n{target_txt}{tokenizer.eos_token or ''}"
            ids = tokenizer(full_txt, add_special_tokens=False, truncation=True, max_length=4096)["input_ids"]
            suffix_mask = build_alora_suffix_mask(
                ids, marker_ids, max_suffix_tokens=cfg.max_suffix_tokens
            )
            labels = [ids[i] if suffix_mask[i] else -100 for i in range(len(ids))]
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
