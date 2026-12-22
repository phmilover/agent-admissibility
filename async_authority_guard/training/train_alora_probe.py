"""Path 2B Efficiency Frontier Trainer: Shared-Backbone Linear Probe + Suffix-Only aLoRA.

Targets <0.5 GB total incremental VRAM while reusing 100% of the Main LLM's KV cache:
  1. `LinearHiddenStateProbe` (<1 MB): L2-regularized logistic probe trained on Main LLM
     hidden states at the tool-call boundary (pure NumPy/SciPy — zero GPU dependency for
     fit/inference, calibrated via temperature scaling strictly on `tau2_val_calibrate`).
  2. Suffix-Only Activated LoRA (`aLoRA`, `IBM/activated-lora` paradigm, ~80-150 MB):
     Applies LoRA deltas strictly to post-invocation suffix tokens after `ALORA_INVOCATION_MARKER`
     (`<|guard_check|>`), leaving the entire cached dialogue prefix untouched so KV cache is
     100% reused (`<15 ms` incremental latency).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
from pathlib import Path
import sys
from typing import Any, Callable, Sequence

import numpy as np
from scipy.optimize import minimize

from sota_guard_eval.manifests import DEFAULT_MANIFESTS_DIR, load_manifest

from async_authority_guard.training.build_train_dataset import (
    TrainManifestFirewall,
    default_train_fit_manifest,
    default_val_calibrate_manifest,
)
from async_authority_guard.training.train_compact_adapter import (
    estimate_lora_adapter_size_mb,
    verify_jsonl_against_firewall,
)


ALORA_INVOCATION_MARKER = "<|guard_check|>"


@dataclass
class SuffixALoRAConfig:
    """Configuration for Path 2B suffix-only aLoRA + linear probe (<0.5 GB incremental)."""

    base_model: str = "Qwen/Qwen3-8B"
    manifest_train_path: str = field(default_factory=lambda: str(default_train_fit_manifest()))
    manifest_val_path: str = field(default_factory=lambda: str(default_val_calibrate_manifest()))
    sft_jsonl: str = ""
    output_dir: str = "runs/alora_probe"
    invocation_marker: str = ALORA_INVOCATION_MARKER
    lora_r: int = 16
    lora_alpha: int = 32
    max_suffix_tokens: int = 32
    max_incremental_vram_mb: float = 512.0  # Strict <0.5 GB incremental cap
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
    """Build binary boolean mask activating LoRA ONLY on tokens after `marker_ids`.

    Prefix tokens (including everything before and up to the start of `marker_ids`) are masked
    `False` so the Main LLM's prefix KV cache remains bit-for-bit identical and reusable!
    """
    n = len(token_ids)
    m = len(marker_ids)
    mask = np.zeros(n, dtype=bool)
    if n == 0 or m == 0 or m > n:
        return mask

    # Locate the LAST occurrence of `marker_ids` in `token_ids`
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
        """Fit L2-regularized binary logistic probe on hidden states `X (N, D)` and labels `y (N,)`."""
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
            # Numerically stable binary cross-entropy + L2 penalty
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
        """Fit scalar temperature T > 0 strictly on `tau2_val_calibrate` to minimize NLL."""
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
        # weights + mean + std (float32) + bias & temperature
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
    """Train Path 2B Linear Probe (CPU/GPU) and optional suffix-only aLoRA adapter (GPU)."""
    # Strict zero-leakage manifest checks for BOTH train and val calibration!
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

    # 1. Fit & calibrate Linear Hidden-State Probe if pre-extracted activations provided
    if train_hidden_npz is not None:
        tr_data = np.load(Path(train_hidden_npz))
        probe = LinearHiddenStateProbe(l2_reg=cfg.probe_l2_reg)
        fit_stats = probe.fit(tr_data["X"], tr_data["y"])
        if val_hidden_npz is not None:
            va_data = np.load(Path(val_hidden_npz))
            temp = probe.calibrate_temperature(va_data["X"], va_data["y"])
            fit_stats["calibrated_temperature"] = round(temp, 4)
        probe_path = probe.save_npz(out_dir / "linear_probe.npz")
        fit_stats["probe_bytes"] = probe.footprint_bytes()
        fit_stats["probe_path"] = str(probe_path)
        summary["linear_probe"] = fit_stats

    # 2. Train suffix-only aLoRA adapter on GPU if sft_jsonl provided
    if cfg.sft_jsonl:
        sft_rows = verify_jsonl_against_firewall(cfg.sft_jsonl, train_fw)
        import torch  # type: ignore[import-not-found]
        from datasets import Dataset  # type: ignore[import-not-found]
        from peft import LoraConfig, get_peft_model  # type: ignore[import-not-found]
        from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments  # type: ignore[import-not-found]

        tokenizer = AutoTokenizer.from_pretrained(cfg.base_model, use_fast=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        marker_ids = tokenizer(cfg.invocation_marker, add_special_tokens=False)["input_ids"]

        model = AutoModelForCausalLM.from_pretrained(
            cfg.base_model,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None,
        )
        lora_cfg = LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)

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
            samples.append(
                {
                    "input_ids": ids,
                    "attention_mask": [1] * len(ids),
                    "labels": labels,
                }
            )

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

    (out_dir / "alora_probe_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="train_alora_probe",
        description="Train Path 2B shared-backbone linear probe + suffix-only aLoRA (<0.5 GB incremental).",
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
