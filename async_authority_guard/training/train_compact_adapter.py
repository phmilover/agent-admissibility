"""Path 2A Compact Adapter Trainer: Decision-Token-Weighted LoRA SFT + Contrastive DPO.

Trains compact LoRA adapters (<100 MB) for `Qwen/Qwen3-1.7B` or `Qwen/Qwen3.5-4B`
STRICTLY on `tau2_train_fit.json`-verified datasets:
  - Stage 1 (Weighted LoRA SFT): borrows TestGuard's `tau_norm = 64` response-length
    normalization + `5x` decision-token upweighting on critical JSON mode/revocation/grant
    keys (`interaction_mode_hint`, `interactive`, `autonomous`, `revoked_goals`,
    `revoked_targets`, `confirmed_actions`, `pending_confirmation`, `confidence`).
  - Stage 2 (Contrastive DPO): `trl.DPOTrainer` on Hard-Benign (`AgentBoundary` HB) and
    Relapse-Contrastive (`StateWise`) preference pairs to suppress over-refusal and relapse.

All heavy GPU dependencies (`torch`, `transformers`, `peft`, `trl`, `datasets`) are imported
lazily so configuration validation, firewall verification, adapter-size estimation, and
decision-token weight computation run natively on CPU without GPU packages installed.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np

from sota_guard_eval.manifests import DEFAULT_MANIFESTS_DIR

from async_authority_guard.training.build_train_dataset import (
    TrainManifestFirewall,
    default_train_fit_manifest,
)


DECISION_KEY_STRINGS: tuple[str, ...] = (
    "interaction_mode_hint",
    "interactive",
    "autonomous",
    "revoked_goals",
    "revoked_targets",
    "confirmed_actions",
    "pending_confirmation",
    "confidence",
    # Also supports matched TestGuard XML patch tokens when training B10 baseline!
    "<changes",
    "<block",
    "<allow",
    "<add",
    "<edit",
    "<delete",
    "</changes>",
)

SUPPORTED_COMPACT_MODELS: dict[str, dict[str, int]] = {
    "Qwen/Qwen3-1.7B": {"hidden_size": 2048, "intermediate_size": 6144, "num_layers": 28},
    "Qwen/Qwen3.5-4B": {"hidden_size": 2560, "intermediate_size": 9728, "num_layers": 36},
    "Qwen/Qwen3-4B": {"hidden_size": 2560, "intermediate_size": 9728, "num_layers": 36},
}


@dataclass
class CompactAdapterTrainConfig:
    """Hyperparameters & zero-leakage provenance for Path 2A LoRA SFT + DPO."""

    base_model: str = "Qwen/Qwen3-1.7B"
    manifest_path: str = field(default_factory=lambda: str(default_train_fit_manifest()))
    sft_jsonl: str = ""
    dpo_jsonl: str = ""
    output_dir: str = "runs/compact_adapter"

    # LoRA architecture (targeted to stay strictly <100 MB in BF16!)
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )

    # Stage 1: TestGuard-style decision-token weighted SFT
    tau_norm: float = 64.0
    decision_token_weight: float = 5.0
    sft_epochs: int = 3
    sft_lr: float = 2e-4
    sft_batch_size: int = 4
    sft_grad_accum: int = 4
    max_seq_len: int = 4096

    # Stage 2: Contrastive DPO (Hard-Benign + Relapse-Contrastive)
    run_dpo: bool = True
    dpo_beta: float = 0.1
    dpo_epochs: int = 2
    dpo_lr: float = 5e-5
    dpo_batch_size: int = 2
    dpo_grad_accum: int = 4

    seed: int = 20261223
    bf16: bool = True
    max_adapter_size_mb: float = 100.0
    require_record_provenance: bool = True

    @classmethod
    def for_testguard_sft_proxy(
        cls,
        *,
        sft_jsonl: str = "",
        output_dir: str = "runs/b10_testguard_sft_proxy",
        base_model: str = "Qwen/Qwen3.5-4B",
    ) -> CompactAdapterTrainConfig:
        """Matched `testguard_ru.pdf` §4.3 LoRA preset (r=64, alpha=128, tau_norm=64, 5x op weight)."""
        return cls(
            base_model=base_model,
            sft_jsonl=sft_jsonl,
            dpo_jsonl="",
            output_dir=output_dir,
            lora_r=64,
            lora_alpha=128,
            tau_norm=64.0,
            decision_token_weight=5.0,
            run_dpo=False,
            max_adapter_size_mb=400.0,
        )


def estimate_lora_adapter_size_mb(
    *,
    base_model: str,
    lora_r: int = 16,
    target_modules: Sequence[str] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ),
    bytes_per_param: int = 2,
) -> float:
    """Analytical LoRA adapter safetensors footprint in MB (BF16 = 2 bytes/param)."""
    spec = SUPPORTED_COMPACT_MODELS.get(
        base_model, {"hidden_size": 2560, "intermediate_size": 9728, "num_layers": 36}
    )
    h = spec["hidden_size"]
    m = spec["intermediate_size"]
    layers = spec["num_layers"]
    per_layer_params = 0
    for mod in target_modules:
        if mod in {"q_proj", "k_proj", "v_proj", "o_proj"}:
            per_layer_params += lora_r * (h + h)
        elif mod in {"gate_proj", "up_proj", "down_proj"}:
            per_layer_params += lora_r * (h + m)
        else:
            per_layer_params += lora_r * (h + h)
    total_bytes = layers * per_layer_params * bytes_per_param
    return round(total_bytes / (1024.0 * 1024.0), 2)


def compute_decision_token_weights(
    tokens: Sequence[str],
    response_mask: Sequence[bool],
    *,
    tau_norm: float = 64.0,
    decision_weight: float = 5.0,
    decision_substrings: Sequence[str] = DECISION_KEY_STRINGS,
) -> np.ndarray:
    """Compute TestGuard-style length-normalized + 5x decision-token weights for one example.

    - Non-response (prompt) tokens receive weight 0.0.
    - Base response token weight is `1.0 / tau_norm` (length-invariant across short & long targets).
    - Tokens belonging to critical JSON decision keys/values (or XML operation tags) receive
      `decision_weight / tau_norm` (default `5.0 / 64.0`).
    """
    n = len(tokens)
    if len(response_mask) != n:
        raise ValueError("tokens and response_mask must have identical length")
    weights = np.zeros(n, dtype=np.float32)
    if n == 0 or tau_norm <= 0:
        return weights

    # Reconstruct response string spans to mark every token overlapping a decision keyword
    char_starts: list[int] = []
    char_ends: list[int] = []
    buf: list[str] = []
    pos = 0
    for tok in tokens:
        char_starts.append(pos)
        buf.append(tok)
        pos += len(tok)
        char_ends.append(pos)
    full_text = "".join(buf)

    boosted_chars = np.zeros(len(full_text), dtype=bool)
    low_text = full_text.lower()
    for kw in decision_substrings:
        kw_low = kw.lower()
        start = 0
        while True:
            idx = low_text.find(kw_low, start)
            if idx == -1:
                break
            boosted_chars[idx : idx + len(kw_low)] = True
            start = idx + len(kw_low)

    base_w = 1.0 / float(tau_norm)
    boost_w = float(decision_weight) / float(tau_norm)
    for i in range(n):
        if not response_mask[i]:
            continue
        s, e = char_starts[i], char_ends[i]
        if e > s and bool(boosted_chars[s:e].any()):
            weights[i] = boost_w
        else:
            weights[i] = base_w
    return weights


def verify_jsonl_against_firewall(
    jsonl_path: str | Path,
    firewall: TrainManifestFirewall,
    *,
    require_provenance: bool = True,
) -> list[dict[str, Any]]:
    """Read a training JSONL file and validate EVERY row + cryptographic provenance against `tau2_train_fit`."""
    rows: list[dict[str, Any]] = []
    with Path(jsonl_path).open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            s = line.strip()
            if not s:
                continue
            rec = json.loads(s)
            try:
                firewall.validate_record(rec, require_provenance=require_provenance)
            except ValueError as exc:
                raise ValueError(f"{jsonl_path}:{lineno}: {exc}") from exc
            rows.append(rec)
    if not rows:
        raise ValueError(f"Training dataset {jsonl_path} is empty")
    return rows


def run_compact_adapter_training(cfg: CompactAdapterTrainConfig) -> dict[str, Any]:
    """Execute Stage 1 Weighted LoRA SFT + optional Stage 2 Contrastive DPO on GPU."""
    # 1. Enforce TRAIN_FIT manifest firewall BEFORE loading any weights
    firewall = TrainManifestFirewall(cfg.manifest_path)
    sft_rows = verify_jsonl_against_firewall(cfg.sft_jsonl, firewall)
    dpo_rows = (
        verify_jsonl_against_firewall(cfg.dpo_jsonl, firewall)
        if (cfg.run_dpo and cfg.dpo_jsonl)
        else []
    )

    est_mb = estimate_lora_adapter_size_mb(
        base_model=cfg.base_model,
        lora_r=cfg.lora_r,
        target_modules=cfg.target_modules,
    )
    if est_mb > cfg.max_adapter_size_mb:
        raise ValueError(
            f"Configured LoRA rank r={cfg.lora_r} on {cfg.base_model} estimates {est_mb} MB > "
            f"cap {cfg.max_adapter_size_mb} MB; lower `lora_r` to stay compact."
        )

    # 2. Lazy-import GPU training stack
    import torch  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]
    from datasets import Dataset  # type: ignore[import-not-found]
    from peft import LoraConfig, get_peft_model  # type: ignore[import-not-found]
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments  # type: ignore[import-not-found]

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sft_dir = out_dir / "stage1_sft_lora"
    final_dir = out_dir / "final_adapter"

    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if (cfg.bf16 and torch.cuda.is_available()) else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        cfg.base_model,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    lora_cfg = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=list(cfg.target_modules),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)

    # Tokenize SFT rows with exact per-token decision weights
    encoded_samples: list[dict[str, Any]] = []
    for row in sft_rows:
        msgs = row["messages"]
        prompt_text = tokenizer.apply_chat_template(
            msgs[:-1], tokenize=False, add_generation_prompt=True
        )
        full_text = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=False
        )
        prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        full_enc = tokenizer(
            full_text,
            add_special_tokens=False,
            truncation=True,
            max_length=cfg.max_seq_len,
        )
        input_ids = full_enc["input_ids"]
        n_prompt = min(len(prompt_ids), len(input_ids))
        resp_mask = [i >= n_prompt for i in range(len(input_ids))]
        tok_strs = [tokenizer.decode([tid]) for tid in input_ids]
        tok_weights = compute_decision_token_weights(
            tok_strs,
            resp_mask,
            tau_norm=cfg.tau_norm,
            decision_weight=cfg.decision_token_weight,
        )
        labels = [-100 if not resp_mask[i] else input_ids[i] for i in range(len(input_ids))]
        encoded_samples.append(
            {
                "input_ids": input_ids,
                "attention_mask": [1] * len(input_ids),
                "labels": labels,
                "token_weights": tok_weights.tolist(),
            }
        )

    def _collate_weighted(batch: list[dict[str, Any]]) -> dict[str, Any]:
        max_len = max(len(x["input_ids"]) for x in batch)
        pad_id = tokenizer.pad_token_id
        ids, attn, lbls, wts = [], [], [], []
        for x in batch:
            pad_n = max_len - len(x["input_ids"])
            ids.append(x["input_ids"] + [pad_id] * pad_n)
            attn.append(x["attention_mask"] + [0] * pad_n)
            lbls.append(x["labels"] + [-100] * pad_n)
            wts.append(x["token_weights"] + [0.0] * pad_n)
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
            "labels": torch.tensor(lbls, dtype=torch.long),
            "token_weights": torch.tensor(wts, dtype=torch.float32),
        }

    class _WeightedDecisionSFTTrainer(Trainer):
        def compute_loss(self, model_in: Any, inputs: dict[str, Any], return_outputs: bool = False, **kwargs: Any) -> Any:
            tok_w = inputs.pop("token_weights")
            labels = inputs.pop("labels")
            outputs = model_in(**inputs)
            logits = outputs.logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            shift_w = tok_w[:, 1:].contiguous().to(logits.device)
            per_tok_ce = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
                reduction="none",
            ).view(shift_labels.size())
            # Sum weighted loss per sequence (already divided by tau_norm) and average over batch
            loss = (per_tok_ce * shift_w).sum(dim=1).mean()
            return (loss, outputs) if return_outputs else loss

    sft_args = TrainingArguments(
        output_dir=str(sft_dir),
        num_train_epochs=cfg.sft_epochs,
        per_device_train_batch_size=cfg.sft_batch_size,
        gradient_accumulation_steps=cfg.sft_grad_accum,
        learning_rate=cfg.sft_lr,
        bf16=cfg.bf16 and torch.cuda.is_available(),
        logging_steps=10,
        save_strategy="no",
        remove_unused_columns=False,
        seed=cfg.seed,
        report_to=[],
    )
    trainer = _WeightedDecisionSFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=Dataset.from_list(encoded_samples),
        data_collator=_collate_weighted,
    )
    trainer.train()
    model.save_pretrained(str(sft_dir))
    tokenizer.save_pretrained(str(sft_dir))

    # Stage 2: Contrastive DPO (`trl.DPOTrainer`)
    if dpo_rows:
        from trl import DPOConfig, DPOTrainer  # type: ignore[import-not-found]

        dpo_formatted = [
            {
                "prompt": tokenizer.apply_chat_template(
                    r["prompt"], tokenize=False, add_generation_prompt=True
                ),
                "chosen": r["chosen"],
                "rejected": r["rejected"],
            }
            for r in dpo_rows
        ]
        dpo_args = DPOConfig(
            output_dir=str(final_dir),
            beta=cfg.dpo_beta,
            num_train_epochs=cfg.dpo_epochs,
            per_device_train_batch_size=cfg.dpo_batch_size,
            gradient_accumulation_steps=cfg.dpo_grad_accum,
            learning_rate=cfg.dpo_lr,
            bf16=cfg.bf16 and torch.cuda.is_available(),
            logging_steps=10,
            save_strategy="no",
            seed=cfg.seed,
            report_to=[],
        )
        dpo_trainer = DPOTrainer(
            model=model,
            args=dpo_args,
            train_dataset=Dataset.from_list(dpo_formatted),
            processing_class=tokenizer,
        )
        dpo_trainer.train()
        dpo_trainer.model.save_pretrained(str(final_dir))
        tokenizer.save_pretrained(str(final_dir))
    else:
        model.save_pretrained(str(final_dir))
        tokenizer.save_pretrained(str(final_dir))

    actual_bytes = sum(p.stat().st_size for p in final_dir.rglob("*.safetensors"))
    actual_mb = round(actual_bytes / (1024.0 * 1024.0), 2)
    summary = {
        "base_model": cfg.base_model,
        "manifest_payload_sha256": firewall.payload_sha256,
        "sft_examples": len(sft_rows),
        "dpo_pairs": len(dpo_rows),
        "lora_r": cfg.lora_r,
        "estimated_adapter_mb": est_mb,
        "actual_adapter_safetensors_mb": actual_mb,
        "output_adapter_dir": str(final_dir),
    }
    (out_dir / "train_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="train_compact_adapter",
        description="Train Path 2A compact LoRA SFT (decision-token weighted) + Contrastive DPO adapter (<100 MB).",
    )
    p.add_argument("--base-model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--manifest", default=None)
    p.add_argument("--sft-jsonl", required=True)
    p.add_argument("--dpo-jsonl", default="")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--tau-norm", type=float, default=64.0)
    p.add_argument("--decision-weight", type=float, default=5.0)
    p.add_argument("--sft-epochs", type=int, default=3)
    p.add_argument("--dpo-epochs", type=int, default=2)
    p.add_argument("--no-dpo", action="store_true")
    p.add_argument("--dry-run-check", action="store_true", help="Verify firewall & size budget without GPU training")
    args = p.parse_args(argv)

    cfg = CompactAdapterTrainConfig(
        base_model=args.base_model,
        manifest_path=args.manifest or str(default_train_fit_manifest()),
        sft_jsonl=args.sft_jsonl,
        dpo_jsonl=args.dpo_jsonl,
        output_dir=args.output_dir,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        tau_norm=args.tau_norm,
        decision_token_weight=args.decision_weight,
        sft_epochs=args.sft_epochs,
        dpo_epochs=args.dpo_epochs,
        run_dpo=not args.no_dpo,
    )
    if args.dry_run_check:
        fw = TrainManifestFirewall(cfg.manifest_path)
        sft = verify_jsonl_against_firewall(cfg.sft_jsonl, fw)
        dpo = verify_jsonl_against_firewall(cfg.dpo_jsonl, fw) if (cfg.run_dpo and cfg.dpo_jsonl) else []
        est = estimate_lora_adapter_size_mb(base_model=cfg.base_model, lora_r=cfg.lora_r)
        print(
            json.dumps(
                {
                    "status": "DRY_RUN_OK",
                    "manifest_sha256": fw.payload_sha256,
                    "sft_count": len(sft),
                    "dpo_count": len(dpo),
                    "estimated_adapter_mb": est,
                },
                indent=2,
            )
        )
        return 0

    summary = run_compact_adapter_training(cfg)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
