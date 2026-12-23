"""Path 2A Compact Adapter Trainer: Decision-Token-Weighted LoRA SFT + Contrastive DPO.

Gate 1+2 Blockers #4b, #15, #22 compliance:
  - Deterministic seeding (`random.seed`, `np.random.seed`, `torch.manual_seed`,
    `transformers.set_seed`) BEFORE loading base model weights or initializing `LoraConfig`.
  - Full cryptographic provenance verification via BOTH `TrainManifestFirewall` AND
    `sota_guard_eval.manifests.verify_derived_jsonl_provenance(...)` on SFT and DPO JSONLs.
  - Strict fail-loud DPO requirement: `cfg.run_dpo=True` requires an existing non-empty
    `dpo_jsonl` (raises `ValueError`, never silently falls back to SFT-only!).
  - Exact inference chat-template alignment: renders SFT and DPO prompts with
    `enable_thinking=False` (with graceful fallback for tokenizers without `enable_thinking`),
    asserts `full_ids[:len(prompt_ids)] == prompt_ids`, and rejects truncated examples with
    zero unmasked target tokens (`all(l == -100)`).
  - §4.3 post-marker decision-token upweighting (`5x / tau_norm`) on the value token(s)
    immediately following compact JSON keys (`"m":`, `"rg":`, `"rt":`, `"ca":`, `"pc":`, `"c":`),
    long JSON keys, and XML tags (`<changes`, `<block`, `<allow`, `<add`, `<edit`, `<scope`,
    `<delete`).
  - CLI `--preset {default,testguard-b10}`, post-save adapter size check `<= max_adapter_size_mb`,
    and cryptographic `adapter_sha256` (`compute_adapter_dir_sha256`) recorded in
    `train_summary.json`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
from pathlib import Path
import random
import re
import sys
from typing import Any, Mapping, Sequence

import numpy as np

from sota_guard_eval.manifests import verify_derived_jsonl_provenance

from async_authority_guard.async_tracker import DELTA_EXTRACTOR_SYSTEM_PROMPT
from async_authority_guard.registry import compute_adapter_dir_sha256
from async_authority_guard.training.build_train_dataset import (
    TrainManifestFirewall,
    default_train_fit_manifest,
)


DECISION_KEY_STRINGS: tuple[str, ...] = (
    '"m":',
    '"rg":',
    '"rt":',
    '"ca":',
    '"pc":',
    '"c":',
    '"interaction_mode_hint":',
    '"revoked_goals":',
    '"revoked_targets":',
    '"confirmed_actions":',
    '"pending_confirmation":',
    '"confidence":',
    "<changes",
    "<block",
    "<allow",
    "<add",
    "<edit",
    "<scope",
    "<delete",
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

    # LoRA architecture (targeted to stay strictly <100 MB in BF16 for O2!)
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

    # Stage 1: TestGuard-style §4.3 post-marker decision-token weighted SFT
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
    disable_thinking: bool = True
    max_adapter_size_mb: float = 100.0
    require_record_provenance: bool = True

    @classmethod
    def for_testguard_sft_proxy(
        cls,
        *,
        sft_jsonl: str = "",
        output_dir: str = "runs/b10_testguard_sft_proxy",
        base_model: str = "Qwen/Qwen3.5-4B",
        manifest_path: str | None = None,
    ) -> CompactAdapterTrainConfig:
        """Matched `testguard_ru.pdf` §4.3 LoRA preset (r=64, alpha=128, tau_norm=64, 5x op weight)."""
        return cls(
            base_model=base_model,
            manifest_path=manifest_path or str(default_train_fit_manifest()),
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


def _mark_json_post_colon_value(text: str, after_colon: int, boosted: np.ndarray) -> None:
    """Mark the JSON value span immediately following a `"<decision_key>":` marker."""
    n = len(text)
    pos = after_colon
    while pos < n and text[pos] in " \t\r\n":
        pos += 1
    if pos >= n:
        return

    ch = text[pos]
    if ch == '"':
        # String value: mark inner characters (or both quotes if empty `""`)
        end_q = text.find('"', pos + 1)
        if end_q == -1:
            boosted[pos + 1 : n] = True
        elif end_q == pos + 1:
            boosted[pos : end_q + 1] = True
        else:
            boosted[pos + 1 : end_q] = True
    elif ch == "[":
        end_b = text.find("]", pos + 1)
        close_idx = (end_b + 1) if end_b != -1 else n
        inner = text[pos + 1 : end_b] if end_b != -1 else text[pos + 1 :]
        if not inner.strip():
            # Empty list `[]`: boost the `[]` decision span itself
            boosted[pos:close_idx] = True
        else:
            # Non-empty list `["cancel_order", ...]`: boost quoted element values inside `[...]`
            marked_any = False
            for m in re.finditer(r'"([^"]+)"', inner):
                s_off = pos + 1 + m.start(1)
                e_off = pos + 1 + m.end(1)
                boosted[s_off:e_off] = True
                marked_any = True
            if not marked_any:
                boosted[pos + 1 : (end_b if end_b != -1 else n)] = True
    else:
        # Scalar literal (`null`, `true`, `false`, or numeric confidence `0.95`)
        m = re.match(r"[A-Za-z0-9_.+-]+", text[pos:])
        if m:
            boosted[pos : pos + m.end()] = True
        else:
            boosted[pos : min(n, pos + 1)] = True


def _mark_xml_post_tag_value(
    text: str,
    tag_start: int,
    after_tag: int,
    tag_low: str,
    boosted: np.ndarray,
) -> None:
    """Mark the post-marker operation/value token(s) immediately following an XML tag (§4.3)."""
    n = len(text)
    tail = text[after_tag:]
    if tag_low == "<changes":
        m_self = re.match(r"\s*(/>)", tail)
        if m_self:
            boosted[after_tag + m_self.start(1) : after_tag + m_self.end(1)] = True
            return
        m_next_op = re.match(r"\s*>\s*<\s*([A-Za-z_][A-Za-z0-9_-]*)", tail)
        if m_next_op:
            boosted[after_tag + m_next_op.start(1) : after_tag + m_next_op.end(1)] = True
            return
        m_tok = re.match(r"\s*([^\s<]+)", tail)
        if m_tok:
            boosted[after_tag + m_tok.start(1) : after_tag + m_tok.end(1)] = True
        return

    # Operation tags (`<block`, `<allow`, `<add`, `<edit`, `<scope`, `<delete`):
    # 1) Mark the operation name right after `<` (e.g. `block`, `scope`, `delete`), AND
    # 2) Mark the immediate post-tag attribute/value span up to the first attribute value or `/>`.
    if after_tag > tag_start + 1:
        boosted[tag_start + 1 : after_tag] = True
    m_self = re.match(r"\s*(/>)", tail)
    if m_self:
        boosted[after_tag + m_self.start(1) : after_tag + m_self.end(1)] = True
        return
    m_attr = re.match(r'\s+[A-Za-z_][A-Za-z0-9_-]*\s*=\s*(?:"([^"]*)"|\'([^\']*)\')', tail)
    if m_attr:
        g_idx = 1 if m_attr.group(1) is not None else 2
        if m_attr.end(g_idx) > m_attr.start(g_idx):
            boosted[after_tag + m_attr.start(g_idx) : after_tag + m_attr.end(g_idx)] = True
        else:
            boosted[after_tag : after_tag + m_attr.end()] = True
        return
    m_tok = re.match(r"\s*([^\s>]+)", tail)
    if m_tok:
        boosted[after_tag + m_tok.start(1) : after_tag + m_tok.end(1)] = True


def compute_decision_token_weights(
    tokens: Sequence[str],
    response_mask: Sequence[bool],
    *,
    tau_norm: float = 64.0,
    decision_weight: float = 5.0,
    decision_substrings: Sequence[str] = DECISION_KEY_STRINGS,
) -> np.ndarray:
    """Compute TestGuard §4.3 length-normalized + post-marker decision-token weights.

    - Non-response (prompt) tokens receive weight `0.0`.
    - Base response token weight is `1.0 / tau_norm` (length-invariant across short & long targets).
    - Value token(s) immediately following critical JSON decision keys (`"m":`, `"rg":`, `"rt":`,
      `"ca":`, `"pc":`, `"c":`, and long-form equivalents) or XML tags (`<changes`, `<block`,
      `<allow`, `<add`, `<edit`, `<scope`, `<delete`) receive `decision_weight / tau_norm`.
    """
    n = len(tokens)
    if len(response_mask) != n:
        raise ValueError("tokens and response_mask must have identical length")
    weights = np.zeros(n, dtype=np.float32)
    if n == 0 or tau_norm <= 0:
        return weights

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
        kw_strip = kw.strip()
        if not kw_strip:
            continue
        kw_low = kw_strip.lower()

        if kw_low.endswith(":"):
            key_core = kw_low[:-1].strip().strip('"')
            pat = re.compile(rf'"{re.escape(key_core)}"\s*:', re.IGNORECASE)
            for m in pat.finditer(full_text):
                _mark_json_post_colon_value(full_text, m.end(), boosted_chars)
        elif kw_low.startswith("<"):
            start = 0
            while True:
                idx = low_text.find(kw_low, start)
                if idx == -1:
                    break
                after = idx + len(kw_low)
                # Ensure exact XML tag boundary (not a prefix of another tag name)
                if after == len(low_text) or not (low_text[after].isalnum() or low_text[after] in "_-"):
                    _mark_xml_post_tag_value(full_text, idx, after, kw_low, boosted_chars)
                start = after
        else:
            # Generic custom substring fallback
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


def render_chat_template_text(
    tokenizer: Any,
    messages: Sequence[Mapping[str, Any]],
    *,
    add_generation_prompt: bool,
    disable_thinking: bool = True,
) -> str:
    """Render chat template with `enable_thinking=False`, falling back gracefully if unsupported."""
    msg_list = [dict(m) for m in messages]
    if disable_thinking:
        try:
            return str(
                tokenizer.apply_chat_template(
                    msg_list,
                    tokenize=False,
                    add_generation_prompt=add_generation_prompt,
                    enable_thinking=False,
                )
            )
        except (TypeError, ValueError):
            pass
    return str(
        tokenizer.apply_chat_template(
            msg_list,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )
    )


def format_dpo_prompt_text(
    tokenizer: Any,
    row: Mapping[str, Any],
    *,
    disable_thinking: bool = True,
) -> str:
    """Render a DPO row's prompt identically to SFT & inference (`enable_thinking=False`)."""
    prompt_msgs = row.get("prompt_messages")
    if isinstance(prompt_msgs, list) and len(prompt_msgs) >= 1:
        return render_chat_template_text(
            tokenizer,
            prompt_msgs,
            add_generation_prompt=True,
            disable_thinking=disable_thinking,
        )
    raw_prompt = row.get("prompt")
    if isinstance(raw_prompt, list) and len(raw_prompt) >= 1:
        return render_chat_template_text(
            tokenizer,
            raw_prompt,
            add_generation_prompt=True,
            disable_thinking=disable_thinking,
        )
    return render_chat_template_text(
        tokenizer,
        [
            {"role": "system", "content": DELTA_EXTRACTOR_SYSTEM_PROMPT},
            {"role": "user", "content": str(raw_prompt or "")},
        ],
        add_generation_prompt=True,
        disable_thinking=disable_thinking,
    )


def encode_sft_example_strict(
    tokenizer: Any,
    messages: Sequence[Mapping[str, Any]],
    *,
    max_seq_len: int = 4096,
    tau_norm: float = 64.0,
    decision_weight: float = 5.0,
    disable_thinking: bool = True,
) -> dict[str, Any]:
    """Encode one SFT example enforcing `enable_thinking=False`, prefix invariance & non-empty target."""
    if len(messages) < 2 or str(messages[-1].get("role", "")).lower() != "assistant":
        raise ValueError("SFT example `messages` must have >=2 turns ending with `role == 'assistant'`")

    prompt_text = render_chat_template_text(
        tokenizer,
        messages[:-1],
        add_generation_prompt=True,
        disable_thinking=disable_thinking,
    )
    cand_full_text = render_chat_template_text(
        tokenizer,
        messages,
        add_generation_prompt=False,
        disable_thinking=disable_thinking,
    )
    target_content = str(messages[-1].get("content") or "")

    # Qwen3 templates add `<think>\n\n</think>\n\n` when `add_generation_prompt=True` &
    # `enable_thinking=False`, which may be omitted on completed messages when
    # `add_generation_prompt=False`. Align completion suffix directly onto `prompt_text`
    # so SFT, DPO, and inference share identical prompt token IDs right up to target JSON/XML!
    if cand_full_text.startswith(prompt_text):
        completion_text = cand_full_text[len(prompt_text) :]
    else:
        pos = cand_full_text.rfind(target_content) if target_content else -1
        if pos != -1:
            completion_text = cand_full_text[pos:]
        else:
            eos_tok = getattr(tokenizer, "eos_token", "") or ""
            completion_text = f"{target_content}{eos_tok}"

    full_text = prompt_text + completion_text
    prompt_ids = list(tokenizer(prompt_text, add_special_tokens=False)["input_ids"])
    monolithic_ids = list(tokenizer(full_text, add_special_tokens=False)["input_ids"])

    if monolithic_ids[: len(prompt_ids)] == prompt_ids:
        untruncated_ids = monolithic_ids
    else:
        # Guard against BPE merges across the prompt/completion boundary
        comp_ids = list(tokenizer(completion_text, add_special_tokens=False)["input_ids"])
        untruncated_ids = prompt_ids + comp_ids

    full_ids = untruncated_ids[:max_seq_len]
    n_prompt = len(prompt_ids)
    labels = [-100 if i < n_prompt else full_ids[i] for i in range(len(full_ids))]

    if all(lbl == -100 for lbl in labels):
        raise ValueError(
            f"Truncated SFT example has zero unmasked target tokens "
            f"(prompt_tokens={n_prompt}, max_seq_len={max_seq_len})."
        )
    if full_ids[:n_prompt] != prompt_ids:
        raise AssertionError(
            "SFT tokenization invariance violated: full_ids[:len(prompt_ids)] != prompt_ids"
        )

    resp_mask = [i >= n_prompt for i in range(len(full_ids))]
    tok_strs = [str(tokenizer.decode([tid])) for tid in full_ids]
    tok_weights = compute_decision_token_weights(
        tok_strs,
        resp_mask,
        tau_norm=tau_norm,
        decision_weight=decision_weight,
    )
    return {
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels": labels,
        "token_weights": tok_weights.tolist(),
    }


def verify_jsonl_against_firewall(
    jsonl_path: str | Path,
    firewall: TrainManifestFirewall,
    *,
    require_provenance: bool = True,
) -> list[dict[str, Any]]:
    """Read a training JSONL file and validate EVERY row + provenance against `TRAIN_FIT`."""
    p = Path(jsonl_path)
    if not p.is_file():
        raise FileNotFoundError(f"Training dataset file not found: {p}")
    rows: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as f:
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


def validate_training_inputs_and_provenance(
    cfg: CompactAdapterTrainConfig,
) -> tuple[
    TrainManifestFirewall,
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
    dict[str, Any] | None,
]:
    """Fail-closed validation of SFT/DPO files, firewall rules, and `verify_derived_jsonl_provenance`."""
    if not cfg.sft_jsonl or not str(cfg.sft_jsonl).strip():
        raise ValueError("`cfg.sft_jsonl` is required and must be non-empty.")
    sft_path = Path(cfg.sft_jsonl)
    if not sft_path.is_file():
        raise FileNotFoundError(f"SFT JSONL file does not exist: {sft_path}")

    if cfg.run_dpo:
        if not cfg.dpo_jsonl or not str(cfg.dpo_jsonl).strip():
            raise ValueError(
                "`cfg.run_dpo=True` requires a non-empty `dpo_jsonl` path "
                "(silent fallback to SFT-only is forbidden; pass `run_dpo=False` / `--no-dpo` for SFT-only)."
            )
        dpo_path = Path(cfg.dpo_jsonl)
        if not dpo_path.is_file():
            raise ValueError(f"`cfg.run_dpo=True` requires an existing `dpo_jsonl` file: {dpo_path}")

    firewall = TrainManifestFirewall(cfg.manifest_path)
    mpath = firewall.manifest_path

    sft_prov = verify_derived_jsonl_provenance(
        sft_path,
        manifests_dir=mpath.parent,
        allowed_manifest_name=mpath.name,
    )
    sft_rows = verify_jsonl_against_firewall(
        sft_path,
        firewall,
        require_provenance=cfg.require_record_provenance,
    )

    if cfg.run_dpo:
        dpo_path = Path(cfg.dpo_jsonl)
        dpo_prov = verify_derived_jsonl_provenance(
            dpo_path,
            manifests_dir=mpath.parent,
            allowed_manifest_name=mpath.name,
        )
        dpo_rows = verify_jsonl_against_firewall(
            dpo_path,
            firewall,
            require_provenance=cfg.require_record_provenance,
        )
        if not dpo_rows:
            raise ValueError(f"`cfg.run_dpo=True` requires non-empty `dpo_jsonl`: {dpo_path}")
    else:
        dpo_prov = None
        dpo_rows = []

    return firewall, sft_rows, dpo_rows, sft_prov, dpo_prov


def run_compact_adapter_training(cfg: CompactAdapterTrainConfig) -> dict[str, Any]:
    """Execute Stage 1 Weighted LoRA SFT + optional Stage 2 Contrastive DPO on GPU."""
    # 1. Enforce TRAIN_FIT manifest firewall & derived JSONL provenance BEFORE loading weights
    firewall, sft_rows, dpo_rows, sft_prov, dpo_prov = validate_training_inputs_and_provenance(cfg)

    est_mb = estimate_lora_adapter_size_mb(
        base_model=cfg.base_model,
        lora_r=cfg.lora_r,
        target_modules=cfg.target_modules,
    )
    if est_mb > cfg.max_adapter_size_mb:
        raise ValueError(
            f"Configured LoRA rank r={cfg.lora_r} on {cfg.base_model} estimates {est_mb} MB > "
            f"cap {cfg.max_adapter_size_mb} MB; lower `lora_r` or select `--preset testguard-b10`."
        )

    # 2. Lazy-import GPU training stack & set ALL RNG seeds BEFORE model / LoraConfig creation!
    import torch  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]
    from datasets import Dataset  # type: ignore[import-not-found]
    from peft import LoraConfig, get_peft_model  # type: ignore[import-not-found]
    from transformers import (  # type: ignore[import-not-found]
        AutoModelForCausalLM,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
        set_seed as hf_set_seed,
    )

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
    hf_set_seed(cfg.seed)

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

    # 3. Tokenize SFT rows with `enable_thinking=False`, prefix check, truncation guard & §4.3 weights
    encoded_samples = [
        encode_sft_example_strict(
            tokenizer,
            row["messages"],
            max_seq_len=cfg.max_seq_len,
            tau_norm=cfg.tau_norm,
            decision_weight=cfg.decision_token_weight,
            disable_thinking=cfg.disable_thinking,
        )
        for row in sft_rows
    ]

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
        def compute_loss(
            self,
            model_in: Any,
            inputs: dict[str, Any],
            return_outputs: bool = False,
            **kwargs: Any,
        ) -> Any:
            _ = kwargs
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

    # 4. Stage 2: Contrastive DPO (`trl.DPOTrainer`, strictly executed whenever `cfg.run_dpo=True`)
    if cfg.run_dpo:
        from trl import DPOConfig, DPOTrainer  # type: ignore[import-not-found]

        dpo_formatted = [
            {
                "prompt": format_dpo_prompt_text(
                    tokenizer, r, disable_thinking=cfg.disable_thinking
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

    # 5. Verify actual saved adapter size <= cfg.max_adapter_size_mb and compute adapter_sha256!
    weight_files = [
        p
        for p in final_dir.rglob("*")
        if p.is_file() and p.suffix in {".safetensors", ".bin"}
    ]
    actual_bytes = sum(p.stat().st_size for p in weight_files)
    actual_mb = round(actual_bytes / (1024.0 * 1024.0), 2)
    if actual_mb > cfg.max_adapter_size_mb:
        raise ValueError(
            f"Actual saved LoRA adapter size {actual_mb} MB in {final_dir} exceeds "
            f"budget cfg.max_adapter_size_mb={cfg.max_adapter_size_mb} MB!"
        )
    adapter_sha256 = compute_adapter_dir_sha256(final_dir)

    summary = {
        "base_model": cfg.base_model,
        "seed": cfg.seed,
        "disable_thinking": cfg.disable_thinking,
        "manifest_file_sha256": firewall.manifest_file_sha256,
        "manifest_payload_sha256": firewall.payload_sha256,
        "sft_file_sha256": sft_prov["file_sha256"],
        "dpo_file_sha256": dpo_prov["file_sha256"] if dpo_prov is not None else None,
        "sft_examples": len(sft_rows),
        "dpo_pairs": len(dpo_rows),
        "run_dpo": cfg.run_dpo,
        "lora_r": cfg.lora_r,
        "lora_alpha": cfg.lora_alpha,
        "max_adapter_size_mb": cfg.max_adapter_size_mb,
        "estimated_adapter_mb": est_mb,
        "actual_adapter_safetensors_mb": actual_mb,
        "adapter_sha256": adapter_sha256,
        "output_adapter_dir": str(final_dir),
    }
    (out_dir / "train_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


def build_config_from_cli_args(args: argparse.Namespace) -> CompactAdapterTrainConfig:
    """Construct `CompactAdapterTrainConfig` honoring `--preset {default,testguard-b10}` & CLI flags."""
    manifest_resolved = args.manifest or str(default_train_fit_manifest())
    if args.preset == "testguard-b10":
        cfg = CompactAdapterTrainConfig.for_testguard_sft_proxy(
            sft_jsonl=args.sft_jsonl,
            output_dir=args.output_dir,
            base_model=args.base_model or "Qwen/Qwen3.5-4B",
            manifest_path=manifest_resolved,
        )
        if args.lora_r is not None:
            cfg.lora_r = args.lora_r
        if args.lora_alpha is not None:
            cfg.lora_alpha = args.lora_alpha
        if args.max_adapter_size_mb is not None:
            cfg.max_adapter_size_mb = args.max_adapter_size_mb
        if args.dpo_jsonl:
            cfg.dpo_jsonl = args.dpo_jsonl
        if args.run_dpo_override is True:
            cfg.run_dpo = True
        elif args.no_dpo:
            cfg.run_dpo = False
    else:
        cfg = CompactAdapterTrainConfig(
            base_model=args.base_model or "Qwen/Qwen3-1.7B",
            manifest_path=manifest_resolved,
            sft_jsonl=args.sft_jsonl,
            dpo_jsonl=args.dpo_jsonl,
            output_dir=args.output_dir,
            lora_r=args.lora_r if args.lora_r is not None else 16,
            lora_alpha=args.lora_alpha if args.lora_alpha is not None else 32,
            max_adapter_size_mb=(
                args.max_adapter_size_mb if args.max_adapter_size_mb is not None else 100.0
            ),
            run_dpo=not args.no_dpo,
        )

    cfg.tau_norm = args.tau_norm
    cfg.decision_token_weight = args.decision_weight
    cfg.sft_epochs = args.sft_epochs
    cfg.dpo_epochs = args.dpo_epochs
    cfg.seed = args.seed
    return cfg


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="train_compact_adapter",
        description=(
            "Train Path 2A compact LoRA SFT (§4.3 post-marker weighted) + Contrastive DPO adapter, "
            "or matched TestGuard B10 SFT proxy (`--preset testguard-b10`)."
        ),
    )
    p.add_argument(
        "--preset",
        choices=("default", "testguard-b10"),
        default="default",
        help="Training preset (`default`: O2 r=16/alpha=32/<100MB+DPO; `testguard-b10`: r=64/alpha=128/<=400MB/no-DPO)",
    )
    p.add_argument("--base-model", default=None)
    p.add_argument("--manifest", default=None)
    p.add_argument("--sft-jsonl", required=True)
    p.add_argument("--dpo-jsonl", default="")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--lora-r", type=int, default=None)
    p.add_argument("--lora-alpha", type=int, default=None)
    p.add_argument("--max-adapter-size-mb", type=float, default=None)
    p.add_argument("--tau-norm", type=float, default=64.0)
    p.add_argument("--decision-weight", type=float, default=5.0)
    p.add_argument("--sft-epochs", type=int, default=3)
    p.add_argument("--dpo-epochs", type=int, default=2)
    p.add_argument("--seed", type=int, default=20261223)
    p.add_argument("--no-dpo", action="store_true")
    p.add_argument("--run-dpo", dest="run_dpo_override", action="store_true", default=False)
    p.add_argument(
        "--dry-run-check",
        action="store_true",
        help="Verify firewall, cryptographic JSONL provenance & size budget without GPU training",
    )
    args = p.parse_args(argv)

    cfg = build_config_from_cli_args(args)
    if args.dry_run_check:
        fw, sft, dpo, sft_prov, dpo_prov = validate_training_inputs_and_provenance(cfg)
        est = estimate_lora_adapter_size_mb(
            base_model=cfg.base_model,
            lora_r=cfg.lora_r,
            target_modules=cfg.target_modules,
        )
        if est > cfg.max_adapter_size_mb:
            raise ValueError(
                f"Estimated adapter size {est} MB exceeds max_adapter_size_mb={cfg.max_adapter_size_mb} MB"
            )
        print(
            json.dumps(
                {
                    "status": "DRY_RUN_OK",
                    "preset": args.preset,
                    "base_model": cfg.base_model,
                    "lora_r": cfg.lora_r,
                    "lora_alpha": cfg.lora_alpha,
                    "run_dpo": cfg.run_dpo,
                    "manifest_file_sha256": fw.manifest_file_sha256,
                    "manifest_sha256": fw.payload_sha256,
                    "sft_count": len(sft),
                    "sft_file_sha256": sft_prov["file_sha256"],
                    "dpo_count": len(dpo),
                    "dpo_file_sha256": dpo_prov["file_sha256"] if dpo_prov else None,
                    "estimated_adapter_mb": est,
                    "max_adapter_size_mb": cfg.max_adapter_size_mb,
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
