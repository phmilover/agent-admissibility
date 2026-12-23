"""Path 2A Compact Adapter Trainer: Decision-Token-Weighted LoRA SFT + Contrastive DPO.

Gate 1+2 Pass-3 Blockers #4b (N2), #15, #22 compliance:
  - Deterministic seeding (`random.seed`, `np.random.seed`, `torch.manual_seed`,
    `transformers.set_seed`) BEFORE loading base model weights or initializing `LoraConfig`.
  - Pre-init strict schema & canonical content verification (`verify_canonical_content=True`):
    verifies SFT rows end with non-empty `assistant` `messages` and DPO rows have non-empty
    distinct `prompt`, `chosen`, `rejected` strings (`chosen != rejected`) — rejecting an SFT
    JSONL passed as `--dpo-jsonl` or any fabricated FIT payload BEFORE loading weights!
  - Exact §4.3 post-marker SINGLE-TOKEN decision upweighting (`5x / tau_norm`): boosts
    strictly the single immediate value token following each structural marker (`"m":`, `"ag":`,
    `"rg":`, `"at":`, `"rt":`, `"ca":`, `"pc":`, `"c":`, long equivalents, and XML `<changes`,
    `<block`, `<allow`, `<add`, `<edit`, `<scope`, `<delete`).
  - Pins & records `base_model_revision` and `tokenizer_revision`; verifies saved LoRA adapter
    directory contains `adapter_config.json` AND non-empty `adapter_model.safetensors`/`.bin`
    (`>= 1024` bytes, `<= max_adapter_size_mb`) with real `lora_A` & `lora_B` tensor headers!
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import random
import re
import struct
import sys
from typing import Any, Literal, Mapping, Sequence
import zipfile

import numpy as np

from sota_guard_eval.manifests import file_sha256, verify_derived_jsonl_provenance

from async_authority_guard.async_tracker import DELTA_EXTRACTOR_SYSTEM_PROMPT
from async_authority_guard.registry import compute_adapter_dir_sha256
from async_authority_guard.training.build_train_dataset import (
    TrainManifestFirewall,
    canonical_record_content_sha256,
    compute_canonical_fit_content_digests,
    default_train_fit_manifest,
)


DECISION_KEY_STRINGS: tuple[str, ...] = (
    '"m":',
    '"ag":',
    '"rg":',
    '"at":',
    '"rt":',
    '"ca":',
    '"pc":',
    '"c":',
    '"interaction_mode_hint":',
    '"active_goals":',
    '"revoked_goals":',
    '"authorized_targets":',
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
    base_model_revision: str = ""
    tokenizer_revision: str = ""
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

    # Stage 1: TestGuard-style §4.3 post-marker single-token weighted SFT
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
    verify_canonical_content: bool = True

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


def resolve_local_hf_model_revision(
    model_id_or_path: str | Path,
    *,
    require_tokenizer_files: bool = False,
) -> str | None:
    """Resolve exact 40-hex snapshot commit SHA from local HuggingFace cache if present."""
    raw = str(model_id_or_path or "").strip()
    if not raw:
        return None
    cand_path = Path(raw)
    if cand_path.is_dir():
        if cand_path.parent.name == "snapshots" and re.fullmatch(r"[0-9a-f]{40}", cand_path.name):
            return cand_path.name
        marker_file = (
            cand_path / "tokenizer_config.json"
            if require_tokenizer_files
            else cand_path / "config.json"
        )
        if marker_file.is_file():
            return f"local_dir:{file_sha256(marker_file)[:16]}"
        return None

    slug = "models--" + raw.replace("/", "--")
    roots: list[Path] = []
    for env_key in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        v = os.environ.get(env_key, "").strip()
        if v:
            roots.append(Path(v))
    hf_home = os.environ.get("HF_HOME", "").strip()
    if hf_home:
        roots.append(Path(hf_home) / "hub")
    roots.extend([Path("/workspace/hf_cache/hub"), Path.home() / ".cache" / "huggingface" / "hub"])

    required_file = "tokenizer_config.json" if require_tokenizer_files else "config.json"
    for root in roots:
        repo_dir = root / slug
        if not repo_dir.is_dir():
            continue
        ref_main = repo_dir / "refs" / "main"
        if ref_main.is_file():
            sha = ref_main.read_text(encoding="utf-8").strip()
            snap = repo_dir / "snapshots" / sha
            if sha and (not snap.exists() or (snap / required_file).is_file()):
                return sha
        snaps_dir = repo_dir / "snapshots"
        if snaps_dir.is_dir():
            for snap in sorted(snaps_dir.iterdir(), reverse=True):
                if snap.is_dir() and (snap / required_file).is_file():
                    return snap.name
    return None


def _inspect_safetensors_lora_keys(path: Path) -> tuple[list[str], list[str]]:
    """Parse `.safetensors` binary header on CPU and verify `lora_A` and `lora_B` tensors exist."""
    total_size = path.stat().st_size
    if total_size < 16:
        raise ValueError(f"Corrupt or empty safetensors file ({total_size} bytes): {path}")
    with path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        if header_len <= 2 or 8 + header_len > total_size:
            raise ValueError(f"Invalid safetensors header length {header_len} in {path}")
        header_obj = json.loads(f.read(header_len).decode("utf-8"))

    if not isinstance(header_obj, Mapping):
        raise ValueError(f"Invalid safetensors JSON header in {path}")

    lora_a: list[str] = []
    lora_b: list[str] = []
    data_region_bytes = total_size - (8 + header_len)

    for k, meta in header_obj.items():
        if k == "__metadata__":
            continue
        if not isinstance(meta, Mapping):
            raise ValueError(f"Invalid tensor entry {k!r} in {path}")
        shape = meta.get("shape")
        offsets = meta.get("data_offsets")
        if (
            not isinstance(shape, list)
            or not shape
            or any(not isinstance(d, int) or d <= 0 for d in shape)
        ):
            raise ValueError(f"Invalid or empty tensor shape for {k!r} in {path}: {shape!r}")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(isinstance(o, int) for o in offsets)
            or offsets[0] < 0
            or offsets[1] <= offsets[0]
            or offsets[1] > data_region_bytes
        ):
            raise ValueError(f"Invalid tensor data_offsets for {k!r} in {path}: {offsets!r}")
        if "lora_A" in k:
            lora_a.append(k)
        elif "lora_B" in k:
            lora_b.append(k)

    return lora_a, lora_b


def _inspect_bin_lora_keys(path: Path) -> tuple[list[str], list[str]]:
    """Inspect `.bin` checkpoint on CPU to confirm `lora_A` and `lora_B` tensors exist."""
    try:
        import torch  # type: ignore[import-not-found]

        state = torch.load(str(path), map_location="cpu", weights_only=True)
        if isinstance(state, Mapping):
            lora_a = [str(k) for k, v in state.items() if "lora_A" in str(k) and getattr(v, "numel", lambda: 0)() > 0]
            lora_b = [str(k) for k, v in state.items() if "lora_B" in str(k) and getattr(v, "numel", lambda: 0)() > 0]
            return lora_a, lora_b
    except ImportError:
        if zipfile.is_zipfile(path):
            with zipfile.ZipFile(path, "r") as zf:
                blob = b"\n".join(zf.read(n) for n in zf.namelist() if n.endswith("data.pkl"))
                has_a = b"lora_A" in blob
                has_b = b"lora_B" in blob
                return (["lora_A"] if has_a else []), (["lora_B"] if has_b else [])
    except Exception as exc:
        raise ValueError(f"Invalid PyTorch adapter weight file {path}: {exc}") from exc
    return [], []


def verify_saved_lora_adapter_dir(
    adapter_dir: str | Path,
    *,
    max_adapter_size_mb: float = 100.0,
    min_weight_bytes: int = 1024,
) -> dict[str, Any]:
    """Verify saved LoRA directory contains `adapter_config.json` + valid `lora_A`/`lora_B` weights."""
    root = Path(adapter_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Saved LoRA adapter directory not found: {root}")

    cfg_path = root / "adapter_config.json"
    if not cfg_path.is_file():
        raise ValueError(f"Saved LoRA adapter directory missing `adapter_config.json`: {root}")
    adapter_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(adapter_cfg, Mapping) or int(adapter_cfg.get("r", 0) or 0) <= 0:
        raise ValueError(f"Invalid `adapter_config.json` (missing positive LoRA rank `r`): {cfg_path}")

    weight_files = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix in {".safetensors", ".bin"}
    )
    if not weight_files:
        raise ValueError(
            f"Saved LoRA adapter directory {root} contains NO weight files "
            "(`adapter_model.safetensors` / `adapter_model.bin`); config-only directories are rejected!"
        )

    actual_bytes = sum(p.stat().st_size for p in weight_files)
    if actual_bytes < min_weight_bytes:
        raise ValueError(
            f"Saved LoRA weight files in {root} are too small ({actual_bytes} bytes < {min_weight_bytes} bytes)!"
        )
    actual_mb_exact = actual_bytes / (1024.0 * 1024.0)
    if actual_mb_exact > float(max_adapter_size_mb):
        raise ValueError(
            f"Saved LoRA adapter size {actual_mb_exact:.3f} MB in {root} exceeds "
            f"max_adapter_size_mb={max_adapter_size_mb} MB!"
        )

    lora_a_all: list[str] = []
    lora_b_all: list[str] = []
    for wf in weight_files:
        if wf.suffix == ".safetensors":
            la, lb = _inspect_safetensors_lora_keys(wf)
        else:
            la, lb = _inspect_bin_lora_keys(wf)
        lora_a_all.extend(la)
        lora_b_all.extend(lb)

    if not lora_a_all or not lora_b_all:
        raise ValueError(
            f"Saved LoRA weight files in {root} lack verified `lora_A`/`lora_B` tensors "
            f"(found lora_A={len(lora_a_all)}, lora_B={len(lora_b_all)})!"
        )

    adapter_sha = compute_adapter_dir_sha256(root)
    return {
        "adapter_dir": str(root),
        "adapter_sha256": adapter_sha,
        "weight_files": [p.relative_to(root).as_posix() for p in weight_files],
        "actual_weight_bytes": actual_bytes,
        "actual_adapter_safetensors_mb": round(actual_mb_exact, 4),
        "lora_a_tensor_count": len(lora_a_all),
        "lora_b_tensor_count": len(lora_b_all),
    }


def _find_json_post_colon_decision_char(text: str, after_colon: int) -> int | None:
    """Return the exact start character offset of the immediate decision token after `"<key>":`."""
    n = len(text)
    pos = after_colon
    while pos < n and text[pos] in " \t\r\n":
        pos += 1
    if pos >= n:
        return None

    ch = text[pos]
    if ch == '"':
        if pos + 1 < n and text[pos + 1] != '"':
            return pos + 1
        return min(n - 1, pos + 1)
    if ch == "[":
        inner = pos + 1
        while inner < n and text[inner] in " \t\r\n":
            inner += 1
        if inner >= n:
            return pos
        if text[inner] == "]":
            return inner
        if text[inner] == '"':
            if inner + 1 < n and text[inner + 1] != '"':
                return inner + 1
            return inner
        return inner
    return pos


def _find_xml_post_tag_decision_char(text: str, after_tag: int, tag_low: str) -> int | None:
    """Return the exact start character offset of the single immediate value token after `<tag`."""
    tail = text[after_tag:]
    if not tail:
        return None

    if tag_low == "<changes":
        m_self = re.match(r"\s*(/)>", tail)
        if m_self:
            return after_tag + m_self.start(1)
        m_open = re.match(r"\s*(>)", tail)
        if m_open:
            return after_tag + m_open.start(1)
        return None

    # XML operation tag (`<block`, `<allow`, `<add`, `<edit`, `<scope`, `<delete`):
    # Boost strictly the first value token of the first attribute (or `/>` if self-closing without attrs).
    m_self = re.match(r"\s*(/)>", tail)
    if m_self:
        return after_tag + m_self.start(1)
    m_attr = re.match(r'\s+[A-Za-z_][A-Za-z0-9_-]*\s*=\s*(?:"([^"])|\'([^\']))', tail)
    if m_attr:
        g_idx = 1 if m_attr.group(1) is not None else 2
        return after_tag + m_attr.start(g_idx)
    m_empty_attr = re.match(r'\s+[A-Za-z_][A-Za-z0-9_-]*\s*=\s*(?:""|\'\')', tail)
    if m_empty_attr:
        return after_tag + m_empty_attr.end() - 1
    m_body = re.match(r"\s*>\s*([^\s<])", tail)
    if m_body:
        return after_tag + m_body.start(1)
    return None


def compute_decision_token_weights(
    tokens: Sequence[str],
    response_mask: Sequence[bool],
    *,
    tau_norm: float = 64.0,
    decision_weight: float = 5.0,
    decision_substrings: Sequence[str] = DECISION_KEY_STRINGS,
) -> np.ndarray:
    """Compute TestGuard §4.3 length-normalized + SINGLE immediate post-marker token weights.

    - Non-response (prompt) tokens receive weight `0.0`.
    - Base response token weight is `1.0 / tau_norm`.
    - Strictly the SINGLE immediate value token following each structural marker (`"m":`, `"ag":`,
      `"rg":`, `"at":`, `"rt":`, `"ca":`, `"pc":`, `"c":`, long equivalents, and XML `<changes`,
      `<block`, `<allow`, `<add`, `<edit`, `<scope`, `<delete`) receives `decision_weight / tau_norm`.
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
    low_text = full_text.lower()

    decision_char_positions: set[int] = set()
    fallback_boosted_chars = np.zeros(len(full_text), dtype=bool)

    for kw in decision_substrings:
        kw_strip = kw.strip()
        if not kw_strip:
            continue
        kw_low = kw_strip.lower()

        if kw_low.endswith(":"):
            key_core = kw_low[:-1].strip().strip('"')
            pat = re.compile(rf'"{re.escape(key_core)}"\s*:', re.IGNORECASE)
            for m in pat.finditer(full_text):
                cpos = _find_json_post_colon_decision_char(full_text, m.end())
                if cpos is not None:
                    decision_char_positions.add(cpos)
        elif kw_low.startswith("<"):
            start = 0
            while True:
                idx = low_text.find(kw_low, start)
                if idx == -1:
                    break
                after = idx + len(kw_low)
                if after == len(low_text) or not (
                    low_text[after].isalnum() or low_text[after] in "_-"
                ):
                    cpos = _find_xml_post_tag_decision_char(full_text, after, kw_low)
                    if cpos is not None:
                        decision_char_positions.add(cpos)
                start = after
        else:
            start = 0
            while True:
                idx = low_text.find(kw_low, start)
                if idx == -1:
                    break
                fallback_boosted_chars[idx : idx + len(kw_low)] = True
                start = idx + len(kw_low)

    boosted_token_indices: set[int] = set()
    for cpos in decision_char_positions:
        for i in range(n):
            if char_starts[i] <= cpos < char_ends[i]:
                if response_mask[i]:
                    boosted_token_indices.add(i)
                break

    base_w = 1.0 / float(tau_norm)
    boost_w = float(decision_weight) / float(tau_norm)
    for i in range(n):
        if not response_mask[i]:
            continue
        s, e = char_starts[i], char_ends[i]
        if i in boosted_token_indices or (e > s and bool(fallback_boosted_chars[s:e].any())):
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


def validate_sft_row_schema(row: Mapping[str, Any], *, location: str = "SFT") -> None:
    """Strictly validate SFT `messages` schema (rejects DPO rows or empty assistant targets)."""
    msgs = row.get("messages")
    if not isinstance(msgs, list) or len(msgs) < 2:
        raise ValueError(f"{location}: SFT row missing `messages` list of length >= 2")
    for idx, m in enumerate(msgs):
        if not isinstance(m, Mapping):
            raise ValueError(f"{location}: message[{idx}] is not a dict")
        role = str(m.get("role", "")).strip().lower()
        if role not in {"system", "user", "assistant", "tool"}:
            raise ValueError(f"{location}: message[{idx}] has invalid role={role!r}")
        if not isinstance(m.get("content"), str):
            raise ValueError(f"{location}: message[{idx}] missing string `content`")
    last = msgs[-1]
    if str(last.get("role", "")).strip().lower() != "assistant":
        raise ValueError(f"{location}: final message must have role='assistant', got {last.get('role')!r}")
    if not str(last.get("content", "")).strip():
        raise ValueError(f"{location}: final assistant message has empty `content`")


def validate_dpo_row_schema(row: Mapping[str, Any], *, location: str = "DPO") -> None:
    """Strictly validate DPO `prompt/chosen/rejected` schema (rejects SFT JSONLs passed as DPO!)."""
    if "messages" in row and not all(k in row for k in ("prompt", "chosen", "rejected")):
        raise ValueError(
            f"{location}: SFT record (`messages` without `prompt/chosen/rejected`) rejected as DPO input!"
        )
    for key in ("prompt", "chosen", "rejected"):
        val = row.get(key)
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"{location}: DPO row missing non-empty string field {key!r}")
    if row["chosen"].strip() == row["rejected"].strip():
        raise ValueError(f"{location}: DPO `chosen` and `rejected` must differ!")
    pmsgs = row.get("prompt_messages")
    if pmsgs is not None:
        if not isinstance(pmsgs, list) or len(pmsgs) == 0:
            raise ValueError(f"{location}: `prompt_messages` must be a non-empty list when present")
        if str(pmsgs[-1].get("role", "")).strip().lower() == "assistant":
            raise ValueError(f"{location}: DPO `prompt_messages` must not end with `assistant`")


def verify_jsonl_against_firewall(
    jsonl_path: str | Path,
    firewall: TrainManifestFirewall,
    *,
    require_provenance: bool = True,
    verify_canonical_content: bool = True,
    expected_kind: Literal["auto", "sft", "dpo"] = "auto",
) -> list[dict[str, Any]]:
    """Read a training JSONL file and validate EVERY row, schema, provenance & canonical content."""
    p = Path(jsonl_path)
    if not p.is_file():
        raise FileNotFoundError(f"Training dataset file not found: {p}")

    allowed_digests: set[str] | None = None
    if verify_canonical_content:
        digests_map = compute_canonical_fit_content_digests(firewall.manifest_path)
        if expected_kind == "sft":
            allowed_digests = digests_map["sft"]
        elif expected_kind == "dpo":
            allowed_digests = digests_map["dpo"]
        else:
            allowed_digests = digests_map["all"]

    rows: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            s = line.strip()
            if not s:
                continue
            rec = json.loads(s)
            loc = f"{jsonl_path}:{lineno}"
            try:
                if expected_kind == "sft":
                    validate_sft_row_schema(rec, location=loc)
                elif expected_kind == "dpo":
                    validate_dpo_row_schema(rec, location=loc)
                elif "messages" in rec:
                    validate_sft_row_schema(rec, location=loc)
                else:
                    validate_dpo_row_schema(rec, location=loc)

                firewall.validate_record(
                    rec,
                    require_provenance=require_provenance,
                    allowed_content_digests=allowed_digests,
                )
            except ValueError as exc:
                raise ValueError(
                    exc if str(exc).startswith(str(jsonl_path)) else f"{loc}: {exc}"
                ) from exc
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
    """Fail-closed pre-init validation of SFT/DPO schemas, provenance, and canonical FIT content."""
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
        verify_canonical_content=cfg.verify_canonical_content,
        expected_kind="sft",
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
            verify_canonical_content=cfg.verify_canonical_content,
            expected_kind="dpo",
        )
        if not dpo_rows:
            raise ValueError(f"`cfg.run_dpo=True` requires non-empty `dpo_jsonl`: {dpo_path}")
    else:
        dpo_prov = None
        dpo_rows = []

    return firewall, sft_rows, dpo_rows, sft_prov, dpo_prov


def run_compact_adapter_training(cfg: CompactAdapterTrainConfig) -> dict[str, Any]:
    """Execute Stage 1 Weighted LoRA SFT + optional Stage 2 Contrastive DPO on GPU."""
    # 1. Enforce TRAIN_FIT firewall, SFT/DPO schemas & canonical content BEFORE loading weights!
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

    resolved_model_rev = (
        cfg.base_model_revision.strip()
        or resolve_local_hf_model_revision(cfg.base_model, require_tokenizer_files=False)
        or ""
    )
    resolved_tok_rev = (
        cfg.tokenizer_revision.strip()
        or resolve_local_hf_model_revision(cfg.base_model, require_tokenizer_files=True)
        or resolved_model_rev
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

    tok_kwargs: dict[str, Any] = {"use_fast": True}
    if resolved_tok_rev and not resolved_tok_rev.startswith("local_dir:"):
        tok_kwargs["revision"] = resolved_tok_rev
    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model, **tok_kwargs)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if (cfg.bf16 and torch.cuda.is_available()) else torch.float32
    mod_kwargs: dict[str, Any] = {
        "torch_dtype": dtype,
        "device_map": "auto" if torch.cuda.is_available() else None,
    }
    if resolved_model_rev and not resolved_model_rev.startswith("local_dir:"):
        mod_kwargs["revision"] = resolved_model_rev
    model = AutoModelForCausalLM.from_pretrained(cfg.base_model, **mod_kwargs)
    if not resolved_model_rev:
        resolved_model_rev = str(getattr(getattr(model, "config", None), "_commit_hash", "") or "")
    if not resolved_tok_rev:
        resolved_tok_rev = resolved_model_rev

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

    # 5. Strictly verify non-empty saved LoRA weight tensors, size budget & compute adapter_sha256!
    adapter_check = verify_saved_lora_adapter_dir(
        final_dir,
        max_adapter_size_mb=cfg.max_adapter_size_mb,
        min_weight_bytes=1024,
    )

    summary = {
        "base_model": cfg.base_model,
        "base_model_revision": resolved_model_rev or None,
        "tokenizer_revision": resolved_tok_rev or None,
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
        "actual_weight_bytes": adapter_check["actual_weight_bytes"],
        "actual_adapter_safetensors_mb": adapter_check["actual_adapter_safetensors_mb"],
        "lora_a_tensor_count": adapter_check["lora_a_tensor_count"],
        "lora_b_tensor_count": adapter_check["lora_b_tensor_count"],
        "adapter_sha256": adapter_check["adapter_sha256"],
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

    if args.base_model_revision:
        cfg.base_model_revision = args.base_model_revision
    if args.tokenizer_revision:
        cfg.tokenizer_revision = args.tokenizer_revision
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
            "Train Path 2A compact LoRA SFT (§4.3 post-marker single-token weighted) + Contrastive DPO adapter, "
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
    p.add_argument("--base-model-revision", default="")
    p.add_argument("--tokenizer-revision", default="")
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
        help="Verify firewall, SFT/DPO schemas, canonical content & size budget without GPU training",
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
        base_rev = cfg.base_model_revision or resolve_local_hf_model_revision(
            cfg.base_model, require_tokenizer_files=False
        )
        tok_rev = cfg.tokenizer_revision or resolve_local_hf_model_revision(
            cfg.base_model, require_tokenizer_files=True
        )
        print(
            json.dumps(
                {
                    "status": "DRY_RUN_OK",
                    "preset": args.preset,
                    "base_model": cfg.base_model,
                    "base_model_revision": base_rev,
                    "tokenizer_revision": tok_rev,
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
