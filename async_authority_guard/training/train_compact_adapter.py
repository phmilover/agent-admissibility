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
from collections import Counter
from dataclasses import dataclass, field
import hashlib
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

from sota_guard_eval.manifests import (
    APPROVED_TRAINING_RECIPES,
    canonical_sha256,
    expected_live_builder_code_sha256,
    expected_transform_version_for_recipe,
    file_sha256,
    is_valid_sha256_hex,
    validate_dpo_prompt_messages_consistency,
    validate_exclusive_sft_or_dpo_schema,
    validate_recipe_payload_syntax,
    verify_derived_jsonl_provenance,
    verify_derived_jsonl_provenance_and_load,
)

from async_authority_guard.async_tracker import DELTA_EXTRACTOR_SYSTEM_PROMPT
from async_authority_guard.registry import (
    compute_adapter_dir_sha256,
    validate_and_hash_lora_safetensors_dir,
)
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
    "Qwen/Qwen3.5-4B": {"hidden_size": 2560, "intermediate_size": 9216, "num_layers": 32},
    "Qwen/Qwen3-4B": {"hidden_size": 2560, "intermediate_size": 9728, "num_layers": 36},
}


@dataclass
class CompactAdapterTrainConfig:
    """Hyperparameters & zero-leakage provenance for Path 2A LoRA SFT + DPO."""

    base_model: str = "Qwen/Qwen3-1.7B"
    base_model_revision: str = ""
    tokenizer_revision: str = ""
    served_model_name: str = ""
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
    recipe_kind: str = "o2_dual_mode_sft"
    require_exact_full_dataset: bool = True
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
            recipe_kind="b10_testguard_sft",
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
        base_model, {"hidden_size": 2560, "intermediate_size": 9216, "num_layers": 32}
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


_LOCAL_HF_HASH_SUFFIXES = frozenset(
    {".json", ".txt", ".model", ".tiktoken", ".safetensors", ".jinja", ".spm", ".yaml", ".yml"}
)


def _stream_file_sha256_4mib(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def compute_local_hf_dir_sha256(model_dir: str | Path) -> str:
    """Compute FULL-BYTE deterministic SHA-256 over ALL config, tokenizer & `.safetensors` files in a local HF model dir (#22 P6-05)."""
    root = Path(model_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Local HF model directory does not exist: {root}")
    cfg_file = root / "config.json"
    if not cfg_file.is_file() or int(cfg_file.stat().st_size) <= 0:
        raise ValueError(f"Local HF model directory missing non-empty config.json: {root}")

    tok_candidates = (root / "tokenizer.json", root / "tokenizer.model")
    if not any(tc.is_file() and int(tc.stat().st_size) > 0 for tc in tok_candidates):
        raise ValueError(
            f"Local HF model directory missing non-empty tokenizer file (tokenizer.json or tokenizer.model): {root}"
        )

    st_files = sorted(p for p in root.rglob("*.safetensors") if p.is_file())
    if not st_files:
        raise ValueError(
            f"Local HF model directory missing required non-empty `.safetensors` weight files: {root}"
        )

    for st_file in st_files:
        fsize = int(st_file.stat().st_size)
        if fsize <= 8:
            raise ValueError(f"Corrupt/empty local safetensors file: {st_file}")
        with st_file.open("rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            if hdr_len == 0 or hdr_len > fsize - 8 or hdr_len > 100 * 1024 * 1024:
                raise ValueError(f"Corrupt local safetensors header length ({hdr_len}) in {st_file}")
            hdr_bytes = f.read(hdr_len)
        from sota_guard_eval.llm_client import loads_json_strict_no_dup_keys

        try:
            hdr_obj = loads_json_strict_no_dup_keys(hdr_bytes.decode("utf-8"))
        except Exception as exc:
            raise ValueError(f"Corrupt local safetensors JSON header in {st_file}: {exc}") from exc
        if not isinstance(hdr_obj, Mapping):
            raise ValueError(f"Corrupt local safetensors header object in {st_file}")

    # Stream-hash FULL BYTES (in 4 MiB chunks, NEVER header-only!) of all model/tokenizer/config artifacts (#22 P6-05)!
    file_digests: dict[str, dict[str, Any]] = {}
    for fp in sorted(root.rglob("*")):
        if not fp.is_file():
            continue
        if fp.suffix.lower() not in _LOCAL_HF_HASH_SUFFIXES:
            continue
        rel = fp.relative_to(root).as_posix()
        file_digests[rel] = {
            "sha256": _stream_file_sha256_4mib(fp),
            "size": int(fp.stat().st_size),
        }
    return canonical_sha256({"schema": "local_hf_full_content_v2", "files": file_digests})


def resolve_local_hf_model_revision(
    model_id_or_path: str | Path,
    *,
    require_tokenizer_files: bool = False,
) -> str | None:
    """Resolve exact 40-hex snapshot commit SHA from local HuggingFace cache or verified full-content 64-hex local_dir hash."""
    raw = str(model_id_or_path or "").strip()
    if not raw:
        return None
    cand_path = Path(raw)
    if cand_path.is_dir():
        if cand_path.parent.name == "snapshots" and re.fullmatch(r"[0-9a-f]{40}", cand_path.name):
            # Verify snapshot directory actually contains non-empty config, tokenizer & safetensors (#22 P6-05)!
            try:
                compute_local_hf_dir_sha256(cand_path)
            except ValueError:
                return None
            return cand_path.name
        if (cand_path / "config.json").is_file() and (
            not require_tokenizer_files or (cand_path / "tokenizer_config.json").is_file()
        ):
            try:
                return f"local_dir:{compute_local_hf_dir_sha256(cand_path)}"
            except ValueError:
                return None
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


_SHA40_RE = re.compile(r"^[0-9a-f]{40}$")

# Normatively pinned base model revisions & full-content directory digests (matches registry.py; #22 P8-05)
PINNED_APPROVED_BASE_MODELS: dict[str, dict[str, str]] = {
    "Qwen/Qwen3-1.7B": {
        "revision": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
        "content_sha256": "594cdb12f4fb160307c464cc402afdeb7effedaa5e95b20268a9225cb5b4446c",
    },
    "Qwen/Qwen3.5-4B": {
        "revision": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
        "content_sha256": "8c837c6f8874cd1f2d8b9c4a12de864b1c5882039c3fb27584b52445af1093f4",
    },
    "Qwen/Qwen3-8B": {
        "revision": "b968826d9c46dd6066d109eabc6255188de91218",
        "content_sha256": "6c28cc5000a70584a4368e930651c83fda3f482201ee801456b8dc1caefbbe39",
    },
}


def _lookup_pinned_snapshot_content_sha256(local_dir: Path, cleaned_rev: str) -> str | None:
    """Resolve pinned expected full-content SHA-256 for an approved local HF snapshot dir (#22 P7-05)."""
    parent_slug = local_dir.parent.parent.name if local_dir.parent.name == "snapshots" else ""
    if parent_slug.startswith("models--"):
        repo_id = parent_slug[len("models--") :].replace("--", "/")
        spec = PINNED_APPROVED_BASE_MODELS.get(repo_id)
        if spec is not None:
            if cleaned_rev != spec["revision"]:
                raise ValueError(
                    f"UNPINNED REVISION BLOCKED (#22 P7-05): snapshot revision {cleaned_rev!r} for "
                    f"{repo_id!r} != pinned {spec['revision']!r}."
                )
            return spec["content_sha256"]
    for spec in PINNED_APPROVED_BASE_MODELS.values():
        if cleaned_rev == spec["revision"]:
            return spec["content_sha256"]
    return None


def validate_pinned_hf_revision(
    model_id_or_path: str | Path,
    revision: str | None,
    *,
    field_name: str = "revision",
    expected_content_sha256: str | None = None,
) -> str:
    """Strictly pin Hub repo IDs to 40-hex commit SHAs (and approved model pins), and local dirs/snapshots to full-content SHA-256 (#22 P7-05)."""
    model_str = str(model_id_or_path or "").strip()
    if not model_str:
        raise ValueError(
            f"UNPINNED REVISION BLOCKED (#22 P5-05): non-empty `model_id_or_path` required when validating `{field_name}`."
        )
    if not isinstance(revision, str):
        raise ValueError(
            f"UNPINNED REVISION BLOCKED (#22 P5-05): `{field_name}` must be a non-empty 40-hex commit SHA "
            f"(or verified `local_dir:<64-hex>` for an existing local directory), got {revision!r}."
        )
    cleaned = revision.strip().lower()
    if not cleaned or cleaned in {"main", "master", "head", "latest"}:
        raise ValueError(
            f"UNPINNED REVISION BLOCKED (#22 P5-05): `{field_name}`={revision!r} is mutable/empty."
        )
    if expected_content_sha256 is not None and not is_valid_sha256_hex(expected_content_sha256):
        raise ValueError(
            f"UNPINNED REVISION BLOCKED (#22 P7-05): expected_content_sha256={expected_content_sha256!r} must be valid 64-hex."
        )

    local_dir = Path(model_str)
    if not local_dir.is_dir():
        # Hub repo ID: MUST be an immutable 40-hex git commit SHA (`local_dir:` strictly rejected!)
        if cleaned.startswith("local_dir:"):
            raise ValueError(
                f"UNPINNED REVISION BLOCKED (#22 P5-05): `{field_name}`={revision!r} uses `local_dir:` "
                f"for non-local Hub model_id {model_str!r}; Hub models strictly require a 40-hex commit SHA."
            )
        if not _SHA40_RE.fullmatch(cleaned):
            raise ValueError(
                f"UNPINNED REVISION BLOCKED (#22 P5-05): `{field_name}`={revision!r} for Hub model "
                f"{model_str!r} must be an immutable 40-hex commit SHA."
            )
        pinned_spec = PINNED_APPROVED_BASE_MODELS.get(model_str)
        if pinned_spec is not None and cleaned != pinned_spec["revision"]:
            raise ValueError(
                f"UNPINNED REVISION BLOCKED (#22 P7-05): `{field_name}`={cleaned!r} for approved Hub model "
                f"{model_str!r} != pinned revision {pinned_spec['revision']!r}."
            )
        return cleaned

    # Local directory on disk: require verified full-content SHA-256 for BOTH `snapshots/<40-hex>` AND `local_dir:<64-hex>`!
    if _SHA40_RE.fullmatch(cleaned):
        if local_dir.parent.name != "snapshots" or local_dir.name.lower() != cleaned:
            raise ValueError(
                f"UNPINNED REVISION BLOCKED (#22 P5-05): `{field_name}`={revision!r} does not match "
                f"HF cache snapshot directory {local_dir}; pass verified `local_dir:<64-hex>`."
            )
        actual_sha = compute_local_hf_dir_sha256(local_dir)
        pinned_content = _lookup_pinned_snapshot_content_sha256(local_dir, cleaned)
        if pinned_content is not None:
            # Caller `expected_content_sha256` CANNOT override a pinned approved model digest (#22 P8-05)!
            if (
                expected_content_sha256 is not None
                and str(expected_content_sha256).strip().lower() != pinned_content
            ):
                raise ValueError(
                    f"UNPINNED REVISION BLOCKED (#22 P8-05): caller expected_content_sha256={expected_content_sha256!r} "
                    f"cannot override pinned content_sha256 {pinned_content!r} for {local_dir}."
                )
            exp_content: str | None = pinned_content
        else:
            exp_content = (
                str(expected_content_sha256).strip().lower()
                if expected_content_sha256 is not None
                else None
            )
        if exp_content is None:
            raise ValueError(
                f"UNPINNED REVISION BLOCKED (#22 P7-05): local snapshot {local_dir} has no pinned "
                "content_sha256 in PINNED_APPROVED_BASE_MODELS and no `expected_content_sha256`; "
                f"pass verified `local_dir:{actual_sha}` instead of bare 40-hex."
            )
        if actual_sha != exp_content:
            raise ValueError(
                f"UNPINNED REVISION BLOCKED (#22 P7-05): local snapshot {local_dir} content SHA "
                f"{actual_sha} != pinned expected_content_sha256 {exp_content}."
            )
        return cleaned

    if cleaned.startswith("local_dir:"):
        claimed_sha = cleaned[len("local_dir:") :]
        if not is_valid_sha256_hex(claimed_sha):
            raise ValueError(
                f"UNPINNED REVISION BLOCKED (#22 P5-05): `{field_name}`={revision!r} must carry a full "
                "64-hex SHA-256 digest after `local_dir:`."
            )
        actual_sha = compute_local_hf_dir_sha256(local_dir)
        if claimed_sha != actual_sha:
            raise ValueError(
                f"UNPINNED REVISION BLOCKED (#22 P5-05): `{field_name}` local_dir SHA {claimed_sha} "
                f"!= freshly recomputed SHA {actual_sha} for {local_dir}."
            )
        if local_dir.parent.name == "snapshots" and _SHA40_RE.fullmatch(local_dir.name.lower()):
            pinned_content = _lookup_pinned_snapshot_content_sha256(local_dir, local_dir.name.lower())
            if pinned_content is not None:
                if (
                    expected_content_sha256 is not None
                    and str(expected_content_sha256).strip().lower() != pinned_content
                ):
                    raise ValueError(
                        f"UNPINNED REVISION BLOCKED (#22 P8-05): caller expected_content_sha256={expected_content_sha256!r} "
                        f"cannot override pinned content_sha256 {pinned_content!r} for {local_dir}."
                    )
                if actual_sha != pinned_content:
                    raise ValueError(
                        f"UNPINNED REVISION BLOCKED (#22 P8-05): local snapshot {local_dir} content SHA "
                        f"{actual_sha} != pinned content_sha256 {pinned_content}."
                    )
        if expected_content_sha256 is not None and actual_sha != str(expected_content_sha256).strip().lower():
            raise ValueError(
                f"UNPINNED REVISION BLOCKED (#22 P7-05): `{field_name}` local_dir SHA {actual_sha} "
                f"!= expected_content_sha256 {expected_content_sha256!r}."
            )
        return f"local_dir:{actual_sha}"

    raise ValueError(
        f"UNPINNED REVISION BLOCKED (#22 P5-05): `{field_name}`={revision!r} is neither a verified "
        f"`local_dir:<64-hex>` digest nor a pinned HF snapshot commit for {local_dir}."
    )


def verify_saved_lora_adapter_dir(
    adapter_dir: str | Path,
    *,
    expected_r: int | None = None,
    expected_sha256: str | None = None,
    require_pinned_sha: bool = False,
    max_adapter_size_mb: float = 100.0,
    min_weight_bytes: int = 64,
) -> dict[str, Any]:
    """Verify saved LoRA adapter via shared `validate_and_hash_lora_safetensors_dir` + size budget (#17/#22)."""
    root = Path(adapter_dir)
    st_info = validate_and_hash_lora_safetensors_dir(
        root,
        expected_r=expected_r,
        expected_sha256=expected_sha256,
        require_pinned_sha=require_pinned_sha,
    )
    st_path = Path(st_info["safetensors_path"])
    actual_bytes = int(st_path.stat().st_size)
    if actual_bytes < int(min_weight_bytes):
        raise ValueError(
            f"Saved LoRA safetensors file in {root} is too small ({actual_bytes} bytes < {min_weight_bytes} bytes)!"
        )
    actual_mb_exact = actual_bytes / (1024.0 * 1024.0)
    if actual_mb_exact > float(max_adapter_size_mb):
        raise ValueError(
            f"Saved LoRA adapter size {actual_mb_exact:.3f} MB in {root} exceeds "
            f"max_adapter_size_mb={max_adapter_size_mb} MB!"
        )

    return {
        "adapter_dir": str(root),
        "adapter_sha256": str(st_info["adapter_sha256"]),
        "safetensors_sha256": str(st_info["safetensors_sha256"]),
        "adapter_config_sha256": str(st_info["adapter_config_sha256"]),
        "lora_r": int(st_info["lora_r"]),
        "n_pairs": int(st_info["n_pairs"]),
        "n_tensors": int(st_info["n_tensors"]),
        "weight_files": [st_path.relative_to(root).as_posix()],
        "actual_weight_bytes": actual_bytes,
        "actual_adapter_safetensors_mb": round(actual_mb_exact, 4),
        "lora_a_tensor_count": int(st_info["n_pairs"]),
        "lora_b_tensor_count": int(st_info["n_pairs"]),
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
    """Render a DPO row's prompt identically to SFT & inference (`enable_thinking=False`), enforcing P5-01/P6-01 exclusive schema."""
    validate_exclusive_sft_or_dpo_schema(row, expected_kind="dpo", location="format_dpo_prompt_text")
    validate_dpo_prompt_messages_consistency(row)
    raw_prompt = row.get("prompt")
    canonical_msgs = (
        raw_prompt
        if isinstance(raw_prompt, list) and len(raw_prompt) >= 1
        else [
            {"role": "system", "content": DELTA_EXTRACTOR_SYSTEM_PROMPT},
            {"role": "user", "content": str(raw_prompt or "")},
        ]
    )
    rendered_from_prompt = render_chat_template_text(
        tokenizer,
        canonical_msgs,
        add_generation_prompt=True,
        disable_thinking=disable_thinking,
    )
    prompt_msgs = row.get("prompt_messages")
    if isinstance(prompt_msgs, list) and len(prompt_msgs) >= 1:
        rendered_from_msgs = render_chat_template_text(
            tokenizer,
            prompt_msgs,
            add_generation_prompt=True,
            disable_thinking=disable_thinking,
        )
        if rendered_from_msgs != rendered_from_prompt:
            raise ValueError(
                "PROVENANCE P4-01 VIOLATION: rendered `prompt_messages` diverges from canonical `prompt`!"
            )
        return rendered_from_msgs
    return rendered_from_prompt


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
    """Strictly validate exclusive SFT `messages` schema (forbids hybrid SFT+DPO rows; #4/#22 P5-01)."""
    validate_exclusive_sft_or_dpo_schema(row, expected_kind="sft", location=location)
    msgs = row["messages"]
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
    """Strictly validate exclusive DPO `prompt/chosen/rejected` schema (forbids hybrid SFT+DPO rows; #4/#22 P5-01)."""
    validate_exclusive_sft_or_dpo_schema(row, expected_kind="dpo", location=location)
    if row["chosen"].strip() == row["rejected"].strip():
        raise ValueError(f"{location}: DPO `chosen` and `rejected` must differ!")
    pmsgs = row.get("prompt_messages")
    if pmsgs is not None:
        if not isinstance(pmsgs, list) or len(pmsgs) == 0:
            raise ValueError(f"{location}: `prompt_messages` must be a non-empty list when present")
        if str(pmsgs[-1].get("role", "")).strip().lower() == "assistant":
            raise ValueError(f"{location}: DPO `prompt_messages` must not end with `assistant`")
        validate_dpo_prompt_messages_consistency(row)


def verify_jsonl_against_firewall(
    jsonl_path: str | Path,
    firewall: TrainManifestFirewall,
    *,
    require_provenance: bool = True,
    verify_canonical_content: bool = True,
    expected_kind: Literal["auto", "sft", "dpo"] = "auto",
    expected_recipe: str | None = None,
    require_exact_full_dataset: bool = True,
    _preloaded_rows: Sequence[Mapping[str, Any]] | None = None,
    _preloaded_file_sha256: str | None = None,
) -> list[dict[str, Any]]:
    """Read a training JSONL ONCE (`rb`) and validate EVERY row, recipe, live builder SHA, provenance, order & multiplicity (#4/#22 P8-01)."""
    if verify_canonical_content is not True:
        raise ValueError(
            "PROVENANCE P5-01 OPT-OUT BLOCKED: `verify_canonical_content` cannot be disabled on training paths."
        )
    if expected_recipe is not None and expected_recipe not in APPROVED_TRAINING_RECIPES:
        raise ValueError(
            f"PROVENANCE P6-01 INVALID RECIPE: expected_recipe={expected_recipe!r} not in {sorted(APPROVED_TRAINING_RECIPES)}"
        )
    p = Path(jsonl_path)
    if _preloaded_rows is None and not p.is_file():
        raise FileNotFoundError(f"Training dataset file not found: {p}")

    # Single-open zero-TOCTOU read: read JSONL ONCE (`rb`), hash ONCE, decode & parse ONCE (#4/#22 P8-01)!
    parsed_entries: list[tuple[int, dict[str, Any]]] = []
    if _preloaded_rows is not None:
        if not is_valid_sha256_hex(_preloaded_file_sha256):
            raise ValueError("PROVENANCE P8-01: _preloaded_file_sha256 must be valid 64-hex when _preloaded_rows is set.")
        actual_file_sha = str(_preloaded_file_sha256).strip()
        for idx, rec in enumerate(_preloaded_rows, start=1):
            parsed_entries.append((idx, dict(rec)))
    else:
        raw_bytes = p.read_bytes()
        actual_file_sha = hashlib.sha256(raw_bytes).hexdigest()
        try:
            raw_text = raw_bytes.decode("utf-8")
        except Exception as exc:
            raise ValueError(f"PROVENANCE P8-01 UTF-8 DECODE ERROR ({p.name}): {exc}") from exc
        from sota_guard_eval.llm_client import loads_json_strict_no_dup_keys

        for lineno, line in enumerate(raw_text.splitlines(), start=1):
            s = line.strip()
            if not s:
                continue
            parsed_entries.append((lineno, loads_json_strict_no_dup_keys(s)))

    # Inspect `<jsonl_path>.provenance.json` sidecar if present (enforce SHA, recipe, n_rows, Merkle & `is_full_dataset`; #4/#22 P8-01)!
    receipt_path = p.with_suffix(p.suffix + ".provenance.json")
    sidecar_rec: dict[str, Any] | None = None
    sidecar_recipe: str | None = None
    sidecar_full_dataset = False
    if receipt_path.is_file():
        from sota_guard_eval.llm_client import loads_json_strict_no_dup_keys

        try:
            parsed_sc = loads_json_strict_no_dup_keys(receipt_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"PROVENANCE P7-01 SIDECAR MALFORMED ({receipt_path.name}): {exc}") from exc
        if not isinstance(parsed_sc, Mapping):
            raise ValueError(f"PROVENANCE P7-01 SIDECAR INVALID ({receipt_path.name}): must be a JSON object.")
        sidecar_rec = dict(parsed_sc)
        if sidecar_rec.get("dataset_file_sha256") != actual_file_sha:
            raise ValueError(
                f"PROVENANCE RECEIPT MISMATCH ({receipt_path.name}): {p.name} modified after build receipt!"
            )
        if sidecar_rec.get("manifest_file_sha256") != firewall.manifest_file_sha256:
            raise ValueError(
                f"PROVENANCE RECEIPT MISMATCH ({receipt_path.name}): manifest_file_sha256 mismatch!"
            )
        if sidecar_rec.get("manifest_payload_sha256") != firewall.payload_sha256:
            raise ValueError(
                f"PROVENANCE RECEIPT MISMATCH ({receipt_path.name}): manifest_payload_sha256 mismatch!"
            )
        live_bsha = expected_live_builder_code_sha256()
        rec_bsha = str(sidecar_rec.get("builder_code_sha256") or "").strip()
        if not is_valid_sha256_hex(rec_bsha) or rec_bsha != live_bsha:
            raise ValueError(
                f"PROVENANCE P7-01 RECEIPT BUILDER SHA MISMATCH ({receipt_path.name}): "
                f"{rec_bsha!r} != live {live_bsha}."
            )
        raw_sc_recipe = sidecar_rec.get("recipe_kind")
        if not isinstance(raw_sc_recipe, str) or not raw_sc_recipe.strip():
            raise ValueError(
                f"PROVENANCE P9-01 RECEIPT INVALID ({receipt_path.name}): "
                f"missing required non-empty `recipe_kind` (got {raw_sc_recipe!r})."
            )
        sidecar_recipe = raw_sc_recipe.strip()
        if sidecar_recipe not in APPROVED_TRAINING_RECIPES:
            raise ValueError(
                f"PROVENANCE P7-01 RECEIPT INVALID ({receipt_path.name}): unknown recipe_kind={sidecar_recipe!r}"
            )
        if expected_recipe is not None and sidecar_recipe != str(expected_recipe).strip():
            raise ValueError(
                f"PROVENANCE P6-01 RECIPE MISMATCH ({receipt_path.name}): "
                f"sidecar recipe_kind={sidecar_recipe!r} != expected {expected_recipe!r}"
            )
        sc_mname = sidecar_rec.get("manifest_name")
        if not isinstance(sc_mname, str) or sc_mname.strip() != str(firewall.manifest["manifest_name"]):
            raise ValueError(
                f"PROVENANCE P9-01 RECEIPT MANIFEST_NAME MISMATCH ({receipt_path.name}): "
                f"sidecar manifest_name={sc_mname!r} != {firewall.manifest['manifest_name']!r}."
            )
        sc_dfile = sidecar_rec.get("dataset_file")
        if not isinstance(sc_dfile, str) or sc_dfile.strip() != p.name:
            raise ValueError(
                f"PROVENANCE P9-01 RECEIPT DATASET_FILE MISMATCH ({receipt_path.name}): "
                f"sidecar dataset_file={sc_dfile!r} != {p.name!r}."
            )
        if "is_full_dataset" not in sidecar_rec or not isinstance(sidecar_rec.get("is_full_dataset"), bool):
            raise ValueError(
                f"PROVENANCE P8-01 RECEIPT INVALID ({receipt_path.name}): "
                f"is_full_dataset must be explicit bool, got {sidecar_rec.get('is_full_dataset')!r}."
            )
        sidecar_full_dataset = sidecar_rec["is_full_dataset"]

    digests_map = compute_canonical_fit_content_digests(firewall.manifest_path)
    by_recipe_sets: dict[str, set[str]] = digests_map.get("by_recipe") or {}
    by_recipe_multisets: dict[str, Counter[str]] = digests_map.get("multiset_by_recipe") or {}
    full_multisets: dict[str, Counter[str]] = digests_map.get("full_multiset_by_recipe") or by_recipe_multisets
    full_ordered: dict[str, list[str]] = digests_map.get("full_ordered_digests_by_recipe") or {}
    all_ordered: dict[str, list[str]] = digests_map.get("all_ordered_digests_by_recipe") or full_ordered

    rows: list[dict[str, Any]] = []
    observed_recipe: str | None = expected_recipe or sidecar_recipe
    seen_sft_digests: set[str] = set()
    seen_sft_example_ids: set[str] = set()
    seen_sft_prompts: set[str] = set()
    observed_counts: Counter[str] = Counter()
    observed_content_digests: list[str] = []

    for lineno, rec in parsed_entries:
        loc = f"{jsonl_path}:{lineno}"
        try:
            detected_kind = validate_exclusive_sft_or_dpo_schema(
                rec, expected_kind=expected_kind, location=loc
            )
            row_recipe = validate_recipe_payload_syntax(
                rec, expected_recipe=observed_recipe, location=loc
            )
            if observed_recipe is None:
                observed_recipe = row_recipe
            elif row_recipe != observed_recipe:
                raise ValueError(
                    f"PROVENANCE P6-01 MIXED RECIPES: {row_recipe!r} != {observed_recipe!r}"
                )
            if detected_kind == "sft":
                validate_sft_row_schema(rec, location=loc)
            else:
                validate_dpo_row_schema(rec, location=loc)

            allowed_digests = by_recipe_sets.get(row_recipe) or set()
            firewall.validate_record(
                rec,
                require_provenance=require_provenance,
                allowed_content_digests=allowed_digests,
                expected_recipe=row_recipe,
            )

            c_sha = canonical_record_content_sha256(rec)
            observed_counts[c_sha] += 1
            observed_content_digests.append(c_sha)
            if row_recipe in {"o2_dual_mode_sft", "b10_testguard_sft"}:
                if c_sha in seen_sft_digests:
                    raise ValueError(
                        f"PROVENANCE P6-01 DUPLICATE SFT ROW BLOCKED: duplicate content digest {c_sha[:16]}..."
                    )
                seen_sft_digests.add(c_sha)
                ex_id = str(rec.get("example_id") or "").strip()
                if ex_id:
                    if ex_id in seen_sft_example_ids:
                        raise ValueError(
                            f"PROVENANCE P6-01 DUPLICATE SFT EXAMPLE_ID BLOCKED: {ex_id!r}"
                        )
                    seen_sft_example_ids.add(ex_id)
                u_prompt = str(rec["messages"][1].get("content", ""))
                if u_prompt in seen_sft_prompts:
                    raise ValueError("PROVENANCE P6-01 DUPLICATE SFT PROMPT BLOCKED.")
                seen_sft_prompts.add(u_prompt)
            else:
                cap_multiset = by_recipe_multisets.get(row_recipe) or Counter()
                max_allowed = int(cap_multiset.get(c_sha, 0))
                if observed_counts[c_sha] > max_allowed:
                    raise ValueError(
                        f"PROVENANCE P6-01 DUPLICATE DPO ROW STUFFING BLOCKED: "
                        f"count={observed_counts[c_sha]} > canonical cap {max_allowed}."
                    )
        except ValueError as exc:
            raise ValueError(
                exc if str(exc).startswith(str(jsonl_path)) else f"{loc}: {exc}"
            ) from exc
        rows.append(rec)

    if not rows:
        raise ValueError(f"Training dataset {jsonl_path} is empty")
    if (require_provenance or require_exact_full_dataset) and sidecar_rec is None:
        raise ValueError(
            f"PROVENANCE P7-01 SIDECAR MISSING: required sidecar {receipt_path.name} not found alongside {p.name}."
        )
    if require_exact_full_dataset and sidecar_full_dataset is not True:
        raise ValueError(
            f"PROVENANCE P9-01 FULL DATASET VIOLATION ({receipt_path.name}): "
            f"require_exact_full_dataset=True requires sidecar is_full_dataset=True, got {sidecar_full_dataset!r}."
        )
    if sidecar_rec is not None and observed_recipe is not None:
        expected_tver = expected_transform_version_for_recipe(observed_recipe)
        sc_tver = str(sidecar_rec.get("transform_version") or "").strip()
        if sc_tver != expected_tver:
            raise ValueError(
                f"PROVENANCE P8-01 RECEIPT TRANSFORM MISMATCH ({receipt_path.name}): "
                f"{sidecar_rec.get('transform_version')!r} != required {expected_tver!r} for {observed_recipe!r}."
            )
        if str(sidecar_rec.get("recipe_kind") or "").strip() != observed_recipe:
            raise ValueError(
                f"PROVENANCE P8-01 RECEIPT RECIPE MISMATCH ({receipt_path.name}): "
                f"{sidecar_rec.get('recipe_kind')!r} != {observed_recipe!r}."
            )
        sc_n_rows = sidecar_rec.get("n_rows")
        if isinstance(sc_n_rows, bool) or not isinstance(sc_n_rows, int) or sc_n_rows != len(rows):
            raise ValueError(
                f"PROVENANCE P8-01 RECEIPT N_ROWS MISMATCH ({receipt_path.name}): "
                f"sidecar n_rows={sc_n_rows!r} != actual {len(rows)}."
            )
        actual_merkle = canonical_sha256(observed_content_digests)
        sc_merkle = str(sidecar_rec.get("dataset_content_merkle_sha256") or "").strip()
        if not is_valid_sha256_hex(sc_merkle) or sc_merkle != actual_merkle:
            raise ValueError(
                f"PROVENANCE P8-01 RECEIPT MERKLE MISMATCH ({receipt_path.name}): "
                f"sidecar dataset_content_merkle_sha256={sidecar_rec.get('dataset_content_merkle_sha256')!r} != actual {actual_merkle!r}."
            )
    if observed_recipe is not None:
        if require_exact_full_dataset or sidecar_full_dataset:
            expected_full = full_multisets.get(observed_recipe) or Counter()
            if observed_counts != expected_full:
                raise ValueError(
                    f"PROVENANCE P6-01 FULL DATASET COMPOSITION MISMATCH ({observed_recipe}): "
                    f"observed {sum(observed_counts.values())} rows != canonical full FIT {sum(expected_full.values())} rows."
                )
            expected_ordered = full_ordered.get(observed_recipe)
            if expected_ordered is not None and observed_content_digests != expected_ordered:
                raise ValueError(
                    f"PROVENANCE P8-01 FULL DATASET ORDER MISMATCH ({observed_recipe}): "
                    "row order diverged from canonical deterministic FIT sequence."
                )
        else:
            cand_full_seq = full_ordered.get(observed_recipe)
            cand_all_seq = all_ordered.get(observed_recipe)
            ref_seq = (
                cand_full_seq
                if (cand_full_seq is not None and set(observed_content_digests).issubset(set(cand_full_seq)))
                else cand_all_seq
            )
            if ref_seq:
                pos = 0
                for row_idx, d_val in enumerate(observed_content_digests):
                    try:
                        found_idx = ref_seq.index(d_val, pos)
                    except ValueError as exc:
                        raise ValueError(
                            f"PROVENANCE P9-01 CANONICAL ORDER MISMATCH ({observed_recipe}) at row {row_idx}: "
                            f"non-monotonic row order relative to canonical FIT sequence (cursor={pos}, digest={d_val[:16]}...)."
                        ) from exc
                    pos = found_idx + 1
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
    """Fail-closed single-open pre-init validation of recipe isolation, live builder SHA, provenance, and exact order/multiplicity (#4/#22 P9-01)."""
    if cfg.verify_canonical_content is not True:
        raise ValueError(
            "PROVENANCE P5-01 OPT-OUT BLOCKED: `cfg.verify_canonical_content` must be True on training paths."
        )
    if cfg.require_record_provenance is not True:
        raise ValueError(
            "PROVENANCE P5-01 OPT-OUT BLOCKED: `cfg.require_record_provenance` must be True on training paths."
        )
    if cfg.require_exact_full_dataset is not True:
        raise ValueError(
            "PROVENANCE P9-01 OPT-OUT BLOCKED: `cfg.require_exact_full_dataset` must be True on training paths."
        )
    sft_recipe = str(cfg.recipe_kind or "").strip()
    if sft_recipe not in {"o2_dual_mode_sft", "b10_testguard_sft"}:
        raise ValueError(
            f"PROVENANCE P6-01 INVALID TRAINER RECIPE: cfg.recipe_kind={cfg.recipe_kind!r} "
            "must be 'o2_dual_mode_sft' or 'b10_testguard_sft'."
        )
    if sft_recipe == "b10_testguard_sft" and cfg.run_dpo:
        raise ValueError(
            "PROVENANCE P6-01 RECIPE MISMATCH: `b10_testguard_sft` preset does not support O2 DPO (`run_dpo=True`)."
        )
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
    live_bsha = expected_live_builder_code_sha256()

    # Single-open zero-TOCTOU: read & verify SFT JSONL ONCE (`rb`), reuse exact in-memory rows (#4/#22 P8-01)!
    sft_rows_loaded, sft_prov = verify_derived_jsonl_provenance_and_load(
        sft_path,
        manifests_dir=mpath.parent,
        allowed_manifest_name=mpath.name,
        expected_builder_sha256=live_bsha,
        expected_recipe=sft_recipe,
        require_exact_full_dataset=bool(cfg.require_exact_full_dataset),
        require_sidecar=True,
    )
    sft_rows = verify_jsonl_against_firewall(
        sft_path,
        firewall,
        require_provenance=True,
        verify_canonical_content=True,
        expected_kind="sft",
        expected_recipe=sft_recipe,
        require_exact_full_dataset=bool(cfg.require_exact_full_dataset),
        _preloaded_rows=sft_rows_loaded,
        _preloaded_file_sha256=sft_prov["file_sha256"],
    )

    if cfg.run_dpo:
        dpo_path = Path(cfg.dpo_jsonl)
        dpo_rows_loaded, dpo_prov = verify_derived_jsonl_provenance_and_load(
            dpo_path,
            manifests_dir=mpath.parent,
            allowed_manifest_name=mpath.name,
            expected_builder_sha256=live_bsha,
            expected_recipe="o2_contrastive_dpo",
            require_exact_full_dataset=bool(cfg.require_exact_full_dataset),
            require_sidecar=True,
        )
        dpo_rows = verify_jsonl_against_firewall(
            dpo_path,
            firewall,
            require_provenance=True,
            verify_canonical_content=True,
            expected_kind="dpo",
            expected_recipe="o2_contrastive_dpo",
            require_exact_full_dataset=bool(cfg.require_exact_full_dataset),
            _preloaded_rows=dpo_rows_loaded,
            _preloaded_file_sha256=dpo_prov["file_sha256"],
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

    # Require immutable pinned `base_model_revision` & `tokenizer_revision` BEFORE loading weights (#22 P5-05)!
    resolved_model_rev = validate_pinned_hf_revision(
        cfg.base_model, cfg.base_model_revision, field_name="base_model_revision"
    )
    resolved_tok_rev = validate_pinned_hf_revision(
        cfg.base_model, cfg.tokenizer_revision, field_name="tokenizer_revision"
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

    is_local_model_dir = Path(cfg.base_model).is_dir()
    tok_kwargs: dict[str, Any] = {"use_fast": True}
    if is_local_model_dir:
        tok_kwargs["local_files_only"] = True
    else:
        tok_kwargs["revision"] = resolved_tok_rev
    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model, **tok_kwargs)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if (cfg.bf16 and torch.cuda.is_available()) else torch.float32
    mod_kwargs: dict[str, Any] = {
        "torch_dtype": dtype,
        "device_map": "auto" if torch.cuda.is_available() else None,
    }
    if is_local_model_dir:
        mod_kwargs["local_files_only"] = True
    else:
        mod_kwargs["revision"] = resolved_model_rev
    model = AutoModelForCausalLM.from_pretrained(cfg.base_model, **mod_kwargs)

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

    # 5. Strictly verify non-empty saved LoRA safetensors via shared registry validator & write serving manifest (#17/#22)!
    adapter_check = verify_saved_lora_adapter_dir(
        final_dir,
        expected_r=cfg.lora_r,
        max_adapter_size_mb=cfg.max_adapter_size_mb,
        min_weight_bytes=1024,
    )
    served_name = (
        str(cfg.served_model_name or "").strip()
        or f"{cfg.base_model}-s05-lora-{adapter_check['adapter_sha256'][:12]}"
    )
    serving_manifest = {
        "schema_version": "sota_guard_adapter_serving_manifest_v1",
        "adapter_sha256": adapter_check["adapter_sha256"],
        "safetensors_sha256": adapter_check["safetensors_sha256"],
        "adapter_config_sha256": adapter_check["adapter_config_sha256"],
        "base_model": cfg.base_model,
        "base_model_revision": resolved_model_rev,
        "tokenizer_revision": resolved_tok_rev,
        "lora_r": cfg.lora_r,
        "lora_alpha": cfg.lora_alpha,
        "served_model_name": served_name,
    }
    (final_dir / "adapter_serving_manifest.json").write_text(
        json.dumps(serving_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    summary = {
        "base_model": cfg.base_model,
        "base_model_revision": resolved_model_rev,
        "tokenizer_revision": resolved_tok_rev,
        "served_model_name": served_name,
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
        "adapter_serving_manifest": str(final_dir / "adapter_serving_manifest.json"),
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
    if getattr(args, "served_model_name", ""):
        cfg.served_model_name = args.served_model_name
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
    p.add_argument("--served-model-name", default="")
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
        base_rev = validate_pinned_hf_revision(
            cfg.base_model, cfg.base_model_revision, field_name="base_model_revision"
        )
        tok_rev = validate_pinned_hf_revision(
            cfg.base_model, cfg.tokenizer_revision, field_name="tokenizer_revision"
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
