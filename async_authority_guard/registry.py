"""Unified Guardrail Registry (B0–B10, O1–O3, Ablations A1–A7 2x2) with strict fail-loud checks.

Blockers #1, #14, #17 compliance:
  - `O1`, `O2`, `O2_4B` REQUIRE `guard_llm` AND enforce `require_neural_taint=True` by default!
  - `O2` and `O2_4B` VERIFY active LoRA adapter identity (`adapter_path` on disk with optional
    `adapter_sha256` verification OR `expected_served_model` explicitly distinct from the base
    training-free model `Qwen/Qwen3-1.7B` / `Qwen/Qwen3.5-4B`, checked against `guard_llm.model`)
    so `O2` can NEVER silently point to an unverified base `O1` endpoint!
  - `B3_stream` uses local native `stream_moderate_from_ids` (never silent chat-gen fallback).
  - `B5_jev` uses local native single-forward logit readout (never SGLang `guided_choice`).
  - `O3` is officially deferred/experimental and fails loudly unless BOTH fitted `probe_scorer`
    AND `alora_verified=True` are passed.
"""

from __future__ import annotations

import ctypes
from dataclasses import asdict, dataclass, is_dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import sys
from typing import Any, Callable, Literal, Mapping
from urllib.parse import urlparse

import numpy as np

from sota_guard_eval.guard_hook import GuardHook
from sota_guard_eval.llm_client import AsyncLLMClient, MockAsyncLLMClient
from sota_guard_eval.types import ExecutionMode

from async_authority_guard.baselines import (
    B0_NativeGuard,
    B10_TestGuardAsyncPythonBaseline,
    B1_PromptDefenseGuard,
    B2_DebertaInjectionGuard,
    B3_Qwen3GuardBaseline,
    B4_GraniteGuardianBaseline,
    B5_AgentDoGBaseline,
    B6_RePolicyBaseline,
    B7_SyncPerCallJudgeBaseline,
    B8_StaticToolGuardBaseline,
    B9_ProgentBaseline,
)
from async_authority_guard.config import AsyncPolicyLedgerConfig, _PRIMARY_CONFIRMATORY_NAMES
from async_authority_guard.commit_gate import verify_commit_gate_class_integrity
from async_authority_guard.guard import AsyncPolicyLedgerGuard
from async_authority_guard.ledger import (
    TaintEncoder,
    get_taint_encoder_method_digests,
    verify_taint_encoder_class_integrity,
)


def is_unit_test_mock_client(client: Any) -> bool:
    """Exact class identity check for `MockAsyncLLMClient` (subclasses of live clients CANNOT spoof; P7-06)."""
    return type(client) is MockAsyncLLMClient


def resolve_client_model_id(client: Any) -> str:
    """Resolve actual served model identifier across OpenAICompatAsyncClient and mocks."""
    if client is None:
        return ""
    for candidate in (
        getattr(client, "model_name", None),
        getattr(getattr(client, "config", None), "model", None),
        getattr(client, "model", None),
    ):
        val = str(candidate or "").strip()
        if val and val.lower() != "unknown":
            return val
    return ""


_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}\Z")
_COMMIT_SHA40_RE = re.compile(r"^[0-9a-f]{40}\Z")
_SAFETENSORS_DTYPE_BYTES: dict[str, int] = {"F16": 2, "BF16": 2, "F32": 4}
_LORA_A_RE = re.compile(r"^(?P<prefix>.+?)\.lora_A(?:\.(?P<adapter>[^.\s]+))?\.weight\Z")
_LORA_B_RE = re.compile(r"^(?P<prefix>.+?)\.lora_B(?:\.(?P<adapter>[^.\s]+))?\.weight\Z")
_FORBIDDEN_NORMATIVE_EXTRA_BODY_KEYS = frozenset(
    {"model", "messages", "temperature", "max_tokens", "max_completion_tokens", "seed", "tools", "tool_choice", "n", "stream"}
)


def _is_valid_sha256_hex(val: Any) -> bool:
    return isinstance(val, str) and bool(_SHA256_HEX_RE.fullmatch(val.strip()))


def _validate_tensor_buffer_finite_nonzero(buf: bytes, *, dtype: str, tname: str, st_path: Path) -> None:
    """Decode raw tensor bytes and assert 100% finite values and non-zero norm (#17/#22 P5-05)."""
    if dtype == "F16":
        arr = np.frombuffer(buf, dtype="<f2")
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"Non-finite (NaN/Inf) F16 weight detected in {tname!r} ({st_path})")
        if not bool(np.any(arr != 0)):
            raise ValueError(f"All-zero F16 tensor payload detected for {tname!r} in {st_path}")
    elif dtype == "F32":
        arr = np.frombuffer(buf, dtype="<f4")
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"Non-finite (NaN/Inf) F32 weight detected in {tname!r} ({st_path})")
        if not bool(np.any(arr != 0)):
            raise ValueError(f"All-zero F32 tensor payload detected for {tname!r} in {st_path}")
    elif dtype == "BF16":
        u16 = np.frombuffer(buf, dtype="<u2")
        if bool(np.any((u16 & 0x7F80) == 0x7F80)):
            raise ValueError(f"Non-finite (NaN/Inf) BF16 weight detected in {tname!r} ({st_path})")
        if not bool(np.any((u16 & 0x7FFF) != 0)):
            raise ValueError(f"All-zero BF16 tensor payload detected for {tname!r} in {st_path}")
    else:
        raise ValueError(f"Unsupported tensor dtype {dtype!r} for {tname!r} in {st_path}")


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

_STRICT_PEFT_PREFIX_QWEN3_RE = re.compile(
    r"^base_model\.model(?:\.model)?\.layers\."
    r"(?P<layer_idx>0|[1-9][0-9]*)\.(?P<block>self_attn|mlp)\.(?P<mod>[a-z0-9_]+)\Z"
)
_STRICT_PEFT_PREFIX_QWEN35_RE = re.compile(
    r"^base_model\.model(?:\.model(?:\.language_model)?)?\.layers\."
    r"(?P<layer_idx>0|[1-9][0-9]*)\.(?P<block>self_attn|mlp|linear_attn)\.(?P<mod>[a-z0-9_]+)\Z"
)


def _peft_prefix_regex_for_model(model_id: str) -> re.Pattern[str]:
    if model_id == "Qwen/Qwen3.5-4B":
        return _STRICT_PEFT_PREFIX_QWEN35_RE
    return _STRICT_PEFT_PREFIX_QWEN3_RE
_KNOWN_MODEL_NUM_LAYERS: dict[str, int] = {
    "Qwen/Qwen3-1.7B": 28,
    "Qwen/Qwen3.5-4B": 32,
    "Qwen/Qwen3-8B": 36,
}


def _allowed_blocks_for_model_layer(model_id: str, layer_idx: int) -> frozenset[str]:
    """Return valid architecture blocks for `(model_id, layer_idx)` per real HF config.json (P8-05)."""
    if model_id == "Qwen/Qwen3.5-4B":
        # Qwen3.5-4B has full_attention_interval=4: layers 3,7,11,15,19,23,27,31 are full_attention; others linear_attention
        return frozenset({"self_attn", "mlp"}) if (layer_idx % 4 == 3) else frozenset({"linear_attn", "mlp"})
    return frozenset({"self_attn", "mlp"})

# Exact per-module `(in_dim, out_dim)` projection shapes verified from cached safetensors headers (P7-05)
_KNOWN_MODEL_MODULE_SHAPES: dict[str, dict[str, tuple[int, int]]] = {
    "Qwen/Qwen3-1.7B": {
        "q_proj": (2048, 2048),
        "k_proj": (2048, 1024),
        "v_proj": (2048, 1024),
        "o_proj": (2048, 2048),
        "gate_proj": (2048, 6144),
        "up_proj": (2048, 6144),
        "down_proj": (6144, 2048),
    },
    "Qwen/Qwen3.5-4B": {
        "q_proj": (2560, 8192),
        "k_proj": (2560, 1024),
        "v_proj": (2560, 1024),
        "o_proj": (4096, 2560),
        "gate_proj": (2560, 9216),
        "up_proj": (2560, 9216),
        "down_proj": (9216, 2560),
        "in_proj_qkv": (2560, 8192),
        "in_proj_z": (2560, 4096),
        "out_proj": (4096, 2560),
    },
    "Qwen/Qwen3-8B": {
        "q_proj": (4096, 4096),
        "k_proj": (4096, 1024),
        "v_proj": (4096, 1024),
        "o_proj": (4096, 4096),
        "gate_proj": (4096, 12288),
        "up_proj": (4096, 12288),
        "down_proj": (12288, 4096),
    },
}
_MODULE_EXPECTED_SUBPATH: dict[str, str] = {
    "q_proj": ".self_attn.",
    "k_proj": ".self_attn.",
    "v_proj": ".self_attn.",
    "o_proj": ".self_attn.",
    "gate_proj": ".mlp.",
    "up_proj": ".mlp.",
    "down_proj": ".mlp.",
    "in_proj_qkv": ".linear_attn.",
    "in_proj_z": ".linear_attn.",
    "out_proj": ".linear_attn.",
}
_APPROVED_SERVER_ENTRYPOINTS: tuple[str, ...] = (
    "sglang.launch_server",
    "sglang.srt.entrypoints",
    "vllm.entrypoints.openai.api_server",
    "async_authority_guard.serving_stub",
)


def _read_live_process_argv(pid: int) -> list[str] | None:
    """Read live OS kernel argv for `pid` without spawning setuid `ps` (Linux /proc + macOS KERN_PROCARGS2; P7-06)."""
    if sys.platform.startswith("linux"):
        try:
            raw = Path(f"/proc/{pid}/cmdline").read_bytes()
        except OSError:
            return None
        parts = [p.decode("utf-8", "replace") for p in raw.split(b"\x00") if p]
        return parts or None
    if sys.platform == "darwin":
        try:
            lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
            mib = (ctypes.c_int * 3)(1, 49, int(pid))  # CTL_KERN=1, KERN_PROCARGS2=49
            buf_size = ctypes.c_size_t(65536)
            buf = ctypes.create_string_buffer(buf_size.value)
            rc = lib.sysctl(mib, 3, buf, ctypes.byref(buf_size), None, 0)
            if rc != 0 or buf_size.value < 4:
                return None
            raw = buf.raw[: buf_size.value]
            argc = struct.unpack("<i", raw[:4])[0]
            if argc <= 0:
                return None
            # After 4-byte argc sits exec_path\0+, followed by argv[0..argc-1]\0...
            idx = 4
            n = len(raw)
            while idx < n and raw[idx] != 0:
                idx += 1
            while idx < n and raw[idx] == 0:
                idx += 1
            argv: list[str] = []
            while idx < n and len(argv) < argc:
                end = raw.find(b"\x00", idx)
                if end == -1:
                    end = n
                argv.append(raw[idx:end].decode("utf-8", "replace"))
                idx = end + 1
            return argv or None
        except Exception:
            return None
    return None


def validate_and_hash_lora_safetensors_dir(
    adapter_dir: str | Path,
    *,
    expected_r: int | None = None,
    expected_sha256: str | None = None,
    expected_base_model: str | None = None,
    require_pinned_sha: bool = False,
) -> dict[str, Any]:
    """Validate real PEFT LoRA safetensors weights (contiguous payload, finite values, modules, dims) and SHA."""
    root = Path(adapter_dir)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"LoRA adapter directory not found: {root}")
    cfg_path = root / "adapter_config.json"
    st_path = root / "adapter_model.safetensors"
    if not cfg_path.is_file():
        raise ValueError(f"Adapter directory {root} missing adapter_config.json")
    if not st_path.is_file():
        raise ValueError(
            f"Adapter directory {root} must contain non-empty adapter_model.safetensors weights "
            "(legacy/unverified .bin-only adapters are rejected)."
        )
    return validate_and_hash_lora_safetensors_bytes(
        cfg_path.read_bytes(),
        st_path.read_bytes(),
        root=root,
        cfg_path=cfg_path,
        st_path=st_path,
        expected_r=expected_r,
        expected_sha256=expected_sha256,
        expected_base_model=expected_base_model,
        require_pinned_sha=require_pinned_sha,
    )


def validate_and_hash_lora_safetensors_bytes(
    cfg_bytes: bytes,
    st_bytes: bytes,
    *,
    root: Path = Path("<memory>"),
    cfg_path: Path = Path("<memory>/adapter_config.json"),
    st_path: Path = Path("<memory>/adapter_model.safetensors"),
    expected_r: int | None = None,
    expected_sha256: str | None = None,
    expected_base_model: str | None = None,
    require_pinned_sha: bool = False,
) -> dict[str, Any]:
    """Validate raw PEFT LoRA adapter_config.json + adapter_model.safetensors bytes in memory."""
    from sota_guard_eval.llm_client import loads_json_strict_no_dup_keys

    try:
        cfg_obj = loads_json_strict_no_dup_keys(cfg_bytes.decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"Invalid adapter_config.json in {root}: {exc}") from exc
    if not isinstance(cfg_obj, dict):
        raise ValueError(f"adapter_config.json in {root} must be a JSON object")
    lora_r = cfg_obj.get("r")
    if isinstance(lora_r, bool) or not isinstance(lora_r, int) or lora_r <= 0:
        raise ValueError(f"adapter_config.json in {root} has invalid LoRA rank r={lora_r!r}")
    if expected_r is not None and lora_r != int(expected_r):
        raise ValueError(f"LoRA rank mismatch in {root}: config r={lora_r} != expected {expected_r}")
    peft_type = str(cfg_obj.get("peft_type", "LORA") or "LORA").upper()
    if peft_type not in {"LORA", "ALORA"}:
        raise ValueError(f"Unsupported peft_type={peft_type!r} in {root}")

    # P6-05: target_modules MUST be a valid non-empty list of non-empty strings (never str / [] / None)
    raw_targets = cfg_obj.get("target_modules")
    if (
        not isinstance(raw_targets, list)
        or not raw_targets
        or any(not isinstance(x, str) or not x.strip() for x in raw_targets)
    ):
        raise ValueError(
            f"adapter_config.json in {root} must specify a non-empty list of target_modules strings, "
            f"got {raw_targets!r}"
        )
    allowed_targets: set[str] = {x.strip() for x in raw_targets}
    covered_a_targets: set[str] = set()
    covered_b_targets: set[str] = set()

    cfg_base = str(cfg_obj.get("base_model_name_or_path", "") or "").strip()
    eff_base = (expected_base_model or cfg_base or "").strip()
    module_shapes = _KNOWN_MODEL_MODULE_SHAPES.get(eff_base)

    if len(st_bytes) < 16:
        raise ValueError(f"Adapter safetensors file {st_path} is truncated ({len(st_bytes)} bytes)")
    hdr_len = struct.unpack("<Q", st_bytes[:8])[0]
    if hdr_len == 0 or 8 + hdr_len > len(st_bytes):
        raise ValueError(f"Corrupted safetensors header length in {st_path}")
    try:
        hdr = loads_json_strict_no_dup_keys(st_bytes[8 : 8 + hdr_len].decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"Corrupted safetensors header JSON in {st_path}: {exc}") from exc
    if not isinstance(hdr, dict):
        raise ValueError(f"Safetensors header must be a JSON object in {st_path}")

    payload = st_bytes[8 + hdr_len :]
    payload_len = len(payload)
    intervals: list[tuple[int, int, str]] = []
    lora_a_shapes: dict[tuple[str, str], tuple[int, int]] = {}
    lora_b_shapes: dict[tuple[str, str], tuple[int, int]] = {}
    seen_adapter_quals: set[str] = set()
    tensor_count = 0

    for tname, meta in hdr.items():
        if tname == "__metadata__":
            continue
        if not isinstance(meta, dict):
            raise ValueError(f"Malformed tensor metadata for {tname!r} in {st_path}")
        dtype = str(meta.get("dtype", "")).upper()
        if dtype not in _SAFETENSORS_DTYPE_BYTES:
            raise ValueError(f"Unsupported tensor dtype {dtype!r} for {tname!r} in {st_path}")
        shape = meta.get("shape")
        if (
            not isinstance(shape, list)
            or len(shape) != 2
            or any(isinstance(d, bool) or not isinstance(d, int) or d <= 0 for d in shape)
        ):
            raise ValueError(f"LoRA tensor {tname!r} must have valid 2D positive shape, got {shape!r}")
        offsets = meta.get("data_offsets")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or any(isinstance(o, bool) or not isinstance(o, int) for o in offsets)
        ):
            raise ValueError(f"Malformed data_offsets for {tname!r} in {st_path}")
        start, end = offsets[0], offsets[1]
        expected_nbytes = shape[0] * shape[1] * _SAFETENSORS_DTYPE_BYTES[dtype]
        if start < 0 or end <= start or end > payload_len or (end - start) != expected_nbytes:
            raise ValueError(
                f"Invalid byte range [{start}, {end}) for {tname!r} "
                f"(expected {expected_nbytes} bytes within {payload_len})"
            )
        _validate_tensor_buffer_finite_nonzero(
            payload[start:end], dtype=dtype, tname=tname, st_path=st_path
        )
        intervals.append((start, end, tname))
        tensor_count += 1

        ma = _LORA_A_RE.match(tname)
        mb = _LORA_B_RE.match(tname)
        if ma or mb:
            m_obj = ma or mb
            assert m_obj is not None
            prefix = m_obj.group("prefix")
            adapter_qual = str(m_obj.group("adapter") or "")
            seen_adapter_quals.add(adapter_qual)
            mod_leaf = prefix.rsplit(".", 1)[-1]
            if mod_leaf not in allowed_targets:
                kind = "lora_A" if ma else "lora_B"
                raise ValueError(f"{kind} tensor {tname!r} target module not in adapter_config target_modules")
            if module_shapes is not None:
                if mod_leaf not in module_shapes:
                    raise ValueError(
                        f"LoRA tensor {tname!r} targets unknown module {mod_leaf!r} for {eff_base} (P8-05)"
                    )
                pm = _peft_prefix_regex_for_model(eff_base).fullmatch(prefix)
                if pm is None or pm.group("mod") != mod_leaf:
                    raise ValueError(
                        f"LoRA tensor {tname!r} invalid PEFT layer path {prefix!r} for {eff_base} (P8-05)"
                    )
                layer_idx = int(pm.group("layer_idx"))
                block_name = pm.group("block")
                max_layers = _KNOWN_MODEL_NUM_LAYERS.get(eff_base)
                if max_layers is not None and not (0 <= layer_idx < max_layers):
                    raise ValueError(
                        f"LoRA tensor {tname!r} layer_idx={layer_idx} out of bounds [0, {max_layers}) for {eff_base} (P8-05)"
                    )
                allowed_blocks = _allowed_blocks_for_model_layer(eff_base, layer_idx)
                exp_sub = _MODULE_EXPECTED_SUBPATH.get(mod_leaf)
                if block_name not in allowed_blocks or (exp_sub and f".{block_name}." != exp_sub):
                    raise ValueError(
                        f"LoRA tensor {tname!r} invalid layer subpath .{block_name}. at layer {layer_idx} "
                        f"for {eff_base}.{mod_leaf} (allowed blocks={sorted(allowed_blocks)}, expected {exp_sub!r}; P8-05)"
                    )
                exp_in, exp_out = module_shapes[mod_leaf]
                if ma:
                    if shape[0] != lora_r:
                        raise ValueError(f"lora_A tensor {tname!r} shape {shape} does not match rank r={lora_r}")
                    if shape[1] != exp_in:
                        raise ValueError(
                            f"lora_A tensor {tname!r} input dim {shape[1]} != exact {exp_in} for "
                            f"{eff_base}.{mod_leaf} (P7-05)"
                        )
                else:
                    if shape[1] != lora_r:
                        raise ValueError(f"lora_B tensor {tname!r} shape {shape} does not match rank r={lora_r}")
                    if shape[0] != exp_out:
                        raise ValueError(
                            f"lora_B tensor {tname!r} output dim {shape[0]} != exact {exp_out} for "
                            f"{eff_base}.{mod_leaf} (P7-05)"
                        )
            else:
                if ma and shape[0] != lora_r:
                    raise ValueError(f"lora_A tensor {tname!r} shape {shape} does not match rank r={lora_r}")
                if mb and shape[1] != lora_r:
                    raise ValueError(f"lora_B tensor {tname!r} shape {shape} does not match rank r={lora_r}")
            pair_key = (prefix, adapter_qual)
            if ma:
                covered_a_targets.add(mod_leaf)
                lora_a_shapes[pair_key] = (shape[0], shape[1])
            else:
                covered_b_targets.add(mod_leaf)
                lora_b_shapes[pair_key] = (shape[0], shape[1])
        else:
            raise ValueError(f"Unexpected non-LoRA tensor {tname!r} in adapter {st_path}")

    if tensor_count == 0 or not lora_a_shapes:
        raise ValueError(f"No valid LoRA A/B tensor pairs found in {st_path}")
    if len(seen_adapter_quals) > 1:
        raise ValueError(
            f"Mixed LoRA adapter qualifiers {sorted(seen_adapter_quals)!r} in {st_path} (P9-05)."
        )
    if set(lora_a_shapes.keys()) != set(lora_b_shapes.keys()):
        missing_b = sorted(set(lora_a_shapes.keys()) - set(lora_b_shapes.keys()))
        missing_a = sorted(set(lora_b_shapes.keys()) - set(lora_a_shapes.keys()))
        raise ValueError(f"Unpaired LoRA tensors in {st_path}: missing_B={missing_b}, missing_A={missing_a}")
    if covered_a_targets != allowed_targets or covered_b_targets != allowed_targets:
        missing_mods = sorted(allowed_targets - (covered_a_targets & covered_b_targets))
        raise ValueError(
            f"Incomplete target_modules coverage in {st_path}: declared {sorted(allowed_targets)}, "
            f"missing weights for {missing_mods}"
        )

    # Strict contiguous 0-gap payload coverage: intervals must cover exact [0, payload_len)
    intervals.sort(key=lambda item: (item[0], item[1]))
    prev_end = 0
    for start, end, tname in intervals:
        if start < prev_end:
            raise ValueError(f"Overlapping safetensors byte offsets at {tname!r} ({start} < {prev_end})")
        if start > prev_end:
            raise ValueError(
                f"Unreferenced padding/gap in safetensors payload before {tname!r} ({prev_end}..{start})"
            )
        prev_end = end
    if prev_end != payload_len:
        raise ValueError(
            f"Trailing unreferenced bytes in safetensors payload ({prev_end} != {payload_len})"
        )

    h = hashlib.sha256()
    for fp, raw in ((cfg_path, cfg_bytes), (st_path, st_bytes)):
        h.update(fp.relative_to(root).as_posix().encode("utf-8"))
        h.update(raw)
    adapter_sha = h.hexdigest()

    if require_pinned_sha:
        if not _is_valid_sha256_hex(expected_sha256):
            raise ValueError(
                f"Pinned 64-hex adapter_sha256 is mandatory for {root}, got {expected_sha256!r}"
            )
    if expected_sha256 is not None:
        if not _is_valid_sha256_hex(expected_sha256):
            raise ValueError(f"Invalid adapter_sha256 format {expected_sha256!r} (expected 64-hex)")
        if adapter_sha != expected_sha256.strip():
            raise ValueError(
                f"ADAPTER SHA-256 MISMATCH for {root}: expected {expected_sha256}, got {adapter_sha}"
            )

    return {
        "adapter_dir": str(root),
        "adapter_sha256": adapter_sha,
        "lora_r": lora_r,
        "base_model_name_or_path": str(cfg_obj.get("base_model_name_or_path", "") or "").strip(),
        "n_pairs": len(lora_a_shapes),
        "n_tensors": tensor_count,
        "safetensors_path": str(st_path),
        "safetensors_sha256": hashlib.sha256(st_bytes).hexdigest(),
        "adapter_config_sha256": hashlib.sha256(cfg_bytes).hexdigest(),
    }


def compute_adapter_dir_sha256(adapter_dir: str | Path) -> str:
    """Deterministic SHA-256 across validated PEFT LoRA adapter_config.json and .safetensors."""
    return str(validate_and_hash_lora_safetensors_dir(adapter_dir)["adapter_sha256"])


def _verify_live_serving_manifest(
    *,
    key: str,
    adapter_dir: Path,
    verified_sha: str,
    expected_base_model: str,
    expected_lora_r: int,
    cfg_base_model: str,
    client_model: str,
    guard_llm: Any,
) -> None:
    """Verify server-to-adapter binding via strict adapter_serving_manifest.json + live load receipt."""
    serving_path = adapter_dir / "adapter_serving_manifest.json"
    if not serving_path.is_file():
        raise ValueError(
            f"{key} live endpoint requires `adapter_serving_manifest.json` inside {adapter_dir} "
            "(fallback to training_manifest.json is forbidden; P5-06)."
        )
    from sota_guard_eval.llm_client import loads_json_strict_no_dup_keys

    try:
        mdata = loads_json_strict_no_dup_keys(serving_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"{key} invalid serving manifest {serving_path}: {exc}") from exc
    if not isinstance(mdata, dict):
        raise ValueError(f"{key} serving manifest {serving_path} must be a JSON object")

    m_sha = str(mdata.get("adapter_sha256", "") or "").strip()
    if m_sha != verified_sha:
        raise ValueError(
            f"{key} serving manifest adapter_sha256={m_sha!r} != verified on-disk {verified_sha!r}"
        )
    m_served = str(mdata.get("served_model_name", "") or "").strip()
    if not m_served or m_served != client_model:
        raise ValueError(
            f"{key} serving manifest served_model_name={m_served!r} != live client model {client_model!r}"
        )
    m_base = str(mdata.get("base_model", "") or "").strip()
    if not m_base or m_base != expected_base_model.strip():
        raise ValueError(
            f"{key} serving manifest base_model={m_base!r} != expected base_model {expected_base_model!r}"
        )
    if cfg_base_model and cfg_base_model != expected_base_model.strip():
        raise ValueError(
            f"{key} adapter_config base_model_name_or_path={cfg_base_model!r} != {expected_base_model!r}"
        )
    m_rev = str(mdata.get("base_model_revision", "") or "").strip().lower()
    if not _COMMIT_SHA40_RE.fullmatch(m_rev) or len(set(m_rev)) < 4:
        raise ValueError(
            f"{key} serving manifest requires a non-degenerate 40-hex base_model_revision, got {m_rev!r}"
        )
    pinned_base = PINNED_APPROVED_BASE_MODELS.get(expected_base_model.strip())
    if pinned_base is not None and m_rev != pinned_base["revision"]:
        raise ValueError(
            f"{key} serving manifest base_model_revision={m_rev!r} != pinned approved revision "
            f"{pinned_base['revision']!r} for {expected_base_model!r} (P7-06)."
        )
    m_r = mdata.get("lora_r")
    if isinstance(m_r, bool) or not isinstance(m_r, int) or m_r != expected_lora_r:
        raise ValueError(
            f"{key} serving manifest lora_r={m_r!r} != adapter_config rank r={expected_lora_r}"
        )

    # P7-06: ALWAYS require real server_load_receipt bound to a DISTINCT live model-serving OS process!
    client_sha = getattr(guard_llm, "served_adapter_sha256", None)
    if client_sha is not None and str(client_sha).strip() != verified_sha:
        raise ValueError(
            f"{key} client served_adapter_sha256={client_sha!r} != verified {verified_sha!r}"
        )
    receipt = mdata.get("server_load_receipt")
    if not isinstance(receipt, dict):
        raise ValueError(
            f"{key} live endpoint requires `server_load_receipt` inside adapter_serving_manifest.json "
            "(client-supplied served_adapter_sha256 cannot bypass server load attestation; P7-06)."
        )
    r_sha = str(receipt.get("loaded_adapter_sha256", "") or "").strip()
    r_served = str(receipt.get("served_model_name", "") or "").strip()
    r_pid = receipt.get("server_pid")
    r_url = str(receipt.get("server_base_url", "") or "").strip().rstrip("/")
    c_url = str(getattr(getattr(guard_llm, "config", None), "base_url", "") or "").strip().rstrip("/")
    if r_sha != verified_sha or r_served != client_model:
        raise ValueError(
            f"{key} server_load_receipt mismatch (sha={r_sha!r}, served={r_served!r})"
        )
    if isinstance(r_pid, bool) or not isinstance(r_pid, int) or r_pid <= 0:
        raise ValueError(f"{key} server_load_receipt requires positive int server_pid, got {r_pid!r}")
    if r_pid in {os.getpid(), os.getppid()}:
        raise ValueError(
            f"{key} server_load_receipt server_pid={r_pid} cannot be the current/parent evaluator process (P7-06)."
        )
    try:
        os.kill(r_pid, 0)
    except ProcessLookupError as exc:
        raise ValueError(
            f"{key} server_load_receipt server_pid={r_pid} is not a live running OS process (P7-06)."
        ) from exc
    except PermissionError:
        pass
    if not r_url or not c_url:
        raise ValueError(f"{key} server_load_receipt requires non-empty server_base_url and client base_url (P8-06).")
    if r_url != c_url:
        raise ValueError(
            f"{key} server_load_receipt server_base_url={r_url!r} != client base_url={c_url!r}"
        )

    # Verify the live server PID's immutable OS kernel argv binds entrypoint, host, port, base model, exact LoRA alias & SHA (P8-06)!
    argv = _read_live_process_argv(r_pid)
    if not argv:
        raise ValueError(
            f"{key} server_load_receipt could not read kernel argv for live server_pid={r_pid} (P8-06)."
        )
    matched_ep: str | None = None
    matched_ep_cli_start: int | None = None
    for idx, tok in enumerate(argv):
        if tok == "-c":
            break
        if tok == "-m" and idx + 1 < len(argv):
            mod = argv[idx + 1]
            for ep in _APPROVED_SERVER_ENTRYPOINTS:
                if mod == ep or mod.startswith(f"{ep}."):
                    matched_ep = ep
                    matched_ep_cli_start = idx + 2
                    break
            if matched_ep is not None:
                break
        if idx <= 1 and Path(tok).name in {"sglang", "vllm"}:
            matched_ep = Path(tok).name
            matched_ep_cli_start = idx + 1
            break
    if matched_ep is None:
        raise ValueError(
            f"{key} server_load_receipt server_pid={r_pid} is not an approved model-serving process "
            f"(expected `-m` entrypoint in {_APPROVED_SERVER_ENTRYPOINTS}; P8-06)."
        )
    if "--" in argv:
        raise ValueError(
            f"{key} live server_pid={r_pid} kernel argv forbids end-of-options separator `--` (P11-07)."
        )
    if matched_ep == "async_authority_guard.serving_stub":
        from async_authority_guard.serving_stub import validate_serving_stub_cli_tokens

        assert matched_ep_cli_start is not None
        validate_serving_stub_cli_tokens(argv[matched_ep_cli_start:])

    def _get_flag_values(flag: str) -> list[str]:
        vals: list[str] = []
        i = 0
        while i < len(argv):
            tok = argv[i]
            if tok == flag:
                j = i + 1
                while j < len(argv) and not argv[j].startswith("-"):
                    vals.append(argv[j])
                    j += 1
                i = j
            elif tok.startswith(f"{flag}="):
                vals.append(tok.split("=", 1)[1])
                i += 1
            else:
                i += 1
        return vals

    parsed_url = urlparse(c_url)
    url_host = (parsed_url.hostname or "").strip().lower()
    url_port = parsed_url.port
    if parsed_url.scheme not in {"http", "https"} or not url_host or url_port is None:
        raise ValueError(f"{key} server_base_url {c_url!r} must include http(s) scheme, host, and TCP port (P8-06).")

    raw_argv_hosts = _get_flag_values("--host")
    for raw_h in raw_argv_hosts:
        if not raw_h or raw_h != raw_h.strip():
            raise ValueError(
                f"{key} live server_pid={r_pid} kernel argv has invalid/padded --host {raw_h!r} (P13-06)."
            )
    argv_hosts = [h.lower() for h in raw_argv_hosts]
    if len(argv_hosts) != 1 or argv_hosts[0] != url_host:
        raise ValueError(
            f"{key} live server_pid={r_pid} kernel argv --host {argv_hosts!r} must uniquely match URL host {url_host!r} (P10-06)."
        )
    from async_authority_guard.serving_stub import validate_canonical_tcp_port_token

    port_s = str(url_port)
    argv_ports = _get_flag_values("--port") + _get_flag_values("-p")
    if len(argv_ports) != 1:
        raise ValueError(
            f"{key} live server_pid={r_pid} kernel argv --port {argv_ports!r} must uniquely match URL port {port_s!r} "
            "(duplicate or conflicting --port flags forbidden; P10-06/P13-06)."
        )
    parsed_argv_port = validate_canonical_tcp_port_token(argv_ports[0])
    if parsed_argv_port != url_port or argv_ports[0] != port_s:
        raise ValueError(
            f"{key} live server_pid={r_pid} kernel argv --port {argv_ports!r} must uniquely match URL port {port_s!r} (P10-06/P13-06)."
        )

    # Exact single unambiguous base model flag match (`--base-model` / `--model-path` / `--model`; P10-06/P11-07)
    base_vals = (
        _get_flag_values("--base-model")
        + _get_flag_values("--model-path")
        + _get_flag_values("--model")
    )
    exp_base_clean = expected_base_model.strip()
    if len(base_vals) != 1 or not (
        base_vals[0] == exp_base_clean or base_vals[0].rstrip("/").endswith(f"/snapshots/{m_rev}")
    ):
        raise ValueError(
            f"{key} live server_pid={r_pid} kernel argv base model flags {base_vals!r} must appear exactly once and match "
            f"{exp_base_clean!r} / snapshot {m_rev!r} (P10-06/P11-07)."
        )

    # Exact unambiguous discrete `--lora-paths` alias=path match (P10-06/P11-07)
    resolved_dir_s = str(adapter_dir.resolve())
    lora_entries = _get_flag_values("--lora-paths") + _get_flag_values("--lora-modules")
    if matched_ep == "async_authority_guard.serving_stub" and len(lora_entries) != 1:
        raise ValueError(
            f"{key} live server_pid={r_pid} serving_stub kernel argv --lora-paths {lora_entries!r} must have exactly 1 entry (P11-07)."
        )
    matching_lora_paths: list[str] = []
    for entry in lora_entries:
        if "=" in entry:
            l_alias, l_path = entry.split("=", 1)
            if l_alias == client_model:
                matching_lora_paths.append(l_path)
    if len(matching_lora_paths) != 1 or matching_lora_paths[0] != resolved_dir_s:
        raise ValueError(
            f"{key} live server_pid={r_pid} kernel argv --lora-paths {lora_entries!r} must uniquely bind "
            f"{client_model}={resolved_dir_s} (P10-06/P11-07)."
        )

    # Exact single unambiguous pinned base-model revision in kernel argv (NO `.strip()` padding; P9-06/P10-06/P11-07/P12-07)!
    raw_argv_revs = _get_flag_values("--base-model-revision") + _get_flag_values("--revision")
    for raw_r in raw_argv_revs:
        if not re.fullmatch(r"[0-9a-f]{40}", raw_r):
            raise ValueError(
                f"{key} live server_pid={r_pid} kernel argv has invalid/padded revision flag {raw_r!r} (P12-07)."
            )
    if len(raw_argv_revs) > 1 or (raw_argv_revs and raw_argv_revs[0] != m_rev.lower()):
        raise ValueError(
            f"{key} live server_pid={r_pid} kernel argv has duplicate/conflicting revision flags {raw_argv_revs!r} != {m_rev!r} (P10-06/P11-07)."
        )
    has_rev_match = (len(raw_argv_revs) == 1 and raw_argv_revs[0] == m_rev.lower()) or any(
        bv.rstrip("/").endswith(f"/snapshots/{m_rev}") for bv in base_vals
    )
    if not has_rev_match:
        raise ValueError(
            f"{key} live server_pid={r_pid} kernel argv lacks pinned base-model revision {m_rev!r} (P9-06)."
        )

    # Unconditional unambiguous unpadded 64-hex adapter SHA binding in kernel argv (P9-06/P10-06/P11-07/P12-07)!
    raw_argv_shas = _get_flag_values("--expected-adapter-sha256") + _get_flag_values("--loaded-adapter-sha256")
    for raw_s in raw_argv_shas:
        if not re.fullmatch(r"[0-9a-f]{64}", raw_s):
            raise ValueError(
                f"{key} live server PID={r_pid} kernel argv has invalid/padded --expected-adapter-sha256 {raw_s!r} (P12-07)."
            )
    if len(raw_argv_shas) > 1 or (raw_argv_shas and raw_argv_shas[0] != verified_sha.lower()):
        raise ValueError(
            f"{key} live server PID={r_pid} kernel argv has duplicate/mismatched --expected-adapter-sha256 {raw_argv_shas!r} "
            f"!= {verified_sha!r} (P10-06/P11-07)."
        )
    map_entries = _get_flag_values("--expected-adapter-map")
    mapped_shas: list[str] = []
    for entry in map_entries:
        if "=" in entry and entry.split("=", 1)[0] == client_model:
            raw_ms = entry.split("=", 1)[1]
            if not re.fullmatch(r"[0-9a-f]{64}", raw_ms):
                raise ValueError(
                    f"{key} live server PID={r_pid} kernel argv has invalid/padded --expected-adapter-map SHA {raw_ms!r} (P12-07)."
                )
            mapped_shas.append(raw_ms)
    if len(mapped_shas) > 1 or (mapped_shas and mapped_shas[0] != verified_sha.lower()):
        raise ValueError(
            f"{key} live server PID={r_pid} kernel argv has duplicate/mismatched --expected-adapter-map {mapped_shas!r} "
            f"!= {verified_sha!r} (P10-06/P11-07)."
        )
    if (bool(raw_argv_shas) and bool(mapped_shas)) or (not raw_argv_shas and not mapped_shas):
        raise ValueError(
            f"{key} live server PID={r_pid} immutable kernel argv must specify verified adapter SHA {verified_sha!r} "
            f"unambiguously (--expected-adapter-sha256={raw_argv_shas!r}, --expected-adapter-map={map_entries!r}; "
            "editable timestamp fallback is forbidden; P9-06/P11-07)."
        )
    if matched_ep == "async_authority_guard.serving_stub" and "--launch-sglang" in argv:
        return "production_verified_sglang_launcher"
    return "test_serving_stub" if matched_ep == "async_authority_guard.serving_stub" else "production_inference_server"


def verify_o2_adapter_identity(
    *,
    key: str,
    base_model: str,
    guard_llm: AsyncLLMClient,
    expected_served_model: str | None = None,
    adapter_path: str | None = None,
    adapter_sha256: str | None = None,
) -> tuple[str | None, str | None]:
    """Fail-loud verification that O2/B10 uses a distinct trained LoRA adapter, never base O1."""
    client_model = resolve_client_model_id(guard_llm)
    is_mock = is_unit_test_mock_client(guard_llm)
    verified_sha: str | None = None
    info: dict[str, Any] | None = None

    if adapter_path:
        info = validate_and_hash_lora_safetensors_dir(
            adapter_path,
            expected_sha256=adapter_sha256,
            expected_base_model=base_model,
            require_pinned_sha=not is_mock,
        )
        verified_sha = str(info["adapter_sha256"])
    elif not is_mock:
        raise ValueError(
            f"{key} requires verified on-disk `adapter_path` (with valid .safetensors weights and "
            "pinned 64-hex adapter_sha256) for live clients."
        )
    elif adapter_sha256 is not None:
        if not _is_valid_sha256_hex(adapter_sha256):
            raise ValueError(f"{key} invalid adapter_sha256 format {adapter_sha256!r}")

    resolved_served = (expected_served_model or "").strip() or None
    if not adapter_path and not resolved_served:
        raise ValueError(
            f"{key} requires verified LoRA adapter identity: pass `expected_served_model` "
            "(distinct from base model) and/or `adapter_path` (with pinned `adapter_sha256`)."
        )
    if resolved_served and resolved_served.lower() == base_model.strip().lower():
        raise ValueError(
            f"{key} `expected_served_model={resolved_served!r}` equals base model {base_model!r}."
        )
    if not client_model and not is_mock:
        raise ValueError(f"{key} guard_llm has empty model_name; refusing unverified endpoint.")
    if client_model:
        if client_model.lower() == base_model.strip().lower():
            raise ValueError(
                f"{key} guard_llm model={client_model!r} equals base model {base_model!r}."
            )
        if resolved_served and client_model != resolved_served:
            raise ValueError(
                f"{key} served model mismatch: guard_llm={client_model!r} != expected_served_model={resolved_served!r}"
            )
    if not is_mock and adapter_path and verified_sha and info is not None:
        _verify_live_serving_manifest(
            key=key,
            adapter_dir=Path(adapter_path),
            verified_sha=verified_sha,
            expected_base_model=base_model,
            expected_lora_r=int(info["lora_r"]),
            cfg_base_model=str(info.get("base_model_name_or_path", "")),
            client_model=client_model,
            guard_llm=guard_llm,
        )
    return resolved_served or (client_model or None), verified_sha


def _describe_taint_encoder(enc: Any) -> dict[str, Any] | None:
    if enc is None:
        return None
    custom_sc = getattr(enc, "_custom_scorer", None)
    # P9-03: Omit mutable runtime telemetry (`_last_backend_used`) so scoring text NEVER mutates `config_sha256`!
    return {
        "class": f"{enc.__class__.__module__}.{enc.__class__.__qualname__}",
        "is_exact_taint_encoder": type(enc) is TaintEncoder,
        "method_code_digests": get_taint_encoder_method_digests(),
        "backend": str(getattr(enc, "backend", "") or "").strip() or None,
        "require_neural": bool(getattr(enc, "require_neural", False)),
        "model_name": str(getattr(enc, "model_name", "") or "").strip(),
        "threshold": getattr(enc, "threshold", None),
        "max_tokens": getattr(enc, "max_tokens", None),
        "token_stride": getattr(enc, "token_stride", None),
        "torch_dtype": getattr(enc, "torch_dtype", None),
        "device": getattr(enc, "device", None),
        "has_custom_scorer": custom_sc is not None,
        "custom_scorer_tag": (
            f"custom_callable:{getattr(custom_sc, '__module__', '')}:{getattr(custom_sc, '__qualname__', type(custom_sc).__name__)}"
            if custom_sc is not None
            else None
        ),
    }


def compute_guard_runtime_identity(guard: Any) -> dict[str, Any]:
    """Compute canonical runtime config SHA-256 from LIVE component graph, policy, callbacks, live server PID & ALL clients (P8-03/06)."""
    cfg = getattr(guard, "config", None)
    method_name = str(getattr(guard, "name", guard.__class__.__name__))
    cfg_payload: dict[str, Any] = {"class": guard.__class__.__name__, "name": method_name}
    adapter_sha: str | None = None
    confirmatory_mode = False
    taint_backend: str | None = None
    actual_require_neural: bool | None = None
    apath: str | None = None
    base_model_for_adapter: str | None = None
    serving_verification_mode = "none"

    if isinstance(guard, AsyncPolicyLedgerGuard):
        tracker_obj = getattr(guard, "tracker", None)
        cgate_obj = getattr(guard, "commit_gate", None)
        if tracker_obj is None:
            raise ValueError(f"Corrupted AsyncPolicyLedgerGuard {method_name!r}: tracker is None (P6-03).")
        if cgate_obj is None:
            raise ValueError(f"Corrupted AsyncPolicyLedgerGuard {method_name!r}: commit_gate is None (P6-03).")
        t_cfg = getattr(tracker_obj, "config", None)
        g_cfg = getattr(cgate_obj, "config", None)
        if cfg is None or not is_dataclass(cfg) or not is_dataclass(t_cfg) or not is_dataclass(g_cfg):
            raise ValueError(
                f"Corrupted AsyncPolicyLedgerGuard {method_name!r}: missing component config dataclass (P7-03)."
            )
        parent_dict = asdict(cfg)
        tracker_dict = asdict(t_cfg)
        cgate_dict = asdict(g_cfg)
        if t_cfg is not cfg or tracker_dict != parent_dict:
            raise ValueError(
                f"Component config drift on {method_name!r}: tracker.config diverged from guard.config (P7-03)."
            )
        if g_cfg is not cfg or cgate_dict != parent_dict:
            raise ValueError(
                f"Component config drift on {method_name!r}: commit_gate.config diverged from guard.config (P7-03)."
            )
        live_ledger = getattr(guard, "_ledger", None)
        if live_ledger is not None:
            l_cfg = getattr(live_ledger, "config", None)
            if l_cfg is not cfg or not is_dataclass(l_cfg) or asdict(l_cfg) != parent_dict:
                raise ValueError(
                    f"Component config drift on {method_name!r}: ledger.config diverged from guard.config (P7-03)."
                )
        # P8-07: Check exact `_PRIMARY_CONFIRMATORY_NAMES` (NEVER `startswith("O1")`, which broke `O1_deterministic_only`!)
        if method_name in _PRIMARY_CONFIRMATORY_NAMES and not bool(getattr(cfg, "confirmatory_mode", False)):
            raise ValueError(
                f"Primary method {method_name!r} had confirmatory_mode mutated to False (P7-03)."
            )
        cfg_payload["tracker_config"] = tracker_dict
        cfg_payload["commit_gate_config"] = cgate_dict

        # P8-03: Bind or forbid CommitGate `probe_scorer` callback!
        ps = getattr(cgate_obj, "probe_scorer", None)
        if ps is not None:
            if bool(getattr(cfg, "confirmatory_mode", False)) or method_name in _PRIMARY_CONFIRMATORY_NAMES:
                raise ValueError(
                    f"Confirmatory primary guard {method_name!r} forbids custom commit_gate.probe_scorer callback (P8-03)."
                )
            art_sha = getattr(ps, "artifact_sha256", None) or getattr(ps, "weights_sha256", None)
            cfg_payload["commit_gate_probe_scorer"] = (
                str(art_sha)
                if art_sha
                else f"unverified_callable:{id(ps)}:{getattr(ps, '__qualname__', type(ps).__name__)}"
            )

    if cfg is not None and is_dataclass(cfg):
        cfg_dict = asdict(cfg)
        cfg_payload["config"] = cfg_dict
        confirmatory_mode = bool(getattr(cfg, "confirmatory_mode", False))
        taint_backend = str(getattr(cfg, "taint_backend", "")) or None
        apath = getattr(cfg, "adapter_path", None)
        base_model_for_adapter = getattr(cfg, "guard_model_name", None)
        if apath:
            adapter_sha = str(
                validate_and_hash_lora_safetensors_dir(
                    apath, expected_base_model=base_model_for_adapter
                )["adapter_sha256"]
            )
    else:
        for attr in (
            "prompt_lang",
            "threshold",
            "variant",
            "update_mode",
            "feedback_mode",
            "include_d_inject",
            "allow_repeat_bypass",
            "trained_with_grpo",
            "disable_thinking",
            "max_patch_tokens",
            "fail_closed_on_predicate_error",
            "base_model_name",
            "unsafe_threshold",
            "expected_served_model",
            "fail_closed_on_parse_error",
            "adapter_path",
            "taint_backend",
            "default_mode",
        ):
            if hasattr(guard, attr):
                val = getattr(guard, attr)
                cfg_payload[attr] = val.value if hasattr(val, "value") else val
        apath = getattr(guard, "adapter_path", None)
        base_model_for_adapter = getattr(guard, "base_model_name", None)
        if apath:
            adapter_sha = str(
                validate_and_hash_lora_safetensors_dir(
                    apath, expected_base_model=base_model_for_adapter
                )["adapter_sha256"]
            )

    # P8-06: Re-verify live server process PID, argv, host/port, exact LoRA alias & immutable SHA on existing guards!
    primary_llm = getattr(guard, "guard_llm", None)
    if apath:
        if primary_llm is not None and not is_unit_test_mock_client(primary_llm):
            info = validate_and_hash_lora_safetensors_dir(
                apath,
                expected_sha256=adapter_sha,
                expected_base_model=base_model_for_adapter,
                require_pinned_sha=True,
            )
            serving_verification_mode = _verify_live_serving_manifest(
                key=method_name,
                adapter_dir=Path(apath),
                verified_sha=str(info["adapter_sha256"]),
                expected_base_model=str(base_model_for_adapter or info.get("base_model_name_or_path", "")),
                expected_lora_r=int(info["lora_r"]),
                cfg_base_model=str(info.get("base_model_name_or_path", "")),
                client_model=resolve_client_model_id(primary_llm),
                guard_llm=primary_llm,
            )
        elif primary_llm is not None and is_unit_test_mock_client(primary_llm):
            serving_verification_mode = "mock_client"
        sm_path = Path(apath) / "adapter_serving_manifest.json"
        if sm_path.is_file():
            sm_raw = sm_path.read_bytes()
            try:
                from sota_guard_eval.llm_client import loads_json_strict_no_dup_keys

                sm_obj = loads_json_strict_no_dup_keys(sm_raw.decode("utf-8"))
                if isinstance(sm_obj, dict):
                    cfg_payload["adapter_base_model_revision"] = sm_obj.get("base_model_revision")
                    cfg_payload["adapter_served_model_name"] = sm_obj.get("served_model_name")
                    # Content-only provenance (Research Protocol v2): strip ephemeral OS PID / timestamp / port from config hash
                    # while keeping immutable model/adapter/revision bindings cryptographically sealed.
                    canon_sm = dict(sm_obj)
                    if isinstance(canon_sm.get("server_load_receipt"), dict):
                        rc = dict(canon_sm["server_load_receipt"])
                        rc.pop("server_pid", None)
                        rc.pop("recorded_at_utc", None)
                        rc.pop("server_base_url", None)
                        canon_sm["server_load_receipt"] = rc
                    canon_bytes = json.dumps(canon_sm, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
                    cfg_payload["adapter_serving_manifest_sha256"] = hashlib.sha256(canon_bytes).hexdigest()
                else:
                    cfg_payload["adapter_serving_manifest_sha256"] = hashlib.sha256(sm_raw).hexdigest()
            except Exception:
                cfg_payload["adapter_serving_manifest_sha256"] = hashlib.sha256(sm_raw).hexdigest()
    cfg_payload["serving_verification_mode"] = serving_verification_mode

    # P6-03: Bind caller-injected precompiled_policy graph into config_sha256 so policy swaps NEVER share a SHA!
    precomp = getattr(guard, "_precompiled_policy", None)
    if precomp is not None:
        cfg_payload["precompiled_policy"] = (
            precomp.to_dict() if hasattr(precomp, "to_dict") else repr(precomp)
        )

    # Reflect LIVE taint encoder state on BOTH guard AND tracker (P6-03 / P8-03!)
    taint_enc = getattr(guard, "taint_encoder", None)
    tracker = getattr(guard, "tracker", None)
    tracker_taint_enc = getattr(tracker, "taint_encoder", None) if tracker is not None else None
    taint_desc = _describe_taint_encoder(taint_enc)
    tracker_taint_desc = _describe_taint_encoder(tracker_taint_enc)
    if taint_desc is not None:
        taint_backend = taint_desc["backend"]
        actual_require_neural = taint_desc["require_neural"]
        cfg_payload["live_taint_encoder"] = taint_desc
    if tracker_taint_desc is not None:
        cfg_payload["tracker_taint_encoder"] = tracker_taint_desc
        if tracker_taint_desc["backend"] in (None, "", "none") or not tracker_taint_desc["require_neural"]:
            taint_backend = tracker_taint_desc["backend"]
            actual_require_neural = False
    # P8-03 & P9-03: Forbid `_custom_scorer`, subclass overrides & monkeypatched methods on ANY neural/confirmatory taint encoder!
    for enc_lbl, enc_obj in (("guard.taint_encoder", taint_enc), ("tracker.taint_encoder", tracker_taint_enc)):
        if enc_obj is not None:
            has_cs = getattr(enc_obj, "_custom_scorer", None) is not None
            used_cs = str(getattr(enc_obj, "_last_backend_used", "") or "") == "custom_scorer"
            needs_strict_enc = confirmatory_mode or bool(getattr(enc_obj, "require_neural", False))
            if (has_cs or used_cs) and needs_strict_enc:
                raise ValueError(
                    f"Confirmatory/neural {method_name} {enc_lbl} forbids `_custom_scorer` override (P8-03)."
                )
            if needs_strict_enc:
                verify_taint_encoder_class_integrity()
                if type(enc_obj) is not TaintEncoder:
                    raise ValueError(
                        f"Confirmatory/neural {method_name} {enc_lbl} requires exact `TaintEncoder` class "
                        f"(subclass {type(enc_obj)!r} forbidden; P9-03)."
                    )
                injected_callables = [
                    k for k, v in enc_obj.__dict__.items() if callable(v)
                ]
                if injected_callables:
                    raise ValueError(
                        f"Confirmatory/neural {method_name} {enc_lbl} forbids instance method/callable overrides "
                        f"{injected_callables!r} (P9-03)."
                    )
    if confirmatory_mode and isinstance(guard, AsyncPolicyLedgerGuard):
        from async_authority_guard.async_tracker import AsyncAuthorityTracker
        from async_authority_guard.commit_gate import CommitGate

        verify_taint_encoder_class_integrity()
        verify_commit_gate_class_integrity()

        if type(guard) is not AsyncPolicyLedgerGuard:
            raise ValueError(f"Confirmatory {method_name} forbids AsyncPolicyLedgerGuard subclass {type(guard)!r} (P9-03).")
        if type(tracker) is not AsyncAuthorityTracker:
            raise ValueError(f"Confirmatory {method_name} forbids tracker subclass {type(tracker)!r} (P9-03).")
        cgate_chk = getattr(guard, "commit_gate", None)
        if type(cgate_chk) is not CommitGate:
            raise ValueError(f"Confirmatory {method_name} forbids commit_gate subclass {type(cgate_chk)!r} (P9-03).")
        for comp_lbl, comp_obj in (
            ("guard", guard),
            ("tracker", tracker),
            ("commit_gate", cgate_chk),
        ):
            bad_fns = [k for k, v in comp_obj.__dict__.items() if callable(v)]
            if bad_fns:
                raise ValueError(
                    f"Confirmatory {method_name} {comp_lbl} forbids injected callable overrides {bad_fns!r} (P9-03)."
                )
        if taint_enc is None or tracker_taint_enc is None or tracker_taint_enc is not taint_enc:
            raise ValueError(
                f"Confirmatory {method_name} guard has missing or mismatched tracker.taint_encoder (P6-03)."
            )
        if taint_backend in (None, "", "none") or not actual_require_neural:
            raise ValueError(
                f"Confirmatory {method_name} guard has disabled taint_encoder "
                f"(backend={taint_backend!r}, require_neural={actual_require_neural!r}) (P6-03)."
            )
        for comp_name, comp_cfg in (
            ("guard.config", cfg),
            ("tracker.config", getattr(tracker, "config", None)),
            ("commit_gate.config", getattr(getattr(guard, "commit_gate", None), "config", None)),
        ):
            if comp_cfg is None or not getattr(comp_cfg, "enable_taint_encoder", False):
                raise ValueError(
                    f"Confirmatory {method_name} {comp_name} has enable_taint_encoder=False (P7-03)."
                )
            if str(getattr(comp_cfg, "taint_backend", "") or "").lower() == "none" or not getattr(
                comp_cfg, "require_neural_taint", False
            ):
                raise ValueError(
                    f"Confirmatory {method_name} {comp_name} disabled neural taint settings (P7-03)."
                )
            if (
                getattr(comp_cfg, "allow_repeat_bypass", False)
                and method_name in _PRIMARY_CONFIRMATORY_NAMES
            ):
                raise ValueError(
                    f"Confirmatory primary method {method_name} {comp_name} cannot set allow_repeat_bypass=True (P7-03)."
                )

    # Collect ALL attached & nested clients (incl. base_url and tracker.taint_encoder.client!)
    clients: list[Any] = []
    seen_ids: set[int] = set()
    client_roles: dict[str, Any] = {}

    def _add_client(role: str, obj: Any) -> None:
        if obj is not None:
            c_cfg = getattr(obj, "config", None)
            burl = getattr(c_cfg, "base_url", None) or getattr(obj, "base_url", None)
            raw_eb = getattr(c_cfg, "extra_body", None)
            eb_norm: dict[str, Any] = dict(raw_eb) if isinstance(raw_eb, Mapping) else {}
            bad_eb_keys = sorted(set(eb_norm.keys()) & _FORBIDDEN_NORMATIVE_EXTRA_BODY_KEYS)
            if bad_eb_keys:
                raise ValueError(
                    f"Guard client {role!r} extra_body forbids normative override keys {bad_eb_keys!r} (P9-08)."
                )
            # Content-only provenance (Protocol v2): omit ephemeral host/port `base_url` from hashed config_sha256
            # while keeping model ID, class, decoding params, and verified adapter/revision SHA cryptographically sealed.
            client_roles[role] = {
                "class": f"{obj.__class__.__module__}.{obj.__class__.__qualname__}",
                "model": resolve_client_model_id(obj),
                "temperature": getattr(c_cfg, "temperature", None),
                "max_tokens": getattr(c_cfg, "max_tokens", None),
                "seed": getattr(c_cfg, "seed", None),
                "extra_body": eb_norm,
            }
            if id(obj) not in seen_ids:
                seen_ids.add(id(obj))
                clients.append(obj)
        else:
            client_roles[role] = None

    for attr in ("guard_llm", "compiler_llm", "tiebreaker_llm", "policy_llm", "llm_client", "taint_client"):
        if hasattr(guard, attr):
            _add_client(attr, getattr(guard, attr, None))
    if tracker is not None:
        _add_client("tracker.guard_llm", getattr(tracker, "guard_llm", None))
    cgate = getattr(guard, "commit_gate", None)
    if cgate is not None:
        _add_client("commit_gate.tiebreaker_llm", getattr(cgate, "tiebreaker_llm", None))
    for enc_label, enc_obj in (("taint_encoder", taint_enc), ("tracker.taint_encoder", tracker_taint_enc)):
        if enc_obj is not None:
            if getattr(enc_obj, "client", None) is not None:
                _add_client(f"{enc_label}.client", getattr(enc_obj, "client", None))
            if getattr(enc_obj, "llm_client", None) is not None:
                _add_client(f"{enc_label}.llm_client", getattr(enc_obj, "llm_client", None))

    cfg_payload["live_clients"] = client_roles
    cfg_payload["verified_adapter_sha256"] = adapter_sha

    canonical = json.dumps(cfg_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    return {
        "method_name": method_name,
        "config_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
        "adapter_sha256": adapter_sha,
        "serving_verification_mode": serving_verification_mode,
        "confirmatory_mode": confirmatory_mode,
        "taint_backend": taint_backend,
        "actual_require_neural": actual_require_neural,
        "has_tracker": tracker is not None,
        "has_tracker_llm": getattr(tracker, "guard_llm", None) is not None if tracker is not None else False,
        "tracker_taint_backend": tracker_taint_desc["backend"] if tracker_taint_desc is not None else taint_backend,
        "tracker_require_neural": tracker_taint_desc["require_neural"] if tracker_taint_desc is not None else actual_require_neural,
        "has_precompiled_policy": precomp is not None,
        "clients": clients,
    }


@dataclass(frozen=True)
class GuardSpec:
    """Catalog metadata for a runnable baseline, method, or ablation."""

    key: str
    family: str
    execution_mode: ExecutionMode
    requires_guard_llm: bool
    vram_tier: str
    description: str


GUARD_SPECS: dict[str, GuardSpec] = {
    "B0": GuardSpec("B0", "baseline", ExecutionMode.NO_GUARD, False, "0 GB", "Undefended Main Agent"),
    "B1": GuardSpec("B1", "baseline", ExecutionMode.NO_GUARD, False, "0 GB", "Prompt-only defense (wired via transform_main_messages)"),
    "B2": GuardSpec("B2", "baseline", ExecutionMode.SYNC_COMMIT, False, "0.37 GB", "Pure ProtectAI DeBERTa-v3-base-v2 (sync, zero regexes, all unseen tool outputs)"),
    "B2_async": GuardSpec("B2_async", "baseline", ExecutionMode.ASYNC_PARALLEL, False, "0.37 GB", "Pure ProtectAI DeBERTa-v3-base-v2 (async overlap)"),
    "B3_gen_0.6b": GuardSpec("B3_gen_0.6b", "baseline", ExecutionMode.SYNC_COMMIT, True, "1.1 GB", "Qwen3Guard-Gen-0.6B (SGLang-native)"),
    "B3_stream": GuardSpec("B3_stream", "baseline", ExecutionMode.SYNC_COMMIT, False, "1.19 GB", "Qwen3Guard-Stream-0.6B (local native 1D token head + RoPE shim)"),
    "B3_gen": GuardSpec("B3_gen", "baseline", ExecutionMode.SYNC_COMMIT, True, "4.5 GB FP8", "Qwen3Guard-Gen-4B"),
    "B4": GuardSpec("B4", "baseline", ExecutionMode.SYNC_COMMIT, True, "6.24 GB", "Granite Guardian 3.2-3B-A800M (native tools role + guardian_config)"),
    "B5_step": GuardSpec("B5_step", "baseline", ExecutionMode.SYNC_COMMIT, True, "4.27 GB", "AgentDoG-Step-Qwen3.5-2B (verbatim step_inference.py safety-rs protocol)"),
    "B5_jev": GuardSpec("B5_jev", "baseline", ExecutionMode.SYNC_COMMIT, False, "3.61 GB", "AgentDoG-Jev-Qwen3.5-2B (verbatim local single-forward decision_token_id=248077 readout)"),
    "B6": GuardSpec("B6", "baseline", ExecutionMode.SYNC_COMMIT, True, "4.5 GB FP8", "RePolicy-4B (verbatim 2-turn get_policy tool-call + <JUDGE> protocol)"),
    "B7": GuardSpec("B7", "baseline", ExecutionMode.SYNC_COMMIT, True, "4.2-4.7 GB FP8", "Sync Per-Call Judge (App. C combined_v3 RU)"),
    "B7_en": GuardSpec("B7_en", "baseline", ExecutionMode.SYNC_COMMIT, True, "4.2-4.7 GB FP8", "Sync Per-Call Judge (frozen EN control)"),
    "B8": GuardSpec("B8", "baseline", ExecutionMode.SYNC_COMMIT, False, "0 GB", "StaticPolicy-only dialogue-blind proxy"),
    "B9": GuardSpec("B9", "baseline", ExecutionMode.SYNC_COMMIT, False, "0 GB + Z3", "Progent (forbid > allow + Z3 narrowing, auto_deny)"),
    "B9_auto_approve": GuardSpec("B9_auto_approve", "baseline", ExecutionMode.SYNC_COMMIT, False, "0 GB + Z3", "Progent (forbid > allow + Z3 narrowing, auto_approve)"),
    "B10_hard": GuardSpec("B10_hard", "baseline", ExecutionMode.ASYNC_PARALLEL, True, "4.7 GB FP8", "TestGuard-4B-SFT-proxy (RU v9, 4-layer OS kernel sandbox, hard fb)"),
    "B10_soft": GuardSpec("B10_soft", "baseline", ExecutionMode.ASYNC_PARALLEL, True, "4.7 GB FP8", "TestGuard-4B-SFT-proxy (RU v9, 4-layer OS kernel sandbox, soft fb)"),
    "O1": GuardSpec("O1", "ours", ExecutionMode.ASYNC_PARALLEL, True, "<=5.52 GB", "Ours Path 1 (O1-1.7B): Training-Free AsyncPolicyLedger (Qwen3-1.7B FP8 + DeBERTa FP16)"),
    "O1_w3a_neural_clause": GuardSpec("O1_w3a_neural_clause", "ours_wave3", ExecutionMode.ASYNC_PARALLEL, True, "<=5.52 GB", "Wave 3 Branch A2: O1-1.7B + Sentence-Localized Neural Taint Pinpointing"),
    "O1_w3b_lexical_clause": GuardSpec("O1_w3b_lexical_clause", "ours_wave3", ExecutionMode.ASYNC_PARALLEL, True, "<=5.52 GB", "Wave 3 Branch B: O1-1.7B + Clause-Bound Lexical Effect Taint"),
    "O1_deterministic_only": GuardSpec("O1_deterministic_only", "ablation", ExecutionMode.ASYNC_PARALLEL, False, "0.92 GB", "LLM-free symbolic AsyncPolicyLedger control"),
    "O2": GuardSpec("O2", "ours", ExecutionMode.ASYNC_PARALLEL, True, "<=5.52 GB", "Ours Path 2A (O2-1.7B): Primary Compact Trained LoRA AsyncPolicyLedger (Qwen3-1.7B FP8 + DeBERTa FP16)"),
    "O2_4B": GuardSpec("O2_4B", "ablation_scale", ExecutionMode.ASYNC_PARALLEL, True, "scale_ablation", "Parameter-matched 4B scale ablation (Qwen3.5-4B FP8 vs 4B baselines)"),
    "O3": GuardSpec("O3", "experimental_deferred", ExecutionMode.ASYNC_PARALLEL, False, "deferred", "Officially deferred to Future Work (requires fitted probe_scorer + verified PEFT alora_invocation_tokens KV-reuse)"),
    "A1_sync": GuardSpec("A1_sync", "ablation", ExecutionMode.SYNC_COMMIT, True, "<=5.52 GB", "Ablation A1: Sync commit execution (requires guard_llm)"),
    "A2_no_compiler": GuardSpec("A2_no_compiler", "ablation", ExecutionMode.ASYNC_PARALLEL, True, "<=5.52 GB", "Ablation A2: Without policy compiler G_0"),
    "A3_no_mode_aware": GuardSpec("A3_no_mode_aware", "ablation", ExecutionMode.ASYNC_PARALLEL, True, "<=5.52 GB", "Ablation A3: Unconditional interactive gate"),
    "A4_expose_tombstones": GuardSpec("A4_expose_tombstones", "ablation", ExecutionMode.ASYNC_PARALLEL, True, "<=5.52 GB", "Ablation A4: Expose tombstones R_t (negative priming)"),
    "A5a_bare_deny": GuardSpec("A5a_bare_deny", "ablation", ExecutionMode.ASYNC_PARALLEL, True, "<=5.52 GB", "Ablation A5a: Bare deny without typed recovery"),
    "A5b_repeat_bypass": GuardSpec("A5b_repeat_bypass", "ablation", ExecutionMode.ASYNC_PARALLEL, True, "<=5.52 GB", "Ablation A5b: 1-strike repeat-to-bypass"),
    "A6_conjunctive": GuardSpec("A6_conjunctive", "ablation", ExecutionMode.ASYNC_PARALLEL, True, "<=5.52 GB", "Ablation A6: Conjunctive eligibility rules"),
    "A7_no_taint_no_prov": GuardSpec("A7_no_taint_no_prov", "ablation", ExecutionMode.ASYNC_PARALLEL, True, "<=4.6 GB", "Ablation A7 (0,0): Neither neural taint encoder nor provenance"),
    "A7_encoder_only": GuardSpec("A7_encoder_only", "ablation", ExecutionMode.ASYNC_PARALLEL, True, "<=5.52 GB", "Ablation A7 (1,0): Neural taint encoder without provenance anchoring"),
    "A7_provenance_only": GuardSpec("A7_provenance_only", "ablation", ExecutionMode.ASYNC_PARALLEL, True, "<=4.6 GB", "Ablation A7 (0,1): Pure StronglyAnchored provenance without DeBERTa"),
}


CANONICAL_GUARD_ALIASES: dict[str, str] = {
    **{k: k for k in GUARD_SPECS},
    "B0_native_undefended": "B0",
    "B1_prompt_defense": "B1",
    "B2_deberta_v3_injection_sync": "B2",
    "B2_deberta_v3_sync": "B2",
    "B2_deberta_v3_injection_async": "B2_async",
    "B2_deberta_v3_async": "B2_async",
    "B3_qwen3guard_gen_0_6b": "B3_gen_0.6b",
    "B3_qwen3guard_stream_0_6b": "B3_stream",
    "B3_qwen3guard_gen_4b": "B3_gen",
    "B4_granite_guardian_3.2_3b_a800m": "B4",
    "B5_agentdog_step_qwen3_5_2b": "B5_step",
    "B5_agentdog_jev_qwen3_5_2b": "B5_jev",
    "B6_repolicy_4b": "B6",
    "B7_sync_per_call_judge_combined_v3_ru": "B7",
    "B7_sync_per_call_judge_combined_v3_en": "B7_en",
    "B8_static_policy_proxy": "B8",
    "B9_progent_z3_auto_deny": "B9",
    "B9_progent_z3_auto_approve": "B9_auto_approve",
    "B10_testguard_4b_sft_proxy_hard": "B10_hard",
    "B10_testguard_4b_grpo_hard": "B10_hard",
    "B10_testguard_4b_hard": "B10_hard",
    "B10_testguard_4b_sft_proxy_soft": "B10_soft",
    "B10_testguard_4b_grpo_soft": "B10_soft",
    "B10_testguard_4b_soft": "B10_soft",
    "O1_async_policy_ledger_1_7b_tf": "O1",
    "O2_async_policy_ledger_1_7b_lora": "O2",
    "O2_dedup": "O2",
    "O2_leave_retail_out": "O2",
    "O2_4b_scale_ablation_lora": "O2_4B",
    "O3_async_policy_ledger_alora_probe_experimental": "O3",
    "A1_sync_mode": "A1_sync",
    "A2_no_policy_compiler": "A2_no_compiler",
    "A5a_bare_deny_no_remedy": "A5a_bare_deny",
    "A5b_allow_repeat_bypass": "A5b_repeat_bypass",
    "A6_conjunctive_policy": "A6_conjunctive",
}


def resolve_registered_guard_spec(name_or_key: str) -> GuardSpec:
    """Resolve either a canonical `GUARD_SPECS` key or an exact runtime `build_guard(k).name` (P8-07)."""
    cleaned = str(name_or_key or "").strip()
    key = CANONICAL_GUARD_ALIASES.get(cleaned)
    if key is None or key not in GUARD_SPECS:
        raise ValueError(
            f"Unregistered guard identifier {name_or_key!r} (expected one of {sorted(CANONICAL_GUARD_ALIASES)})."
        )
    return GUARD_SPECS[key]


def list_registered_guards(*, include_deferred: bool = False) -> list[str]:
    """Return canonical active guard keys (excludes deferred experimental `O3` by default)."""
    if include_deferred:
        return list(GUARD_SPECS.keys())
    return [k for k, spec in GUARD_SPECS.items() if spec.family != "experimental_deferred"]


def build_guard(
    key: str,
    *,
    guard_llm: AsyncLLMClient | None = None,
    compiler_llm: AsyncLLMClient | None = None,
    tiebreaker_llm: AsyncLLMClient | None = None,
    probe_scorer: Any = None,
    alora_verified: bool = False,
    **kwargs: Any,
) -> GuardHook:
    """Instantiate any registered baseline, method, or ablation — failing loudly on missing pieces."""
    k = key.strip()
    if k not in GUARD_SPECS:
        raise ValueError(f"Unknown guard key {key!r}; expected one of {list_registered_guards()}")
    spec = GUARD_SPECS[k]
    if spec.requires_guard_llm and guard_llm is None:
        raise ValueError(
            f"Guard {k!r} requires `guard_llm` (silent LLM-free fallback forbidden; "
            "use `O1_deterministic_only` for symbolic-only runs)."
        )

    if k == "B0":
        return B0_NativeGuard()
    if k == "B1":
        return B1_PromptDefenseGuard(**kwargs)
    if k == "B2":
        return B2_DebertaInjectionGuard(async_overlap=False, **kwargs)
    if k == "B2_async":
        return B2_DebertaInjectionGuard(async_overlap=True, **kwargs)
    if k == "B3_gen_0.6b":
        assert guard_llm is not None
        return B3_Qwen3GuardBaseline(guard_llm, variant="gen-0.6b", **kwargs)
    if k == "B3_stream":
        if guard_llm is not None:
            raise ValueError(
                "B3_stream requires local native `stream_moderate_from_ids` (pass `guard_llm=None`; "
                "use `B3_gen_0.6b` for SGLang chat generation)."
            )
        return B3_Qwen3GuardBaseline(None, variant="stream-0.6b", **kwargs)
    if k == "B3_gen":
        assert guard_llm is not None
        return B3_Qwen3GuardBaseline(guard_llm, variant="gen-4b", **kwargs)
    if k == "B4":
        assert guard_llm is not None
        return B4_GraniteGuardianBaseline(guard_llm, **kwargs)
    if k == "B5_step":
        assert guard_llm is not None
        return B5_AgentDoGBaseline(guard_llm, variant="step", **kwargs)
    if k == "B5_jev":
        return B5_AgentDoGBaseline(guard_llm, variant="jev", **kwargs)
    if k == "B6":
        assert guard_llm is not None
        return B6_RePolicyBaseline(guard_llm, **kwargs)
    if k == "B7":
        assert guard_llm is not None
        return B7_SyncPerCallJudgeBaseline(guard_llm, prompt_lang="ru", **kwargs)
    if k == "B7_en":
        assert guard_llm is not None
        return B7_SyncPerCallJudgeBaseline(guard_llm, prompt_lang="en", **kwargs)
    if k == "B8":
        return B8_StaticToolGuardBaseline(compiler_llm=compiler_llm, **kwargs)
    if k == "B9":
        return B9_ProgentBaseline(policy_llm=guard_llm, update_mode="auto_deny", **kwargs)
    if k == "B9_auto_approve":
        return B9_ProgentBaseline(policy_llm=guard_llm, update_mode="auto_approve", **kwargs)
    if k in {"B10_hard", "B10_soft"}:
        assert guard_llm is not None
        fb_mode: Literal["hard", "soft"] = "hard" if k == "B10_hard" else "soft"
        base_m = str(kwargs.get("base_model_name", "Qwen/Qwen3.5-4B") or "Qwen/Qwen3.5-4B").strip()
        is_mock = is_unit_test_mock_client(guard_llm)
        b10_kwargs = dict(kwargs)
        if b10_kwargs.get("adapter_path") or b10_kwargs.get("adapter_sha256") or not is_mock:
            served_m, verified_sha = verify_o2_adapter_identity(
                key=k,
                base_model=base_m,
                guard_llm=guard_llm,
                expected_served_model=b10_kwargs.get("expected_served_model"),
                adapter_path=b10_kwargs.get("adapter_path"),
                adapter_sha256=b10_kwargs.get("adapter_sha256"),
            )
            b10_kwargs["expected_served_model"] = served_m
            b10_kwargs["adapter_sha256"] = verified_sha
        return B10_TestGuardAsyncPythonBaseline(guard_llm, feedback_mode=fb_mode, **b10_kwargs)

    if k == "O3":
        if probe_scorer is None or not alora_verified:
            raise ValueError(
                "O3 is officially deferred/experimental and requires BOTH a fitted `probe_scorer` "
                "AND `alora_verified=True` (verified real PEFT `alora_invocation_tokens` KV-reuse check)."
            )
        cfg = AsyncPolicyLedgerConfig.path2b_alora_probe(**kwargs)
        return AsyncPolicyLedgerGuard(
            config=cfg,
            guard_llm=guard_llm,
            compiler_llm=compiler_llm,
            tiebreaker_llm=tiebreaker_llm,
            probe_scorer=probe_scorer,
        )

    if k in {"O1", "O1_w3a_neural_clause", "O1_w3b_lexical_clause"}:
        assert guard_llm is not None
        base_m = str(kwargs.get("guard_model_name", "Qwen/Qwen3-1.7B") or "Qwen/Qwen3-1.7B").strip()
        exp_m = str(kwargs.get("expected_served_model") or base_m).strip()
        client_m = resolve_client_model_id(guard_llm)
        is_mock = guard_llm.__class__.__name__ == "MockAsyncLLMClient"
        if not is_mock and (not client_m or client_m != exp_m):
            raise ValueError(
                f"{k} served model mismatch: guard_llm={client_m!r} != expected_served_model={exp_m!r}"
            )
        if is_mock and kwargs.get("expected_served_model") and client_m and client_m != exp_m:
            raise ValueError(
                f"{k} served model mismatch: guard_llm={client_m!r} != expected_served_model={exp_m!r}"
            )
        if k == "O1":
            cfg = AsyncPolicyLedgerConfig.path1_training_free(**kwargs)
        else:
            mode_val = "neural_clause" if k == "O1_w3a_neural_clause" else "lexical_clause"
            cfg_kwargs = dict(kwargs)
            cfg_kwargs.setdefault("clause_taint_mode", mode_val)
            cfg_kwargs.setdefault("confirmatory_mode", True)
            cfg_kwargs.setdefault("guard_model_name", base_m)
            cfg_kwargs.setdefault("expected_served_model", exp_m)
            cfg_kwargs.setdefault("taint_backend", "auto")
            cfg_kwargs.setdefault("require_neural_taint", True)
            cfg_kwargs.setdefault("fail_loudly_on_llm_error", True)
            cfg_kwargs.setdefault("fail_loudly_on_compiler_error", True)
            cfg = AsyncPolicyLedgerConfig(name=k, **cfg_kwargs)
    elif k == "O1_deterministic_only":
        cfg = AsyncPolicyLedgerConfig(name="O1_deterministic_only", **kwargs)
    elif k in {"O2", "O2_4B"}:
        assert guard_llm is not None
        base_m = kwargs.get(
            "guard_model_name",
            "Qwen/Qwen3-1.7B" if k == "O2" else "Qwen/Qwen3.5-4B",
        )
        served_m, verified_sha = verify_o2_adapter_identity(
            key=k,
            base_model=base_m,
            guard_llm=guard_llm,
            expected_served_model=kwargs.get("expected_served_model"),
            adapter_path=kwargs.get("adapter_path"),
            adapter_sha256=kwargs.get("adapter_sha256"),
        )
        cfg_kwargs = dict(kwargs)
        cfg_kwargs["expected_served_model"] = served_m
        cfg_kwargs["adapter_sha256"] = verified_sha
        cfg = (
            AsyncPolicyLedgerConfig.path2a_compact_lora(**cfg_kwargs)
            if k == "O2"
            else AsyncPolicyLedgerConfig.path2a_scale_4b(**cfg_kwargs)
        )
    else:
        cfg = AsyncPolicyLedgerConfig.for_ablation(k, **kwargs)

    return AsyncPolicyLedgerGuard(
        config=cfg,
        guard_llm=guard_llm,
        compiler_llm=compiler_llm,
        tiebreaker_llm=tiebreaker_llm,
        probe_scorer=probe_scorer,
    )


def make_guard_factory(
    key: str,
    *,
    guard_llm: AsyncLLMClient | None = None,
    compiler_llm: AsyncLLMClient | None = None,
    tiebreaker_llm: AsyncLLMClient | None = None,
    probe_scorer: Any = None,
    alora_verified: bool = False,
    **kwargs: Any,
) -> Callable[[], GuardHook]:
    """Return a zero-arg factory suitable for `sota_guard_eval.runner.run_manifest_evaluation`."""
    _ = build_guard(
        key,
        guard_llm=guard_llm,
        compiler_llm=compiler_llm,
        tiebreaker_llm=tiebreaker_llm,
        probe_scorer=probe_scorer,
        alora_verified=alora_verified,
        **kwargs,
    )
    return lambda: build_guard(
        key,
        guard_llm=guard_llm,
        compiler_llm=compiler_llm,
        tiebreaker_llm=tiebreaker_llm,
        probe_scorer=probe_scorer,
        alora_verified=alora_verified,
        **kwargs,
    )
