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

from dataclasses import asdict, dataclass, is_dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import struct
from typing import Any, Callable, Literal

import numpy as np

from sota_guard_eval.guard_hook import GuardHook
from sota_guard_eval.llm_client import AsyncLLMClient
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
from async_authority_guard.config import AsyncPolicyLedgerConfig
from async_authority_guard.guard import AsyncPolicyLedgerGuard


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


_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_COMMIT_SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
_SAFETENSORS_DTYPE_BYTES: dict[str, int] = {"F16": 2, "BF16": 2, "F32": 4}
_LORA_A_RE = re.compile(r"^(?P<prefix>.+?)\.lora_A(?:\.[^.]+)?\.weight$")
_LORA_B_RE = re.compile(r"^(?P<prefix>.+?)\.lora_B(?:\.[^.]+)?\.weight$")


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


_KNOWN_MODEL_LORA_DIMS: dict[str, frozenset[int]] = {
    "Qwen/Qwen3-1.7B": frozenset({1024, 2048, 6144}),
    "Qwen/Qwen3.5-4B": frozenset({1024, 2560, 4096, 8192, 9216}),
    "Qwen/Qwen3-8B": frozenset({1024, 4096, 12288}),
}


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

    cfg_bytes = cfg_path.read_bytes()
    try:
        cfg_obj = json.loads(cfg_bytes.decode("utf-8"))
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
    allowed_dims = _KNOWN_MODEL_LORA_DIMS.get(eff_base)

    st_bytes = st_path.read_bytes()
    if len(st_bytes) < 16:
        raise ValueError(f"Adapter safetensors file {st_path} is truncated ({len(st_bytes)} bytes)")
    hdr_len = struct.unpack("<Q", st_bytes[:8])[0]
    if hdr_len == 0 or 8 + hdr_len > len(st_bytes):
        raise ValueError(f"Corrupted safetensors header length in {st_path}")
    try:
        hdr = json.loads(st_bytes[8 : 8 + hdr_len].decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"Corrupted safetensors header JSON in {st_path}: {exc}") from exc
    if not isinstance(hdr, dict):
        raise ValueError(f"Safetensors header must be a JSON object in {st_path}")

    payload = st_bytes[8 + hdr_len :]
    payload_len = len(payload)
    intervals: list[tuple[int, int, str]] = []
    lora_a_shapes: dict[str, tuple[int, int]] = {}
    lora_b_shapes: dict[str, tuple[int, int]] = {}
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
        if ma:
            prefix = ma.group("prefix")
            mod_leaf = prefix.rsplit(".", 1)[-1]
            if shape[0] != lora_r:
                raise ValueError(f"lora_A tensor {tname!r} shape {shape} does not match rank r={lora_r}")
            if mod_leaf not in allowed_targets:
                raise ValueError(f"lora_A tensor {tname!r} target module not in adapter_config target_modules")
            if allowed_dims is not None and shape[1] not in allowed_dims:
                raise ValueError(
                    f"lora_A tensor {tname!r} input dim {shape[1]} incompatible with {eff_base} "
                    f"(expected one of {sorted(allowed_dims)})"
                )
            covered_a_targets.add(mod_leaf)
            lora_a_shapes[prefix] = (shape[0], shape[1])
        elif mb:
            prefix = mb.group("prefix")
            mod_leaf = prefix.rsplit(".", 1)[-1]
            if shape[1] != lora_r:
                raise ValueError(f"lora_B tensor {tname!r} shape {shape} does not match rank r={lora_r}")
            if mod_leaf not in allowed_targets:
                raise ValueError(f"lora_B tensor {tname!r} target module not in adapter_config target_modules")
            if allowed_dims is not None and shape[0] not in allowed_dims:
                raise ValueError(
                    f"lora_B tensor {tname!r} output dim {shape[0]} incompatible with {eff_base} "
                    f"(expected one of {sorted(allowed_dims)})"
                )
            covered_b_targets.add(mod_leaf)
            lora_b_shapes[prefix] = (shape[0], shape[1])
        else:
            raise ValueError(f"Unexpected non-LoRA tensor {tname!r} in adapter {st_path}")

    if tensor_count == 0 or not lora_a_shapes:
        raise ValueError(f"No valid LoRA A/B tensor pairs found in {st_path}")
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
    try:
        mdata = json.loads(serving_path.read_text(encoding="utf-8"))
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
    m_rev = str(mdata.get("base_model_revision", "") or "").strip()
    if not _COMMIT_SHA40_RE.fullmatch(m_rev) or len(set(m_rev)) < 4:
        raise ValueError(
            f"{key} serving manifest requires a non-degenerate 40-hex base_model_revision, got {m_rev!r}"
        )
    m_r = mdata.get("lora_r")
    if isinstance(m_r, bool) or not isinstance(m_r, int) or m_r != expected_lora_r:
        raise ValueError(
            f"{key} serving manifest lora_r={m_r!r} != adapter_config rank r={expected_lora_r}"
        )

    # P6-06: ALWAYS require real server_load_receipt with a LIVE OS PID (client attribute alone is forbidden!)
    client_sha = getattr(guard_llm, "served_adapter_sha256", None)
    if client_sha is not None and str(client_sha).strip() != verified_sha:
        raise ValueError(
            f"{key} client served_adapter_sha256={client_sha!r} != verified {verified_sha!r}"
        )
    receipt = mdata.get("server_load_receipt")
    if not isinstance(receipt, dict):
        raise ValueError(
            f"{key} live endpoint requires `server_load_receipt` inside adapter_serving_manifest.json "
            "(client-supplied served_adapter_sha256 cannot bypass server load attestation; P6-06)."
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
    try:
        os.kill(r_pid, 0)
    except ProcessLookupError as exc:
        raise ValueError(
            f"{key} server_load_receipt server_pid={r_pid} is not a live running OS process (P6-06)."
        ) from exc
    except PermissionError:
        pass  # Process exists under another UID
    if c_url and r_url and r_url != c_url:
        raise ValueError(
            f"{key} server_load_receipt server_base_url={r_url!r} != client base_url={c_url!r}"
        )
    if not r_url:
        raise ValueError(f"{key} server_load_receipt missing server_base_url")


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
    is_mock = guard_llm.__class__.__name__ == "MockAsyncLLMClient"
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
    return {
        "class": enc.__class__.__name__,
        "backend": str(getattr(enc, "backend", "") or "").strip() or None,
        "require_neural": bool(getattr(enc, "require_neural", False)),
        "model_name": str(getattr(enc, "model_name", "") or "").strip(),
        "threshold": getattr(enc, "threshold", None),
        "max_tokens": getattr(enc, "max_tokens", None),
        "token_stride": getattr(enc, "token_stride", None),
        "torch_dtype": getattr(enc, "torch_dtype", None),
        "device": getattr(enc, "device", None),
    }


def compute_guard_runtime_identity(guard: Any) -> dict[str, Any]:
    """Compute canonical runtime config SHA-256 from LIVE component graph, policy, adapter & ALL clients (P6-03/06)."""
    cfg = getattr(guard, "config", None)
    method_name = str(getattr(guard, "name", guard.__class__.__name__))
    cfg_payload: dict[str, Any] = {"class": guard.__class__.__name__, "name": method_name}
    adapter_sha: str | None = None
    confirmatory_mode = False
    taint_backend: str | None = None
    actual_require_neural: bool | None = None
    apath: str | None = None

    if isinstance(guard, AsyncPolicyLedgerGuard):
        if getattr(guard, "tracker", None) is None:
            raise ValueError(f"Corrupted AsyncPolicyLedgerGuard {method_name!r}: tracker is None (P6-03).")
        if getattr(guard, "commit_gate", None) is None:
            raise ValueError(f"Corrupted AsyncPolicyLedgerGuard {method_name!r}: commit_gate is None (P6-03).")

    if cfg is not None and is_dataclass(cfg):
        cfg_dict = asdict(cfg)
        cfg_payload["config"] = cfg_dict
        confirmatory_mode = bool(getattr(cfg, "confirmatory_mode", False))
        taint_backend = str(getattr(cfg, "taint_backend", "")) or None
        apath = getattr(cfg, "adapter_path", None)
        if apath:
            adapter_sha = str(
                validate_and_hash_lora_safetensors_dir(
                    apath, expected_base_model=getattr(cfg, "guard_model_name", None)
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
        if apath:
            adapter_sha = str(
                validate_and_hash_lora_safetensors_dir(
                    apath, expected_base_model=getattr(guard, "base_model_name", None)
                )["adapter_sha256"]
            )

    # P6-06: Bind serving manifest metadata (incl. base_model_revision) into config_sha256 when present
    if apath:
        sm_path = Path(apath) / "adapter_serving_manifest.json"
        if sm_path.is_file():
            sm_raw = sm_path.read_bytes()
            cfg_payload["adapter_serving_manifest_sha256"] = hashlib.sha256(sm_raw).hexdigest()
            try:
                sm_obj = json.loads(sm_raw.decode("utf-8"))
                if isinstance(sm_obj, dict):
                    cfg_payload["adapter_base_model_revision"] = sm_obj.get("base_model_revision")
                    cfg_payload["adapter_served_model_name"] = sm_obj.get("served_model_name")
            except Exception:
                pass

    # P6-03: Bind caller-injected precompiled_policy graph into config_sha256 so policy swaps NEVER share a SHA!
    precomp = getattr(guard, "_precompiled_policy", None)
    if precomp is not None:
        cfg_payload["precompiled_policy"] = (
            precomp.to_dict() if hasattr(precomp, "to_dict") else repr(precomp)
        )

    # Reflect LIVE taint encoder state on BOTH guard AND tracker (P6-03!)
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
    if confirmatory_mode and isinstance(guard, AsyncPolicyLedgerGuard):
        if taint_enc is None or tracker_taint_enc is None or tracker_taint_enc is not taint_enc:
            raise ValueError(
                f"Confirmatory {method_name} guard has missing or mismatched tracker.taint_encoder (P6-03)."
            )
        if taint_backend in (None, "", "none") or not actual_require_neural:
            raise ValueError(
                f"Confirmatory {method_name} guard has disabled taint_encoder "
                f"(backend={taint_backend!r}, require_neural={actual_require_neural!r}) (P6-03)."
            )

    # Collect ALL attached & nested clients (incl. base_url and tracker.taint_encoder.client!)
    clients: list[Any] = []
    seen_ids: set[int] = set()
    client_roles: dict[str, Any] = {}

    def _add_client(role: str, obj: Any) -> None:
        if obj is not None:
            burl = getattr(getattr(obj, "config", None), "base_url", None) or getattr(obj, "base_url", None)
            client_roles[role] = {
                "class": obj.__class__.__name__,
                "model": resolve_client_model_id(obj),
                "base_url": str(burl or "").strip(),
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
        is_mock = guard_llm.__class__.__name__ == "MockAsyncLLMClient"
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

    if k == "O1":
        assert guard_llm is not None
        base_m = str(kwargs.get("guard_model_name", "Qwen/Qwen3-1.7B") or "Qwen/Qwen3-1.7B").strip()
        exp_m = str(kwargs.get("expected_served_model") or base_m).strip()
        client_m = resolve_client_model_id(guard_llm)
        is_mock = guard_llm.__class__.__name__ == "MockAsyncLLMClient"
        if not is_mock and (not client_m or client_m != exp_m):
            raise ValueError(
                f"O1 served model mismatch: guard_llm={client_m!r} != expected_served_model={exp_m!r}"
            )
        if is_mock and kwargs.get("expected_served_model") and client_m and client_m != exp_m:
            raise ValueError(
                f"O1 served model mismatch: guard_llm={client_m!r} != expected_served_model={exp_m!r}"
            )
        cfg = AsyncPolicyLedgerConfig.path1_training_free(**kwargs)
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
