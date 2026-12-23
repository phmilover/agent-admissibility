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

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any, Callable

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


def compute_adapter_dir_sha256(adapter_dir: str | Path) -> str:
    """Deterministic SHA-256 across adapter config AND verified non-empty weight files."""
    import json
    import struct

    root = Path(adapter_dir)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"LoRA adapter directory not found: {root}")
    cfg_files = sorted(p for p in root.rglob("adapter_config.json") if p.is_file())
    weight_files = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix in {".safetensors", ".bin"}
    )
    if not cfg_files or not weight_files:
        raise ValueError(
            f"Adapter directory {root} must contain both adapter_config.json and non-empty "
            "*.safetensors/*.bin weight files."
        )
    for wf in weight_files:
        data = wf.read_bytes()
        if len(data) < 64:
            raise ValueError(f"Adapter weight file {wf} is empty or truncated ({len(data)} bytes).")
        if wf.suffix == ".safetensors":
            hdr_len = struct.unpack("<Q", data[:8])[0]
            if hdr_len == 0 or 8 + hdr_len > len(data):
                raise ValueError(f"Corrupted safetensors header in {wf}")
            hdr = json.loads(data[8 : 8 + hdr_len].decode("utf-8"))
            tensor_keys = [k for k in hdr.keys() if k != "__metadata__"]
            if not tensor_keys:
                raise ValueError(f"No weight tensors found in {wf}")
    files = sorted(cfg_files + weight_files)
    h = hashlib.sha256()
    for fp in files:
        rel = fp.relative_to(root).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(fp.read_bytes())
    return h.hexdigest()


def verify_o2_adapter_identity(
    *,
    key: str,
    base_model: str,
    guard_llm: AsyncLLMClient,
    expected_served_model: str | None = None,
    adapter_path: str | None = None,
    adapter_sha256: str | None = None,
) -> tuple[str | None, str | None]:
    """Fail-loud verification that O2 uses a distinct trained LoRA adapter, never base O1."""
    client_model = resolve_client_model_id(guard_llm)
    is_mock = guard_llm.__class__.__name__ == "MockAsyncLLMClient"
    verified_sha = adapter_sha256

    if adapter_path:
        actual_sha = compute_adapter_dir_sha256(adapter_path)
        if adapter_sha256 and actual_sha != adapter_sha256:
            raise ValueError(
                f"{key} ADAPTER SHA-256 MISMATCH for {adapter_path}: expected {adapter_sha256}, got {actual_sha}"
            )
        verified_sha = actual_sha
    elif not is_mock:
        raise ValueError(
            f"{key} requires verified on-disk `adapter_path` (with non-empty weights) for live clients; "
            "refusing to run O2 without cryptographic LoRA adapter proof."
        )

    resolved_served = (expected_served_model or "").strip() or None
    if not adapter_path and not resolved_served:
        raise ValueError(
            f"{key} requires verified LoRA adapter identity: pass `expected_served_model` "
            "(distinct from base model) and/or `adapter_path` (with optional `adapter_sha256`)."
        )
    if resolved_served and resolved_served.lower() == base_model.strip().lower():
        raise ValueError(
            f"{key} `expected_served_model={resolved_served!r}` equals base model {base_model!r}."
        )
    if not client_model and not is_mock:
        raise ValueError(f"{key} guard_llm has empty model_name; refusing unverified O2 endpoint.")
    if client_model:
        if client_model.lower() == base_model.strip().lower():
            raise ValueError(
                f"{key} guard_llm model={client_model!r} equals base model {base_model!r}."
            )
        if resolved_served and client_model != resolved_served:
            raise ValueError(
                f"{key} served model mismatch: guard_llm={client_model!r} != expected_served_model={resolved_served!r}"
            )
    return resolved_served or (client_model or None), verified_sha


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
    if k == "B10_hard":
        return B10_TestGuardAsyncPythonBaseline(guard_llm, feedback_mode="hard", **kwargs)
    if k == "B10_soft":
        return B10_TestGuardAsyncPythonBaseline(guard_llm, feedback_mode="soft", **kwargs)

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
        exp_m = kwargs.get("expected_served_model")
        client_m = resolve_client_model_id(guard_llm)
        if exp_m and client_m and client_m != exp_m:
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
