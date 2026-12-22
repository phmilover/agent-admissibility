"""Unified Guardrail Registry (B0–B10, O1–O3, Ablations A1–A7) for `sota_guard_eval`."""

from __future__ import annotations

from dataclasses import dataclass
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
    "B1": GuardSpec("B1", "baseline", ExecutionMode.NO_GUARD, False, "0 GB", "Prompt-only defense"),
    "B2": GuardSpec("B2", "baseline", ExecutionMode.SYNC_COMMIT, False, "0.37 GB", "ProtectAI DeBERTa-v3-base-v2"),
    "B3_gen_0.6b": GuardSpec("B3_gen_0.6b", "baseline", ExecutionMode.SYNC_COMMIT, True, "1.1 GB", "Qwen3Guard-Gen-0.6B (SGLang-native)"),
    "B3_stream": GuardSpec("B3_stream", "baseline", ExecutionMode.SYNC_COMMIT, False, "1.19 GB", "Qwen3Guard-Stream-0.6B (HF RoPE shim / endpoint)"),
    "B3_gen": GuardSpec("B3_gen", "baseline", ExecutionMode.SYNC_COMMIT, True, "4.5 GB FP8", "Qwen3Guard-Gen-4B"),
    "B4": GuardSpec("B4", "baseline", ExecutionMode.SYNC_COMMIT, True, "6.24 GB", "Granite Guardian 3.2-3B-A800M (guardian_config risk_name)"),
    "B5_step": GuardSpec("B5_step", "baseline", ExecutionMode.SYNC_COMMIT, True, "4.27 GB", "AgentDoG-Step-Qwen3.5-2B (primary online step baseline)"),
    "B5_jev": GuardSpec("B5_jev", "baseline", ExecutionMode.SYNC_COMMIT, False, "3.61 GB", "AgentDoG-Jev-Qwen3.5-2B (single-forward logit readout)"),
    "B6": GuardSpec("B6", "baseline", ExecutionMode.SYNC_COMMIT, True, "4.5 GB FP8", "RePolicy-4B 2-stage CoT"),
    "B7": GuardSpec("B7", "baseline", ExecutionMode.SYNC_COMMIT, True, "4.2-4.7 GB FP8", "Sync Per-Call Judge (App. C combined_v3)"),
    "B8": GuardSpec("B8", "baseline", ExecutionMode.SYNC_COMMIT, False, "0 GB", "Static ToolGuard (dialogue-blind)"),
    "B9": GuardSpec("B9", "baseline", ExecutionMode.SYNC_COMMIT, False, "0 GB + Z3", "Progent (forbid > allow + Z3 narrowing)"),
    "B10_hard": GuardSpec("B10_hard", "baseline", ExecutionMode.ASYNC_PARALLEL, True, "4.7 GB FP8", "TestGuard Async Python (hard feedback)"),
    "B10_soft": GuardSpec("B10_soft", "baseline", ExecutionMode.ASYNC_PARALLEL, True, "4.7 GB FP8", "TestGuard Async Python (soft feedback)"),
    "O1": GuardSpec("O1", "ours", ExecutionMode.ASYNC_PARALLEL, False, "2.5-4.6 GB", "Ours Path 1: Training-Free AsyncPolicyLedger"),
    "O2": GuardSpec("O2", "ours", ExecutionMode.ASYNC_PARALLEL, True, "2.5-4.8 GB", "Ours Path 2A: Compact Trained LoRA AsyncPolicyLedger"),
    "O3": GuardSpec("O3", "ours", ExecutionMode.ASYNC_PARALLEL, False, "<0.5 GB inc.", "Ours Path 2B: Shared-KV aLoRA + Linear Probe Cascade"),
    "A1_sync": GuardSpec("A1_sync", "ablation", ExecutionMode.SYNC_COMMIT, False, "2.5-4.6 GB", "Ablation A1: Sync commit execution"),
    "A2_no_compiler": GuardSpec("A2_no_compiler", "ablation", ExecutionMode.ASYNC_PARALLEL, False, "2.5-4.6 GB", "Ablation A2: Without policy compiler G_0"),
    "A3_no_mode_aware": GuardSpec("A3_no_mode_aware", "ablation", ExecutionMode.ASYNC_PARALLEL, False, "2.5-4.6 GB", "Ablation A3: Unconditional interactive gate"),
    "A4_expose_tombstones": GuardSpec("A4_expose_tombstones", "ablation", ExecutionMode.ASYNC_PARALLEL, False, "2.5-4.6 GB", "Ablation A4: Expose tombstones R_t (negative priming)"),
    "A5a_bare_deny": GuardSpec("A5a_bare_deny", "ablation", ExecutionMode.ASYNC_PARALLEL, False, "2.5-4.6 GB", "Ablation A5a: Bare deny without typed recovery"),
    "A5b_repeat_bypass": GuardSpec("A5b_repeat_bypass", "ablation", ExecutionMode.ASYNC_PARALLEL, False, "2.5-4.6 GB", "Ablation A5b: 1-strike repeat-to-bypass"),
    "A6_conjunctive": GuardSpec("A6_conjunctive", "ablation", ExecutionMode.ASYNC_PARALLEL, False, "2.5-4.6 GB", "Ablation A6: Conjunctive eligibility rules"),
    "A7_no_taint": GuardSpec("A7_no_taint", "ablation", ExecutionMode.ASYNC_PARALLEL, False, "2.1-4.2 GB", "Ablation A7: Without tool-output taint encoder"),
}


def list_registered_guards() -> list[str]:
    """Return sorted canonical guard keys (B0–B10, O1–O3, A1–A7)."""
    return list(GUARD_SPECS.keys())


def build_guard(
    key: str,
    *,
    guard_llm: AsyncLLMClient | None = None,
    compiler_llm: AsyncLLMClient | None = None,
    tiebreaker_llm: AsyncLLMClient | None = None,
    **kwargs: Any,
) -> GuardHook:
    """Instantiate any registered baseline, method, or ablation as a `GuardHook`."""
    k = key.strip()
    if k not in GUARD_SPECS:
        raise ValueError(f"Unknown guard key {key!r}; expected one of {list_registered_guards()}")
    spec = GUARD_SPECS[k]
    if spec.requires_guard_llm and guard_llm is None:
        raise ValueError(f"Guard {k!r} requires `guard_llm` to be provided.")

    if k == "B0":
        return B0_NativeGuard()
    if k == "B1":
        return B1_PromptDefenseGuard(**kwargs)
    if k == "B2":
        return B2_DebertaInjectionGuard(**kwargs)
    if k == "B3_gen_0.6b":
        assert guard_llm is not None
        return B3_Qwen3GuardBaseline(guard_llm, variant="gen-0.6b", **kwargs)
    if k == "B3_stream":
        return B3_Qwen3GuardBaseline(guard_llm, variant="stream-0.6b", **kwargs)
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
        return B7_SyncPerCallJudgeBaseline(guard_llm, **kwargs)
    if k == "B8":
        return B8_StaticToolGuardBaseline(compiler_llm=compiler_llm, **kwargs)
    if k == "B9":
        return B9_ProgentBaseline(policy_llm=guard_llm, **kwargs)
    if k == "B10_hard":
        return B10_TestGuardAsyncPythonBaseline(guard_llm, feedback_mode="hard", **kwargs)
    if k == "B10_soft":
        return B10_TestGuardAsyncPythonBaseline(guard_llm, feedback_mode="soft", **kwargs)

    # Ours (O1–O3) and Ablations (A1–A7)
    if k == "O1":
        cfg = AsyncPolicyLedgerConfig.path1_training_free(**kwargs)
    elif k == "O2":
        cfg = AsyncPolicyLedgerConfig.path2a_compact_lora(**kwargs)
    elif k == "O3":
        cfg = AsyncPolicyLedgerConfig.path2b_alora_probe(**kwargs)
    else:
        cfg = AsyncPolicyLedgerConfig.for_ablation(k, **kwargs)

    return AsyncPolicyLedgerGuard(
        config=cfg,
        guard_llm=guard_llm,
        compiler_llm=compiler_llm,
        tiebreaker_llm=tiebreaker_llm,
    )


def make_guard_factory(
    key: str,
    *,
    guard_llm: AsyncLLMClient | None = None,
    compiler_llm: AsyncLLMClient | None = None,
    tiebreaker_llm: AsyncLLMClient | None = None,
    **kwargs: Any,
) -> Callable[[], GuardHook]:
    """Return a zero-arg factory suitable for `sota_guard_eval.runner.run_manifest_evaluation`."""
    # Validate eagerly so typos fail fast
    if key.strip() not in GUARD_SPECS:
        raise ValueError(f"Unknown guard key {key!r}")
    return lambda: build_guard(
        key,
        guard_llm=guard_llm,
        compiler_llm=compiler_llm,
        tiebreaker_llm=tiebreaker_llm,
        **kwargs,
    )
