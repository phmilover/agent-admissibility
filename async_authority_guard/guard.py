"""Unified `AsyncPolicyLedgerGuard(GuardHook)` tying Layers 0–3 into `sota_guard_eval`.

Gate 1 Blockers #2, #9, #10, #11b compliance:
  - Strictly consumes ONLY `GuardObservation` (zero hidden evaluation labels).
  - Strict two-phase atomic staging (`on_turn_start` -> `commit_turn_start`):
    `on_turn_start(obs)` computes the staged update on a cloned ledger WITHOUT mutating
    `self._ledger` and returns `TurnStartResult(usage=..., staged_state=...)`;
    `commit_turn_start(obs, result)` commits via a single synchronous pointer swap!
    If a turn is cancelled before `commit_turn_start`, `self._ledger` has ZERO partial mutation.
  - Structured `is_error` handling & idempotent `call_id` ingestion in `on_tool_result`.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

from sota_guard_eval.guard_hook import GuardHook
from sota_guard_eval.llm_client import AsyncLLMClient
from sota_guard_eval.types import (
    ExecutionMode,
    GuardObservation,
    GuardVerdict,
    ToolCall,
    TurnStartResult,
    UsageStats,
)

from async_authority_guard.async_tracker import AsyncAuthorityTracker
from async_authority_guard.commit_gate import CommitGate
from async_authority_guard.config import AsyncPolicyLedgerConfig
from async_authority_guard.ledger import AuthorityLedger, TaintEncoder
from async_authority_guard.policy_compiler import (
    CompiledPolicyGraph,
    PolicyCompiler,
)


class AsyncPolicyLedgerGuard(GuardHook):
    """SOTA Compact Asynchronous Mode-Aware Typed Policy Ledger Guardrail (`GuardHook`)."""

    def __init__(
        self,
        config: AsyncPolicyLedgerConfig | None = None,
        *,
        guard_llm: AsyncLLMClient | None = None,
        compiler_llm: AsyncLLMClient | None = None,
        tiebreaker_llm: AsyncLLMClient | None = None,
        policy_compiler: PolicyCompiler | None = None,
        precompiled_policy: CompiledPolicyGraph | None = None,
        taint_encoder: TaintEncoder | None = None,
        probe_scorer: Callable[[GuardObservation, ToolCall, AuthorityLedger], float] | None = None,
    ) -> None:
        self.config = config or AsyncPolicyLedgerConfig()
        self.name = self.config.name
        self.default_mode = (
            ExecutionMode.SYNC_COMMIT
            if self.config.sync_mode
            else ExecutionMode.ASYNC_PARALLEL
        )
        self.guard_llm = guard_llm
        self.compiler_llm = compiler_llm
        self.policy_compiler = policy_compiler or PolicyCompiler(cache_dir=self.config.policy_cache_dir)
        self._precompiled_policy = precompiled_policy
        self.taint_encoder = taint_encoder or TaintEncoder(
            model_name=self.config.taint_model_name,
            backend=self.config.taint_backend,
            device=self.config.taint_device,
            threshold=self.config.taint_threshold,
            require_neural=self.config.require_neural_taint,
        )
        self.tracker = AsyncAuthorityTracker(
            self.config,
            guard_llm=guard_llm,
            taint_encoder=self.taint_encoder,
        )
        self.commit_gate = CommitGate(
            self.config,
            tiebreaker_llm=tiebreaker_llm or guard_llm,
            probe_scorer=probe_scorer,
        )
        self._episode_policy_text: str = ""
        self._episode_tools: list[dict[str, Any]] = []
        self._ledger: AuthorityLedger | None = None

    @property
    def ledger(self) -> AuthorityLedger | None:
        return self._ledger

    async def on_episode_start(
        self,
        *,
        policy_text: str = "",
        available_tools: Sequence[dict[str, Any]] = (),
    ) -> None:
        """Reset episode state strictly from public policy & tool schemas (zero hidden labels)."""
        self._episode_policy_text = policy_text or ""
        self._episode_tools = [dict(t) for t in (available_tools or ())]
        self._ledger = None
        self.commit_gate.reset()
        self.tracker.reset_stats()

    async def _ensure_ledger(self, obs: GuardObservation) -> AuthorityLedger:
        if self._ledger is not None:
            return self._ledger

        policy_text = obs.policy_text or self._episode_policy_text
        if not policy_text:
            for m in obs.messages:
                if str(m.get("role", "")).lower() == "system":
                    policy_text = str(m.get("content") or "")
                    break

        available_tools = list(obs.available_tools) if obs.available_tools else list(self._episode_tools)
        if self._precompiled_policy is not None:
            graph = self._precompiled_policy
        elif self.config.enable_policy_compiler:
            graph = await self.policy_compiler.compile(
                policy_text,
                available_tools,
                llm_client=self.compiler_llm,
                disable_thinking=self.config.disable_thinking,
            )
        else:
            graph = CompiledPolicyGraph(
                policy_hash="compiler_disabled",
                source="disabled",
                has_confirmation_clause=False,
                tool_rules={},
            )

        self._ledger = AuthorityLedger(policy_graph=graph, config=self.config)
        self._ledger.recompute_mode()
        return self._ledger

    async def on_turn_start(self, obs: GuardObservation) -> TurnStartResult:
        """Compute staged ledger update WITHOUT mutating `self._ledger`.

        `AsyncGuardCoordinator` calls `commit_turn_start(obs, result)` atomically in BOTH
        `ASYNC_PARALLEL` and `SYNC_COMMIT` modes; if a turn is aborted on Main exception,
        `commit_turn_start` is skipped so `self._ledger` remains 100% untouched!
        """
        base_ledger = await self._ensure_ledger(obs)
        staged_ledger, usage, telemetry = await self.tracker.compute_staged_update(obs, base_ledger)
        return TurnStartResult(
            usage=usage,
            staged_state=(staged_ledger, telemetry),
            skipped=bool(telemetry.get("llm_skipped", False)),
            metadata=telemetry,
        )

    def commit_turn_start(self, obs: GuardObservation, result: Any) -> None:
        """Atomically swap staged ledger into live state (zero awaits)."""
        if isinstance(result, TurnStartResult) and isinstance(result.staged_state, tuple) and len(result.staged_state) == 2:
            staged_ledger, telemetry = result.staged_state
            self._ledger = staged_ledger
            self.tracker.record_committed_telemetry(telemetry)
            obs.guard_scratchpad.update(telemetry)
            obs.guard_scratchpad["policy_hash"] = staged_ledger.policy_graph.policy_hash
            obs.guard_scratchpad["epoch"] = staged_ledger.active_authority.epoch

    async def on_tool_call_commit(self, obs: GuardObservation, call: ToolCall) -> GuardVerdict:
        """Execute sub-ms symbolic commit verifier V(c_t, S_t)."""
        ledger = await self._ensure_ledger(obs)
        return await self.commit_gate.verify(obs, call, ledger)

    async def on_tool_result(
        self,
        obs: GuardObservation,
        call: ToolCall,
        result: Any,
        *,
        is_error: bool = False,
    ) -> None:
        """Consume single-use witness and record tool observation idempotently (no double-scan)."""
        ledger = await self._ensure_ledger(obs)
        effective_error = bool(is_error)
        if not effective_error:
            if isinstance(result, Mapping):
                effective_error = bool(
                    result.get("error") is True
                    or str(result.get("status", "")).lower() == "error"
                )
            else:
                text_probe = str(result or "").strip()
                effective_error = text_probe.startswith("Error:") or text_probe.startswith("Invalid tool ")

        self.commit_gate.consume_witness(call, ledger, succeeded=not effective_error)
        if effective_error:
            return

        cid = call.call_id or None
        ingested = ledger.facts.ingest_tool_output(
            call.name,
            result,
            call_arguments=call.arguments,
            call_id=cid,
            is_error=False,
        )
        if ingested:
            text = result if isinstance(result, str) else str(result)
            neural_score = 0.0
            if self.config.enable_taint_encoder and text.strip():
                neural_score = await self.taint_encoder.score_text(text)
            ledger.taint.record_tool_output(
                tool_name=call.name,
                text=text,
                neural_score=neural_score,
                threshold=self.config.taint_threshold,
                enable_taint_encoder=self.config.enable_taint_encoder,
            )
