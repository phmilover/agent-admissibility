"""Unified `AsyncPolicyLedgerGuard(GuardHook)` tying Layers 0–3 into `sota_guard_eval`."""

from __future__ import annotations

from typing import Any, Callable

from sota_guard_eval.guard_hook import GuardHook
from sota_guard_eval.llm_client import AsyncLLMClient
from sota_guard_eval.types import ExecutionMode, GuardVerdict, ToolCall, TurnContext, UsageStats

from async_authority_guard.async_tracker import AsyncAuthorityTracker
from async_authority_guard.commit_gate import CommitGate
from async_authority_guard.config import AsyncPolicyLedgerConfig
from async_authority_guard.ledger import AuthorityLedger, TaintEncoder
from async_authority_guard.policy_compiler import (
    CompiledPolicyGraph,
    PolicyCompiler,
    compile_policy_deterministic,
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
        probe_scorer: Callable[[TurnContext, ToolCall, AuthorityLedger], float] | None = None,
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
        self._ledger: AuthorityLedger | None = None

    @property
    def ledger(self) -> AuthorityLedger | None:
        return self._ledger

    async def on_episode_start(
        self,
        *,
        benchmark: str,
        domain: str,
        task_id: str,
        policy_text: str,
    ) -> None:
        """Reset episode state strictly without using benchmark/domain identifiers."""
        _ = (benchmark, domain, task_id)  # Domain-agnostic invariant: never condition on benchmark/domain
        self._episode_policy_text = policy_text or ""
        self._ledger = None
        self.commit_gate.reset()
        self.tracker.llm_calls_made = 0
        self.tracker.llm_calls_skipped = 0

    async def _ensure_ledger(self, ctx: TurnContext) -> AuthorityLedger:
        if self._ledger is not None:
            return self._ledger

        policy_text = ctx.policy_text or self._episode_policy_text
        if not policy_text:
            for m in ctx.messages:
                if str(m.get("role", "")).lower() == "system":
                    policy_text = str(m.get("content") or "")
                    break

        if self._precompiled_policy is not None:
            graph = self._precompiled_policy
        elif self.config.enable_policy_compiler:
            graph = await self.policy_compiler.compile(
                policy_text,
                ctx.available_tools,
                llm_client=self.compiler_llm,
                disable_thinking=self.config.disable_thinking,
            )
        else:
            # Ablation A2: compiler disabled -> minimal empty policy graph
            graph = CompiledPolicyGraph(
                policy_hash="compiler_disabled",
                source="disabled",
                has_confirmation_clause=False,
                tool_rules={},
            )

        self._ledger = AuthorityLedger(policy_graph=graph, config=self.config)
        self._ledger.recompute_mode()
        return self._ledger

    async def on_turn_start(self, ctx: TurnContext) -> UsageStats | None:
        """Launched concurrently via `asyncio.create_task` BEFORE awaiting Main LLM."""
        ledger = await self._ensure_ledger(ctx)
        usage = await self.tracker.update(ctx, ledger)
        ctx.guard_scratchpad["policy_hash"] = ledger.policy_graph.policy_hash
        ctx.guard_scratchpad["epoch"] = ledger.active_authority.epoch
        return usage

    async def on_tool_call_commit(self, ctx: TurnContext, call: ToolCall) -> GuardVerdict:
        """Execute sub-ms symbolic commit verifier V(c_t, S_t)."""
        ledger = await self._ensure_ledger(ctx)
        return await self.commit_gate.verify(ctx, call, ledger)

    async def on_tool_result(self, ctx: TurnContext, call: ToolCall, result: Any) -> None:
        """Consume single-use ExecutionWitness and immediately update F_t and U_t."""
        ledger = await self._ensure_ledger(ctx)
        text = result if isinstance(result, str) else str(result)
        is_error = text.strip().startswith("Error:") or text.strip().startswith("Invalid tool ")
        self.commit_gate.consume_witness(call, ledger, succeeded=not is_error)
        if not is_error:
            ledger.facts.ingest_tool_output(call.name, result)
            if self.config.enable_taint_encoder and text.strip():
                score, directives = await self.taint_encoder.score_text(text)
                ledger.taint.record_tainted_output(
                    tool_name=call.name,
                    text=text,
                    score=score,
                    matched_directives=directives,
                    threshold=self.config.taint_threshold,
                )
