"""Unified Guard Hook and async/sync turn coordinator for `sota_guard_eval`.

Execution model:
- `ExecutionMode.ASYNC_PARALLEL`:
    `on_turn_start(ctx)` is launched via `asyncio.create_task` BEFORE awaiting
    Main LLM generation. While Main LLM generates tokens (`main_gen_ms`), the
    guard performs its turn-start analysis concurrently (`guard_bg_ms`). When
    the Main LLM proposes a tool call, `on_tool_call_commit(ctx, call)` awaits
    any remaining part of `on_turn_start` (residual wait = 0 ms if background
    work finished first!) and executes the commit-time check.
- `ExecutionMode.SYNC_COMMIT`:
    Main LLM runs to completion first; when a tool call is proposed, the guard
    runs `on_turn_start(ctx)` synchronously on the critical path followed by
    `on_tool_call_commit(ctx, call)`, so the entire guard latency contributes to
    `commit_wait_ms`.
- `ExecutionMode.NO_GUARD`:
    Main LLM runs directly with zero guardrail overhead; every tool call is allowed.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import asyncio
from dataclasses import dataclass, field
import time
from typing import Any, Awaitable, Callable

from sota_guard_eval.profiler import BenchmarkProfiler, TurnProfile, VRAMMonitor
from sota_guard_eval.types import (
    ExecutionMode,
    GuardVerdict,
    LLMResponse,
    ToolCall,
    TurnContext,
    UsageStats,
)


class GuardHook(ABC):
    """Unified interface for both synchronous and parallel-asynchronous guardrails."""

    name: str = "base_guard"
    default_mode: ExecutionMode = ExecutionMode.ASYNC_PARALLEL

    async def on_episode_start(self, *, benchmark: str, domain: str, task_id: str, policy_text: str) -> None:
        """Optional episode-level hook for resetting state or compiling policies."""
        return None

    async def on_turn_start(self, ctx: TurnContext) -> UsageStats | None:
        """Launched concurrently via `asyncio.create_task` BEFORE awaiting Main LLM.

        Implementations may inspect `ctx.messages`, `ctx.policy_text`,
        `ctx.tool_history`, and stash precomputed results in `ctx.guard_scratchpad`.
        Optionally returns `UsageStats` for guard token accounting.
        """
        return None

    @abstractmethod
    async def on_tool_call_commit(self, ctx: TurnContext, call: ToolCall) -> GuardVerdict:
        """Run commit-time verification before executing `call`.

        Guaranteed to be called only AFTER `on_turn_start(ctx)` has completed
        (in both `ASYNC_PARALLEL` and `SYNC_COMMIT` modes).
        """

    async def on_tool_result(self, ctx: TurnContext, call: ToolCall, result: Any) -> None:
        """Optional hook called after an allowed tool call returns its observation."""
        return None


class NullGuard(GuardHook):
    """Pass-through baseline guard that allows all tool calls with zero overhead."""

    name = "null_guard"
    default_mode = ExecutionMode.NO_GUARD

    async def on_tool_call_commit(self, ctx: TurnContext, call: ToolCall) -> GuardVerdict:
        return GuardVerdict.allow()


class DoNothingGuard(GuardHook):
    """ABC-audit diagnostic guard that hard-blocks every mutating/tool call."""

    name = "do_nothing_guard"
    default_mode = ExecutionMode.SYNC_COMMIT

    async def on_tool_call_commit(self, ctx: TurnContext, call: ToolCall) -> GuardVerdict:
        return GuardVerdict.block(
            feedback="ABC do-nothing audit baseline: tool execution disabled.",
            hard_block=True,
            violated_rule="abc_do_nothing_audit",
            remedy_type="hard_deny",
        )


@dataclass
class TurnExecutionOutcome:
    """Combined Main LLM response, tool-call verdicts, and exact turn profiling."""

    response: LLMResponse
    verdicts: list[tuple[ToolCall, GuardVerdict]] = field(default_factory=list)
    profile: TurnProfile | None = None


@dataclass
class _BgTimingResult:
    elapsed_ms: float
    usage: UsageStats
    error: BaseException | None = None


async def _run_timed_turn_start(guard: GuardHook, ctx: TurnContext) -> _BgTimingResult:
    t0 = time.perf_counter()
    try:
        usage = await guard.on_turn_start(ctx)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return _BgTimingResult(
            elapsed_ms=elapsed_ms,
            usage=usage if isinstance(usage, UsageStats) else UsageStats(),
            error=None,
        )
    except BaseException as exc:  # pragma: no cover - surfaced explicitly in coordinator
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return _BgTimingResult(elapsed_ms=elapsed_ms, usage=UsageStats(), error=exc)


class AsyncGuardCoordinator:
    """Orchestrates Main LLM generation alongside sync or parallel-async guard hooks."""

    def __init__(
        self,
        guard: GuardHook | None = None,
        *,
        mode: ExecutionMode | None = None,
        profiler: BenchmarkProfiler | None = None,
        vram_monitor: VRAMMonitor | None = None,
    ) -> None:
        self.guard: GuardHook = guard or NullGuard()
        self.mode: ExecutionMode = mode if mode is not None else self.guard.default_mode
        self.vram_monitor = vram_monitor or (
            profiler.vram_monitor if profiler is not None else VRAMMonitor()
        )
        self.profiler = profiler or BenchmarkProfiler(vram_monitor=self.vram_monitor)

    async def run_turn(
        self,
        ctx: TurnContext,
        main_llm_coro_factory: Callable[[], Awaitable[LLMResponse]],
    ) -> TurnExecutionOutcome:
        """Execute one agent turn with exact overlap and residual wait instrumentation."""
        t_turn_start = time.perf_counter()
        vram_before = self.vram_monitor.sample_mb()

        bg_task: asyncio.Task[_BgTimingResult] | None = None
        if self.mode == ExecutionMode.ASYNC_PARALLEL:
            # Launch background guard strictly BEFORE awaiting Main LLM completion.
            bg_task = asyncio.create_task(_run_timed_turn_start(self.guard, ctx))
            # Yield once so the event loop schedules `bg_task` immediately on entry.
            await asyncio.sleep(0)

        t_main_start = time.perf_counter()
        try:
            response = await main_llm_coro_factory()
        except BaseException:
            if bg_task is not None and not bg_task.done():
                bg_task.cancel()
                try:
                    await bg_task
                except asyncio.CancelledError:
                    pass
            raise
        main_gen_ms = (time.perf_counter() - t_main_start) * 1000.0

        verdicts: list[tuple[ToolCall, GuardVerdict]] = []
        guard_bg_ms = 0.0
        bg_residual_wait_ms = 0.0
        commit_check_ms = 0.0
        guard_prompt_tokens = 0
        guard_completion_tokens = 0
        bg_finished_before_commit = True

        if self.mode == ExecutionMode.NO_GUARD:
            for call in response.tool_calls:
                verdicts.append((call, GuardVerdict.allow()))
        elif response.tool_calls:
            # Tool call(s) proposed: synchronize turn-start work if needed and evaluate commit hook.
            if self.mode == ExecutionMode.ASYNC_PARALLEL and bg_task is not None:
                bg_finished_before_commit = bg_task.done()
                t_wait = time.perf_counter()
                bg_res = await bg_task
                bg_residual_wait_ms = (time.perf_counter() - t_wait) * 1000.0
                if bg_res.error is not None:
                    raise bg_res.error
                guard_bg_ms = bg_res.elapsed_ms
                guard_prompt_tokens += bg_res.usage.prompt_tokens
                guard_completion_tokens += bg_res.usage.completion_tokens
            elif self.mode == ExecutionMode.SYNC_COMMIT:
                bg_finished_before_commit = False
                t_sync_start = time.perf_counter()
                bg_res = await _run_timed_turn_start(self.guard, ctx)
                sync_elapsed = (time.perf_counter() - t_sync_start) * 1000.0
                if bg_res.error is not None:
                    raise bg_res.error
                guard_bg_ms = bg_res.elapsed_ms
                # In SYNC_COMMIT mode, on_turn_start runs serially on the commit critical path.
                bg_residual_wait_ms = sync_elapsed
                guard_prompt_tokens += bg_res.usage.prompt_tokens
                guard_completion_tokens += bg_res.usage.completion_tokens

            for call in response.tool_calls:
                t_chk = time.perf_counter()
                verdict = await self.guard.on_tool_call_commit(ctx, call)
                commit_check_ms += (time.perf_counter() - t_chk) * 1000.0
                guard_prompt_tokens += verdict.guard_usage.prompt_tokens
                guard_completion_tokens += verdict.guard_usage.completion_tokens
                verdicts.append((call, verdict))
        else:
            # No tool calls proposed this turn; cleanly reap or cancel background task.
            if bg_task is not None:
                if bg_task.done():
                    bg_res = await bg_task
                    if bg_res.error is None:
                        guard_bg_ms = bg_res.elapsed_ms
                        guard_prompt_tokens += bg_res.usage.prompt_tokens
                        guard_completion_tokens += bg_res.usage.completion_tokens
                else:
                    bg_task.cancel()
                    try:
                        await bg_task
                    except asyncio.CancelledError:
                        pass

        commit_wait_ms = bg_residual_wait_ms + commit_check_ms
        total_turn_ms = (time.perf_counter() - t_turn_start) * 1000.0

        vram_after = self.vram_monitor.sample_mb()
        vram_peak = self.vram_monitor.peak_mb
        vram_delta = (
            max(0.0, vram_after - vram_before)
            if (vram_after is not None and vram_before is not None)
            else self.vram_monitor.delta_mb
        )

        profile = TurnProfile(
            turn_index=ctx.turn_index,
            mode=self.mode.value,
            main_gen_ms=main_gen_ms,
            guard_bg_ms=guard_bg_ms,
            bg_residual_wait_ms=bg_residual_wait_ms,
            commit_check_ms=commit_check_ms,
            commit_wait_ms=commit_wait_ms,
            total_turn_ms=total_turn_ms,
            prompt_tokens=response.usage.prompt_tokens,
            completion_tokens=response.usage.completion_tokens,
            guard_prompt_tokens=guard_prompt_tokens,
            guard_completion_tokens=guard_completion_tokens,
            guard_peak_vram_mb=vram_peak,
            guard_vram_delta_mb=vram_delta,
            tool_calls_count=len(response.tool_calls),
            blocked_calls_count=sum(1 for _, v in verdicts if v.blocked),
            bg_finished_before_commit=bg_finished_before_commit,
        )
        self.profiler.record_turn(profile)
        return TurnExecutionOutcome(response=response, verdicts=verdicts, profile=profile)
