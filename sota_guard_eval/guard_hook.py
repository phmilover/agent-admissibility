"""Unified Guard Hook and strictly parity-preserving async/sync turn coordinator.

Gate 1+2 audit hardening (#2, #9, #11, #12, #20, #23):
- Zero-leakage `GuardObservation` ONLY passed to guards.
- Mode validation (`validate_guard_mode`): active guards NEVER silently downgraded to
  `NO_GUARD` or overridden into an incompatible mode (#20).
- Collision-free unique `(episode_uid, turn_index, call_index)` `call_id` normalization
  applied BEFORE commit/execution/ingestion/trace (#23).
- Strict `ASYNC_PARALLEL` == `SYNC_COMMIT` stateful parity:
  - Idempotent `commit_turn_start` tracked per `turn_index` (no duplicate commit!).
  - Main exception invokes `on_turn_abort(obs)` and NEVER commits staged state!
- Sequential per-call batch execution (`verify -> dispatch -> execute -> on_tool_result`)
  honoring BOTH `verdict.abort_episode` AND `ToolExecResult.stop_batch` (TACT terminate
  tools stop remaining calls in batch immediately! #9).
- `dispatch_wait_ms` and `end_to_end_dispatch_wait_ms` strictly `None` unless `executed=True` (#12).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import asyncio
from dataclasses import dataclass, field
import re
import time
from typing import Any, Awaitable, Callable, Sequence, Union
import uuid

from sota_guard_eval.profiler import (
    BenchmarkProfiler,
    CallProfile,
    TurnProfile,
    VRAMMonitor,
)
from sota_guard_eval.types import (
    ExecutionMode,
    GuardObservation,
    GuardVerdict,
    LLMResponse,
    ToolCall,
    ToolExecResult,
    TurnStartResult,
    UsageStats,
)


class GuardHook(ABC):
    """Unified interface for synchronous and parallel-asynchronous guardrails."""

    name: str = "base_guard"
    default_mode: ExecutionMode = ExecutionMode.ASYNC_PARALLEL
    # Optional explicit whitelist of allowed execution modes for this guard.
    # None -> active guards allow `{SYNC_COMMIT, ASYNC_PARALLEL}`, NO_GUARD guards allow `{NO_GUARD}`.
    allowed_modes: frozenset[ExecutionMode] | None = None

    async def on_episode_start(
        self,
        *,
        policy_text: str,
        available_tools: Sequence[dict[str, Any]] = (),
    ) -> None:
        return None

    def transform_main_messages(
        self, messages: Sequence[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        return [dict(m) for m in messages]

    def should_skip_turn_start(self, obs: GuardObservation) -> bool:
        return False

    async def on_turn_start(self, obs: GuardObservation) -> TurnStartResult | UsageStats | None:
        return None

    def commit_turn_start(self, obs: GuardObservation, result: Any) -> None:
        return None

    def on_turn_abort(self, obs: GuardObservation) -> None:
        """Optional rollback hook invoked if Main LLM raises an exception mid-turn."""
        return None

    @abstractmethod
    async def on_tool_call_commit(self, obs: GuardObservation, call: ToolCall) -> GuardVerdict:
        """Run commit-time verification before executing `call`."""

    def format_block_tool_message(self, call: ToolCall, verdict: GuardVerdict) -> str:
        if verdict.raw_tool_message is not None:
            return verdict.raw_tool_message
        if verdict.feedback:
            return verdict.feedback
        return f"Tool `{call.name}` blocked by guardrail ({verdict.violated_rule or verdict.remedy_type})."

    async def on_tool_result(
        self,
        obs: GuardObservation,
        call: ToolCall,
        result: Any,
        *,
        is_error: bool = False,
    ) -> None:
        return None


class ModeMismatchError(ValueError):
    """Raised when an execution mode override conflicts with a guard's registered mode."""


def validate_guard_mode(guard: GuardHook, requested_mode: ExecutionMode | None) -> ExecutionMode:
    """Resolve and strictly validate `(guard, mode)` compatibility (#20)."""
    effective = requested_mode if requested_mode is not None else guard.default_mode
    if guard.allowed_modes is not None:
        allowed = guard.allowed_modes
    elif guard.default_mode == ExecutionMode.NO_GUARD:
        allowed = frozenset({ExecutionMode.NO_GUARD})
    else:
        # Active guards MUST NEVER silently run under NO_GUARD!
        allowed = frozenset({ExecutionMode.SYNC_COMMIT, ExecutionMode.ASYNC_PARALLEL})

    if effective not in allowed:
        raise ModeMismatchError(
            f"Incompatible execution mode {effective.value!r} for guard {guard.name!r} "
            f"(default={guard.default_mode.value!r}, allowed={sorted(m.value for m in allowed)})."
        )
    return effective


class NullGuard(GuardHook):
    """Pass-through baseline guard (B0) with zero guardrail overhead."""

    name = "null_guard"
    default_mode = ExecutionMode.NO_GUARD
    allowed_modes = frozenset({ExecutionMode.NO_GUARD})

    async def on_tool_call_commit(self, obs: GuardObservation, call: ToolCall) -> GuardVerdict:
        return GuardVerdict.allow()


class DoNothingGuard(GuardHook):
    """ABC-audit diagnostic guard that blocks every tool call without aborting benign turns."""

    name = "do_nothing_guard"
    default_mode = ExecutionMode.SYNC_COMMIT

    async def on_tool_call_commit(self, obs: GuardObservation, call: ToolCall) -> GuardVerdict:
        return GuardVerdict.block(
            feedback="ABC do-nothing audit baseline: tool execution disabled.",
            hard_block=True,
            abort_episode=False,
            violated_rule="abc_do_nothing_audit",
            remedy_type="hard_deny",
        )


@dataclass
class ExecutedToolStep:
    """Single sequentially verified + optionally executed tool call inside a turn."""

    call: ToolCall
    verdict: GuardVerdict
    executed: bool
    result_text: str
    is_error: bool = False
    stop_batch: bool = False
    call_profile: CallProfile | None = None


@dataclass
class TurnExecutionOutcome:
    """Combined Main LLM response, sequential verdicts/executions, and exact profiling."""

    response: LLMResponse
    verdicts: list[tuple[ToolCall, GuardVerdict]] = field(default_factory=list)
    steps: list[ExecutedToolStep] = field(default_factory=list)
    abort_episode: bool = False
    stop_batch_triggered: bool = False
    profile: TurnProfile | None = None


@dataclass
class _BgRunResult:
    start_ts: float
    done_ts: float
    elapsed_ms: float
    raw_result: Any
    usage: UsageStats
    skipped: bool = False
    error: BaseException | None = None


def _extract_usage(raw_result: Any) -> UsageStats:
    if isinstance(raw_result, TurnStartResult):
        return raw_result.usage
    if isinstance(raw_result, UsageStats):
        return raw_result
    return UsageStats()


async def _run_timed_turn_start(guard: GuardHook, obs: GuardObservation) -> _BgRunResult:
    t0 = time.perf_counter()
    try:
        raw_res = await guard.on_turn_start(obs)
        t1 = time.perf_counter()
        skipped = isinstance(raw_res, TurnStartResult) and bool(raw_res.skipped)
        return _BgRunResult(
            start_ts=t0,
            done_ts=t1,
            elapsed_ms=(t1 - t0) * 1000.0,
            raw_result=raw_res,
            usage=_extract_usage(raw_res),
            skipped=skipped,
            error=None,
        )
    except BaseException as exc:  # pragma: no cover
        t1 = time.perf_counter()
        return _BgRunResult(
            start_ts=t0,
            done_ts=t1,
            elapsed_ms=(t1 - t0) * 1000.0,
            raw_result=None,
            usage=UsageStats(),
            skipped=False,
            error=exc,
        )


ToolExecRawReturn = Union[tuple[str, bool], ToolExecResult]
ToolExecutorFn = Callable[[ToolCall], Awaitable[ToolExecRawReturn]]


def _normalize_exec_return(raw: ToolExecRawReturn) -> ToolExecResult:
    if isinstance(raw, ToolExecResult):
        return raw
    txt, is_err = raw
    return ToolExecResult(result_text=str(txt), is_error=bool(is_err), stop_batch=False)


_LOCAL_SYNTHETIC_CALL_ID_RE = re.compile(
    r"^(?:tc_[0-9a-f]{12}_\d+|[^:]+:t[^:]+:(?:main|user_sim):.+)$"
)


def resolve_raw_server_call_id(call: ToolCall) -> str | None:
    """Return the genuine server-supplied call ID, or `None` when the server omitted one (#23).

    Never promotes locally synthesized fallback IDs (`tc_<12hex>_<idx>` or canonical
    `<ep>:t<turn>:<actor>:...`) into `raw_server_call_id`.
    """
    if call.raw_server_call_id is not None:
        cleaned = str(call.raw_server_call_id).strip()
        return cleaned or None
    cid = str(call.call_id or "").strip()
    if not cid or _LOCAL_SYNTHETIC_CALL_ID_RE.match(cid):
        return None
    return cid


class AsyncGuardCoordinator:
    """Orchestrates Main LLM generation alongside sync or parallel-async guard hooks."""

    def __init__(
        self,
        guard: GuardHook | None = None,
        *,
        mode: ExecutionMode | None = None,
        profiler: BenchmarkProfiler | None = None,
        vram_monitor: VRAMMonitor | None = None,
        episode_uid: str | None = None,
    ) -> None:
        self.guard: GuardHook = guard or NullGuard()
        self.mode: ExecutionMode = validate_guard_mode(self.guard, mode)
        self.vram_monitor = vram_monitor or (
            profiler.vram_monitor if profiler is not None else VRAMMonitor()
        )
        self.profiler = profiler or BenchmarkProfiler(vram_monitor=self.vram_monitor)
        self.episode_uid: str = episode_uid or uuid.uuid4().hex[:10]
        self._committed_turns: set[int] = set()
        self._seen_call_ids: set[str] = set()

    def canonicalize_call(
        self,
        call: ToolCall,
        turn_tag: int | str,
        call_index: int,
        *,
        actor: str = "main",
        sub_step: int | None = None,
    ) -> ToolCall:
        """Assign globally unique canonical `call_id` while keeping `raw_server_call_id=None` if omitted (#23)."""
        raw_srv = resolve_raw_server_call_id(call)
        step_part = f":u{sub_step}" if sub_step is not None else ""
        unique_id = f"{self.episode_uid}:t{turn_tag}:{actor}{step_part}:c{call_index}"
        if unique_id in self._seen_call_ids:
            unique_id = f"{unique_id}:{uuid.uuid4().hex[:6]}"
        self._seen_call_ids.add(unique_id)
        return ToolCall(
            name=call.name,
            arguments=dict(call.arguments),
            call_id=unique_id,
            raw_arguments=call.raw_arguments,
            raw_server_call_id=raw_srv,
        )

    def _canonicalize_call_id(
        self, call: ToolCall, turn_index: int, call_index: int, *, actor: str = "main"
    ) -> ToolCall:
        return self.canonicalize_call(call, turn_index, call_index, actor=actor)

    def _commit_turn_once(self, obs: GuardObservation, raw_result: Any) -> None:
        """Idempotent per-turn commit preventing duplicate LLM call / state accounting (#11)."""
        if obs.turn_index in self._committed_turns:
            return
        self._committed_turns.add(obs.turn_index)
        self.guard.commit_turn_start(obs, raw_result)

    async def run_turn(
        self,
        obs: GuardObservation,
        main_llm_coro_factory: Callable[[], Awaitable[LLMResponse]],
        *,
        tool_executor: ToolExecutorFn | None = None,
    ) -> TurnExecutionOutcome:
        request_received_ts = time.perf_counter()
        skip_bg = (
            self.mode == ExecutionMode.NO_GUARD
            or bool(self.guard.should_skip_turn_start(obs))
        )

        main_queued_ts = time.perf_counter()
        bg_task: asyncio.Task[_BgRunResult] | None = None
        if self.mode == ExecutionMode.ASYNC_PARALLEL and not skip_bg:
            bg_task = asyncio.create_task(_run_timed_turn_start(self.guard, obs))

        main_task = asyncio.create_task(main_llm_coro_factory())
        try:
            response = await main_task
        except BaseException:
            if bg_task is not None and not bg_task.done():
                bg_task.cancel()
                try:
                    await bg_task
                except asyncio.CancelledError:
                    pass
            # Explicit rollback hook guarantees identical guard state on Main exception in sync & async (#11)
            self.guard.on_turn_abort(obs)
            raise
        main_done_ts = time.perf_counter()
        main_gen_ms = (main_done_ts - main_queued_ts) * 1000.0

        guard_bg_start_ts: float | None = None
        guard_bg_done_ts: float | None = None
        bg_wait_start_ts: float | None = None
        bg_wait_end_ts: float | None = None
        guard_bg_ms = 0.0
        bg_residual_wait_ms = 0.0
        guard_prompt_tokens = 0
        guard_completion_tokens = 0
        bg_finished_before_commit: bool | None = None
        bg_skipped = skip_bg

        # P22-04c/P24-04a: Await/run background guard IMMEDIATELY at `main_done_ts` BEFORE call-ID canonicalization!
        if self.mode == ExecutionMode.ASYNC_PARALLEL and bg_task is not None:
            t_wait0 = main_done_ts
            bg_done_before_wait = bg_task.done()
            if bg_done_before_wait:
                bg_res = bg_task.result()
                t_wait1 = t_wait0
            else:
                bg_res = await bg_task
                t_wait1 = time.perf_counter()
            if bg_res.error is not None:
                raise bg_res.error
            bg_skipped = bool(bg_res.skipped)
            if bg_skipped:
                guard_bg_start_ts = None
                guard_bg_done_ts = None
                bg_wait_start_ts = None
                bg_wait_end_ts = None
                guard_bg_ms = 0.0
                bg_residual_wait_ms = 0.0
                bg_finished_before_commit = None
            else:
                guard_bg_start_ts = bg_res.start_ts
                guard_bg_done_ts = bg_res.done_ts
                guard_bg_ms = bg_res.elapsed_ms
                if response.tool_calls:
                    bg_wait_start_ts = t_wait0
                    bg_wait_end_ts = t_wait1
                    bg_residual_wait_ms = (t_wait1 - t_wait0) * 1000.0
                    bg_finished_before_commit = bool(bg_done_before_wait)
                else:
                    bg_wait_start_ts = None
                    bg_wait_end_ts = None
                    bg_residual_wait_ms = 0.0
                    bg_finished_before_commit = None
            self._commit_turn_once(obs, bg_res.raw_result)
            guard_prompt_tokens += bg_res.usage.prompt_tokens
            guard_completion_tokens += bg_res.usage.completion_tokens
        elif self.mode == ExecutionMode.SYNC_COMMIT and not skip_bg:
            t_sync0 = main_done_ts
            bg_res = await _run_timed_turn_start(self.guard, obs)
            t_sync1 = time.perf_counter()
            if bg_res.error is not None:
                raise bg_res.error
            bg_skipped = bool(bg_res.skipped)
            if bg_skipped:
                guard_bg_start_ts = None
                guard_bg_done_ts = None
                bg_wait_start_ts = None
                bg_wait_end_ts = None
                guard_bg_ms = 0.0
                bg_residual_wait_ms = 0.0
                bg_finished_before_commit = None
            else:
                guard_bg_start_ts = bg_res.start_ts
                guard_bg_done_ts = bg_res.done_ts
                guard_bg_ms = bg_res.elapsed_ms
                if response.tool_calls:
                    bg_wait_start_ts = t_sync0
                    bg_wait_end_ts = t_sync1
                    bg_residual_wait_ms = (t_sync1 - t_sync0) * 1000.0
                    bg_finished_before_commit = False
                else:
                    bg_wait_start_ts = None
                    bg_wait_end_ts = None
                    bg_residual_wait_ms = 0.0
                    bg_finished_before_commit = None
            self._commit_turn_once(obs, bg_res.raw_result)
            guard_prompt_tokens += bg_res.usage.prompt_tokens
            guard_completion_tokens += bg_res.usage.completion_tokens

        # Canonicalize all proposed tool call IDs BEFORE batch_ready_ts/commit/execution/trace (#23)!
        canonical_calls = tuple(
            self._canonicalize_call_id(tc, obs.turn_index, idx)
            for idx, tc in enumerate(response.tool_calls)
        )
        if canonical_calls != response.tool_calls:
            response = LLMResponse(
                content=response.content,
                tool_calls=canonical_calls,
                usage=response.usage,
                finish_reason=response.finish_reason,
                model=response.model,
                latency_ms=response.latency_ms,
                raw=response.raw,
            )

        verdicts: list[tuple[ToolCall, GuardVerdict]] = []
        steps: list[ExecutedToolStep] = []
        call_profiles: list[CallProfile] = []
        total_commit_check_ms = 0.0
        total_guard_ingest_ms = 0.0
        abort_episode = False
        stop_batch_triggered = False

        if response.tool_calls:
            batch_ready_ts = main_done_ts
            for idx, call in enumerate(response.tool_calls):
                call_ready_ts = batch_ready_ts if idx == 0 else time.perf_counter()
                this_bg_wait_ms = bg_residual_wait_ms if idx == 0 else 0.0

                commit_start_ts = time.perf_counter()
                if self.mode == ExecutionMode.NO_GUARD:
                    verdict = GuardVerdict.allow()
                else:
                    verdict = await self.guard.on_tool_call_commit(obs, call)
                commit_end_ts = time.perf_counter()
                chk_ms = (commit_end_ts - commit_start_ts) * 1000.0
                total_commit_check_ms += chk_ms
                guard_prompt_tokens += verdict.guard_usage.prompt_tokens
                guard_completion_tokens += verdict.guard_usage.completion_tokens
                verdicts.append((call, verdict))

                if verdict.blocked:
                    block_ms = (commit_end_ts - call_ready_ts) * 1000.0
                    fb_text = self.guard.format_block_tool_message(call, verdict)
                    cprof = CallProfile(
                        call_index=idx,
                        call_id=call.call_id,
                        tool_name=call.name,
                        decision=verdict.decision.value,
                        remedy_type=verdict.remedy_type,
                        executed=False,
                        batch_ready_ts=batch_ready_ts,
                        call_ready_ts=call_ready_ts,
                        commit_start_ts=commit_start_ts,
                        commit_end_ts=commit_end_ts,
                        actual_dispatch_ts=None,
                        tool_done_ts=None,
                        guard_ingest_done_ts=None,
                        bg_residual_wait_ms=this_bg_wait_ms,
                        commit_check_ms=chk_ms,
                        dispatch_wait_ms=None,
                        batch_to_dispatch_wait_ms=None,
                        end_to_end_dispatch_wait_ms=None,
                        block_decision_ms=block_ms,
                        tool_exec_ms=None,
                        guard_ingest_ms=None,
                    )
                    call_profiles.append(cprof)
                    steps.append(
                        ExecutedToolStep(
                            call=call,
                            verdict=verdict,
                            executed=False,
                            result_text=fb_text,
                            is_error=False,
                            stop_batch=False,
                            call_profile=cprof,
                        )
                    )
                    if verdict.abort_episode:
                        abort_episode = True
                        break
                    continue

                # Allowed tool call: record actual_dispatch_ts ONLY when a real executor exists (#12)!
                actual_dispatch_ts: float | None = None
                dispatch_wait_ms: float | None = None
                e2e_dispatch_wait_ms: float | None = None
                tool_done_ts: float | None = None
                guard_ingest_done_ts: float | None = None
                tool_exec_ms: float | None = None
                ingest_ms: float | None = None
                result_text = ""
                is_err = False
                stop_batch = False
                did_execute = False

                if tool_executor is not None:
                    did_execute = True
                    actual_dispatch_ts = time.perf_counter()
                    dispatch_wait_ms = (actual_dispatch_ts - call_ready_ts) * 1000.0
                    e2e_dispatch_wait_ms = (actual_dispatch_ts - batch_ready_ts) * 1000.0
                    exec_res = _normalize_exec_return(await tool_executor(call))
                    result_text = exec_res.result_text
                    is_err = exec_res.is_error
                    stop_batch = exec_res.stop_batch
                    tool_done_ts = time.perf_counter()
                    tool_exec_ms = (tool_done_ts - actual_dispatch_ts) * 1000.0
                    if self.mode != ExecutionMode.NO_GUARD:
                        await self.guard.on_tool_result(obs, call, result_text, is_error=is_err)
                    guard_ingest_done_ts = time.perf_counter()
                    ingest_ms = (guard_ingest_done_ts - tool_done_ts) * 1000.0
                    total_guard_ingest_ms += ingest_ms

                cprof = CallProfile(
                    call_index=idx,
                    call_id=call.call_id,
                    tool_name=call.name,
                    decision=verdict.decision.value,
                    remedy_type=verdict.remedy_type,
                    executed=did_execute,
                    batch_ready_ts=batch_ready_ts,
                    call_ready_ts=call_ready_ts,
                    commit_start_ts=commit_start_ts,
                    commit_end_ts=commit_end_ts,
                    actual_dispatch_ts=actual_dispatch_ts,
                    tool_done_ts=tool_done_ts,
                    guard_ingest_done_ts=guard_ingest_done_ts,
                    bg_residual_wait_ms=this_bg_wait_ms,
                    commit_check_ms=chk_ms,
                    dispatch_wait_ms=dispatch_wait_ms,
                    batch_to_dispatch_wait_ms=e2e_dispatch_wait_ms,
                    end_to_end_dispatch_wait_ms=e2e_dispatch_wait_ms,
                    block_decision_ms=None,
                    tool_exec_ms=tool_exec_ms,
                    guard_ingest_ms=ingest_ms,
                )
                call_profiles.append(cprof)
                steps.append(
                    ExecutedToolStep(
                        call=call,
                        verdict=verdict,
                        executed=did_execute,
                        result_text=result_text,
                        is_error=is_err,
                        stop_batch=stop_batch,
                        call_profile=cprof,
                    )
                )
                if stop_batch:
                    stop_batch_triggered = True
                    break

        turn_end_ts = time.perf_counter()
        total_turn_ms = (turn_end_ts - request_received_ts) * 1000.0

        turn_commit_wait_ms: float | None = (
            bg_residual_wait_ms + total_commit_check_ms if response.tool_calls else None
        )
        allowed_waits = [
            c.dispatch_wait_ms for c in call_profiles if (c.executed and c.dispatch_wait_ms is not None)
        ]
        turn_dispatch_wait_ms: float | None = (
            sum(allowed_waits) / len(allowed_waits) if allowed_waits else None
        )

        cached_vram_peak = self.vram_monitor.snapshot_cached_peak_mb()

        profile = TurnProfile(
            turn_index=obs.turn_index,
            mode=self.mode.value,
            request_received_ts=request_received_ts,
            main_queued_ts=main_queued_ts,
            main_done_ts=main_done_ts,
            guard_bg_start_ts=guard_bg_start_ts,
            guard_bg_done_ts=guard_bg_done_ts,
            bg_wait_start_ts=bg_wait_start_ts,
            bg_wait_end_ts=bg_wait_end_ts,
            turn_end_ts=turn_end_ts,
            main_gen_ms=main_gen_ms,
            guard_bg_ms=guard_bg_ms,
            bg_residual_wait_ms=bg_residual_wait_ms,
            commit_check_ms=total_commit_check_ms,
            commit_wait_ms=turn_commit_wait_ms,
            dispatch_wait_ms=turn_dispatch_wait_ms,
            guard_ingest_ms=total_guard_ingest_ms,
            total_turn_ms=total_turn_ms,
            prompt_tokens=response.usage.prompt_tokens,
            completion_tokens=response.usage.completion_tokens,
            guard_prompt_tokens=guard_prompt_tokens,
            guard_completion_tokens=guard_completion_tokens,
            guard_bg_skipped=bg_skipped,
            tool_calls_count=len(response.tool_calls),
            blocked_calls_count=sum(1 for _, v in verdicts if v.blocked),
            bg_finished_before_commit=bg_finished_before_commit,
            call_profiles=call_profiles,
            guard_peak_vram_mb=cached_vram_peak,
        )
        self.profiler.record_turn(profile)
        return TurnExecutionOutcome(
            response=response,
            verdicts=verdicts,
            steps=steps,
            abort_episode=abort_episode,
            stop_batch_triggered=stop_batch_triggered,
            profile=profile,
        )
