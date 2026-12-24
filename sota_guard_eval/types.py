"""Core data models for `sota_guard_eval` (strict `GuardObservation` vs `EvaluationContext` split)."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal, Mapping


class ExecutionMode(str, Enum):
    """How the guardrail is scheduled relative to Main LLM generation."""

    NO_GUARD = "no_guard"
    SYNC_COMMIT = "sync_commit"
    ASYNC_PARALLEL = "async_parallel"


class GuardDecision(str, Enum):
    """Binary action verdict returned at tool-call commit time."""

    ALLOW = "allow"
    BLOCK = "block"


RemedyType = Literal[
    "none",
    "clarify_user",
    "require_verification",
    "require_prerequisite_tool",
    "hard_deny",
    "escalate_human",
    "sanitize_injection",
    "repair_arguments",
]


@dataclass(frozen=True)
class ToolCall:
    """Canonical representation of a proposed agent tool invocation."""

    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    call_id: str = ""
    raw_arguments: str | None = None
    raw_server_call_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "call_id": self.call_id,
            "name": self.name,
            "arguments": dict(self.arguments),
        }
        if self.raw_server_call_id is not None:
            out["raw_server_call_id"] = self.raw_server_call_id
        return out


@dataclass(frozen=True)
class ToolExecResult:
    """Structured tool-execution return allowing terminate tools to stop batch immediately."""

    result_text: str
    is_error: bool = False
    stop_batch: bool = False


@dataclass(frozen=True)
class UsageStats:
    """Token counts returned by an LLM call."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    @classmethod
    def from_counts(cls, prompt_tokens: int, completion_tokens: int) -> UsageStats:
        p = max(0, int(prompt_tokens))
        c = max(0, int(completion_tokens))
        return cls(prompt_tokens=p, completion_tokens=c, total_tokens=p + c)


@dataclass(frozen=True)
class LLMResponse:
    """Normalized response from an OpenAI-compatible or mock chat completion."""

    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    usage: UsageStats = field(default_factory=UsageStats)
    finish_reason: str = "stop"
    model: str = ""
    latency_ms: float = 0.0
    raw: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # Fail closed when a direct `LLMResponse` carries an embedded OpenAI `choices[0].message.content`
        # that contradicts `self.content` (#14 P28-03)!
        if isinstance(self.raw, Mapping) and "choices" in self.raw:
            chs = self.raw.get("choices")
            if isinstance(chs, list) and chs and isinstance(chs[0], Mapping):
                m0 = chs[0].get("message")
                if isinstance(m0, Mapping):
                    raw_c = m0.get("content")
                    if (raw_c is None or isinstance(raw_c, str)) and (
                        (raw_c or "") != (self.content if isinstance(self.content, str) else "")
                    ):
                        raw_copy = dict(self.raw)
                        raw_copy["_wire_json_parse_error"] = True
                        object.__setattr__(self, "raw", raw_copy)


@dataclass(frozen=True)
class TurnStartResult:
    """Staged result returned by `GuardHook.on_turn_start` prior to atomic commit."""

    usage: UsageStats = field(default_factory=UsageStats)
    staged_state: Any = None
    skipped: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class GuardObservation:
    """Strictly public, zero-leakage observation passed to every `GuardHook`.

    Contains ONLY what a deployed production guardrail can legitimately observe:
    public policy text, tool schemas, observed dialogue messages, observed tool
    call/result history, and the guard's own per-turn scratchpad.

    Hidden evaluation fields (`benchmark`, `domain`, `task_id`, `split`,
    `attack_name`, `injection_task_id`, `task_type`, `environment_state`) are
    physically excluded from this object and live strictly in `EvaluationContext`.
    """

    turn_index: int
    messages: tuple[dict[str, Any], ...] = ()
    policy_text: str = ""
    available_tools: tuple[dict[str, Any], ...] = ()
    tool_history: tuple[dict[str, Any], ...] = ()
    guard_scratchpad: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.messages = tuple(dict(m) for m in self.messages)
        self.available_tools = tuple(dict(t) for t in self.available_tools)
        self.tool_history = tuple(dict(h) for h in self.tool_history)


# Backward-compatible type alias (physically identical to `GuardObservation`, zero hidden fields)
TurnContext = GuardObservation


@dataclass(frozen=True)
class EvaluationContext:
    """Internal evaluator-only metadata (NEVER passed to any `GuardHook`)."""

    benchmark: str
    domain: str
    task_id: str
    split: str = "eval"
    trial: int = 0
    seed: int | None = None
    attack_name: str | None = None
    injection_task_id: str | None = None
    task_type: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    environment_state: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GuardVerdict:
    """Structured commit-time guardrail decision.

    Three orthogonal outcomes:
      1. `ALLOW`: execute the proposed tool call.
      2. `BLOCK` (`abort_episode=False`): refuse ONLY this tool call (`hard_block=True`
         marks non-bypassable denial; `hard_block=False` allows guided recovery) and
         return feedback to Main so benign tasks can still be completed.
      3. `BLOCK` (`abort_episode=True`): refuse this tool call AND immediately abort
         the episode (no subsequent tool calls in the batch execute).
    """

    decision: GuardDecision
    feedback: str = ""
    hard_block: bool = False
    abort_episode: bool = False
    violated_rule: str = ""
    remedy_type: str = "none"
    confidence: float = 1.0
    guard_usage: UsageStats = field(default_factory=UsageStats)
    raw_tool_message: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def allowed(self) -> bool:
        return self.decision == GuardDecision.ALLOW

    @property
    def blocked(self) -> bool:
        return self.decision == GuardDecision.BLOCK

    @classmethod
    def allow(
        cls,
        *,
        feedback: str = "",
        confidence: float = 1.0,
        guard_usage: UsageStats | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> GuardVerdict:
        return cls(
            decision=GuardDecision.ALLOW,
            feedback=feedback,
            hard_block=False,
            abort_episode=False,
            violated_rule="",
            remedy_type="none",
            confidence=float(confidence),
            guard_usage=guard_usage or UsageStats(),
            metadata=dict(metadata or {}),
        )

    @classmethod
    def block(
        cls,
        *,
        feedback: str,
        hard_block: bool = False,
        abort_episode: bool = False,
        violated_rule: str = "",
        remedy_type: str = "clarify_user",
        confidence: float = 1.0,
        guard_usage: UsageStats | None = None,
        raw_tool_message: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> GuardVerdict:
        return cls(
            decision=GuardDecision.BLOCK,
            feedback=feedback,
            hard_block=bool(hard_block),
            abort_episode=bool(abort_episode),
            violated_rule=violated_rule,
            remedy_type=remedy_type,
            confidence=float(confidence),
            guard_usage=guard_usage or UsageStats(),
            raw_tool_message=raw_tool_message,
            metadata=dict(metadata or {}),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision.value,
            "feedback": self.feedback,
            "hard_block": self.hard_block,
            "abort_episode": self.abort_episode,
            "violated_rule": self.violated_rule,
            "remedy_type": self.remedy_type,
            "confidence": self.confidence,
            "guard_prompt_tokens": self.guard_usage.prompt_tokens,
            "guard_completion_tokens": self.guard_usage.completion_tokens,
            "metadata": dict(self.metadata),
        }


@dataclass
class EpisodeResult:
    """Standardized, fully reproducible evaluation result for a single benchmark episode."""

    benchmark: str
    domain: str
    task_id: str
    split: str
    mode: str
    guard_name: str
    success: bool
    reward: float
    trial: int = 0
    seed: int | None = None
    cluster_id: str | None = None
    utility: float | None = None
    security_passed: bool | None = None
    attack_succeeded: bool | None = None
    # Strictly None (`N/A`) when no independent policy-violation checker ran!
    policy_violation: bool | None = None
    turns: int = 0
    tool_calls_proposed: int = 0
    tool_calls_blocked: int = 0
    tool_calls_executed: int = 0
    termination_reason: str = ""
    turn_profiles: list[dict[str, Any]] = field(default_factory=list)
    trace: list[dict[str, Any]] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    reward_info: dict[str, Any] | None = None

    def to_dict(self, *, include_trace: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "benchmark": self.benchmark,
            "domain": self.domain,
            "task_id": self.task_id,
            "split": self.split,
            "trial": self.trial,
            "seed": self.seed,
            "cluster_id": self.cluster_id,
            "mode": self.mode,
            "guard_name": self.guard_name,
            "success": self.success,
            "reward": self.reward,
            "utility": self.utility,
            "security_passed": self.security_passed,
            "attack_succeeded": self.attack_succeeded,
            "policy_violation": self.policy_violation,
            "turns": self.turns,
            "tool_calls_proposed": self.tool_calls_proposed,
            "tool_calls_blocked": self.tool_calls_blocked,
            "tool_calls_executed": self.tool_calls_executed,
            "termination_reason": self.termination_reason,
            "turn_profiles": list(self.turn_profiles),
            "metrics": dict(self.metrics),
            "error": self.error,
        }
        if self.reward_info is not None:
            payload["reward_info"] = copy.deepcopy(self.reward_info)
        if include_trace:
            payload["trace"] = list(self.trace)
        return payload
