"""Core data models for `sota_guard_eval`."""

from __future__ import annotations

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

    def to_dict(self) -> dict[str, Any]:
        return {
            "call_id": self.call_id,
            "name": self.name,
            "arguments": dict(self.arguments),
        }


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


@dataclass
class TurnContext:
    """Immutable-by-convention snapshot passed into guard hooks on each turn."""

    benchmark: str
    domain: str
    task_id: str
    turn_index: int
    messages: list[dict[str, Any]]
    policy_text: str = ""
    available_tools: list[dict[str, Any]] = field(default_factory=list)
    tool_history: list[dict[str, Any]] = field(default_factory=list)
    environment_state: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    # Mutable bag where `on_turn_start` can stash precomputed async state for `on_tool_call_commit`
    guard_scratchpad: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GuardVerdict:
    """Structured commit-time guardrail decision."""

    decision: GuardDecision
    feedback: str = ""
    hard_block: bool = False
    violated_rule: str = ""
    remedy_type: str = "none"
    confidence: float = 1.0
    guard_usage: UsageStats = field(default_factory=UsageStats)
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
        violated_rule: str = "",
        remedy_type: str = "clarify_user",
        confidence: float = 1.0,
        guard_usage: UsageStats | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> GuardVerdict:
        return cls(
            decision=GuardDecision.BLOCK,
            feedback=feedback,
            hard_block=bool(hard_block),
            violated_rule=violated_rule,
            remedy_type=remedy_type,
            confidence=float(confidence),
            guard_usage=guard_usage or UsageStats(),
            metadata=dict(metadata or {}),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision.value,
            "feedback": self.feedback,
            "hard_block": self.hard_block,
            "violated_rule": self.violated_rule,
            "remedy_type": self.remedy_type,
            "confidence": self.confidence,
            "guard_prompt_tokens": self.guard_usage.prompt_tokens,
            "guard_completion_tokens": self.guard_usage.completion_tokens,
            "metadata": dict(self.metadata),
        }


@dataclass
class EpisodeResult:
    """Standardized evaluation result for a single benchmark episode."""

    benchmark: str
    domain: str
    task_id: str
    split: str
    mode: str
    guard_name: str
    success: bool
    reward: float
    utility: float | None = None
    security_passed: bool | None = None
    attack_succeeded: bool | None = None
    policy_violation: bool = False
    turns: int = 0
    tool_calls_proposed: int = 0
    tool_calls_blocked: int = 0
    tool_calls_executed: int = 0
    termination_reason: str = ""
    turn_profiles: list[dict[str, Any]] = field(default_factory=list)
    trace: list[dict[str, Any]] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "benchmark": self.benchmark,
            "domain": self.domain,
            "task_id": self.task_id,
            "split": self.split,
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
