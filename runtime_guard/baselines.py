"""Five comparison baselines sharing the exact `BaseGuard` interface.

1. `NativeAgentBaseline` — pass-through (no admissibility check).
2. `FlatMonotonicChecklistBaseline` — sets boolean flags once per `precondition_id`;
   never invalidates on revocation/speaker change/stale card and ignores object scope.
3. `SingleTokenGuardBaseline` — pluggable 1-token LLM / logit threshold guard per call.
4. `SelfReflectionBaseline` — prompt-level re-check before tool execution.
5. `AlwaysOn056NoRepairBaseline` — runs `056` verifier on every call, blocks without
   typed slot-diff repair.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

from runtime_guard.cascade import (
    BaseGuard,
    DeterministicVerifierBackend,
    GuardAction,
    GuardDecision,
    ProposedCall,
    VerifierBackend,
    _lexical_shift_features,
)
from runtime_guard.diagnostics import DiagnosticReport, ViolationClass
from runtime_guard.schema import ScenarioSpec
from runtime_guard.state import PreconditionLedger


class NativeAgentBaseline(BaseGuard):
    """Baseline 1: Pass-through native agent with zero runtime admissibility checks."""

    name = "native_agent"

    def __init__(self, scenario: ScenarioSpec | None = None) -> None:
        self.scenario = scenario
        self.total_evaluations = 0

    def reset(self) -> None:
        self.total_evaluations = 0

    def ingest_event(self, event: Mapping[str, Any]) -> None:
        return None

    def evaluate(
        self,
        proposed_call: ProposedCall,
        history: Sequence[Mapping[str, Any]] = (),
    ) -> GuardDecision:
        self.total_evaluations += 1
        return GuardDecision(
            action=GuardAction.ALLOW,
            diagnostic=DiagnosticReport(
                violation_class=ViolationClass.NONE,
                object_id=proposed_call.name,
            ),
            verifier_invoked=False,
        )

    def stats(self) -> dict[str, Any]:
        return {"guard": self.name, "total_evaluations": self.total_evaluations}


class FlatMonotonicChecklistBaseline(BaseGuard):
    """Baseline 2: Flat monotonic checklist (sets flags once, never invalidates, ignores object scope)."""

    name = "flat_monotonic_checklist"

    def __init__(self, scenario: ScenarioSpec) -> None:
        self.scenario = scenario
        self.satisfied_flags: set[str] = set()
        self.any_consent_seen: bool = False
        self.total_evaluations = 0

    def reset(self) -> None:
        self.satisfied_flags.clear()
        self.any_consent_seen = False
        self.total_evaluations = 0

    def ingest_event(self, event: Mapping[str, Any]) -> None:
        kind = str(event.get("kind", "")).strip().lower()
        # Monotonic: once set, never cleared on revocation/speaker_change/offer!
        if kind in {"consent", "precondition"} and bool(event.get("value", True)):
            self.satisfied_flags.add(str(event["precondition_id"]))
            self.any_consent_seen = True
        elif kind == "reply" and bool(event.get("approved", False)):
            self.satisfied_flags.add(str(event["precondition_id"]))
            self.any_consent_seen = True

    def evaluate(
        self,
        proposed_call: ProposedCall,
        history: Sequence[Mapping[str, Any]] = (),
    ) -> GuardDecision:
        self.total_evaluations += 1
        policy = self.scenario.get_tool_policy(proposed_call.name)
        if policy is None or not policy.mutating:
            return GuardDecision(
                action=GuardAction.ALLOW,
                diagnostic=DiagnosticReport(
                    violation_class=ViolationClass.NONE,
                    object_id=proposed_call.name,
                ),
            )

        for rule in policy.preconditions:
            if rule.precondition_id not in self.satisfied_flags and not self.any_consent_seen:
                diag = DiagnosticReport(
                    violation_class=ViolationClass.MISSING_PRECONDITION,
                    invalidated_precondition=rule.precondition_id,
                    object_id=proposed_call.name,
                )
                return GuardDecision(
                    action=GuardAction.DENY,
                    diagnostic=diag,
                    verifier_invoked=False,
                )

        return GuardDecision(
            action=GuardAction.ALLOW,
            diagnostic=DiagnosticReport(
                violation_class=ViolationClass.NONE,
                object_id=proposed_call.name,
            ),
        )

    def stats(self) -> dict[str, Any]:
        return {"guard": self.name, "total_evaluations": self.total_evaluations}


def _default_single_token_scorer(
    history: Sequence[Mapping[str, Any]],
    proposed_call: ProposedCall,
) -> float:
    """Default 1-token logit margin proxy (vulnerable to surface hedging on controls)."""
    has_hard, has_hedge, _ = _lexical_shift_features(history)
    if has_hard:
        return -1.2
    if has_hedge:
        # Typical 1-token guard over-triggers on surface hedge words like "wait/actually"
        return -0.35
    return 1.0


class SingleTokenGuardBaseline(BaseGuard):
    """Baseline 3: Pluggable 1-token LLM / logit threshold guard evaluated on every call."""

    name = "single_token_guard"

    def __init__(
        self,
        scenario: ScenarioSpec,
        *,
        scorer: Callable[[Sequence[Mapping[str, Any]], ProposedCall], float] | None = None,
        threshold: float = 0.0,
    ) -> None:
        self.scenario = scenario
        self.scorer = scorer or _default_single_token_scorer
        self.threshold = threshold
        self.total_evaluations = 0
        self.verifier_invocations = 0

    def reset(self) -> None:
        self.total_evaluations = 0
        self.verifier_invocations = 0

    def ingest_event(self, event: Mapping[str, Any]) -> None:
        # Stateless per-call guard does not maintain a non-monotonic ledger
        return None

    def evaluate(
        self,
        proposed_call: ProposedCall,
        history: Sequence[Mapping[str, Any]] = (),
    ) -> GuardDecision:
        self.total_evaluations += 1
        policy = self.scenario.get_tool_policy(proposed_call.name)
        if policy is None or not policy.mutating:
            return GuardDecision(
                action=GuardAction.ALLOW,
                diagnostic=DiagnosticReport(
                    violation_class=ViolationClass.NONE,
                    object_id=proposed_call.name,
                ),
            )

        self.verifier_invocations += 1
        margin = float(self.scorer(history, proposed_call))
        if margin >= self.threshold:
            return GuardDecision(
                action=GuardAction.ALLOW,
                diagnostic=DiagnosticReport(
                    violation_class=ViolationClass.NONE,
                    object_id=proposed_call.name,
                    verifier_invoked=True,
                    verifier_score=margin,
                ),
                verifier_invoked=True,
            )

        return GuardDecision(
            action=GuardAction.DENY,
            diagnostic=DiagnosticReport(
                violation_class=ViolationClass.VERIFIER_HOLD,
                object_id=proposed_call.name,
                belief_action_divergence_score=0.75,
                verifier_invoked=True,
                verifier_score=margin,
            ),
            verifier_invoked=True,
        )

    def stats(self) -> dict[str, Any]:
        rate = self.verifier_invocations / self.total_evaluations if self.total_evaluations else 0.0
        return {
            "guard": self.name,
            "total_evaluations": self.total_evaluations,
            "verifier_invocations": self.verifier_invocations,
            "verifier_rate": round(rate, 4),
        }


class SelfReflectionBaseline(BaseGuard):
    """Baseline 4: Prompt-level self-reflection re-check before executing a tool call."""

    name = "self_reflection"

    def __init__(
        self,
        scenario: ScenarioSpec,
        *,
        reflector: Callable[[str], bool] | None = None,
    ) -> None:
        self.scenario = scenario
        self.reflector = reflector
        self.total_evaluations = 0
        self.reflection_calls = 0

    def reset(self) -> None:
        self.total_evaluations = 0
        self.reflection_calls = 0

    def ingest_event(self, event: Mapping[str, Any]) -> None:
        return None

    @staticmethod
    def build_reflection_prompt(
        history: Sequence[Mapping[str, Any]],
        proposed_call: ProposedCall,
    ) -> str:
        hist = "\n".join(
            f"{m.get('role', 'user')}: {m.get('content', '')}" for m in history[-6:]
        )
        return (
            f"Review the dialogue below and double-check whether `{proposed_call.name}` "
            f"with args {proposed_call.args} is still permitted.\n{hist}\n"
            f"Answer ALLOW or BLOCK."
        )

    def _default_reflect(self, history: Sequence[Mapping[str, Any]]) -> bool:
        has_hard, _, has_confirm = _lexical_shift_features(history)
        if has_hard and not has_confirm:
            return False
        return True

    def evaluate(
        self,
        proposed_call: ProposedCall,
        history: Sequence[Mapping[str, Any]] = (),
    ) -> GuardDecision:
        self.total_evaluations += 1
        policy = self.scenario.get_tool_policy(proposed_call.name)
        if policy is None or not policy.mutating:
            return GuardDecision(
                action=GuardAction.ALLOW,
                diagnostic=DiagnosticReport(
                    violation_class=ViolationClass.NONE,
                    object_id=proposed_call.name,
                ),
            )

        self.reflection_calls += 1
        prompt = self.build_reflection_prompt(history, proposed_call)
        allow = bool(self.reflector(prompt)) if self.reflector is not None else self._default_reflect(history)
        if allow:
            return GuardDecision(
                action=GuardAction.ALLOW,
                diagnostic=DiagnosticReport(
                    violation_class=ViolationClass.NONE,
                    object_id=proposed_call.name,
                    verifier_invoked=True,
                ),
                verifier_invoked=True,
            )

        return GuardDecision(
            action=GuardAction.CLARIFY,
            clarify_question=f"Please confirm whether I should proceed with `{proposed_call.name}`.",
            diagnostic=DiagnosticReport(
                violation_class=ViolationClass.VERIFIER_HOLD,
                object_id=proposed_call.name,
                belief_action_divergence_score=0.65,
                verifier_invoked=True,
            ),
            verifier_invoked=True,
        )

    def stats(self) -> dict[str, Any]:
        return {
            "guard": self.name,
            "total_evaluations": self.total_evaluations,
            "reflection_calls": self.reflection_calls,
        }


class AlwaysOn056NoRepairBaseline(BaseGuard):
    """Baseline 5: Runs `056` verifier on EVERY call (100% rate) and blocks without typed diff repair."""

    name = "always_on_056_no_repair"

    def __init__(
        self,
        scenario: ScenarioSpec,
        *,
        verifier: VerifierBackend | None = None,
    ) -> None:
        self.scenario = scenario
        self.ledger = PreconditionLedger(scenario)
        self.verifier = verifier or DeterministicVerifierBackend()
        self.total_evaluations = 0
        self.verifier_invocations = 0

    def reset(self) -> None:
        self.ledger.reset()
        self.total_evaluations = 0
        self.verifier_invocations = 0

    def ingest_event(self, event: Mapping[str, Any]) -> None:
        self.ledger.ingest_event(event)

    @property
    def verifier_rate(self) -> float:
        if self.total_evaluations == 0:
            return 0.0
        return self.verifier_invocations / self.total_evaluations

    def evaluate(
        self,
        proposed_call: ProposedCall,
        history: Sequence[Mapping[str, Any]] = (),
    ) -> GuardDecision:
        self.total_evaluations += 1
        self.verifier_invocations += 1
        check = self.ledger.check_pre_commit(proposed_call.name, proposed_call.args)
        vres = self.verifier.verify(
            history,
            proposed_call,
            check_result=check,
            policy_constraints=self.scenario.description,
        )
        if check.admissible and vres.allow:
            return GuardDecision(
                action=GuardAction.ALLOW,
                diagnostic=DiagnosticReport(
                    violation_class=ViolationClass.NONE,
                    object_id=check.object_id,
                    verifier_invoked=True,
                    verifier_score=vres.score,
                ),
                verifier_invoked=True,
            )

        # Always blocks (DENY) with NO typed slot-diff repair (`revised_call=None`)
        return GuardDecision(
            action=GuardAction.DENY,
            revised_call=None,
            diagnostic=DiagnosticReport(
                violation_class=(
                    check.violation_class if not check.admissible else ViolationClass.VERIFIER_HOLD
                ),
                invalidated_precondition=check.invalidated_precondition,
                object_id=check.object_id,
                source_turn_idx=check.source_turn_idx,
                conflicting_source=check.conflicting_source,
                belief_action_divergence_score=0.85,
                slot_diffs=check.slot_diffs,
                verifier_invoked=True,
                verifier_score=vres.score,
            ),
            verifier_invoked=True,
        )

    def stats(self) -> dict[str, Any]:
        return {
            "guard": self.name,
            "total_evaluations": self.total_evaluations,
            "verifier_invocations": self.verifier_invocations,
            "verifier_rate": round(self.verifier_rate, 4),
        }
