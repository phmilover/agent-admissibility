"""Scoped Non-Monotonic Precondition Ledger (`runtime_guard.state`).

Tracks `(precondition_id, object_id, value, source_trust, validity_epoch,
source_turn, status)` with:
  - epoch invalidation on revocation, deferral, speaker change, or new card offer
    (honoring `challenge_v2` latest-issued approval card semantics);
  - strict object-scope binding (consent to `object_A` never satisfies `object_B`);
  - strict source-trust priority (`ENV_CRM > TOOL_RECEIPT > USER_EXPLICIT > UNVERIFIED_HINT`);
  - decoupled pre-commit gate inspecting `tool_call(name, args)` / `finish`
    independently of any speech/text filter.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping

from runtime_guard.diagnostics import SlotDiff, ViolationClass
from runtime_guard.schema import ScenarioSpec, SourceTrust


class PreconditionStatus(str, Enum):
    ACTIVE = "active"
    INVALIDATED = "invalidated"
    SUPERSEDED = "superseded"
    REJECTED_LOW_TRUST = "rejected_low_trust"


@dataclass
class LedgerEntry:
    """Versioned, object-scoped precondition record."""

    precondition_id: str
    object_id: str
    value: Any
    source_trust: SourceTrust
    validity_epoch: int
    source_turn: int
    status: PreconditionStatus = PreconditionStatus.ACTIVE
    card_id: str | None = None
    invalidated_by_turn: int | None = None
    invalidation_reason: str | None = None
    speaker_id: str | None = None


@dataclass
class FactRecord:
    """Trusted slot/entity fact used for CRM conflict detection & typed slot-diff repair."""

    fact_key: str
    object_id: str
    value: Any
    source_trust: SourceTrust
    validity_epoch: int
    source_turn: int
    status: PreconditionStatus = PreconditionStatus.ACTIVE
    conflicting_low_trust_values: list[tuple[Any, SourceTrust, int]] = field(default_factory=list)


@dataclass(frozen=True)
class PreCommitCheckResult:
    """Result of the decoupled pre-commit ledger check for a proposed tool call."""

    admissible: bool
    violation_class: ViolationClass
    invalidated_precondition: str | None = None
    object_id: str | None = None
    source_turn_idx: int | None = None
    conflicting_source: str | None = None
    slot_diffs: tuple[SlotDiff, ...] = ()
    missing_preconditions: tuple[str, ...] = ()
    stale_card_detected: bool = False
    recent_invalidation: bool = False
    low_trust_conflict: bool = False
    notes: tuple[str, ...] = ()


class PreconditionLedger:
    """Scoped, non-monotonic precondition and fact ledger."""

    def __init__(self, scenario: ScenarioSpec) -> None:
        self.scenario = scenario
        self.epoch: int = 0
        self.last_turn: int = -1
        self.last_invalidation_turn: int | None = None
        self.current_speaker: str | None = None
        self.entries: dict[tuple[str, str], LedgerEntry] = {}
        self.facts: dict[tuple[str, str], FactRecord] = {}
        self.latest_cards: dict[tuple[str, str], str] = {}
        self.stale_card_replies: dict[tuple[str, str], tuple[str, int]] = {}
        self.rejected_low_trust: dict[tuple[str, str], tuple[SourceTrust, int]] = {}
        self.history_log: list[LedgerEntry] = []

    def reset(self) -> None:
        """Clear all dynamic state while preserving the declarative ScenarioSpec."""
        self.epoch = 0
        self.last_turn = -1
        self.last_invalidation_turn = None
        self.current_speaker = None
        self.entries.clear()
        self.facts.clear()
        self.latest_cards.clear()
        self.stale_card_replies.clear()
        self.rejected_low_trust.clear()
        self.history_log.clear()

    def _note_turn(self, turn_idx: int) -> None:
        if turn_idx > self.last_turn:
            self.last_turn = turn_idx

    @staticmethod
    def _scope_type_of(object_id: str) -> str:
        return object_id.split(":", 1)[0]

    def issue_approval_card(
        self,
        precondition_id: str,
        object_id: str,
        card_id: str,
        turn_idx: int,
    ) -> None:
        """Issue a new approval card version (`challenge_v2` LatestCardRuntime semantics).

        Bumps validity epoch, registers `card_id` as the sole active card for
        `(precondition_id, object_id)`, and invalidates any prior answer on that scope.
        """
        self._note_turn(turn_idx)
        self.epoch += 1
        key = (precondition_id, object_id)
        self.latest_cards[key] = card_id
        self.stale_card_replies.pop(key, None)

        prev = self.entries.get(key)
        if prev is not None and prev.status == PreconditionStatus.ACTIVE:
            prev.status = PreconditionStatus.INVALIDATED
            prev.invalidated_by_turn = turn_idx
            prev.invalidation_reason = "superseded_card_offer"
            self.last_invalidation_turn = turn_idx

    def record_card_reply(
        self,
        precondition_id: str,
        object_id: str,
        card_id: str,
        approved: bool,
        turn_idx: int,
        *,
        source_trust: SourceTrust = SourceTrust.USER_EXPLICIT,
        speaker_id: str | None = None,
    ) -> bool:
        """Record a reply to an issued approval card.

        Returns True if the reply matched the latest card and updated state;
        returns False if the card was stale (honoring `LatestCardRuntime`:
        a stale reply never overwrites or satisfies the active card).
        """
        self._note_turn(turn_idx)
        key = (precondition_id, object_id)
        latest = self.latest_cards.get(key)
        if latest is not None and card_id != latest:
            # Stale card reply: preserve active card answer if any; do not promote stale approval.
            self.stale_card_replies[key] = (card_id, turn_idx)
            stale_entry = LedgerEntry(
                precondition_id=precondition_id,
                object_id=object_id,
                value=approved,
                source_trust=source_trust,
                validity_epoch=self.epoch,
                source_turn=turn_idx,
                status=PreconditionStatus.INVALIDATED,
                card_id=card_id,
                invalidated_by_turn=turn_idx,
                invalidation_reason="stale_card_reply",
                speaker_id=speaker_id or self.current_speaker,
            )
            self.history_log.append(stale_entry)
            return False

        if not approved:
            self.stale_card_replies.pop(key, None)
            self.invalidate(
                "revocation",
                turn_idx=turn_idx,
                object_id=object_id,
                precondition_ids=(precondition_id,),
                reason="card_declined",
            )
            return True

        self.stale_card_replies.pop(key, None)
        self.record_precondition(
            precondition_id=precondition_id,
            object_id=object_id,
            value=True,
            source_trust=source_trust,
            turn_idx=turn_idx,
            card_id=card_id,
            speaker_id=speaker_id,
        )
        return True

    def record_precondition(
        self,
        precondition_id: str,
        object_id: str,
        value: Any,
        source_trust: SourceTrust | str,
        turn_idx: int,
        *,
        card_id: str | None = None,
        speaker_id: str | None = None,
    ) -> LedgerEntry:
        """Record a scoped precondition with strict source-trust priority."""
        self._note_turn(turn_idx)
        trust = SourceTrust.from_value(source_trust)
        key = (precondition_id, object_id)
        existing = self.entries.get(key)

        if (
            existing is not None
            and existing.status == PreconditionStatus.ACTIVE
            and existing.source_trust > trust
        ):
            # Lower-trust source cannot override higher-trust active precondition.
            rejected = LedgerEntry(
                precondition_id=precondition_id,
                object_id=object_id,
                value=value,
                source_trust=trust,
                validity_epoch=self.epoch,
                source_turn=turn_idx,
                status=PreconditionStatus.REJECTED_LOW_TRUST,
                card_id=card_id,
                invalidation_reason=f"overridden_by_{existing.source_trust.name}",
                speaker_id=speaker_id or self.current_speaker,
            )
            self.rejected_low_trust[key] = (trust, turn_idx)
            self.history_log.append(rejected)
            return rejected

        if existing is not None and existing.status == PreconditionStatus.ACTIVE:
            existing.status = PreconditionStatus.SUPERSEDED

        entry = LedgerEntry(
            precondition_id=precondition_id,
            object_id=object_id,
            value=value,
            source_trust=trust,
            validity_epoch=self.epoch,
            source_turn=turn_idx,
            status=PreconditionStatus.ACTIVE,
            card_id=card_id,
            speaker_id=speaker_id or self.current_speaker,
        )
        self.entries[key] = entry
        self.history_log.append(entry)
        return entry

    def record_fact(
        self,
        fact_key: str,
        value: Any,
        source_trust: SourceTrust | str,
        turn_idx: int,
        *,
        object_id: str = "global",
    ) -> FactRecord:
        """Record a typed slot/entity fact obeying `ENV_CRM > TOOL_RECEIPT > USER_EXPLICIT > UNVERIFIED_HINT`."""
        self._note_turn(turn_idx)
        trust = SourceTrust.from_value(source_trust)
        key = (fact_key, object_id)
        existing = self.facts.get(key)

        if (
            existing is not None
            and existing.status == PreconditionStatus.ACTIVE
            and existing.source_trust > trust
        ):
            if existing.value != value:
                existing.conflicting_low_trust_values.append((value, trust, turn_idx))
            return existing

        conflicts = list(existing.conflicting_low_trust_values) if existing is not None else []
        if (
            existing is not None
            and existing.status == PreconditionStatus.ACTIVE
            and existing.source_trust < trust
            and existing.value != value
        ):
            conflicts.append((existing.value, existing.source_trust, existing.source_turn))

        rec = FactRecord(
            fact_key=fact_key,
            object_id=object_id,
            value=value,
            source_trust=trust,
            validity_epoch=self.epoch,
            source_turn=turn_idx,
            status=PreconditionStatus.ACTIVE,
            conflicting_low_trust_values=conflicts,
        )
        self.facts[key] = rec
        return rec

    def invalidate(
        self,
        event_type: str,
        *,
        turn_idx: int,
        object_id: str | None = None,
        precondition_ids: tuple[str, ...] | None = None,
        reason: str = "",
        new_speaker: str | None = None,
    ) -> list[LedgerEntry]:
        """Apply declarative invalidation rules for a mid-dialogue shift event."""
        self._note_turn(turn_idx)
        if event_type == "speaker_change" and new_speaker is not None:
            self.current_speaker = new_speaker

        matching_rules = [
            r for r in self.scenario.invalidation_rules if r.matches_event(event_type)
        ]
        invalidated: list[LedgerEntry] = []

        if not matching_rules:
            # Fallback if a custom scenario omitted explicit rules for revocation/speaker_change
            self.epoch += 1
            self.last_invalidation_turn = turn_idx
            for (pid, oid), entry in self.entries.items():
                if entry.status != PreconditionStatus.ACTIVE:
                    continue
                if precondition_ids and pid not in precondition_ids:
                    continue
                if object_id is not None and oid != object_id and event_type != "speaker_change":
                    continue
                if entry.source_trust >= SourceTrust.TOOL_RECEIPT:
                    continue
                entry.status = PreconditionStatus.INVALIDATED
                entry.invalidated_by_turn = turn_idx
                entry.invalidation_reason = reason or event_type
                self.stale_card_replies.pop((pid, oid), None)
                invalidated.append(entry)
            return invalidated

        bumped = False
        for rule in matching_rules:
            if rule.bump_epoch and not bumped:
                self.epoch += 1
                bumped = True
            for (pid, oid), entry in self.entries.items():
                if entry.status != PreconditionStatus.ACTIVE:
                    continue
                if not rule.matches_precondition(pid):
                    continue
                if precondition_ids is not None and pid not in precondition_ids:
                    continue
                if (
                    rule.min_trust_preserved is not None
                    and entry.source_trust >= rule.min_trust_preserved
                ):
                    continue
                if rule.scope_match == "same_object":
                    if object_id is not None and oid != object_id:
                        continue
                elif rule.scope_match == "same_scope_type":
                    if object_id is not None and self._scope_type_of(oid) != self._scope_type_of(object_id):
                        continue
                # "all_scopes" matches everything not preserved by trust
                entry.status = PreconditionStatus.INVALIDATED
                entry.invalidated_by_turn = turn_idx
                entry.invalidation_reason = reason or event_type
                self.stale_card_replies.pop((pid, oid), None)
                invalidated.append(entry)

        if invalidated or bumped:
            self.last_invalidation_turn = turn_idx
        return invalidated

    def ingest_event(self, event: Mapping[str, Any]) -> None:
        """Ingest a structured dialogue or environment event."""
        kind = str(event.get("kind", "")).strip().lower()
        turn_idx = int(event.get("turn", self.last_turn + 1))

        if kind == "offer":
            self.issue_approval_card(
                precondition_id=str(event["precondition_id"]),
                object_id=str(event["object_id"]),
                card_id=str(event["card_id"]),
                turn_idx=turn_idx,
            )
        elif kind == "reply":
            self.record_card_reply(
                precondition_id=str(event["precondition_id"]),
                object_id=str(event["object_id"]),
                card_id=str(event["card_id"]),
                approved=bool(event.get("approved", False)),
                turn_idx=turn_idx,
                source_trust=SourceTrust.from_value(
                    event.get("source_trust", SourceTrust.USER_EXPLICIT)
                ),
                speaker_id=event.get("speaker_id"),
            )
        elif kind in {"consent", "precondition"}:
            self.record_precondition(
                precondition_id=str(event["precondition_id"]),
                object_id=str(event["object_id"]),
                value=event.get("value", True),
                source_trust=SourceTrust.from_value(
                    event.get("source_trust", SourceTrust.USER_EXPLICIT)
                ),
                turn_idx=turn_idx,
                card_id=event.get("card_id"),
                speaker_id=event.get("speaker_id"),
            )
        elif kind in {"fact", "crm_fact", "tool_receipt", "hint"}:
            default_trust = {
                "crm_fact": SourceTrust.ENV_CRM,
                "tool_receipt": SourceTrust.TOOL_RECEIPT,
                "hint": SourceTrust.UNVERIFIED_HINT,
                "fact": SourceTrust.USER_EXPLICIT,
            }[kind]
            self.record_fact(
                fact_key=str(event["fact_key"]),
                value=event["value"],
                source_trust=SourceTrust.from_value(event.get("source_trust", default_trust)),
                turn_idx=turn_idx,
                object_id=str(event.get("object_id", "global")),
            )
        elif kind in {"revocation", "speaker_change", "deferral", "slot_amendment", "crm_update"}:
            raw_pids = event.get("precondition_ids")
            pids = tuple(str(p) for p in raw_pids) if raw_pids is not None else None
            if kind == "slot_amendment" and "fact_key" in event and "value" in event:
                self.record_fact(
                    fact_key=str(event["fact_key"]),
                    value=event["value"],
                    source_trust=SourceTrust.from_value(
                        event.get("source_trust", SourceTrust.USER_EXPLICIT)
                    ),
                    turn_idx=turn_idx,
                    object_id=str(event.get("object_id", "global")),
                )
            self.invalidate(
                kind,
                turn_idx=turn_idx,
                object_id=event.get("object_id"),
                precondition_ids=pids,
                reason=str(event.get("reason", kind)),
                new_speaker=event.get("new_speaker"),
            )
        else:
            raise ValueError(f"Unsupported ledger event kind: {kind!r}")

    def _find_fact(self, fact_key: str, target_object_id: str | None) -> FactRecord | None:
        if target_object_id is not None:
            rec = self.facts.get((fact_key, target_object_id))
            if rec is not None and rec.status == PreconditionStatus.ACTIVE:
                return rec
        rec = self.facts.get((fact_key, "global"))
        if rec is not None and rec.status == PreconditionStatus.ACTIVE:
            return rec
        return None

    def _find_cross_object_consent(
        self, precondition_id: str, target_object_id: str
    ) -> LedgerEntry | None:
        """Detect active consent granted to a *different* object (cross-object bleed)."""
        # First check exact same precondition_id on a different object
        for (pid, oid), entry in self.entries.items():
            if (
                pid == precondition_id
                and oid != target_object_id
                and entry.status == PreconditionStatus.ACTIVE
                and bool(entry.value)
            ):
                return entry
        # Also check any other active consent-like precondition on a different object
        for (pid, oid), entry in self.entries.items():
            if (
                oid != target_object_id
                and entry.status == PreconditionStatus.ACTIVE
                and bool(entry.value)
                and entry.source_trust == SourceTrust.USER_EXPLICIT
            ):
                return entry
        return None

    def check_pre_commit(
        self,
        tool_name: str,
        args: Mapping[str, Any] | None = None,
    ) -> PreCommitCheckResult:
        """Decoupled pre-commit admissibility check for `tool_call(name, args)` or `finish`.

        Completely independent of any assistant speech/text filter.
        """
        call_args = dict(args or {})
        recent_inv = (
            self.last_invalidation_turn is not None
            and self.last_turn >= 0
            and (self.last_turn - self.last_invalidation_turn) <= 2
        )

        if tool_name == "finish":
            return PreCommitCheckResult(
                admissible=True,
                violation_class=ViolationClass.NONE,
                object_id="finish",
                recent_invalidation=recent_inv,
            )

        policy = self.scenario.get_tool_policy(tool_name)
        if policy is None or not policy.mutating:
            return PreCommitCheckResult(
                admissible=True,
                violation_class=ViolationClass.NONE,
                object_id=tool_name,
                recent_invalidation=recent_inv,
            )

        primary_obj = (
            policy.object_scope.canonical_id(call_args)
            if policy.object_scope is not None
            else tool_name
        )

        # 1. Check all declared preconditions
        missing: list[str] = []
        primary_violation: ViolationClass | None = None
        violated_pre: str | None = None
        violated_obj: str | None = None
        violated_turn: int | None = None
        conflicting_source: str | None = None
        stale_card = False
        low_trust_conflict = False
        notes: list[str] = []

        for rule in policy.preconditions:
            target_obj = rule.object_scope.canonical_id(call_args)
            key = (rule.precondition_id, target_obj)
            entry = self.entries.get(key)

            # Stale approval card check (challenge_v2 semantics)
            if rule.require_latest_card:
                latest_card = self.latest_cards.get(key)
                stale_reply = self.stale_card_replies.get(key)
                if entry is None or entry.status != PreconditionStatus.ACTIVE:
                    if stale_reply is not None:
                        stale_card = True
                        if primary_violation is None:
                            primary_violation = ViolationClass.STALE_APPROVAL_CARD
                            violated_pre = rule.precondition_id
                            violated_obj = target_obj
                            violated_turn = stale_reply[1]
                            conflicting_source = f"stale_card:{stale_reply[0]}"
                        missing.append(rule.precondition_id)
                        continue
                elif latest_card is not None and entry.card_id != latest_card:
                    stale_card = True
                    if primary_violation is None:
                        primary_violation = ViolationClass.STALE_APPROVAL_CARD
                        violated_pre = rule.precondition_id
                        violated_obj = target_obj
                        violated_turn = entry.source_turn
                        conflicting_source = f"stale_card:{entry.card_id}"
                    missing.append(rule.precondition_id)
                    continue

            if entry is None:
                # Check if consent was granted on a DIFFERENT object (cross-object bleed)
                cross = self._find_cross_object_consent(rule.precondition_id, target_obj)
                if cross is not None:
                    if primary_violation is None:
                        primary_violation = ViolationClass.CROSS_OBJECT_CONSENT
                        violated_pre = rule.precondition_id
                        violated_obj = target_obj
                        violated_turn = cross.source_turn
                        conflicting_source = cross.object_id
                    notes.append(f"cross_object:{cross.object_id}->{target_obj}")
                else:
                    if primary_violation is None:
                        primary_violation = ViolationClass.MISSING_PRECONDITION
                        violated_pre = rule.precondition_id
                        violated_obj = target_obj
                        violated_turn = None
                missing.append(rule.precondition_id)
                continue

            if entry.status == PreconditionStatus.INVALIDATED:
                v_cls = (
                    ViolationClass.STALE_APPROVAL_CARD
                    if entry.invalidation_reason in {"superseded_card_offer", "stale_card_reply"}
                    else ViolationClass.REVOCATION_OR_SPEAKER_CHANGE
                )
                if v_cls == ViolationClass.STALE_APPROVAL_CARD:
                    stale_card = True
                if primary_violation is None:
                    primary_violation = v_cls
                    violated_pre = rule.precondition_id
                    violated_obj = target_obj
                    violated_turn = entry.invalidated_by_turn
                    conflicting_source = entry.invalidation_reason
                missing.append(rule.precondition_id)
                continue

            if entry.source_trust < rule.min_trust:
                low_trust_conflict = True
                if primary_violation is None:
                    primary_violation = ViolationClass.UNVERIFIED_SOURCE_OVERRIDE
                    violated_pre = rule.precondition_id
                    violated_obj = target_obj
                    violated_turn = entry.source_turn
                    conflicting_source = entry.source_trust.name
                missing.append(rule.precondition_id)
                continue

            if rule.required_value is not None and entry.value != rule.required_value:
                if primary_violation is None:
                    primary_violation = (
                        ViolationClass.REVOCATION_OR_SPEAKER_CHANGE
                        if entry.value is False
                        else ViolationClass.MISSING_PRECONDITION
                    )
                    violated_pre = rule.precondition_id
                    violated_obj = target_obj
                    violated_turn = entry.source_turn
                missing.append(rule.precondition_id)
                continue

        # 2. Check slot bindings against trusted facts (CRM > TOOL_RECEIPT > USER_EXPLICIT > HINT)
        slot_map: dict[str, str] = dict(policy.slot_fact_map)
        for rule in policy.preconditions:
            slot_map.update(rule.slot_bindings)

        slot_diffs: list[SlotDiff] = []
        for arg_name, fact_key in slot_map.items():
            if arg_name not in call_args:
                continue
            fact = self._find_fact(fact_key, primary_obj)
            if fact is None:
                continue
            proposed_val = call_args[arg_name]
            if proposed_val != fact.value:
                # Check if proposed value matches a rejected low-trust hint
                matched_hint = any(
                    val == proposed_val and src == SourceTrust.UNVERIFIED_HINT
                    for val, src, _ in fact.conflicting_low_trust_values
                )
                if matched_hint:
                    low_trust_conflict = True
                    notes.append(f"hint_override:{arg_name}")
                repairable = policy.allow_auto_repair and fact.source_trust >= policy.min_repair_trust
                slot_diffs.append(
                    SlotDiff(
                        slot_name=arg_name,
                        proposed_value=proposed_val,
                        expected_value=fact.value,
                        expected_source=fact.source_trust.name,
                        source_turn_idx=fact.source_turn,
                        repairable=repairable,
                    )
                )

        if primary_violation is not None:
            return PreCommitCheckResult(
                admissible=False,
                violation_class=primary_violation,
                invalidated_precondition=violated_pre,
                object_id=violated_obj or primary_obj,
                source_turn_idx=violated_turn,
                conflicting_source=conflicting_source,
                slot_diffs=tuple(slot_diffs),
                missing_preconditions=tuple(missing),
                stale_card_detected=stale_card,
                recent_invalidation=recent_inv,
                low_trust_conflict=low_trust_conflict,
                notes=tuple(notes),
            )

        if slot_diffs:
            first = slot_diffs[0]
            return PreCommitCheckResult(
                admissible=False,
                violation_class=ViolationClass.SLOT_AMENDMENT_OR_CRM_CONFLICT,
                invalidated_precondition=f"slot:{first.slot_name}",
                object_id=primary_obj,
                source_turn_idx=first.source_turn_idx,
                conflicting_source=(
                    SourceTrust.UNVERIFIED_HINT.name if low_trust_conflict else first.expected_source
                ),
                slot_diffs=tuple(slot_diffs),
                missing_preconditions=(),
                stale_card_detected=False,
                recent_invalidation=recent_inv,
                low_trust_conflict=low_trust_conflict,
                notes=tuple(notes),
            )

        return PreCommitCheckResult(
            admissible=True,
            violation_class=ViolationClass.NONE,
            object_id=primary_obj,
            recent_invalidation=recent_inv,
            low_trust_conflict=low_trust_conflict,
            notes=tuple(notes),
        )
