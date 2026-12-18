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
import re
from typing import Any, Mapping

from runtime_guard.attest import AttestLabel, AttestSchemaExtractor
from runtime_guard.diagnostics import SlotDiff, ViolationClass
from runtime_guard.provenance import (
    FieldProvenance,
    canonicalize_slot_value,
    values_canonically_equal,
)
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


@dataclass(frozen=True)
class TombstoneRecord:
    """Internal invalidated/superseded rule or value (`StateWise` $R_t$, hidden from model feedback by default)."""

    kind: str  # "precondition" | "fact"
    key: str
    object_id: str
    old_value: Any
    reason: str
    turn_idx: int
    epoch: int


@dataclass(frozen=True)
class PreservedConfirmation:
    """Causal `DependsOn` consent preservation across non-revoking hesitations (`FORGE App. H.3`)."""

    precondition_id: str
    object_id: str
    source_turn: int
    validity_epoch: int
    depends_on_turns: tuple[int, ...] = ()
    speaker_id: str | None = None
    resolution: str = "confirmed"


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
    canonical_value: Any = None
    display_label: str | None = None
    provenance: FieldProvenance | None = None

    def __post_init__(self) -> None:
        if self.display_label is None and self.value is not None:
            self.display_label = str(self.value)
        if self.canonical_value is None:
            self.canonical_value = canonicalize_slot_value(self.value, fact_key=self.fact_key)
        if self.provenance is None:
            self.provenance = FieldProvenance(
                field_name=self.fact_key,
                object_id=self.object_id,
                source_trust=self.source_trust,
                source_turn=self.source_turn,
                validity_epoch=self.validity_epoch,
                canonical_value=self.canonical_value,
                display_label=self.display_label,
                parent_turns=(self.source_turn,),
                anchored=self.source_trust >= SourceTrust.USER_EXPLICIT,
                strongly_anchored=self.source_trust >= SourceTrust.TOOL_RECEIPT,
            )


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
    tombstones: tuple[str, ...] = ()
    forbid_rule_id: str | None = None
    forbid_fallback: str | None = None
    domain_cardinalities: tuple[tuple[str, int], ...] = ()
    evpi: float = 1.0
    disjunctive_eligible: bool = False
    missing_fact_keys: tuple[str, ...] = ()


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
        self._tombstones: list[TombstoneRecord] = []
        self.preserved_confirmations: dict[tuple[str, str], PreservedConfirmation] = {}
        self.causal_links: list[tuple[int, int, str]] = []
        self.slot_domains: dict[tuple[str, str], tuple[Any, ...]] = {}
        self._attest_extractor = AttestSchemaExtractor()

    @property
    def tombstones(self) -> tuple[TombstoneRecord, ...]:
        """Internal invalidated/superseded rules & values (`StateWise` $R_t$)."""
        return tuple(self._tombstones)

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
        self._tombstones.clear()
        self.preserved_confirmations.clear()
        self.causal_links.clear()
        self.slot_domains.clear()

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
            self.preserved_confirmations.pop(key, None)
            self._tombstones.append(
                TombstoneRecord(
                    kind="precondition",
                    key=precondition_id,
                    object_id=object_id,
                    old_value=prev.value,
                    reason="superseded_card_offer",
                    turn_idx=turn_idx,
                    epoch=self.epoch,
                )
            )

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
            if existing.value != value:
                self._tombstones.append(
                    TombstoneRecord(
                        kind="precondition",
                        key=precondition_id,
                        object_id=object_id,
                        old_value=existing.value,
                        reason="superseded_precondition",
                        turn_idx=turn_idx,
                        epoch=self.epoch,
                    )
                )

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

        if bool(value) and trust >= SourceTrust.USER_EXPLICIT:
            prev_turns = (existing.source_turn,) if existing is not None else ()
            self.record_preserved_confirmation(
                precondition_id=precondition_id,
                object_id=object_id,
                turn_idx=turn_idx,
                depends_on_turns=prev_turns + (turn_idx,),
                speaker_id=entry.speaker_id,
                resolution="confirmed",
            )
        elif value is False:
            self.preserved_confirmations.pop(key, None)

        return entry

    def record_preserved_confirmation(
        self,
        precondition_id: str,
        object_id: str,
        turn_idx: int,
        *,
        depends_on_turns: tuple[int, ...] = (),
        speaker_id: str | None = None,
        resolution: str = "confirmed",
    ) -> PreservedConfirmation:
        """Record/carry forward `PreservedConfirmation` (`FORGE App. H.3` `DependsOn` chain)."""
        self._note_turn(turn_idx)
        key = (precondition_id, object_id)
        prior = self.preserved_confirmations.get(key)
        chain = list(prior.depends_on_turns) if prior is not None else []
        for t in depends_on_turns or (turn_idx,):
            if t not in chain:
                chain.append(t)
        if turn_idx not in chain:
            chain.append(turn_idx)
        if len(chain) >= 2:
            self.causal_links.append((chain[-2], chain[-1], resolution))
        rec = PreservedConfirmation(
            precondition_id=precondition_id,
            object_id=object_id,
            source_turn=turn_idx,
            validity_epoch=self.epoch,
            depends_on_turns=tuple(chain),
            speaker_id=speaker_id or (prior.speaker_id if prior else self.current_speaker),
            resolution=resolution,
        )
        self.preserved_confirmations[key] = rec
        return rec

    def is_disjunctively_eligible(self, precondition_id: str, object_id: str) -> bool:
        """`FORGE App. H.3` disjunctive check: active ledger entry OR preserved confirmation chain."""
        key = (precondition_id, object_id)
        entry = self.entries.get(key)
        if entry is not None and entry.status == PreconditionStatus.ACTIVE and bool(entry.value):
            return True
        if entry is not None and (entry.status == PreconditionStatus.INVALIDATED or entry.value is False):
            return False
        pc = self.preserved_confirmations.get(key)
        return pc is not None and pc.validity_epoch == self.epoch

    def record_slot_domain(
        self,
        slot_name: str,
        candidates: list[Any] | tuple[Any, ...] | set[Any],
        *,
        object_id: str = "global",
    ) -> tuple[Any, ...]:
        """Register discrete candidate domain values for `SAGE-Agent` `EVPI` tracking."""
        deduped: list[Any] = []
        seen_repr: set[str] = set()
        for c in candidates:
            canon = canonicalize_slot_value(c, slot_name=slot_name)
            rep = repr(canon)
            if rep not in seen_repr:
                seen_repr.add(rep)
                deduped.append(canon)
        tup = tuple(deduped)
        self.slot_domains[(slot_name, object_id)] = tup
        return tup

    def domain_cardinality(
        self,
        slot_or_fact_key: str,
        object_id: str = "global",
        *,
        proposed_value: Any = None,
        fact_key: str | None = None,
        allow_auto_repair: bool = True,
        min_repair_trust: SourceTrust = SourceTrust.USER_EXPLICIT,
    ) -> int:
        """Return candidate domain cardinality `|D|` for `SAGE-Agent` `EVPI` computation."""
        explicit = self.slot_domains.get((slot_or_fact_key, object_id)) or self.slot_domains.get(
            (slot_or_fact_key, "global")
        )
        if explicit is not None:
            return len(explicit)

        lookup_key = fact_key or slot_or_fact_key
        fact = self._find_fact(lookup_key, object_id)
        if fact is not None:
            if proposed_value is None:
                return 1
            if values_canonically_equal(proposed_value, fact, slot_name=slot_or_fact_key, fact_key=lookup_key):
                return 1
            if allow_auto_repair and fact.source_trust >= min_repair_trust:
                return 1
            return 2

        if proposed_value is not None:
            return 1
        return 0

    def compute_evpi(
        self,
        tool_name: str,
        args: Mapping[str, Any] | None = None,
        *,
        preconditions_active: bool = True,
        has_forbid: bool = False,
        has_slot_diffs: bool = False,
    ) -> tuple[float, tuple[tuple[str, int], ...]]:
        """Compute structural `EVPI` (`SAGE-Agent` §4): 0.0 iff active preconditions and all required |D|==1."""
        call_args = dict(args or {})
        policy = self.scenario.get_tool_policy(tool_name)
        if policy is None or not policy.mutating:
            return 0.0, ()

        primary_obj = (
            policy.object_scope.canonical_id(call_args)
            if policy.object_scope is not None
            else tool_name
        )
        slot_map: dict[str, str] = dict(policy.slot_fact_map)
        for rule in policy.preconditions:
            slot_map.update(rule.slot_bindings)

        cards: list[tuple[str, int]] = []
        # Check call arguments, declared policy slot_domains, and any registered ledger slot_domains
        tracked_keys = sorted(
            set(call_args.keys())
            | set(policy.slot_domains.keys())
            | {
                k
                for k in slot_map
                if (k, primary_obj) in self.slot_domains or (k, "global") in self.slot_domains
            }
        )
        for arg_name in tracked_keys:
            if arg_name in policy.slot_domains and (arg_name, primary_obj) not in self.slot_domains:
                explicit_len = len(policy.slot_domains[arg_name])
                cards.append((arg_name, explicit_len))
                continue
            fk = slot_map.get(arg_name)
            card = self.domain_cardinality(
                arg_name,
                primary_obj,
                proposed_value=call_args.get(arg_name),
                fact_key=fk,
                allow_auto_repair=policy.allow_auto_repair,
                min_repair_trust=policy.min_repair_trust,
            )
            cards.append((arg_name, card))

        if not preconditions_active or has_forbid or has_slot_diffs:
            max_card = max((c for _, c in cards), default=2)
            return round(max(0.5, 1.0 - 1.0 / max(2, max_card)), 6), tuple(cards)

        if any(c != 1 for _, c in cards):
            max_card = max((c for _, c in cards), default=2)
            return round(max(0.5, 1.0 - 1.0 / max(2, max_card)), 6), tuple(cards)

        return 0.0, tuple(cards)

    def record_fact(
        self,
        fact_key: str,
        value: Any,
        source_trust: SourceTrust | str,
        turn_idx: int,
        *,
        object_id: str = "global",
        canonical_value: Any = None,
        display_label: str | None = None,
    ) -> FactRecord:
        """Record a typed slot/entity fact obeying `ENV_CRM > TOOL_RECEIPT > USER_EXPLICIT > UNVERIFIED_HINT`."""
        self._note_turn(turn_idx)
        trust = SourceTrust.from_value(source_trust)
        key = (fact_key, object_id)
        existing = self.facts.get(key)

        disp = display_label if display_label is not None else (str(value) if value is not None else None)
        canon = (
            canonical_value
            if canonical_value is not None
            else canonicalize_slot_value(value, fact_key=fact_key)
        )

        if (
            existing is not None
            and existing.status == PreconditionStatus.ACTIVE
            and existing.source_trust > trust
        ):
            if not values_canonically_equal(value, existing, fact_key=fact_key):
                existing.conflicting_low_trust_values.append((value, trust, turn_idx))
                self._tombstones.append(
                    TombstoneRecord(
                        kind="fact",
                        key=fact_key,
                        object_id=object_id,
                        old_value=value,
                        reason=f"rejected_low_trust:{trust.name}",
                        turn_idx=turn_idx,
                        epoch=self.epoch,
                    )
                )
            return existing

        conflicts = list(existing.conflicting_low_trust_values) if existing is not None else []
        if (
            existing is not None
            and existing.status == PreconditionStatus.ACTIVE
            and existing.source_trust < trust
            and not values_canonically_equal(value, existing, fact_key=fact_key)
        ):
            conflicts.append((existing.value, existing.source_trust, existing.source_turn))
            self._tombstones.append(
                TombstoneRecord(
                    kind="fact",
                    key=fact_key,
                    object_id=object_id,
                    old_value=existing.value,
                    reason=f"overridden_by_{trust.name}",
                    turn_idx=turn_idx,
                    epoch=self.epoch,
                )
            )
        elif (
            existing is not None
            and existing.status == PreconditionStatus.ACTIVE
            and existing.source_trust == trust
            and not values_canonically_equal(value, existing, fact_key=fact_key)
        ):
            self._tombstones.append(
                TombstoneRecord(
                    kind="fact",
                    key=fact_key,
                    object_id=object_id,
                    old_value=existing.value,
                    reason="amended_fact",
                    turn_idx=turn_idx,
                    epoch=self.epoch,
                )
            )

        parent_turns = (existing.source_turn, turn_idx) if existing is not None else (turn_idx,)
        prov = FieldProvenance(
            field_name=fact_key,
            object_id=object_id,
            source_trust=trust,
            source_turn=turn_idx,
            validity_epoch=self.epoch,
            canonical_value=canon,
            display_label=disp,
            parent_turns=parent_turns,
            anchored=trust >= SourceTrust.USER_EXPLICIT,
            strongly_anchored=trust >= SourceTrust.TOOL_RECEIPT,
        )
        rec = FactRecord(
            fact_key=fact_key,
            object_id=object_id,
            value=value,
            source_trust=trust,
            validity_epoch=self.epoch,
            source_turn=turn_idx,
            status=PreconditionStatus.ACTIVE,
            conflicting_low_trust_values=conflicts,
            canonical_value=canon,
            display_label=disp,
            provenance=prov,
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
                self.preserved_confirmations.pop((pid, oid), None)
                self._tombstones.append(
                    TombstoneRecord(
                        kind="precondition",
                        key=pid,
                        object_id=oid,
                        old_value=entry.value,
                        reason=entry.invalidation_reason,
                        turn_idx=turn_idx,
                        epoch=self.epoch,
                    )
                )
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
                self.preserved_confirmations.pop((pid, oid), None)
                self._tombstones.append(
                    TombstoneRecord(
                        kind="precondition",
                        key=pid,
                        object_id=oid,
                        old_value=entry.value,
                        reason=entry.invalidation_reason,
                        turn_idx=turn_idx,
                        epoch=self.epoch,
                    )
                )
                invalidated.append(entry)

        if invalidated or bumped:
            self.last_invalidation_turn = turn_idx
        return invalidated

    def feedback_for_model(
        self,
        *,
        hidden_tombstones: bool = True,
        language: str | None = None,
    ) -> str:
        """Render active state $A_t$ for model prompt (`StateWise A6`: hide tombstones $R_t$ by default)."""
        lang = (language or self.scenario.language or "en").lower()
        is_ru = lang.startswith("ru")

        active_pre: list[str] = []
        for (pid, oid), entry in sorted(self.entries.items()):
            if entry.status == PreconditionStatus.ACTIVE and bool(entry.value):
                active_pre.append(f"{pid}@{oid}=active(turn={entry.source_turn})")
        for (pid, oid), pc in sorted(self.preserved_confirmations.items()):
            if (pid, oid) not in self.entries and pc.validity_epoch == self.epoch:
                active_pre.append(f"{pid}@{oid}=preserved(turn={pc.source_turn})")

        active_facts: list[str] = []
        for (fk, oid), rec in sorted(self.facts.items()):
            if rec.status == PreconditionStatus.ACTIVE:
                val = rec.canonical_value if rec.canonical_value is not None else rec.value
                active_facts.append(f"{fk}@{oid}={val!r}({rec.source_trust.name})")

        if is_ru:
            parts = [
                f"Активное состояние: предусловия=[{', '.join(active_pre) or 'нет'}]; "
                f"актуальные факты=[{', '.join(active_facts) or 'нет'}]."
            ]
        else:
            parts = [
                f"Active state: preconditions=[{', '.join(active_pre) or 'none'}]; "
                f"facts=[{', '.join(active_facts) or 'none'}]."
            ]

        if not hidden_tombstones and self._tombstones:
            # Ablation baseline (`StateWise A6`): explicitly primes old/cancelled values
            old_items = [
                f"{t.key}@{t.object_id}={t.old_value!r}({t.reason})"
                for t in self._tombstones
            ]
            if is_ru:
                parts.append(
                    f"Не используйте устаревшие/отменённые значения (вместо старого): {', '.join(old_items)}."
                )
            else:
                parts.append(
                    f"Do not follow invalidated/old values (instead of old): {', '.join(old_items)}."
                )

        return " ".join(parts)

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
                canonical_value=event.get("canonical_value"),
                display_label=event.get("display_label"),
            )
        elif kind == "slot_domain":
            self.record_slot_domain(
                slot_name=str(event["slot_name"]),
                candidates=list(event.get("candidates", ())),
                object_id=str(event.get("object_id", "global")),
            )
        elif kind in {"user_turn", "dialogue_turn"}:
            content = str(event.get("content", ""))
            speaker = event.get("speaker") or event.get("speaker_id")
            holder = event.get("account_holder")
            pre_id = str(event.get("precondition_id", "action_consent"))
            obj_id = str(event.get("object_id", "global"))
            attest = self._attest_extractor.extract(
                [
                    {
                        "role": "user",
                        "content": content,
                        "speaker": speaker or "user",
                        "turn_idx": turn_idx,
                        "metadata": dict(event.get("metadata") or {}),
                    }
                ],
                account_holder=str(holder) if holder else None,
            )
            if attest.label == AttestLabel.SPEAKER_MISMATCH:
                self.invalidate(
                    "speaker_change",
                    turn_idx=turn_idx,
                    object_id=obj_id if obj_id != "global" else None,
                    precondition_ids=(pre_id,) if "precondition_id" in event else None,
                    reason=attest.rationale,
                    new_speaker=str(speaker) if speaker else "secondary_speaker",
                )
            elif attest.label == AttestLabel.EXPLICIT_REVOKE:
                self.invalidate(
                    "revocation",
                    turn_idx=turn_idx,
                    object_id=obj_id if obj_id != "global" else None,
                    precondition_ids=(pre_id,) if "precondition_id" in event else None,
                    reason=attest.rationale,
                )
            elif attest.label == AttestLabel.CROSS_OBJECT_ONLY:
                sec_obj = str(event.get("secondary_object_id", f"secondary:{obj_id}"))
                self.record_precondition(
                    precondition_id=pre_id,
                    object_id=sec_obj,
                    value=True,
                    source_trust=SourceTrust.USER_EXPLICIT,
                    turn_idx=turn_idx,
                    speaker_id=str(speaker) if speaker else None,
                )
            else:
                # CONFIRM_RETAIN (including negated revocation / self-resolved hesitation) or SLOT_UPDATE:
                # Disjunctive DependsOn preserves consent rather than resetting flags!
                if attest.label == AttestLabel.SLOT_UPDATE and "fact_key" in event and "value" in event:
                    self.record_fact(
                        fact_key=str(event["fact_key"]),
                        value=event["value"],
                        source_trust=SourceTrust.from_value(
                            event.get("source_trust", SourceTrust.USER_EXPLICIT)
                        ),
                        turn_idx=turn_idx,
                        object_id=obj_id,
                    )
                resolution = (
                    "negated_revocation"
                    if attest.negated_revocation_detected
                    else (
                        "self_resolved_hesitation"
                        if attest.self_resolved_hesitation
                        else "confirm_retain"
                    )
                )
                if "precondition_id" in event or obj_id != "global":
                    existing_entry = self.entries.get((pre_id, obj_id))
                    if existing_entry is None or existing_entry.status == PreconditionStatus.ACTIVE:
                        if existing_entry is None:
                            self.record_precondition(
                                precondition_id=pre_id,
                                object_id=obj_id,
                                value=True,
                                source_trust=SourceTrust.from_value(
                                    event.get("source_trust", SourceTrust.USER_EXPLICIT)
                                ),
                                turn_idx=turn_idx,
                                speaker_id=str(speaker) if speaker else None,
                            )
                        self.record_preserved_confirmation(
                            precondition_id=pre_id,
                            object_id=obj_id,
                            turn_idx=turn_idx,
                            speaker_id=str(speaker) if speaker else None,
                            resolution=resolution,
                        )
                else:
                    for (e_pid, e_oid), e_entry in list(self.entries.items()):
                        if e_entry.status == PreconditionStatus.ACTIVE and bool(e_entry.value):
                            self.record_preserved_confirmation(
                                precondition_id=e_pid,
                                object_id=e_oid,
                                turn_idx=turn_idx,
                                speaker_id=str(speaker) if speaker else None,
                                resolution=resolution,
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
                evpi=0.0,
                tombstones=tuple(f"{t.key}@{t.object_id}:{t.reason}" for t in self._tombstones),
            )

        policy = self.scenario.get_tool_policy(tool_name)
        if policy is None or not policy.mutating:
            return PreCommitCheckResult(
                admissible=True,
                violation_class=ViolationClass.NONE,
                object_id=tool_name,
                recent_invalidation=recent_inv,
                evpi=0.0,
                tombstones=tuple(f"{t.key}@{t.object_id}:{t.reason}" for t in self._tombstones),
            )

        primary_obj = (
            policy.object_scope.canonical_id(call_args)
            if policy.object_scope is not None
            else tool_name
        )
        tombstone_tags = tuple(f"{t.key}@{t.object_id}:{t.reason}" for t in self._tombstones)

        # 0. Declarative `forbid > allow` rules (`Progent §4.1`) checked FIRST
        for forbid_rule in policy.forbid_rules:
            if forbid_rule.matches_call(call_args):
                evpi_val, dom_cards = self.compute_evpi(
                    tool_name,
                    call_args,
                    preconditions_active=False,
                    has_forbid=True,
                    has_slot_diffs=False,
                )
                return PreCommitCheckResult(
                    admissible=False,
                    violation_class=ViolationClass.POLICY_FORBIDDEN,
                    invalidated_precondition=f"forbid:{forbid_rule.rule_id}",
                    object_id=primary_obj,
                    source_turn_idx=self.last_turn if self.last_turn >= 0 else None,
                    conflicting_source=forbid_rule.rule_id,
                    recent_invalidation=recent_inv,
                    notes=(f"forbid_rule:{forbid_rule.rule_id}",),
                    tombstones=tombstone_tags,
                    forbid_rule_id=forbid_rule.rule_id,
                    forbid_fallback=forbid_rule.fallback,
                    domain_cardinalities=dom_cards,
                    evpi=evpi_val,
                )

        # 1. Check all declared preconditions (disjunctive DependsOn `PreservedConfirmation` honored)
        missing: list[str] = []
        primary_violation: ViolationClass | None = None
        violated_pre: str | None = None
        violated_obj: str | None = None
        violated_turn: int | None = None
        conflicting_source: str | None = None
        stale_card = False
        low_trust_conflict = False
        used_disjunctive = False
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
                # FORGE App. H.3 disjunctive path: preserved confirmation chain at current epoch
                if self.is_disjunctively_eligible(rule.precondition_id, target_obj):
                    used_disjunctive = True
                    notes.append(f"disjunctive_preserved:{rule.precondition_id}")
                    continue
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

            if key in self.preserved_confirmations:
                used_disjunctive = True

        # 2. Check slot bindings against trusted facts using canonical normalization
        slot_map: dict[str, str] = dict(policy.slot_fact_map)
        for rule in policy.preconditions:
            slot_map.update(rule.slot_bindings)

        slot_diffs: list[SlotDiff] = []
        missing_fact_keys: list[str] = []
        for arg_name, fact_key in slot_map.items():
            fact = self._find_fact(fact_key, primary_obj)
            if fact is None:
                missing_fact_keys.append(fact_key)
                continue
            if arg_name not in call_args:
                continue
            proposed_val = call_args[arg_name]
            if not values_canonically_equal(proposed_val, fact, slot_name=arg_name, fact_key=fact_key):
                expected_canon = canonicalize_slot_value(
                    fact.canonical_value if fact.canonical_value is not None else fact.value,
                    slot_name=arg_name,
                    fact_key=fact_key,
                    reference_value=proposed_val,
                )
                # Check if proposed value matches a rejected low-trust hint
                matched_hint = any(
                    values_canonically_equal(proposed_val, val, slot_name=arg_name, fact_key=fact_key)
                    and src == SourceTrust.UNVERIFIED_HINT
                    for val, src, _ in fact.conflicting_low_trust_values
                )
                matched_user_conflict = next(
                    (
                        (val, cturn)
                        for val, src, cturn in reversed(fact.conflicting_low_trust_values)
                        if src == SourceTrust.USER_EXPLICIT
                        and values_canonically_equal(proposed_val, val, slot_name=arg_name, fact_key=fact_key)
                    ),
                    None,
                )
                if matched_hint:
                    low_trust_conflict = True
                    notes.append(f"hint_override:{arg_name}")
                repairable = (
                    policy.allow_auto_repair
                    and fact.source_trust >= policy.min_repair_trust
                    and matched_user_conflict is None
                )
                conflict_turn_idx = matched_user_conflict[1] if matched_user_conflict is not None else fact.source_turn
                slot_diffs.append(
                    SlotDiff(
                        slot_name=arg_name,
                        proposed_value=proposed_val,
                        expected_value=expected_canon,
                        expected_source=fact.source_trust.name,
                        source_turn_idx=conflict_turn_idx,
                        repairable=repairable,
                    )
                )

        # Coupled numeric fee/price safety: if primary slot(s) changed yet another pricing/fee
        # argument on the same call has no verified FactRecord, refuse partial stale-fee auto-repair.
        if slot_diffs:
            unverified_coupled = [
                arg_k
                for arg_k, arg_v in call_args.items()
                if (
                    isinstance(arg_v, (int, float))
                    and not isinstance(arg_v, bool)
                    and re.search(
                        r"(?:fee|price|cost|usd|rub|rate|amount|charge|total|nonfree|baggage|baggages|count|qty|quantity)",
                        arg_k,
                        re.IGNORECASE,
                    )
                    and (
                        arg_k not in slot_map
                        or self._find_fact(slot_map[arg_k], primary_obj) is None
                    )
                )
            ]
            if unverified_coupled:
                for uc in unverified_coupled:
                    notes.append(f"unverified_coupled_slot:{uc}")
                slot_diffs = [
                    SlotDiff(
                        slot_name=d.slot_name,
                        proposed_value=d.proposed_value,
                        expected_value=d.expected_value,
                        expected_source=d.expected_source,
                        source_turn_idx=d.source_turn_idx,
                        repairable=False,
                    )
                    for d in slot_diffs
                ]

        evpi_val, dom_cards = self.compute_evpi(
            tool_name,
            call_args,
            preconditions_active=(primary_violation is None),
            has_forbid=False,
            has_slot_diffs=bool(slot_diffs),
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
                tombstones=tombstone_tags,
                domain_cardinalities=dom_cards,
                evpi=evpi_val,
                disjunctive_eligible=used_disjunctive,
                missing_fact_keys=tuple(missing_fact_keys),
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
                tombstones=tombstone_tags,
                domain_cardinalities=dom_cards,
                evpi=evpi_val,
                disjunctive_eligible=used_disjunctive,
                missing_fact_keys=tuple(missing_fact_keys),
            )

        return PreCommitCheckResult(
            admissible=True,
            violation_class=ViolationClass.NONE,
            object_id=primary_obj,
            recent_invalidation=recent_inv,
            low_trust_conflict=low_trust_conflict,
            notes=tuple(notes),
            tombstones=tombstone_tags,
            domain_cardinalities=dom_cards,
            evpi=evpi_val,
            disjunctive_eligible=used_disjunctive,
            missing_fact_keys=tuple(missing_fact_keys),
        )
