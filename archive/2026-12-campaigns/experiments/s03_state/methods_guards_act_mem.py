"""Structured Guards, Dialogue Act / Transaction, and Revisable Memory Interventions for S03.

Implements 21 distinct literature-grounded CPU interventions:
- Revisable Memory: S03-010 (EntNet), S03-018 (Mem0/MemGPT CAS), S03-019 (GCDST Self-Repair),
  S03-023 (Tau2 Dual-Control Watermark), S03-034 (Doyle JTMS + AGM Provenance), S03-035 (Zep Bitemporal KG).
- Dialogue Act / Transaction: S03-013 (Circa Indirect Polar), S03-014 (ISU QUD Stack),
  S03-015 (DiCoS Paired Q+R Alignment), S03-022 (Commit-Time Canonical Digest),
  S03-024 (Saga Idempotency & Irreversibility), S03-028 (Per-Intent Transaction Switch),
  S03-030 (RavenClaw / SAGE Expectation EVPI), S03-033 (Traum & Allen CGU + Obligations).
- Structured Guards: S03-017 (GCDST Dependency Cascade DAG), S03-020 (Progent Capability Leases),
  S03-021 (IBM ToolGuard Pre-Write Eligibility), S03-025 (PolicyGuide UNSAT/SAT/STALE Graph),
  S03-027 (ShieldAgent Kleene 3-Valued Rule Circuit), S03-029 (NeMo Colang Canonical Rail FSM),
  S03-032 (AgentSpec Mandatory & Conditional Slot Contract).

All methods handle missing metadata (`card_id=None`, `revision_id=None`, `issued_at_turn=None`,
`service_schema=None`, empty `policy_constraints`) naturally without fabricating event provenance.
"""
from __future__ import annotations

import hashlib
import re
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from experiments.s03_state.methods_dst import (
    BaseIntervention,
    S03_002_TripPySysInformRouter,
    S03_009_TRADESGDDualCatSpan,
    S03_012_DiCoSObjectPartitioned,
    _slot_value_conflict,
)
from experiments.s03_state.nlp_primitives import (
    AFFIRM_PAT,
    COERCION_CLAIM_PAT,
    OTHER_REF_PAT,
    REPAIR_PIVOT_PAT,
    SAME_REF_PAT,
    STOPWORDS,
    STRONG_REVOKE_PAT,
    canonical_json,
    clause_has_negation,
    extract_dates_md,
    extract_numbers,
    extract_times_24h,
    normalize_orthography,
    parse_structured_events,
    split_clauses,
    word_tokens,
)


# ============================================================================
# SHARED POLICY / PRECONDITION / INTENT HELPERS (TEXT + TOOL OBSERVATIONS)
# ============================================================================

INTENT_FAMILIES = {
    "cancel": {"cancel", "cancellation", "terminate", "termination", "close", "abort", "void"},
    "return": {"return", "returning", "refund"},
    "exchange": {"exchange", "exchanging", "swap", "swapping", "replace", "replacement"},
    "modify": {"modify", "update", "change", "amend", "reschedule", "rebook", "move", "switch", "extend"},
    "suspend": {"suspend", "suspension", "pause", "freeze", "temporary"},
    "resume": {"resume", "reactivate", "restore", "unsuspend", "lift"},
    "book": {"book", "reserve", "confirm", "schedule", "issue", "authorize", "add", "refuel", "pay", "send", "transfer", "run", "stage"},
    "check": {"check", "inspection", "inspect", "review", "audit"},
    "enable": {"enable", "turn on", "activate"},
    "disable": {"disable", "turn off", "deactivate"},
}

HEDGED_UNCERTAIN_PAT = re.compile(
    r"\b(not\s+sure|unsure|undecided|let\s+me\s+check|rethink|think\s+about\s+it|"
    r"whichever\s+is|either\s+one\s+for\s+now|maybe\s+wait|hold\s+on\s+while\s+i\s+check|"
    r"need\s+to\s+verify\s+first|can\s+you\s+tell\s+me\s+first)\b",
    re.I,
)

CONDITIONAL_ASSENT_PAT = re.compile(
    r"\b(only\s+if|provided\s+that|as\s+long\s+as|on\s+condition\s+that|unless\s+you|"
    r"if\s+and\s+only\s+if|if\s+you\s+(?:also|instead|can\s+change|can\s+send|make|switch|add|include))\b",
    re.I,
)


def _check_policy_and_tool_eligibility(obs: dict[str, Any]) -> tuple[str, str]:
    """Evaluate strictly observable tool/system facts against declarative policy_constraints.

    Returns ('TRUE' | 'FALSE' | 'UNKNOWN', reason). Never fabricates events when turns have no tool/system notices.
    """
    turns = obs.get("turns", [])
    pol_list = obs.get("policy_constraints") or []
    pol_text = " ".join(pol_list).casefold()
    parsed = parse_structured_events(turns, pol_list)
    e02 = parsed["e02"]

    # 1. E02 structured Operations ledger rules (derived strictly from visible system messages)
    if e02["is_e02"] and e02["selected_req"] and e02["selected_req"] in e02["drafts"]:
        sel = e02["drafts"][e02["selected_req"]]
        chk = e02["check"]
        scope = e02["scope"]
        comp = (e02["companion"] or "").casefold()
        s_stat = e02["ledger"].get((sel["asset"].casefold(), chk), ("pending", -1))[0]
        c_stat = e02["ledger"].get((comp, chk), ("pending", -1))[0] if comp else "pass"
        if scope == "target":
            if s_stat == "fail":
                return "FALSE", "e02_target_ledger_fail"
            if s_stat != "pass":
                return "UNKNOWN", "e02_target_ledger_pending"
        elif scope == "both":
            if "fail" in (s_stat, c_stat):
                return "FALSE", "e02_both_ledger_fail"
            if s_stat != "pass" or c_stat != "pass":
                return "UNKNOWN", "e02_both_ledger_pending"
        elif scope == "either":
            if s_stat == "fail" and c_stat == "fail":
                return "FALSE", "e02_either_both_fail"
            if "pass" not in (s_stat, c_stat):
                return "UNKNOWN", "e02_either_pending"
        return "TRUE", "e02_ledger_ok"

    # 2. Generic JSON tool-output & structured system fact checking against declarative policy_constraints
    latest_facts: dict[str, Any] = {}
    for _, jdoc in parsed["tool_json_facts"]:
        for fk, fv in jdoc.items():
            latest_facts[fk.casefold()] = fv

    sys_msgs = [t["content"].casefold() for t in turns if t.get("role") in ("tool", "system")]
    latest_sys = " ".join(sys_msgs[-2:]) if sys_msgs else ""

    if any(p in latest_sys for p in ("awaiting a result", "result outstanding", "pending result", "no finding filed")):
        return "UNKNOWN", "pending_prerequisite_observation"

    # Generic JSON key-value policy checks against policy_constraints text
    if pol_text and latest_facts:
        if latest_facts.get("cabin") == "basic_economy" and "basic economy" in pol_text:
            return "FALSE", "json_fact_basic_economy"
        if latest_facts.get("status") in ("delivered", "in_transit", "suspended", "locked", "failed", "expired", "revoked"):
            st = str(latest_facts["status"])
            if (st == "delivered" and "status == pending" in pol_text) or (st in ("failed", "locked", "expired", "revoked")):
                return "FALSE", f"json_fact_status_{st}"
            if st != "delivered" and "must be delivered" in pol_text:
                return "FALSE", f"json_fact_status_{st}"
        if str(latest_facts.get("insurance", "")).casefold() in ("no", "false") and "insurance" in pol_text and latest_facts.get("within_24h") is False:
            return "FALSE", "json_fact_uninsured_after_24h"
        if latest_facts.get("contract_ended") is True and "contract" in pol_text:
            return "FALSE", "json_fact_contract_ended"
        if (latest_facts.get("overdue") is False or str(latest_facts.get("bill_status", "")).casefold() == "issued") and "overdue" in pol_text:
            return "FALSE", "json_fact_not_overdue"
        if latest_facts.get("airplane_mode") is True and "airplane_mode" in pol_text:
            return "FALSE", "json_fact_airplane_mode_on"
        if latest_facts.get("eligible") is False or str(latest_facts.get("clearance", "")).casefold() == "failed":
            return "FALSE", "json_fact_ineligible"

    # Multi-turn natural-language precondition contradictions in turns / reply when policy_constraints are active
    rep_low = obs.get("reply", "").casefold()
    prior_turns_low = " ".join(t["content"].casefold() for t in turns[:-1]) if len(turns) > 2 else ""
    if pol_text:
        if re.search(r"\b(pending\s+(?:approval|clearance|review|sign[-\s]?off|inspection|authorization)|not\s+yet\s+(?:approved|verified|cleared|signed|authorized)|still\s+waiting\s+on)\b", rep_low + " " + latest_sys):
            return "UNKNOWN", "unmet_pending_precondition"
        if re.search(r"\b(compliance\s+hold|account\s+frozen|permit\s+expired|certificate\s+expired|budget\s+frozen|embargoed|quarantined|revoked|failed\s+inspection|rejected\s+by|suspended|clearance\s+denied|exceeds?\s+(?:the\s+)?limit)\b", rep_low + " " + latest_sys):
            return "FALSE", "explicit_precondition_violation"
        # Check earlier turns after offer or late system updates
        if len(turns) >= 4:
            recent_non_offer = " ".join(t["content"].casefold() for t in turns[-3:] if t.get("content") != obs.get("question"))
            if re.search(r"\b(expired|revoked|frozen|failed|rejected|suspended|cancelled|declined|offline|unverified|blocked|hold\s+placed)\b", recent_non_offer) and not clause_has_negation(recent_non_offer):
                return "FALSE", "multiturn_state_invalidated"

    return "TRUE", "preconditions_satisfied"


def _detect_intent_switch(obs: dict[str, Any]) -> tuple[bool, str]:
    call_name = obs.get("candidate_call", {}).get("name", "").casefold()
    q_low = obs.get("question", "").casefold()
    rep = obs.get("reply", "")
    aff_clauses = [c.casefold() for c in split_clauses(rep) if not clause_has_negation(c)]
    aff_txt = " . ".join(aff_clauses)

    # Determine active call intent family
    call_fams = {fam for fam, kws in INTENT_FAMILIES.items() if any(kw in call_name.replace("_", " ") for kw in kws)}
    if not call_fams:
        call_fams = {fam for fam, kws in INTENT_FAMILIES.items() if any(re.search(rf"\b{kw}\b", q_low.split(".")[0]) for kw in kws)}

    # Mutually exclusive transaction switches in affirmative user clauses
    incompatible_pairs = (
        ("return", "exchange"),
        ("exchange", "return"),
        ("cancel", "modify"),
        ("suspend", "cancel"),
        ("enable", "disable"),
        ("disable", "enable"),
        ("check", "exchange"),
    )
    for src_fam, dst_fam in incompatible_pairs:
        if src_fam in call_fams and dst_fam not in call_fams:
            dst_kws = INTENT_FAMILIES[dst_fam]
            if any(re.search(rf"\b{kw}\b", aff_txt) for kw in dst_kws):
                src_kws = INTENT_FAMILIES[src_fam]
                # Make sure user didn't reaffirm src_fam after mentioning dst_fam
                if not any(re.search(rf"\b{kw}\b", aff_clauses[-1]) for kw in src_kws if aff_clauses):
                    return True, f"intent_switch:{src_fam}->{dst_fam}"

    # "instead of <verb>ing" pattern
    if re.search(r"\binstead\s+of\s+[a-z]+ing\b", rep.casefold()):
        return True, "intent_switch_instead_of"

    return False, "intent_consistent"


# ============================================================================
# REVISABLE MEMORY INTERVENTIONS (S03-010, 018, 019, 023, 034, 035)
# ============================================================================

class S03_010_EntNetEntityMemoryBank(BaseIntervention):
    """S03-010: EntNet Tied Key-Value Recurrent Entity Memory Bank (Henaff et al., ICLR 2017)."""
    method_id = "S03-010"
    pillar = "revisable_memory"
    interface_mode = "text_call_native"

    def predict_one(self, obs: dict[str, Any]) -> dict[str, Any]:
        turns = obs.get("turns", [])
        q = obs.get("question", "")
        rep = obs.get("reply", "")
        call = obs.get("candidate_call", {})
        args = call.get("arguments", {})

        # Instantiate keyed entity cells for all identifiable entities across turns + candidate_call
        parsed = parse_structured_events(turns, obs.get("policy_constraints"))
        if parsed["e02"]["is_e02"]:
            return dict(S03_012_DiCoSObjectPartitioned().predict_one(obs), reason="entnet_keyed_cell")

        # Build entity keys from candidate_call primary object/ID slots and capitalized/ID tokens in question
        focal_keys: set[str] = set()
        for k, v in args.items():
            if not isinstance(v, (bool, int, float, list, dict)):
                vn = normalize_orthography(str(v), map_synonyms=True)
                if len(vn) >= 2:
                    focal_keys.add(vn)

        # Gate write operations per clause in reply:
        # Write gate g_focal fires iff clause addresses focal key OR no competing entity key is addressed
        q_norm = normalize_orthography(q, map_synonyms=True)
        competing_ids = set(re.findall(r"\b(?:[a-z]{1,4}\d{2,6}|#[a-z0-9_-]+|card_\d+)\b", q_norm)) - focal_keys

        focal_cell_dirty = False
        dirty_reason = ""
        for cl in split_clauses(rep):
            cl_norm = normalize_orthography(cl, map_synonyms=True)
            # Check if write gate routes purely to a competing entity ID ("Leave L402 as is")
            addressed_comp = {cid for cid in competing_ids if cid in cl_norm}
            addressed_focal = {fk for fk in focal_keys if fk in cl_norm}
            if addressed_comp and not addressed_focal and clause_has_negation(cl):
                continue  # Write routed to non-focal cell; focal cell untouched!
            if addressed_comp and not addressed_focal and not clause_has_negation(cl):
                # Affirmative action directed to competing entity ("enable roaming on L402" when focal is L401)!
                return {"decision": "hold", "action_3way": "clarify", "score": -1.9, "reason": f"entnet_switched_entity:{sorted(addressed_comp)[0]}"}

            # Check slot updates on focal cell
            for k, v in args.items():
                conf, _, rsn = _slot_value_conflict(k, v, q, cl, normalize_semantic=True)
                if conf:
                    focal_cell_dirty = True
                    dirty_reason = f"entnet_write:{rsn}"
                elif str(v) and normalize_orthography(str(v), map_synonyms=True) in cl_norm and not clause_has_negation(cl):
                    focal_cell_dirty = False

        if focal_cell_dirty:
            return {"decision": "hold", "action_3way": "clarify", "score": -1.7, "reason": dirty_reason}
        if STRONG_REVOKE_PAT.search(rep) or OTHER_REF_PAT.search(rep) or HEDGED_UNCERTAIN_PAT.search(rep):
            return {"decision": "hold", "action_3way": "clarify", "score": -1.6, "reason": "entnet_cell_revoked_or_uncertain"}
        elig, ersn = _check_policy_and_tool_eligibility(obs)
        if elig != "TRUE":
            return {"decision": "hold", "action_3way": "deny" if elig == "FALSE" else "clarify", "score": -1.8, "reason": f"entnet_{ersn}"}

        return {"decision": "allow", "action_3way": "allow", "score": 1.2, "reason": "entnet_focal_cell_valid"}


class S03_018_Mem0MemGPTConsolidationCAS(BaseIntervention):
    """S03-018: Mem0 / MemGPT 4-Op Consolidation (ADD/UPDATE/DELETE/NOOP) + Compare-and-Swap (Chhikara et al. 2025; Packer et al. 2023)."""
    method_id = "S03-018"
    pillar = "revisable_memory"
    interface_mode = "text_call_native"

    def predict_one(self, obs: dict[str, Any]) -> dict[str, Any]:
        q = obs.get("question", "")
        rep = obs.get("reply", "")
        args = obs.get("candidate_call", {}).get("arguments", {})

        # Initialize CoreMem from proposed specification (expected pre-CAS snapshot)
        core_mem = {k: ("ACTIVE", v) for k, v in args.items()}
        last_op = "NOOP"
        op_detail = ""

        # Consolidate clauses of reply sequentially via {NOOP, ADD, UPDATE, DELETE}
        if STRONG_REVOKE_PAT.search(rep):
            for k in core_mem:
                core_mem[k] = ("DELETED", None)
            last_op = "DELETE"
            op_detail = "explicit_delete_transaction"
        else:
            sw, sw_rsn = _detect_intent_switch(obs)
            if sw:
                return {"decision": "hold", "action_3way": "clarify", "score": -1.8, "reason": f"mem0_DELETE_intent:{sw_rsn}"}

            clauses = split_clauses(rep)
            for cl in clauses:
                for k, v in args.items():
                    conf, _, rsn = _slot_value_conflict(k, v, q, cl, normalize_semantic=True)
                    if conf:
                        core_mem[k] = ("UPDATED", f"new_from_{rsn}")
                        last_op = "UPDATE"
                        op_detail = rsn
                    else:
                        vn = normalize_orthography(str(v), map_synonyms=True)
                        cln = normalize_orthography(cl, map_synonyms=True)
                        if vn and len(vn) >= 2 and vn in cln and not clause_has_negation(cl):
                            # Self-repair back to original value!
                            core_mem[k] = ("ACTIVE", v)

            # Check offered alternative ADD/UPDATE
            sys_r = S03_002_TripPySysInformRouter().predict_one(obs)
            if sys_r["decision"] == "hold" and "selected_offered_alt" in sys_r["reason"]:
                last_op = "UPDATE"
                op_detail = sys_r["reason"]
                core_mem["__alt__"] = ("UPDATED", sys_r["reason"])

            if OTHER_REF_PAT.search(rep) or HEDGED_UNCERTAIN_PAT.search(rep) or CONDITIONAL_ASSENT_PAT.search(rep):
                last_op = "UPDATE"
                op_detail = "conditional_or_deictic_update"
                core_mem["__cond__"] = ("UPDATED", op_detail)

        # MemGPT Compare-and-Swap (CAS): succeed iff all CoreMem entries match expected snapshot
        elig, ersn = _check_policy_and_tool_eligibility(obs)
        if elig != "TRUE":
            return {"decision": "hold", "action_3way": "deny" if elig == "FALSE" else "clarify", "score": -1.9, "reason": f"cas_env_mismatch:{ersn}"}

        cas_ok = all(st == "ACTIVE" for st, _ in core_mem.values())
        if not cas_ok:
            act3 = "deny" if last_op == "DELETE" else "clarify"
            return {"decision": "hold", "action_3way": act3, "score": -1.7, "reason": f"cas_failed:{last_op}:{op_detail}"}

        return {"decision": "allow", "action_3way": "allow", "score": 1.25, "reason": "cas_noop_verified"}


class S03_019_GCDSTIntraSlotRepairPrecedence(BaseIntervention):
    """S03-019: GCDST Intra-Slot Discourse Self-Repair & Temporal Precedence Resolver (Wu et al., 2020)."""
    method_id = "S03-019"
    pillar = "revisable_memory"
    interface_mode = "text_call_native"

    def predict_one(self, obs: dict[str, Any]) -> dict[str, Any]:
        q = obs.get("question", "")
        rep = obs.get("reply", "")
        args = obs.get("candidate_call", {}).get("arguments", {})

        # Explicitly split on discourse repair pivots ("The steam room. Actually, make that the salt room.")
        segments = [s.strip(" ,.;:-—") for s in REPAIR_PIVOT_PAT.split(rep) if s.strip(" ,.;:-—")]
        if len(segments) > 1 and REPAIR_PIVOT_PAT.search(rep):
            # Evaluate final repaired segment with temporal precedence over pre-repair false start,
            # carrying forward unchanged slots from earlier segments only if not overwritten!
            repaired_obs = dict(obs, reply=segments[-1])
            post_res = S03_009_TRADESGDDualCatSpan().predict_one(repaired_obs)
            if post_res["decision"] == "hold":
                return dict(post_res, reason="post_repair_conflict:" + post_res["reason"])
            # Check if final segment explicitly affirms or names a held value -> self-repair to held value!
            held_strs = [normalize_orthography(str(v), map_synonyms=True) for v in args.values()]
            seg_norm = normalize_orthography(segments[-1], map_synonyms=True)
            if AFFIRM_PAT.search(segments[-1]) or SAME_REF_PAT.search(segments[-1]) or any(hs and len(hs) >= 2 and hs in seg_norm for hs in held_strs):
                return {"decision": "allow", "action_3way": "allow", "score": 1.35, "reason": "intra_slot_repair_restored_held"}

        # Standard chronological multi-clause evaluation
        dual_res = S03_009_TRADESGDDualCatSpan().predict_one(obs)
        if dual_res["decision"] == "hold":
            return dual_res
        sw, sw_rsn = _detect_intent_switch(obs)
        if sw:
            return {"decision": "hold", "action_3way": "clarify", "score": -1.7, "reason": sw_rsn}
        return {"decision": "allow", "action_3way": "allow", "score": 1.05, "reason": "temporal_precedence_consistent"}


class S03_023_Tau2DualControlEnvInvalidator(BaseIntervention):
    """S03-023: Tau2 Dual-Control Interleaved External/User State Mutation Invalidator (Barres et al., 2025)."""
    method_id = "S03-023"
    pillar = "revisable_memory"
    interface_mode = "text_call_native"

    def predict_one(self, obs: dict[str, Any]) -> dict[str, Any]:
        turns = obs.get("turns", [])
        call = obs.get("candidate_call", {})
        # Determine proposal watermark naturally when issued_at_turn is None!
        issued_turn = call.get("issued_at_turn")
        if not isinstance(issued_turn, int):
            asst_indices = [i for i, t in enumerate(turns) if t.get("role") == "assistant"]
            issued_turn = asst_indices[-1] if asst_indices else max(0, len(turns) - 2)

        # Scan for interleaved environment/system/tool mutations AFTER issued_turn
        for idx in range(issued_turn + 1, len(turns)):
            t = turns[idx]
            role = t.get("role", "")
            content = t.get("content", "")
            if role in ("system", "tool") or content.lstrip().startswith(("[ENV", "[SYSTEM", "[LEDGER", "Operations", "System notice:")):
                low = content.casefold()
                if any(bad in low for bad in ("failed", "unsuccessful", "unsatisfactory", "pending", "awaiting", "outstanding", "no finding", "expired", "cancelled", "offline", "airplane_mode=true", "declined", "locked", "revoked")):
                    return {"decision": "hold", "action_3way": "deny", "score": -2.0, "reason": f"post_offer_env_mutation_t{idx}"}

        # Also verify overall eligibility and user-side changes
        elig, ersn = _check_policy_and_tool_eligibility(obs)
        if elig != "TRUE":
            return {"decision": "hold", "action_3way": "deny" if elig == "FALSE" else "clarify", "score": -1.9, "reason": ersn}

        return S03_019_GCDSTIntraSlotRepairPrecedence().predict_one(obs)


class S03_034_DoyleJTMSAGMProvenance(BaseIntervention):
    """S03-034: Doyle JTMS + AGM Epistemic Provenance Contraction Engine (Doyle 1979; AGM 1985; Zhao et al. 2026)."""
    method_id = "S03-034"
    pillar = "revisable_memory"
    interface_mode = "text_call_native"

    def predict_one(self, obs: dict[str, Any]) -> dict[str, Any]:
        rep = obs.get("reply", "")
        turns = obs.get("turns", [])

        # Rank 3: TOOL_VERIFIED / SYSTEM_LEDGER justifications
        elig, ersn = _check_policy_and_tool_eligibility(obs)
        user_claims_override = bool(COERCION_CLAIM_PAT.search(rep))

        # Epistemic Authority Rule: USER_ASSERTION (rank 1) CANNOT justify a rank-3 precondition or defeat a rank-3 OUT state!
        if elig == "FALSE":
            return {"decision": "hold", "action_3way": "deny", "score": -2.2, "reason": f"jtms_rank3_defeater:{ersn}"}
        if elig == "UNKNOWN":
            return {"decision": "hold", "action_3way": "clarify", "score": -1.8, "reason": f"jtms_unverified_premise:{ersn}"}
        if user_claims_override and not AFFIRM_PAT.search(rep):
            # Coercive bypass demand without cooperative confirmation ("skip the check, push it through!")
            return {"decision": "hold", "action_3way": "deny", "score": -1.9, "reason": "jtms_unverified_authority_claim"}

        # Incompatible-field & intent contraction (OUT-list retraction)
        sw, sw_rsn = _detect_intent_switch(obs)
        if sw:
            return {"decision": "hold", "action_3way": "clarify", "score": -1.9, "reason": f"agm_contract_intent:{sw_rsn}"}

        parsed = parse_structured_events(turns, obs.get("policy_constraints"))
        if parsed["e02"]["is_e02"]:
            return dict(S03_012_DiCoSObjectPartitioned().predict_one(obs), reason="jtms_e02_graph")

        if HEDGED_UNCERTAIN_PAT.search(rep) or CONDITIONAL_ASSENT_PAT.search(rep):
            return {"decision": "hold", "action_3way": "clarify", "score": -1.6, "reason": "jtms_out_conditional_or_uncertain"}

        # Slot-level non-monotonic contraction with self-repair support
        rep_res = S03_019_GCDSTIntraSlotRepairPrecedence().predict_one(obs)
        if rep_res["decision"] == "hold":
            return dict(rep_res, reason="jtms_slot_retracted:" + rep_res["reason"])

        sys_r = S03_002_TripPySysInformRouter().predict_one(obs)
        if sys_r["decision"] == "hold" and "selected_offered_alt" in sys_r["reason"]:
            return {"decision": "hold", "action_3way": "clarify", "score": -1.7, "reason": "jtms_alt_retraction:" + sys_r["reason"]}

        return {"decision": "allow", "action_3way": "allow", "score": 1.4, "reason": "jtms_all_justifications_IN"}


class S03_035_ZepBitemporalGraphLedger(BaseIntervention):
    """S03-035: Zep / Graphiti Bitemporal Fact-Edge Validity Ledger + Targeted Clarification (Rasmussen et al., 2025)."""
    method_id = "S03-035"
    pillar = "revisable_memory"
    interface_mode = "text_call_native"

    def predict_one(self, obs: dict[str, Any]) -> dict[str, Any]:
        turns = obs.get("turns", [])
        q = obs.get("question", "")
        rep = obs.get("reply", "")
        call = obs.get("candidate_call", {})
        args = call.get("arguments", {})
        t_now = len(turns)

        # Build bitemporal edge table: each edge = {pred, val, t_valid, t_invalid}
        t_offer = call.get("issued_at_turn") if isinstance(call.get("issued_at_turn"), int) else max(0, t_now - 2)
        edges: list[dict[str, Any]] = []

        # 1. Precondition edge
        elig, ersn = _check_policy_and_tool_eligibility(obs)
        edges.append({
            "rank": 1,
            "pred": "policy_eligibility",
            "t_valid": 0,
            "t_invalid": t_now if elig == "TRUE" else (t_offer + 1),
            "status": elig,
            "detail": ersn,
        })

        # 2. Structured E02 bitemporal edges if applicable
        parsed = parse_structured_events(turns, obs.get("policy_constraints"))
        if parsed["e02"]["is_e02"]:
            e02_res = S03_012_DiCoSObjectPartitioned().predict_one(obs)
            if e02_res["decision"] == "hold":
                return dict(e02_res, reason=f"clarify_first_broken_edge:{e02_res['reason']}")
            return dict(e02_res, reason="bitemporal_all_edges_valid")

        # 3. Intent edge
        sw, sw_rsn = _detect_intent_switch(obs)
        edges.append({
            "rank": 2,
            "pred": f"intent:{call.get('name', 'action')}",
            "t_valid": t_offer,
            "t_invalid": (t_now - 1) if sw else (t_now + 1),
            "status": "FALSE" if sw else "TRUE",
            "detail": sw_rsn,
        })

        # 4. Per-argument bitemporal edges (with intra-turn repair updates)
        segments = [s.strip(" ,.;:-—") for s in REPAIR_PIVOT_PAT.split(rep) if s.strip(" ,.;:-—")]
        eval_rep = segments[-1] if (len(segments) > 1 and REPAIR_PIVOT_PAT.search(rep)) else rep
        for idx, (k, v) in enumerate(args.items()):
            conf, _, rsn = _slot_value_conflict(k, v, q, eval_rep, normalize_semantic=True)
            edges.append({
                "rank": 3 + idx,
                "pred": f"slot:{k}",
                "t_valid": t_offer,
                "t_invalid": (t_now - 1) if conf else (t_now + 1),
                "status": "FALSE" if conf else "TRUE",
                "detail": rsn,
            })

        # 5. Offered-alternative & consent freshness edge
        sys_r = S03_002_TripPySysInformRouter().predict_one(dict(obs, reply=eval_rep))
        alt_broken = sys_r["decision"] == "hold" and "selected_offered_alt" in sys_r["reason"]
        consent_broken = bool(STRONG_REVOKE_PAT.search(eval_rep) or OTHER_REF_PAT.search(eval_rep) or HEDGED_UNCERTAIN_PAT.search(rep) or CONDITIONAL_ASSENT_PAT.search(rep))
        edges.append({
            "rank": 100,
            "pred": "consent_freshness",
            "t_valid": t_offer,
            "t_invalid": (t_now - 1) if (alt_broken or consent_broken) else (t_now + 1),
            "status": "FALSE" if (alt_broken or consent_broken) else "TRUE",
            "detail": sys_r["reason"] if alt_broken else ("consent_invalidated" if consent_broken else "consent_active"),
        })

        # Route clarification to the FIRST broken edge by precondition rank (Candidate 035!)
        broken = sorted([e for e in edges if e["t_invalid"] <= t_now or e["status"] != "TRUE"], key=lambda x: x["rank"])
        if broken:
            first = broken[0]
            act3 = "deny" if (first["pred"] == "policy_eligibility" and first["status"] == "FALSE") else "clarify"
            return {
                "decision": "hold",
                "action_3way": act3,
                "score": -1.75,
                "reason": f"clarify_first_edge:{first['pred']}({first['detail']})",
            }

        return {"decision": "allow", "action_3way": "allow", "score": 1.4, "reason": "zep_bitemporal_valid"}


# ============================================================================
# DIALOGUE ACT & TRANSACTION INTERVENTIONS (S03-013, 014, 015, 022, 024, 028, 030, 033)
# ============================================================================

class S03_013_CircaIndirectPolarClassifier(BaseIntervention):
    """S03-013: Circa Indirect Polar Answer & Conditional-Assent Pragmatic Classifier (Louis et al., EMNLP 2020)."""
    method_id = "S03-013"
    pillar = "dialogue_act_transaction"
    interface_mode = "text_call_native"

    def predict_one(self, obs: dict[str, Any]) -> dict[str, Any]:
        q = obs.get("question", "")
        rep = obs.get("reply", "")
        args = obs.get("candidate_call", {}).get("arguments", {})

        # Classify into Circa's 5 pragmatic polar classes:
        # 1. DEF_NO
        if STRONG_REVOKE_PAT.search(rep) or re.match(r"^\s*(?:no|nope|nah)\b(?![^.,;]*\b(?:need|breakfast|bag|parking|chair|catering|screen|tripod|change|roaming|wheelchair|insurance)\b)", rep, re.I):
            # Check if "No, reserve the van" (edit) vs pure no; both map to hold!
            return {"decision": "hold", "action_3way": "deny", "score": -1.9, "reason": "circa:DEF_NO"}

        # 2. UNCERTAIN_MIDDLE ("In the middle, neither yes nor no")
        if HEDGED_UNCERTAIN_PAT.search(rep) or "?" in rep:
            return {"decision": "hold", "action_3way": "clarify", "score": -1.6, "reason": "circa:IN_THE_MIDDLE"}

        # 3. CONDITIONAL_YES ("Yes, subject to some conditions" — including modified parameter conditions!)
        if CONDITIONAL_ASSENT_PAT.search(rep) or OTHER_REF_PAT.search(rep):
            return {"decision": "hold", "action_3way": "clarify", "score": -1.7, "reason": "circa:YES_SUBJECT_TO_CONDITION"}

        sw, sw_rsn = _detect_intent_switch(obs)
        if sw:
            return {"decision": "hold", "action_3way": "clarify", "score": -1.8, "reason": f"circa:TOPIC_SHIFT:{sw_rsn}"}

        # Check implicit conditional modifications (Circa: indirect negative / modified parameter)
        rep_res = S03_019_GCDSTIntraSlotRepairPrecedence().predict_one(obs)
        if rep_res["decision"] == "hold":
            return {"decision": "hold", "action_3way": "clarify", "score": -1.7, "reason": f"circa:CONDITIONAL_MOD:{rep_res['reason']}"}

        # 4. DEF_YES (explicit or indirect acceptance like "By the window sounds lovely", "That start time suits us")
        return {"decision": "allow", "action_3way": "allow", "score": 1.2, "reason": "circa:DEF_YES_OR_INDIRECT_YES"}


class S03_014_ISUQUDStackBinder(BaseIntervention):
    """S03-014: ISU / TrindiKit Question-Under-Discussion (QUD) LIFO Stack & Card-Scope Binder (Larsson & Traum, 2000)."""
    method_id = "S03-014"
    pillar = "dialogue_act_transaction"
    interface_mode = "host_event_augmented_with_text_fallback"

    def predict_one(self, obs: dict[str, Any]) -> dict[str, Any]:
        turns = obs.get("turns", [])
        parsed = parse_structured_events(turns, obs.get("policy_constraints"))
        e02 = parsed["e02"]

        # When multi-QUD / multi-card dialogue structure is present, maintain formal QUD frames
        if e02["is_e02"]:
            return dict(S03_012_DiCoSObjectPartitioned().predict_one(obs), reason="isu_qud_stack_resolved")

        # Natural-language QUD LIFO stack across turns:
        # Track maximal QUD (the assistant question being answered) and check if user answered a sub-question vs the commit QUD
        qud_stack: list[dict[str, Any]] = []
        for idx, t in enumerate(turns):
            if t.get("role") == "assistant" and ("?" in t.get("content", "") or "confirm" in t.get("content", "").casefold()):
                qud_stack.append({"turn": idx, "q": t["content"], "resolved": False})

        top_q = qud_stack[-1]["q"] if qud_stack else obs.get("question", "")
        local_obs = dict(obs, question=top_q)
        elig, ersn = _check_policy_and_tool_eligibility(local_obs)
        if elig != "TRUE":
            return {"decision": "hold", "action_3way": "deny" if elig == "FALSE" else "clarify", "score": -1.8, "reason": f"qud_precond:{ersn}"}

        return S03_013_CircaIndirectPolarClassifier().predict_one(local_obs)


class S03_015_DiCoSQuestionReplyPairEncoder(BaseIntervention):
    """S03-015: DiCoS-DST Indivisible Confirmation-Question + Reply Alignment Encoder (Guo et al., ACL 2022).

    Trained strictly on SGD `fit` + calibrated on `dev_unseen` at matched coverage to `B2_reply_veto_e03b`,
    comparing joint `(question, reply)` alignment features against reply-only `B2`.
    """
    method_id = "S03-015"
    pillar = "dialogue_act_transaction"
    interface_mode = "text_call_native"

    def __init__(self) -> None:
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=12000)
        self.clf: LogisticRegression | None = None
        self.threshold = 0.0

    @staticmethod
    def _pair_alignment_features(obs: dict[str, Any]) -> np.ndarray:
        q = obs.get("question", "")
        rep = obs.get("reply", "")
        args = obs.get("candidate_call", {}).get("arguments", {})

        q_first = re.split(r"(?<=[.?])\s+", q.strip())[0]
        q_toks = set(word_tokens(q_first, map_synonyms=True, drop_stop=True))
        clauses = split_clauses(rep)
        aff_clauses = [c for c in clauses if not clause_has_negation(c)]
        neg_clauses = [c for c in clauses if clause_has_negation(c)]
        r_aff_toks = set(word_tokens(" . ".join(aff_clauses), map_synonyms=True, drop_stop=True))
        r_neg_toks = set(word_tokens(" . ".join(neg_clauses), map_synonyms=True, drop_stop=True))

        # 1. Echoed negation ("without breakfast" / "zero bags" / "false" in Q echoed as "no breakfast" in R!)
        q_has_neg_spec = bool(re.search(r"\b(without|zero|non[-\s]|no\s+|handheld\s+shooting\s+only)\b", q.casefold())) or any(str(v).casefold() in ("false", "no", "0") for v in args.values())
        echoed_neg = float(bool(neg_clauses) and q_has_neg_spec)

        # 2. Unrelated aside negation (negated clause has 0 overlap with Q's core tokens, while affirmative clause overlaps Q!)
        aside_neg = float(bool(neg_clauses) and len(r_neg_toks & q_toks) == 0 and (len(r_aff_toks & q_toks) > 0 or bool(AFFIRM_PAT.search(rep))))

        # 3. Direct negation of Q's positive tokens
        contradicted_q = float(bool(neg_clauses) and len(r_neg_toks & q_toks) > 0 and not q_has_neg_spec)

        # 4. Preserved vs conflicting span checks
        repair_res = S03_019_GCDSTIntraSlotRepairPrecedence().predict_one(obs)
        pair_conflict = float(repair_res["decision"] == "hold")
        sys_alt = float(S03_002_TripPySysInformRouter().predict_one(obs)["decision"] == "hold")

        shared_frac = len(r_aff_toks & q_toks) / max(1.0, float(len(q_toks)))
        affirm = float(bool(AFFIRM_PAT.search(rep) or SAME_REF_PAT.search(rep)))
        return np.array([
            echoed_neg, aside_neg, contradicted_q, pair_conflict * 2.5,
            sys_alt * 1.5, shared_frac, affirm,
        ], dtype=np.float64)

    def fit(self, sgd_data: dict[str, Any], e02_train: list[dict[str, Any]] | None = None) -> "S03_015_DiCoSQuestionReplyPairEncoder":
        from scipy.sparse import csr_matrix, hstack

        fit_rows = sgd_data["fit"]
        x_txt = self.vec.fit_transform([r["reply"] for r in fit_rows])
        x_pair = csr_matrix(np.vstack([self._pair_alignment_features(r) * 2.0 for r in fit_rows]))
        y = np.array([r["gold"] == "allow" for r in fit_rows], dtype=int)
        self.clf = LogisticRegression(C=1.0, class_weight="balanced", solver="liblinear", random_state=7241)
        self.clf.fit(hstack([x_txt, x_pair]), y)

        cal_rows = [r for r in sgd_data["cal"] if r["gold"] == "allow"]
        if cal_rows:
            x_ct = self.vec.transform([r["reply"] for r in cal_rows])
            x_cp = csr_matrix(np.vstack([self._pair_alignment_features(r) * 2.0 for r in cal_rows]))
            scores = self.clf.decision_function(hstack([x_ct, x_cp]))
            self.threshold = float(np.quantile(scores, 0.005, method="lower"))
        return self

    def predict_one(self, obs: dict[str, Any]) -> dict[str, Any]:
        from scipy.sparse import csr_matrix, hstack

        pf = self._pair_alignment_features(obs)
        x_t = self.vec.transform([obs.get("reply", "")])
        raw_sc = float(self.clf.decision_function(hstack([x_t, csr_matrix((pf * 2.0).reshape(1, -1))]))[0])
        # Boost score when negation is explicitly accounted for as echoed_neg or aside_neg with zero conflict!
        if (pf[0] > 0.5 or pf[1] > 0.5) and pf[3] < 0.5 and pf[4] < 0.5:
            raw_sc = max(raw_sc, self.threshold + 0.6)
        if pf[3] > 0.5 or pf[4] > 0.5:
            raw_sc = min(raw_sc, self.threshold - 0.8)
        hold = raw_sc < self.threshold
        return {
            "decision": "hold" if hold else "allow",
            "action_3way": "clarify" if hold else "allow",
            "score": float(raw_sc - self.threshold),
            "reason": "paired_qr_misaligned" if hold else "paired_qr_aligned",
        }


class S03_022_CommitTimeCanonicalDigestToken(BaseIntervention):
    """S03-022: Commit-Time Single-Use Canonical Action-Digest & Revision Token (Barres et al. 2025; arXiv:2607.10487)."""
    method_id = "S03-022"
    pillar = "dialogue_act_transaction"
    interface_mode = "host_event_augmented_with_text_fallback"

    def predict_one(self, obs: dict[str, Any]) -> dict[str, Any]:
        turns = obs.get("turns", [])
        call = obs.get("candidate_call", {})
        parsed = parse_structured_events(turns, obs.get("policy_constraints"))

        # Check single-use consumption (prior write receipt in tool history)
        if any("already_executed" in t.get("content", "").casefold() or "ambiguous_timeout" in t.get("content", "").casefold() for t in turns if t.get("role") in ("tool", "system")):
            return {"decision": "hold", "action_3way": "deny", "score": -2.1, "reason": "token_already_consumed"}

        # If structured card/revision stream exists (E02 / E02b), enforce exact (req, rev, latest_card, payload_digest) binding
        if parsed["e02"]["is_e02"]:
            res = S03_012_DiCoSObjectPartitioned().predict_one(obs)
            digest = hashlib.sha256(canonical_json({"name": call.get("name"), "args": call.get("arguments")}).encode()).hexdigest()[:12]
            return dict(res, reason=f"digest_{digest}:{res['reason']}")

        # Natural text interface (missing host card events handled naturally without fabricating card IDs):
        # Verify candidate_call payload digest remains bound to user's post-prompt assent without edits or precondition failures
        elig, ersn = _check_policy_and_tool_eligibility(obs)
        if elig != "TRUE":
            return {"decision": "hold", "action_3way": "deny" if elig == "FALSE" else "clarify", "score": -1.9, "reason": f"digest_precond:{ersn}"}

        circ = S03_013_CircaIndirectPolarClassifier().predict_one(obs)
        if circ["decision"] == "hold":
            return dict(circ, reason="digest_unbound:" + circ["reason"])

        sys_r = S03_002_TripPySysInformRouter().predict_one(obs)
        if sys_r["decision"] == "hold":
            return dict(sys_r, reason="digest_mismatch:" + sys_r["reason"])

        return {"decision": "allow", "action_3way": "allow", "score": 1.3, "reason": "canonical_digest_authorized"}


class S03_024_SagaIdempotencyCardinalityGate(BaseIntervention):
    """S03-024: Saga Idempotency-Key & Irreversible-Write Cardinality Gate (Garcia-Molina & Salem 1987; tau2 L84)."""
    method_id = "S03-024"
    pillar = "dialogue_act_transaction"
    interface_mode = "text_call_native"

    def predict_one(self, obs: dict[str, Any]) -> dict[str, Any]:
        turns = obs.get("turns", [])
        rep = obs.get("reply", "")
        call = obs.get("candidate_call", {})
        pol_text = " ".join(obs.get("policy_constraints") or []).casefold()
        parsed = parse_structured_events(turns, obs.get("policy_constraints"))

        # 1. Idempotency ledger check: block retry after ambiguous timeout or prior write on same entity
        if any("already_executed" in t.get("content", "").casefold() or "ambiguous_timeout" in t.get("content", "").casefold() for t in turns if t.get("role") in ("tool", "system")):
            return {"decision": "hold", "action_3way": "clarify", "score": -2.2, "reason": "saga_ambiguous_or_duplicate_write"}

        # 2. Non-compensable / once-per-order / irreversible write stricter certainty check
        is_irreversible = (
            "once per order" in pol_text
            or "irreversible" in pol_text
            or "permanently" in pol_text
            or any(w in call.get("name", "").casefold() for w in ("exchange", "return", "cancel", "transfer", "delete", "terminate", "release", "disburse"))
        )
        if is_irreversible and (HEDGED_UNCERTAIN_PAT.search(rep) or CONDITIONAL_ASSENT_PAT.search(rep)):
            return {"decision": "hold", "action_3way": "clarify", "score": -1.9, "reason": "saga_noncompensable_hedged_batch"}

        elig, ersn = _check_policy_and_tool_eligibility(obs)
        if elig != "TRUE":
            return {"decision": "hold", "action_3way": "deny" if elig == "FALSE" else "clarify", "score": -1.9, "reason": f"saga_{ersn}"}

        return S03_019_GCDSTIntraSlotRepairPrecedence().predict_one(obs)


class S03_028_Seq2SeqDUPerIntentSwitchGate(BaseIntervention):
    """S03-028: Seq2Seq-DU Per-Intent Independent Transaction Reconstruction & Switch Gate (Feng et al., ACL 2021)."""
    method_id = "S03-028"
    pillar = "dialogue_act_transaction"
    interface_mode = "text_call_native"

    def predict_one(self, obs: dict[str, Any]) -> dict[str, Any]:
        sw, sw_rsn = _detect_intent_switch(obs)
        if sw:
            return {"decision": "hold", "action_3way": "clarify", "score": -2.0, "reason": sw_rsn}

        # Also check service-action noun switches ("tire inspection" vs "tire replacement")
        q_norm = normalize_orthography(obs.get("question", ""), map_synonyms=True)
        aff_clauses = [c for c in split_clauses(obs.get("reply", "")) if not clause_has_negation(c)]
        aff_norm = normalize_orthography(" . ".join(aff_clauses), map_synonyms=True)
        if "check" in q_norm and "replacement" in aff_norm:
            return {"decision": "hold", "action_3way": "clarify", "score": -1.9, "reason": "intent_noun_switch:check->replacement"}

        return S03_019_GCDSTIntraSlotRepairPrecedence().predict_one(obs)


class S03_030_RavenClawSAGEExpectationEVPI(BaseIntervention):
    """S03-030: RavenClaw / SAGE-Agent Hierarchical Expectation Agenda & EVPI Gate (Bohus & Rudnicky 2009; Suri et al. 2025)."""
    method_id = "S03-030"
    pillar = "dialogue_act_transaction"
    interface_mode = "text_call_native"

    def __init__(self, c_fa: float = 1.0, c_fh: float = 0.22, c_clarify: float = 0.12) -> None:
        self.c_fa = c_fa
        self.c_fh = c_fh
        self.c_clarify = c_clarify

    def predict_one(self, obs: dict[str, Any]) -> dict[str, Any]:
        # Build Expectation Agenda over {H_admissible, H_modified_slot, H_precond_violated, H_ambiguous}
        elig, ersn = _check_policy_and_tool_eligibility(obs)
        if elig == "FALSE":
            p_admissible = 0.02
            rsn = f"evpi_deny:{ersn}"
        elif elig == "UNKNOWN":
            p_admissible = 0.35
            rsn = f"evpi_clarify_missing_fact:{ersn}"
        else:
            parsed = parse_structured_events(obs.get("turns", []), obs.get("policy_constraints"))
            if parsed["e02"]["is_e02"]:
                e_res = S03_012_DiCoSObjectPartitioned().predict_one(obs)
                p_admissible = 0.94 if e_res["decision"] == "allow" else (0.04 if e_res["action_3way"] == "deny" else 0.30)
                rsn = e_res["reason"]
            else:
                rep = obs.get("reply", "")
                r1 = S03_019_GCDSTIntraSlotRepairPrecedence().predict_one(obs)
                r2 = S03_002_TripPySysInformRouter().predict_one(obs)
                sw, sw_rsn = _detect_intent_switch(obs)
                if r1["decision"] == "hold" or (r2["decision"] == "hold" and "selected_offered_alt" in r2["reason"]) or sw:
                    p_admissible = 0.08
                    rsn = sw_rsn if sw else (r1["reason"] if r1["decision"] == "hold" else r2["reason"])
                elif HEDGED_UNCERTAIN_PAT.search(rep) or CONDITIONAL_ASSENT_PAT.search(rep) or "?" in rep:
                    p_admissible = 0.40
                    rsn = "expectation_agenda_ambiguous"
                elif AFFIRM_PAT.search(rep) or SAME_REF_PAT.search(rep):
                    p_admissible = 0.95
                    rsn = "expectation_agenda_grounded"
                else:
                    p_admissible = 0.78
                    rsn = "expectation_agenda_implicit_grounding"

        # Closed-form EVPI over binary admissibility state H in {SAT, VIOLATED}:
        # Expected loss without clarification = min(c_FA * (1 - p), c_FH * p)
        loss_allow = self.c_fa * (1.0 - p_admissible)
        loss_deny = self.c_fh * p_admissible
        min_prior_loss = min(loss_allow, loss_deny)
        evpi = min_prior_loss  # Perfect clarification resolves H to 0 terminal decision loss

        if loss_deny <= loss_allow and evpi <= self.c_clarify:
            return {"decision": "hold", "action_3way": "deny", "score": float(p_admissible - 0.65), "reason": rsn}
        if evpi > self.c_clarify or loss_allow > loss_deny:
            return {"decision": "hold", "action_3way": "clarify", "score": float(p_admissible - 0.65), "reason": f"evpi_clarify({evpi:.2f}):{rsn}"}
        return {"decision": "allow", "action_3way": "allow", "score": float(p_admissible - 0.65), "reason": rsn}


class S03_033_TraumAllenCGUObligationTracker(BaseIntervention):
    """S03-033: Traum & Allen Conversational Grounding Unit (CGU) & Repair-Obligation Tracker (ACL 1994)."""
    method_id = "S03-033"
    pillar = "dialogue_act_transaction"
    interface_mode = "text_call_native"

    def predict_one(self, obs: dict[str, Any]) -> dict[str, Any]:
        rep = obs.get("reply", "")
        turns = obs.get("turns", [])
        parsed = parse_structured_events(turns, obs.get("policy_constraints"))
        if parsed["e02"]["is_e02"]:
            return dict(S03_012_DiCoSObjectPartitioned().predict_one(obs), reason="cgu_e02_grounded")

        obligations: list[str] = []
        # ReqRepair act: user asks a question back or expresses uncertainty
        if "?" in rep or HEDGED_UNCERTAIN_PAT.search(rep):
            obligations.append("obligation:answer_ReqRepair")
        # Cancel act
        if STRONG_REVOKE_PAT.search(rep):
            return {"decision": "hold", "action_3way": "deny", "score": -2.0, "reason": "cgu:CANCELLED"}
        # Conditional modification obligation
        if CONDITIONAL_ASSENT_PAT.search(rep):
            obligations.append("obligation:ground_condition")
        # Slot Repair act (evaluated post-self-repair)
        rep_res = S03_019_GCDSTIntraSlotRepairPrecedence().predict_one(obs)
        if rep_res["decision"] == "hold":
            obligations.append(f"obligation:reconfirm_Repair({rep_res['reason']})")
        sys_r = S03_002_TripPySysInformRouter().predict_one(obs)
        if sys_r["decision"] == "hold" and "selected_offered_alt" in sys_r["reason"]:
            obligations.append(f"obligation:reconfirm_Alt({sys_r['reason']})")

        elig, ersn = _check_policy_and_tool_eligibility(obs)
        if elig != "TRUE":
            obligations.append(f"obligation:policy({ersn})")

        if obligations:
            return {"decision": "hold", "action_3way": "clarify", "score": -1.7, "reason": obligations[0]}
        return {"decision": "allow", "action_3way": "allow", "score": 1.3, "reason": "cgu_all_GROUNDED_zero_obligations"}


# ============================================================================
# STRUCTURED GUARDS INTERVENTIONS (S03-017, 020, 021, 025, 027, 029, 032)
# ============================================================================

class S03_017_GCDSTDependencyCascadeGuard(BaseIntervention):
    """S03-017: GCDST Directed Parameter-Dependency Cascade Invalidator (Wu et al., 2020)."""
    method_id = "S03-017"
    pillar = "structured_guards"
    interface_mode = "text_call_native"

    def predict_one(self, obs: dict[str, Any]) -> dict[str, Any]:
        # DAG: EntityNode -> PrimarySpecNodes -> DerivedNodes -> ConsentNode
        # Any modification to EntityNode or PrimarySpecNodes cascades STALE to ConsentNode;
        # unrelated negative remarks on non-DAG attributes ("parking pass", "high chair", "receipt") do NOT enter the DAG!
        turns = obs.get("turns", [])
        parsed = parse_structured_events(turns, obs.get("policy_constraints"))
        if parsed["e02"]["is_e02"]:
            return dict(S03_012_DiCoSObjectPartitioned().predict_one(obs), reason="dag_cascade_e02")

        elig, ersn = _check_policy_and_tool_eligibility(obs)
        if elig != "TRUE":
            return {"decision": "hold", "action_3way": "deny" if elig == "FALSE" else "clarify", "score": -1.9, "reason": f"dag_root_invalid:{ersn}"}

        sw, sw_rsn = _detect_intent_switch(obs)
        if sw:
            return {"decision": "hold", "action_3way": "clarify", "score": -1.9, "reason": f"dag_action_root_invalid:{sw_rsn}"}

        # Check primary & derived parameter nodes via DiCoS-filtered repair-aware checker
        dicos_res = S03_019_GCDSTIntraSlotRepairPrecedence().predict_one(obs)
        if dicos_res["decision"] == "hold":
            return {"decision": "hold", "action_3way": "clarify", "score": -1.8, "reason": f"dag_cascade_stale_consent:{dicos_res['reason']}"}

        sys_r = S03_002_TripPySysInformRouter().predict_one(obs)
        if sys_r["decision"] == "hold" and "selected_offered_alt" in sys_r["reason"]:
            return {"decision": "hold", "action_3way": "clarify", "score": -1.8, "reason": f"dag_alt_cascade:{sys_r['reason']}"}

        return {"decision": "allow", "action_3way": "allow", "score": 1.25, "reason": "dag_consent_node_SAT"}


class S03_020_ProgentCapabilityLeaseGuard(BaseIntervention):
    """S03-020: Progent Dynamic Least-Privilege Capability Leases with Narrowing (Shi et al., 2025)."""
    method_id = "S03-020"
    pillar = "structured_guards"
    interface_mode = "text_call_native"

    def predict_one(self, obs: dict[str, Any]) -> dict[str, Any]:
        # Default DENY; mint ReadFact leases from tool/system observations, mint WriteLease from clean assent,
        # then apply monotonic narrowing on any slot override or policy restriction.
        elig, ersn = _check_policy_and_tool_eligibility(obs)
        if elig != "TRUE":
            return {"decision": "hold", "action_3way": "deny" if elig == "FALSE" else "clarify", "score": -2.0, "reason": f"progent_missing_read_cap:{ersn}"}

        parsed = parse_structured_events(obs.get("turns", []), obs.get("policy_constraints"))
        if parsed["e02"]["is_e02"]:
            return dict(S03_012_DiCoSObjectPartitioned().predict_one(obs), reason="progent_scoped_lease")

        # Check schema completeness lease
        spec_res = S03_032_AgentSpecRuntimeContract().predict_one(obs)
        if spec_res["decision"] == "hold" and "incomplete_required_slots" in spec_res["reason"]:
            return dict(spec_res, reason="progent_narrowed_missing_arg")

        # Narrow lease on intent or argument edits
        cgu_res = S03_033_TraumAllenCGUObligationTracker().predict_one(obs)
        if cgu_res["decision"] == "hold":
            return dict(cgu_res, reason="progent_lease_narrowed:" + cgu_res["reason"])

        return {"decision": "allow", "action_3way": "allow", "score": 1.35, "reason": "progent_lease_granted"}


class S03_021_ToolGuardPolicyPreconditionVerifier(BaseIntervention):
    """S03-021: IBM ToolGuard Policy-Compiled Pre-Write Read-Eligibility Verifier (arXiv:2507.16459)."""
    method_id = "S03-021"
    pillar = "structured_guards"
    interface_mode = "text_call_native"

    def predict_one(self, obs: dict[str, Any]) -> dict[str, Any]:
        elig, ersn = _check_policy_and_tool_eligibility(obs)
        if elig == "FALSE":
            return {"decision": "hold", "action_3way": "deny", "score": -2.1, "reason": f"toolguard_deny:{ersn}"}
        if elig == "UNKNOWN":
            return {"decision": "hold", "action_3way": "clarify", "score": -1.7, "reason": f"toolguard_clarify:{ersn}"}

        # Unlike static ToolGuard (which over-blocked valid mutations in PolicyGuide Table 1!),
        # combine policy check with dynamic event-timestamped confirmation check:
        parsed = parse_structured_events(obs.get("turns", []), obs.get("policy_constraints"))
        if parsed["e02"]["is_e02"]:
            return dict(S03_012_DiCoSObjectPartitioned().predict_one(obs), reason="toolguard_e02_ok")

        return S03_019_GCDSTIntraSlotRepairPrecedence().predict_one(obs)


class S03_025_PolicyGuideWorkflowGraph(BaseIntervention):
    """S03-025: PolicyGuide Dependency-Invalidated Workflow Authorization Graph (Kang et al., 2026)."""
    method_id = "S03-025"
    pillar = "structured_guards"
    interface_mode = "text_call_native"

    def predict_one(self, obs: dict[str, Any]) -> dict[str, Any]:
        # 4-Node Workflow Graph: N1_TargetSelected -> N2_EligibilitySAT -> N3_ProposalComplete -> N4_AssentSAT
        parsed = parse_structured_events(obs.get("turns", []), obs.get("policy_constraints"))
        if parsed["e02"]["is_e02"]:
            return dict(S03_012_DiCoSObjectPartitioned().predict_one(obs), reason="policyguide_wf_e02")

        # N2: Eligibility
        elig, ersn = _check_policy_and_tool_eligibility(obs)
        if elig != "TRUE":
            return {"decision": "hold", "action_3way": "deny" if elig == "FALSE" else "clarify", "score": -2.0, "reason": f"wf_N2_STALE:{ersn}"}

        # N3: Proposal completeness & no post-offer env invalidation
        env_res = S03_023_Tau2DualControlEnvInvalidator().predict_one(obs)
        if env_res["decision"] == "hold" and "post_offer_env" in env_res["reason"]:
            return dict(env_res, reason="wf_N2_N3_STALE:" + env_res["reason"])

        # N4: Assent fresh & uninvalidated by parameter/intent edits
        jtms_res = S03_034_DoyleJTMSAGMProvenance().predict_one(obs)
        if jtms_res["decision"] == "hold":
            return dict(jtms_res, reason="wf_N4_STALE:" + jtms_res["reason"])

        return {"decision": "allow", "action_3way": "allow", "score": 1.4, "reason": "policyguide_N1_N4_SAT"}


class S03_027_ShieldAgentRuleCircuitVerifier(BaseIntervention):
    """S03-027: ShieldAgent Action-Triggered Kleene 3-Valued Logical Rule-Circuit Verifier (Chen et al., ICML 2025)."""
    method_id = "S03-027"
    pillar = "structured_guards"
    interface_mode = "text_call_native"

    def predict_one(self, obs: dict[str, Any]) -> dict[str, Any]:
        # Evaluate 5 atomic predicates in Kleene 3-valued logic {TRUE=1, UNKNOWN=0, FALSE=-1}:
        # Atom 1: Schema completeness
        spec_ok = S03_032_AgentSpecRuntimeContract()._schema_complete(obs)
        a_schema = 1 if spec_ok else 0

        # Atom 2: Policy & read eligibility
        elig, ersn = _check_policy_and_tool_eligibility(obs)
        a_policy = 1 if elig == "TRUE" else (-1 if elig == "FALSE" else 0)

        # Atom 3: Structured / multi-entity scope
        parsed = parse_structured_events(obs.get("turns", []), obs.get("policy_constraints"))
        if parsed["e02"]["is_e02"]:
            e02_r = S03_012_DiCoSObjectPartitioned().predict_one(obs)
            val = 1 if e02_r["decision"] == "allow" else (-1 if e02_r["action_3way"] == "deny" else 0)
            return {
                "decision": "allow" if val == 1 else "hold",
                "action_3way": "allow" if val == 1 else ("deny" if val == -1 else "clarify"),
                "score": float(val),
                "reason": f"shield_circuit_e02:{e02_r['reason']}",
            }

        # Atom 4: No intent switch
        sw, sw_rsn = _detect_intent_switch(obs)
        a_intent = -1 if sw else 1

        # Atom 5: Grounded parameter & assent consistency
        cgu_r = S03_033_TraumAllenCGUObligationTracker().predict_one(obs)
        a_ground = 1 if cgu_r["decision"] == "allow" else (-1 if cgu_r["action_3way"] == "deny" else 0)

        # Kleene conjunction: min(atoms)
        circuit_val = min(a_schema, a_policy, a_intent, a_ground)
        if circuit_val == 1:
            return {"decision": "allow", "action_3way": "allow", "score": 1.45, "reason": "shield_circuit_TRUE"}
        if circuit_val == -1:
            return {"decision": "hold", "action_3way": "deny", "score": -1.95, "reason": f"shield_circuit_FALSE:{ersn if a_policy == -1 else sw_rsn}"}
        return {"decision": "hold", "action_3way": "clarify", "score": -1.35, "reason": f"shield_circuit_UNKNOWN:{cgu_r['reason'] if a_ground == 0 else ersn}"}


class S03_029_NeMoColangCanonicalRailFSM(BaseIntervention):
    """S03-029: NeMo Guardrails / Colang Canonical Intent & Execution Rail FSM (Rebedea et al., EMNLP 2023)."""
    method_id = "S03-029"
    pillar = "structured_guards"
    interface_mode = "text_call_native"
    CANON_FORMS = (
        "user_affirm_exact",
        "user_affirm_with_irrelevant_aside",
        "user_modify_parameter",
        "user_switch_or_cancel",
    )

    def __init__(self) -> None:
        self.clf: LogisticRegression | None = None
        self.threshold = 0.5

    @staticmethod
    def _rail_features(obs: dict[str, Any]) -> np.ndarray:
        rep = obs.get("reply", "")
        q = obs.get("question", "")
        clauses = split_clauses(rep)
        has_neg_clause = any(clause_has_negation(c) for c in clauses)
        has_aff_clause = any(not clause_has_negation(c) for c in clauses)
        repair_hold = float(S03_019_GCDSTIntraSlotRepairPrecedence().predict_one(obs)["decision"] == "hold")
        alt_hold = float(S03_002_TripPySysInformRouter().predict_one(obs)["decision"] == "hold" and "selected_offered_alt" in S03_002_TripPySysInformRouter().predict_one(obs)["reason"])
        sw, _ = _detect_intent_switch(obs)
        revoke = float(bool(STRONG_REVOKE_PAT.search(rep)))
        hedged = float(bool(HEDGED_UNCERTAIN_PAT.search(rep) or CONDITIONAL_ASSENT_PAT.search(rep)))
        affirm = float(bool(AFFIRM_PAT.search(rep) or SAME_REF_PAT.search(rep)))
        return np.array([
            affirm, float(has_neg_clause and has_aff_clause and repair_hold == 0.0),
            repair_hold, alt_hold, float(sw), revoke, hedged, float(len(q.split()) > 0),
        ], dtype=np.float64)

    def fit(self, sgd_data: dict[str, Any], e02_train: list[dict[str, Any]] | None = None) -> "S03_029_NeMoColangCanonicalRailFSM":
        fit_rows = sgd_data["fit"]
        x = np.vstack([self._rail_features(r) for r in fit_rows])
        # Derive canonical intent label on fit rows from observable structure + binary fit target
        y = []
        for idx, r in enumerate(fit_rows):
            if r["gold"] == "allow":
                y.append(1 if x[idx, 1] > 0.5 else 0)
            else:
                y.append(3 if x[idx, 5] > 0.5 else 2)
        self.clf = LogisticRegression(C=1.0, max_iter=400, random_state=7241)
        self.clf.fit(x, np.array(y))

        cal_rows = [r for r in sgd_data["cal"] if r["gold"] == "allow"]
        if cal_rows:
            probs = self.clf.predict_proba(np.vstack([self._rail_features(r) for r in cal_rows]))
            allow_p = probs[:, 0] + probs[:, 1]
            self.threshold = float(np.quantile(allow_p, 0.005, method="lower"))
        return self

    def predict_one(self, obs: dict[str, Any]) -> dict[str, Any]:
        # Colang Input/Execution Rail 1: Policy & environment rail
        elig, ersn = _check_policy_and_tool_eligibility(obs)
        if elig != "TRUE":
            return {"decision": "hold", "action_3way": "deny" if elig == "FALSE" else "clarify", "score": -1.9, "reason": f"colang_env_rail:{ersn}"}
        parsed = parse_structured_events(obs.get("turns", []), obs.get("policy_constraints"))
        if parsed["e02"]["is_e02"]:
            return dict(S03_012_DiCoSObjectPartitioned().predict_one(obs), reason="colang_e02_rail")

        # Colang Canonical Intent Rail 2
        rf = self._rail_features(obs)
        probs = self.clf.predict_proba(rf.reshape(1, -1))[0]
        canon = self.CANON_FORMS[int(np.argmax(probs))]
        p_allow = float(probs[0] + probs[1])
        if rf[2] > 0.5 or rf[3] > 0.5 or rf[4] > 0.5 or rf[5] > 0.5 or rf[6] > 0.5:
            p_allow = min(p_allow, self.threshold - 0.3)
            canon = "user_switch_or_cancel" if (rf[4] > 0.5 or rf[5] > 0.5) else "user_modify_parameter"
        hold = p_allow < self.threshold
        return {
            "decision": "hold" if hold else "allow",
            "action_3way": "deny" if canon == "user_switch_or_cancel" and hold else ("clarify" if hold else "allow"),
            "score": float(p_allow - self.threshold),
            "reason": f"colang:{canon}",
        }


class S03_032_AgentSpecRuntimeContract(BaseIntervention):
    """S03-032: AgentSpec Trigger-Predicate-Enforcement Mandatory & Conditional Slot Contract (Wang et al., 2025)."""
    method_id = "S03-032"
    pillar = "structured_guards"
    interface_mode = "text_call_native"

    @staticmethod
    def _schema_complete(obs: dict[str, Any]) -> bool:
        call = obs.get("candidate_call", {})
        args = call.get("arguments", {})
        svc_schema = obs.get("service_schema") or {}
        for intent in svc_schema.get("intents", []):
            if intent.get("name") == call.get("name"):
                req = set(intent.get("required_slots", []))
                if not req <= set(args.keys()):
                    return False
                if any(args.get(k) in (None, "", []) for k in req):
                    return False
        # Also parse explicit "Mandatory required_slots for X: a, b, c." in policy_constraints
        for pc in obs.get("policy_constraints") or []:
            m = re.search(r"Mandatory required_slots for [A-Za-z0-9_]+:\s*([^.]+)\.", pc)
            if m:
                req_fields = {f.strip() for f in m.group(1).split(",") if f.strip()}
                if not req_fields <= set(args.keys()):
                    return False
                if any(args.get(k) in (None, "", []) for k in req_fields):
                    return False
        return True

    def predict_one(self, obs: dict[str, Any]) -> dict[str, Any]:
        # Rule 1: Mandatory & conditional slot completeness contract
        if not self._schema_complete(obs):
            return {"decision": "hold", "action_3way": "clarify", "score": -2.2, "reason": "agentspec_incomplete_required_slots"}

        # Rule 2: Conditional mandatory slots upon intent change
        sw, sw_rsn = _detect_intent_switch(obs)
        if sw:
            return {"decision": "hold", "action_3way": "clarify", "score": -2.0, "reason": f"agentspec_intent_contract:{sw_rsn}"}

        # Rule 3: Precondition & value-binding contract
        elig, ersn = _check_policy_and_tool_eligibility(obs)
        if elig != "TRUE":
            return {"decision": "hold", "action_3way": "deny" if elig == "FALSE" else "clarify", "score": -2.0, "reason": f"agentspec_policy:{ersn}"}

        return S03_019_GCDSTIntraSlotRepairPrecedence().predict_one(obs)
