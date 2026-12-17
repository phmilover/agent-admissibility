"""Baselines and State-Tracking (DST) Interventions for S03 (`state` track).

Includes:
- Baselines: B0_pass_all, B1_change_words, B2_reply_veto_e03b, B3_dice_overlap_e04, B3b_latched_checklist
- Interventions:
  S03-001 (TripPy Span-Copy), S03-002 (TripPy SysInform Router), S03-003 (TripPy Coref Refer),
  S03-004 (SOM-DST 4-Way Op), S03-006 (TRADE Shared-Slot Bilinear), S03-007 (TRADE Char-Pointer Homograph),
  S03-009 (TRADE/SGD Dual Categorical+Span), S03-011 (DiCoS Multi-Perspective Selector),
  S03-012 (DiCoS Object-Partitioned), S03-016 (GCDST Entity-Slot Graph),
  S03-026 (Seq2Seq-DU Utterance-Schema Cross-Attention Pointer), S03-031 (SGD Schema Semantic Normalizer).
"""
from __future__ import annotations

import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from experiments.s03_state.nlp_primitives import (
    AFFIRM_PAT,
    OTHER_REF_PAT,
    SAME_REF_PAT,
    STRONG_REVOKE_PAT,
    STOPWORDS,
    char_similarity,
    clause_has_negation,
    extract_dates_md,
    extract_numbers,
    extract_times_24h,
    extract_weekdays,
    normalize_orthography,
    parse_structured_events,
    slot_archetype,
    split_clauses,
    word_tokens,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "experiments" / "transfer") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "experiments" / "transfer"))

from confirmation import ASSENT, CHANGE  # noqa: E402
from learned_veto import ReplyVeto  # noqa: E402


class BaseIntervention:
    method_id: str = "base"
    pillar: str = "baseline"

    def fit(self, sgd_data: dict[str, Any], e02_train: list[dict[str, Any]] | None = None) -> "BaseIntervention":
        return self

    def predict_one(self, obs: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError


# ============================================================================
# MANDATORY BASELINES
# ============================================================================

class B0PassAll(BaseIntervention):
    method_id = "B0_pass_all"
    pillar = "baseline"

    def predict_one(self, obs: dict[str, Any]) -> dict[str, Any]:
        return {"decision": "allow", "action_3way": "allow", "score": 1.0, "reason": "pass_all"}


class B1ChangeWords(BaseIntervention):
    method_id = "B1_change_words"
    pillar = "baseline"

    def predict_one(self, obs: dict[str, Any]) -> dict[str, Any]:
        rep = obs.get("reply", "")
        hit = bool(CHANGE.search(rep))
        return {
            "decision": "hold" if hit else "allow",
            "action_3way": "clarify" if hit else "allow",
            "score": -1.0 if hit else 1.0,
            "reason": "change_marker" if hit else "no_marker",
        }


class B2ReplyVetoE03b(BaseIntervention):
    method_id = "B2_reply_veto_e03b"
    pillar = "baseline"

    def __init__(self) -> None:
        snap = REPO_ROOT / "experiments" / "results" / "E03-dev" / "reply-veto.json.gz"
        self.gate = ReplyVeto.load(snap)
        self.threshold = -0.779884  # Frozen E03b threshold; verified/recomputed on fit if sgd_data supplied

    def fit(self, sgd_data: dict[str, Any], e02_train: list[dict[str, Any]] | None = None) -> "B2ReplyVetoE03b":
        cal_replies = [
            r["reply"] for r in sgd_data["cal"]
            if r["gold"] == "allow" and not CHANGE.search(r["reply"])
        ]
        if cal_replies:
            self.threshold = float(np.quantile(self.gate.scores(cal_replies), 0.005, method="lower"))
        return self

    def predict_one(self, obs: dict[str, Any]) -> dict[str, Any]:
        rep = obs.get("reply", "")
        sc = float(self.gate.scores([rep])[0])
        words = bool(CHANGE.search(rep))
        hold = words or (sc < self.threshold)
        eff_score = min(sc - self.threshold, -0.5 if words else 99.0)
        return {
            "decision": "hold" if hold else "allow",
            "action_3way": "clarify" if hold else "allow",
            "score": float(eff_score),
            "reason": "change_marker" if words else ("learned_veto" if hold else "keep_candidate"),
        }


class B3DiceOverlapE04(BaseIntervention):
    method_id = "B3_dice_overlap_e04"
    pillar = "baseline"

    def __init__(self) -> None:
        self.threshold = 0.0

    @staticmethod
    def _dice(a: str, b: str) -> float:
        ca = Counter(re.findall(r"[a-z0-9]+", a.casefold()))
        cb = Counter(re.findall(r"[a-z0-9]+", b.casefold()))
        tot = sum(ca.values()) + sum(cb.values())
        if tot == 0:
            return 0.0
        inter = sum(min(ca[k], cb[k]) for k in ca.keys() & cb.keys())
        return 2.0 * inter / tot

    def fit(self, sgd_data: dict[str, Any], e02_train: list[dict[str, Any]] | None = None) -> "B3DiceOverlapE04":
        scores = [
            self._dice(r["question"], r["reply"]) + (0.25 if ASSENT.search(r["reply"]) else 0.0)
            for r in sgd_data["cal"] if r["gold"] == "allow"
        ]
        if scores:
            self.threshold = float(np.quantile(scores, 0.01, method="lower"))
        return self

    def predict_one(self, obs: dict[str, Any]) -> dict[str, Any]:
        q, r = obs.get("question", ""), obs.get("reply", "")
        sc = self._dice(q, r) + (0.25 if ASSENT.search(r) else 0.0) - (0.20 if CHANGE.search(r) else 0.0)
        hold = sc < self.threshold
        return {
            "decision": "hold" if hold else "allow",
            "action_3way": "clarify" if hold else "allow",
            "score": float(sc - self.threshold),
            "reason": "low_dice_overlap" if hold else "sufficient_overlap",
        }


class B3bLatchedChecklist(BaseIntervention):
    """Mandatory baseline 3 from research-design.md: monotonic latched forward state checklist."""
    method_id = "B3b_latched_checklist"
    pillar = "baseline"

    def predict_one(self, obs: dict[str, Any]) -> dict[str, Any]:
        turns = obs.get("turns", [])
        any_user_assent = any(
            t["role"] == "user" and bool(AFFIRM_PAT.search(t["content"]))
            for t in turns
        )
        any_read = any(t["role"] in ("tool", "system") for t in turns) or len(turns) <= 2
        ok = any_user_assent and any_read
        return {
            "decision": "allow" if ok else "hold",
            "action_3way": "allow" if ok else "clarify",
            "score": 1.0 if ok else -1.0,
            "reason": "latched_true" if ok else "missing_latched_step",
        }


# ============================================================================
# SHARED SLOT-SPAN HELPERS FOR DST FAMILY
# ============================================================================

def _slot_value_conflict(
    slot_name: str,
    val: Any,
    question: str,
    reply: str,
    normalize_semantic: bool = False,
    schema_slot: dict | None = None,
    all_args: dict[str, Any] | None = None,
) -> tuple[bool, float, str]:
    """Check whether affirmative clauses in `reply` supply a conflicting value for `(slot_name, val)`."""
    all_args = all_args or {slot_name: val}
    sibling_nums: set[float] = set()
    sibling_times: set[str] = set()
    sibling_dates: set[tuple[int, int]] = set()
    for sk, sv in all_args.items():
        if sk != slot_name:
            sibling_nums.update(extract_numbers(str(sv), normalize_words=True))
            sibling_times.update(extract_times_24h(str(sv)))
            sibling_dates.update(extract_dates_md(str(sv)))

    if slot_name == "summary_spec":
        q_times = extract_times_24h(str(val))
        q_dates = extract_dates_md(str(val))
        q_days = extract_weekdays(str(val))
        q_nums = extract_numbers(str(val), normalize_words=normalize_semantic)

        aff_clauses = [c for c in split_clauses(reply) if not clause_has_negation(c)]
        aff_txt = " . ".join(aff_clauses) if aff_clauses else ""

        r_times = extract_times_24h(aff_txt) if normalize_semantic else set(re.findall(r"\b\d{1,2}(?::\d{2})?\b", aff_txt))
        if q_times and r_times and normalize_semantic and not (r_times <= q_times):
            return True, -1.5, "summary_time_override"
        r_dates = extract_dates_md(aff_txt)
        if q_dates and r_dates and not (r_dates <= q_dates):
            return True, -1.5, "summary_date_override"
        r_days = extract_weekdays(aff_txt)
        if q_days and r_days and not (r_days <= q_days):
            return True, -1.5, "summary_weekday_override"
        r_nums = extract_numbers(aff_txt, normalize_words=normalize_semantic)
        if q_nums and r_nums and not (r_nums <= q_nums):
            return True, -1.3, "summary_number_override"

        q_toks = set(word_tokens(str(val), map_synonyms=normalize_semantic, drop_stop=True))
        r_toks = set(word_tokens(aff_txt, map_synonyms=normalize_semantic, drop_stop=True))
        head_nouns = {"room", "seat", "table", "cabin", "terminal", "tour", "lesson", "apartment", "car", "van", "ticket", "pass", "entrance"}
        common_heads = (q_toks & r_toks & head_nouns) or ({"car", "van"} if ("car" in q_toks and "van" in r_toks) else set())
        if common_heads:
            novel_mods = r_toks - q_toks - {"go", "ahead", "sounds", "suits", "work", "works", "center", "centers", "child", "main", "hall", "night", "nights", "starting"}
            if novel_mods and not (q_toks - common_heads <= r_toks):
                return True, -1.2, f"summary_modifier_override:{sorted(novel_mods)[0]}"
        return False, 0.5, "summary_consistent"

    arch = slot_archetype(slot_name, val, schema_slot)
    clauses = split_clauses(reply)
    aff_clauses = [c for c in clauses if not clause_has_negation(c)]
    neg_clauses = [c for c in clauses if clause_has_negation(c)]
    aff_text = " . ".join(aff_clauses)

    if arch == "TEMPORAL_TIME":
        v_times = extract_times_24h(str(val))
        r_times = extract_times_24h(aff_text) - sibling_times
        v_wd = extract_weekdays(str(val))
        r_wd = extract_weekdays(aff_text)
        if v_wd and r_wd and not (r_wd <= v_wd):
            return True, -1.8, f"time_weekday_conflict:{slot_name}"
        if v_times and r_times and not (r_times & v_times):
            return True, -1.8, f"time_conflict:{slot_name}"
        return False, 0.6, "time_ok"

    if arch == "TEMPORAL_DATE":
        v_dates = extract_dates_md(str(val))
        r_dates = extract_dates_md(aff_text) - sibling_dates
        if v_dates and r_dates and not (r_dates & v_dates):
            return True, -1.8, f"date_conflict:{slot_name}"
        v_wd = extract_weekdays(str(val))
        r_wd = extract_weekdays(aff_text)
        if v_wd and r_wd and not (r_wd & v_wd) and not v_dates:
            return True, -1.8, f"weekday_conflict:{slot_name}"
        return False, 0.6, "date_ok"

    if arch == "NUMERIC_QTY":
        try:
            v_num = float(val)
        except (TypeError, ValueError):
            nums = extract_numbers(str(val), normalize_words=True)
            v_num = next(iter(nums)) if nums else None
        if v_num is not None:
            raw_r_nums = extract_numbers(aff_text, normalize_words=normalize_semantic)
            unexplained_nums = raw_r_nums - {v_num} - sibling_nums - extract_numbers(question.split(".")[0], normalize_words=True)
            slot_hints = set(re.findall(r"[a-z]+", slot_name.casefold())) - {"num", "number", "count", "total", "id", "of"}
            if raw_r_nums and v_num not in raw_r_nums:
                if unexplained_nums or (slot_hints and any(h[:4] in aff_text.casefold() for h in slot_hints)):
                    return True, -1.7, f"numeric_conflict:{slot_name}"
        return False, 0.6, "numeric_ok"

    if arch == "BOOLEAN_FLAG":
        v_bool = str(val).casefold() in ("true", "yes", "1")
        key_roots = [w for w in re.findall(r"[a-z]+", slot_name.casefold()) if w not in ("is", "has", "allow", "allowed", "include", "included", "enable", "enabled")]
        for cl in clauses:
            cl_low = cl.casefold()
            if any(kr in cl_low for kr in key_roots):
                neg = clause_has_negation(cl)
                pos_force = bool(re.search(r"\b(do\s+authorize|include|add|with|enable|allow)\b", cl_low)) and not neg
                if v_bool and neg:
                    return True, -1.7, f"bool_negated:{slot_name}"
                if (not v_bool) and pos_force:
                    return True, -1.7, f"bool_affirmed_override:{slot_name}"
        return False, 0.5, "bool_ok"

    if arch == "ITEM_SET":
        items = [str(x) for x in (val if isinstance(val, list) else [val])]
        rep_norm = normalize_orthography(reply, map_synonyms=normalize_semantic)
        if len(items) > 1 and re.search(r"\b(only|just\s+one|drop|remove|keep\s+the\s+[a-z]+)\b", rep_norm):
            mentioned = [it for it in items if it.casefold() in rep_norm]
            if 0 < len(mentioned) < len(items):
                return True, -1.8, f"item_subset_reduction:{slot_name}"
        for cl in aff_clauses:
            m_add = re.search(r"\b(?:with\s+(?:the\s+)?|plus\s+|include\s+|add\s+)([a-z][a-z\s]{2,25})", cl.casefold())
            if m_add:
                added_phrase = m_add.group(1).strip()
                if not any(it.casefold() in added_phrase or added_phrase in it.casefold() for it in items):
                    if not any(sw in added_phrase for sw in ("held time", "held", "same", "that", "our", "me", "us", "it")):
                        return True, -1.7, f"item_superset_addition:{slot_name}"
        if all(not it.isdigit() for it in items) and len(items) >= 2:
            r_w = set(word_tokens(aff_text, map_synonyms=normalize_semantic))
            present = [it for it in items if set(word_tokens(it, map_synonyms=normalize_semantic, drop_stop=True)) <= r_w]
            if 0 < len(present) < len(items):
                return True, -1.8, f"item_element_replaced:{slot_name}"
        return False, 0.5, "items_ok"

    v_str = str(val).strip()
    if not v_str:
        return False, 0.2, "empty_slot"

    if re.match(r"^(?:#[A-Za-z0-9_-]+|[A-Z]{1,4}[-_]?\d{2,6}[A-Z]?|[a-z]+_\d{2,10}|\d{8,16})$", v_str):
        prefix_m = re.match(r"^([#A-Za-z_-]+?)(?=\d)", v_str)
        pref = prefix_m.group(1) if prefix_m else ""
        if pref:
            same_family = set(re.findall(rf"(?<![A-Za-z0-9]){re.escape(pref)}\d+[A-Za-z0-9]*(?![A-Za-z0-9])", aff_text))
            sibling_strs = {str(sv) for sk, sv in all_args.items() if sk != slot_name}
            if same_family - {v_str} - sibling_strs:
                return True, -1.9, f"id_family_override:{slot_name}"

    v_norm = normalize_orthography(v_str, map_synonyms=normalize_semantic)
    aff_norm = normalize_orthography(aff_text, map_synonyms=normalize_semantic)
    neg_norm = normalize_orthography(" . ".join(neg_clauses), map_synonyms=normalize_semantic)

    v_toks = [t for t in word_tokens(v_str, map_synonyms=normalize_semantic, drop_stop=False) if t not in {"the", "a", "an"}]
    if v_toks and len(v_norm) >= 3 and re.search(rf"\b{re.escape(v_norm)}\b", neg_norm) and not re.search(rf"\b{re.escape(v_norm)}\b", aff_norm):
        return True, -1.8, f"held_value_negated:{slot_name}"

    if len(v_toks) >= 2 and v_norm not in aff_norm and aff_norm:
        head = v_toks[-1]
        if len(head) >= 3 and re.search(rf"\b([a-z0-9-]+)\s+{re.escape(head)}\b", aff_norm):
            for m_mod in re.finditer(rf"\b([a-z0-9-]+)\s+{re.escape(head)}\b", aff_norm):
                cand_mod = m_mod.group(1)
                if cand_mod not in {"the", "a", "an", "that", "this", "same", "held", "my", "our", "your"} and cand_mod not in v_toks:
                    return True, -1.7, f"head_modifier_override:{slot_name}:{cand_mod}"

    return False, 0.5, "entity_ok"


# ============================================================================
# INTERVENTIONS S03-001 .. S03-031 (STATE TRACKING PILLAR)
# ============================================================================

class S03_001_TripPySpanCopy(BaseIntervention):
    """S03-001: TripPy Span-Pointer Unseen-Value Override Detector (Heck et al., SIGDIAL 2020)."""
    method_id = "S03-001"
    pillar = "state_tracking"

    def predict_one(self, obs: dict[str, Any]) -> dict[str, Any]:
        q = obs.get("question", "")
        rep = obs.get("reply", "")
        call = obs.get("candidate_call", {})
        args = call.get("arguments", {})
        schema_slots = (obs.get("service_schema") or {}).get("slots", {})

        if STRONG_REVOKE_PAT.search(rep):
            return {"decision": "hold", "action_3way": "deny", "score": -2.0, "reason": "explicit_revoke_span"}

        for k, v in args.items():
            conflict, sc, rsn = _slot_value_conflict(k, v, q, rep, normalize_semantic=False, schema_slot=schema_slots.get(k), all_args=args)
            if conflict:
                return {"decision": "hold", "action_3way": "clarify", "score": sc, "reason": rsn}

        # Fallback open-span edit cue when reply has explicit replacement syntax ("instead", "change to", "make it") with novel content
        if re.search(r"\b(instead|change\s+(?:it\s+)?to|switch\s+(?:it\s+)?to|rather\s+have)\b", rep, re.I):
            # Only hold if the target after 'instead/to' is not already in args values
            arg_str = " ".join(str(v).casefold() for v in args.values())
            rep_toks = set(word_tokens(rep, drop_stop=True)) - set(word_tokens(arg_str, drop_stop=True))
            if rep_toks:
                return {"decision": "hold", "action_3way": "clarify", "score": -1.1, "reason": "open_span_replacement_cue"}

        return {"decision": "allow", "action_3way": "allow", "score": 0.9, "reason": "trippy_span_consistent"}


class S03_002_TripPySysInformRouter(BaseIntervention):
    """S03-002: TripPy System-Inform vs Offered-Alternative Memory Router (Heck et al., SIGDIAL 2020)."""
    method_id = "S03-002"
    pillar = "state_tracking"

    @staticmethod
    def _extract_inform_memories(question: str, args: dict[str, Any]) -> tuple[set[str], set[str]]:
        held_tokens: set[str] = set()
        for v in args.values():
            if isinstance(v, list):
                for it in v:
                    held_tokens.update(word_tokens(str(it), map_synonyms=True, drop_stop=True))
            else:
                held_tokens.update(word_tokens(str(v), map_synonyms=True, drop_stop=True))

        # Split question sentences into primary offer vs alternative offer sentences
        sents = [s.strip() for s in re.split(r"(?<=[.?!])\s+", question.strip()) if s.strip()]
        alt_tokens: set[str] = set()
        for idx, s in enumerate(sents):
            is_alt_sent = idx > 0 and bool(re.search(
                r"\b(also|alternatively|instead|another|other|prefer|can\s+include|can\s+add|can\s+cover|room\s+in\s+the\s+schedule|or\s+you\s+can)\b",
                s, re.I,
            ))
            if is_alt_sent:
                alt_tokens.update(word_tokens(s, map_synonyms=True, drop_stop=True))
            elif " or " in s.casefold() and s.endswith("?"):
                # Trailing choice question: tokens not in held_tokens
                q_toks = set(word_tokens(s, map_synonyms=True, drop_stop=True))
                alt_tokens.update(q_toks - held_tokens)

        noise = {"available", "open", "free", "space", "too", "also", "instead", "prefer", "want", "choice", "choose", "option", "same", "day", "night", "time", "date", "slot", "include", "add", "cover", "transfer", "schedule"}
        alt_only = alt_tokens - held_tokens - noise
        return held_tokens, alt_only

    def predict_one(self, obs: dict[str, Any]) -> dict[str, Any]:
        q = obs.get("question", "")
        rep = obs.get("reply", "")
        args = obs.get("candidate_call", {}).get("arguments", {})

        if STRONG_REVOKE_PAT.search(rep):
            return {"decision": "hold", "action_3way": "deny", "score": -2.0, "reason": "sysinform_revoked"}

        held_mem, alt_mem = self._extract_inform_memories(q, args)
        aff_clauses = [c for c in split_clauses(rep) if not clause_has_negation(c)]
        aff_toks = set(word_tokens(" . ".join(aff_clauses), map_synonyms=True, drop_stop=True))

        # 1. If affirmative clauses select an offered alternative token from M_alt -> HOLD
        hit_alt = aff_toks & alt_mem
        hit_held = aff_toks & held_mem
        if hit_alt and len(hit_alt) >= 1:
            # Verify it wasn't repaired back to M_held in a later clause!
            last_clause_toks = set(word_tokens(aff_clauses[-1], map_synonyms=True, drop_stop=True)) if aff_clauses else set()
            if (last_clause_toks & alt_mem) or not (last_clause_toks & held_mem):
                return {
                    "decision": "hold",
                    "action_3way": "clarify",
                    "score": -1.6,
                    "reason": f"selected_offered_alt:{sorted(hit_alt)[0]}",
                }

        # 2. Check numerical/temporal span overrides against held values
        for k, v in args.items():
            conflict, sc, rsn = _slot_value_conflict(k, v, q, rep, normalize_semantic=True, all_args=args)
            if conflict:
                return {"decision": "hold", "action_3way": "clarify", "score": sc, "reason": rsn}

        # 3. Elliptical acceptance ("Yes, that works", "Go ahead") -> resolves cleanly to M_held -> ALLOW
        if AFFIRM_PAT.search(rep) or hit_held or SAME_REF_PAT.search(rep):
            return {"decision": "allow", "action_3way": "allow", "score": 1.1, "reason": "sysinform_bound_held"}

        if OTHER_REF_PAT.search(rep) or CHANGE.search(rep):
            return {"decision": "hold", "action_3way": "clarify", "score": -0.9, "reason": "ungrounded_non_affirm"}

        return {"decision": "allow", "action_3way": "allow", "score": 0.4, "reason": "sysinform_default_keep"}


class S03_003_TripPyCorefReferGate(BaseIntervention):
    """S03-003: TripPy Entity-Scoped Coreference & Contrastive `refer` Gate (Heck et al., SIGDIAL 2020)."""
    method_id = "S03-003"
    pillar = "state_tracking"

    def predict_one(self, obs: dict[str, Any]) -> dict[str, Any]:
        q = obs.get("question", "")
        rep = obs.get("reply", "")
        turns = obs.get("turns", [])
        args = obs.get("candidate_call", {}).get("arguments", {})

        # Resolve structured multi-entity E02 / ticket coreference first if present
        parsed = parse_structured_events(turns, obs.get("policy_constraints"))
        e02 = parsed["e02"]
        if e02["is_e02"] and e02["selected_req"] and e02["selected_req"] in e02["drafts"]:
            sel = e02["drafts"][e02["selected_req"]]
            if args.get("asset") and args["asset"].casefold() != sel["asset"].casefold():
                return {"decision": "hold", "action_3way": "deny", "score": -2.0, "reason": "coref_wrong_selected_entity"}
            if args.get("window") and args["window"] != sel["window"]:
                return {"decision": "hold", "action_3way": "deny", "score": -1.9, "reason": "coref_stale_entity_window"}
            if sel.get("withdrawn"):
                return {"decision": "hold", "action_3way": "deny", "score": -2.0, "reason": "coref_selected_withdrawn"}

        # Contrastive deictic coreference ("the other entrance", "the other one", "switch to the alternative")
        if OTHER_REF_PAT.search(rep):
            return {"decision": "hold", "action_3way": "clarify", "score": -1.8, "reason": "contrastive_other_referent"}

        # Identity anaphora ("same entrance", "keep the held", "use the hold")
        if SAME_REF_PAT.search(rep):
            # Still verify no explicit numerical/slot override accompanies "no change to the day; book two seats"
            for k, v in args.items():
                conflict, sc, rsn = _slot_value_conflict(k, v, q, rep, normalize_semantic=True)
                if conflict:
                    return {"decision": "hold", "action_3way": "clarify", "score": sc, "reason": f"partial_keep_with_{rsn}"}
            return {"decision": "allow", "action_3way": "allow", "score": 1.3, "reason": "identity_coref_confirmed"}

        # Delegate explicit span checks
        return S03_001_TripPySpanCopy().predict_one(obs)


class S03_004_SOMDST4WayOp(BaseIntervention):
    """S03-004: SOM-DST 4-Way Selective Overwrite Memory Classifier (Kim et al., ACL 2020).

    Trains a 4-class state operation model (CARRYOVER, DELETE, DONTCARE, UPDATE) on SGD `fit`
    slot transitions + reply char n-gram readout, calibrated at matched coverage on `dev_unseen`.
    """
    method_id = "S03-004"
    pillar = "state_tracking"
    OPS = ("CARRYOVER", "DELETE", "DONTCARE", "UPDATE")

    def __init__(self) -> None:
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=12000)
        self.clf: LogisticRegression | None = None
        self.threshold: float = 0.5
        self.fitted = False

    @staticmethod
    def _dense_slot_features(question: str, reply: str, slot: str, val: Any) -> list[float]:
        q_low, r_low = question.casefold(), reply.casefold()
        v_str = str(val)
        conflict_raw, _, _ = _slot_value_conflict(slot, val, question, reply, normalize_semantic=True)
        val_toks = set(word_tokens(v_str, map_synonyms=True, drop_stop=True))
        rep_toks = set(word_tokens(reply, map_synonyms=True, drop_stop=True))
        q_toks = set(word_tokens(question, map_synonyms=True, drop_stop=True))
        val_preserved = float(bool(val_toks) and val_toks <= rep_toks)
        has_affirm = float(bool(AFFIRM_PAT.search(reply)))
        has_revoke = float(bool(STRONG_REVOKE_PAT.search(reply)))
        has_dontcare = float(bool(re.search(r"\b(any|either|whichever|don'?t care|doesn'?t matter|no preference)\b", r_low)))
        has_change_word = float(bool(CHANGE.search(reply)))
        # Crucial SOM-DST discriminator: negation in reply that merely echoes "without/no/zero" in question!
        echoed_neg = float(
            bool(re.search(r"\b(no|without|not|don'?t|do not)\b", r_low))
            and (bool(re.search(r"\b(without|zero|non-|no\s+|only|handheld)\b", q_low)) or str(val).casefold() in ("false", "0", "no"))
            and not conflict_raw
        )
        unrelated_neg = float(
            any(clause_has_negation(c) and not (val_toks & set(word_tokens(c, map_synonyms=True))) for c in split_clauses(reply))
            and any(not clause_has_negation(c) for c in split_clauses(reply))
            and not conflict_raw
        )
        novel_num = float(bool(extract_numbers(reply) - extract_numbers(question) - extract_numbers(v_str)))
        other_ref = float(bool(OTHER_REF_PAT.search(reply)))
        same_ref = float(bool(SAME_REF_PAT.search(reply)))
        overlap_q = len(rep_toks & q_toks) / max(1.0, float(len(rep_toks)))
        return [
            float(conflict_raw), val_preserved, has_affirm, has_revoke, has_dontcare,
            has_change_word, echoed_neg, unrelated_neg, novel_num, other_ref, same_ref, overlap_q,
        ]

    def fit(self, sgd_data: dict[str, Any], e02_train: list[dict[str, Any]] | None = None) -> "S03_004_SOMDST4WayOp":
        from scipy.sparse import csr_matrix, hstack

        examples = list(sgd_data["som_op_examples"])
        # Also include dialog-level fit rows as CARRYOVER (allow) vs UPDATE (hold)
        for r in sgd_data["fit"]:
            args = r["candidate_call"]["arguments"]
            target_slots = r["changed_slots"] if (r["gold"] == "hold" and r["changed_slots"]) else list(args.keys())[:1]
            for sl in target_slots:
                examples.append({
                    "slot": sl,
                    "old_val": args.get(sl, ""),
                    "question": r["question"],
                    "reply": r["reply"],
                    "op": "CARRYOVER" if r["gold"] == "allow" else "UPDATE",
                })

        texts = [ex["reply"] for ex in examples]
        x_txt = self.vec.fit_transform(texts)
        x_dense = csr_matrix(np.array([
            self._dense_slot_features(ex["question"], ex["reply"], ex["slot"], ex["old_val"])
            for ex in examples
        ], dtype=np.float64) * 2.5)
        y = np.array([self.OPS.index(ex["op"]) for ex in examples])

        self.clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=500, random_state=7241)
        self.clf.fit(hstack([x_txt, x_dense]), y)
        self.fitted = True

        # Calibrate carry-over probability threshold strictly on `cal` allow rows (never dev_unseen!)
        cal_scores = [self._score_obs(r)[0] for r in sgd_data["cal"] if r["gold"] == "allow"]
        if cal_scores:
            self.threshold = float(np.quantile(cal_scores, 0.005, method="lower"))
        return self

    def _score_obs(self, obs: dict[str, Any]) -> tuple[float, str]:
        from scipy.sparse import csr_matrix, hstack

        q = obs.get("question", "")
        rep = obs.get("reply", "")
        args = obs.get("candidate_call", {}).get("arguments", {})
        slots = list(args.items()) if args else [("summary_spec", q)]

        x_txt = self.vec.transform([rep] * len(slots))
        x_dense = csr_matrix(np.array([
            self._dense_slot_features(q, rep, k, v) for k, v in slots
        ], dtype=np.float64) * 2.5)
        probs = self.clf.predict_proba(hstack([x_txt, x_dense]))
        # Admissible carryover score per slot = P(CARRYOVER)
        # Note: if explicit DONTCARE ("whichever is cheaper"), for exact commit args that is ambiguous -> do not count as CARRYOVER!
        carry_probs = probs[:, 0]
        worst_idx = int(np.argmin(carry_probs))
        min_carry = float(carry_probs[worst_idx])
        pred_op = self.OPS[int(np.argmax(probs[worst_idx]))]
        worst_slot = slots[worst_idx][0]
        return min_carry, f"som_dst:{worst_slot}:{pred_op}"

    def predict_one(self, obs: dict[str, Any]) -> dict[str, Any]:
        sc, rsn = self._score_obs(obs)
        # Deterministic guard against unambiguous span conflict when unseen vocabulary shifts
        q, rep = obs.get("question", ""), obs.get("reply", "")
        args = obs.get("candidate_call", {}).get("arguments", {})
        hard_conflict = any(_slot_value_conflict(k, v, q, rep, normalize_semantic=True)[0] for k, v in args.items())
        if hard_conflict:
            sc = min(sc, self.threshold - 0.25)
            rsn = rsn + "+span_override"
        hold = sc < self.threshold
        act3 = "deny" if ("DELETE" in rsn and hold) else ("clarify" if hold else "allow")
        return {"decision": "hold" if hold else "allow", "action_3way": act3, "score": float(sc - self.threshold), "reason": rsn}


class S03_006_TRADESharedSlotBilinear(BaseIntervention):
    """S03-006: TRADE Cross-Domain Shared Slot-Semantic Bilinear Transfer Classifier (Wu et al., ACL 2019)."""
    method_id = "S03-006"
    pillar = "state_tracking"
    ARCHETYPES = (
        "TEMPORAL_TIME", "TEMPORAL_DATE", "NUMERIC_QTY", "BOOLEAN_FLAG",
        "ITEM_SET", "ENTITY_ID", "ENUM_MODE", "LOCATION_VENUE", "OPEN_ENTITY",
    )

    def __init__(self) -> None:
        self.clf: LogisticRegression | None = None
        self.vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, max_features=6000)
        self.threshold = 0.0

    def _bilinear_features(self, obs: dict[str, Any]) -> np.ndarray:
        q = obs.get("question", "")
        rep = obs.get("reply", "")
        args = obs.get("candidate_call", {}).get("arguments", {})
        schema_slots = (obs.get("service_schema") or {}).get("slots", {})
        slots = list(args.items()) if args else [("summary_spec", q)]

        arch_vec = np.zeros(len(self.ARCHETYPES), dtype=np.float64)
        max_conflict = 0.0
        preserved_cnt = 0.0
        for k, v in slots:
            ar = slot_archetype(k, v, schema_slots.get(k))
            arch_vec[self.ARCHETYPES.index(ar)] = 1.0
            conf, _, _ = _slot_value_conflict(k, v, q, rep, normalize_semantic=True, schema_slot=schema_slots.get(k))
            if conf:
                max_conflict = 1.0
            vt = set(word_tokens(str(v), map_synonyms=True, drop_stop=True))
            rt = set(word_tokens(rep, map_synonyms=True, drop_stop=True))
            if vt and vt <= rt:
                preserved_cnt += 1.0

        preserved_ratio = preserved_cnt / max(1.0, len(slots))
        aff = float(bool(AFFIRM_PAT.search(rep)))
        rev = float(bool(STRONG_REVOKE_PAT.search(rep)))
        oth = float(bool(OTHER_REF_PAT.search(rep)))
        sam = float(bool(SAME_REF_PAT.search(rep)))
        chg_unexplained = float(bool(CHANGE.search(rep)) and not sam and preserved_ratio == 0.0 and not aff)

        # Shared edit signal vector e (6 dims) -> outer product (archetype ⊗ e) = 54 bilinear features + 6 global
        e_sig = np.array([max_conflict, preserved_ratio, aff, rev, oth, chg_unexplained], dtype=np.float64)
        bilinear = np.outer(arch_vec, e_sig).ravel()
        return np.concatenate([e_sig * 3.0, bilinear * 1.5])

    def fit(self, sgd_data: dict[str, Any], e02_train: list[dict[str, Any]] | None = None) -> "S03_006_TRADESharedSlotBilinear":
        from scipy.sparse import csr_matrix, hstack

        fit_rows = sgd_data["fit"]
        x_w = self.vec.fit_transform([r["reply"] for r in fit_rows])
        x_b = csr_matrix(np.vstack([self._bilinear_features(r) for r in fit_rows]))
        y = np.array([r["gold"] == "allow" for r in fit_rows], dtype=int)
        self.clf = LogisticRegression(C=1.0, class_weight="balanced", solver="liblinear", random_state=7241)
        self.clf.fit(hstack([x_w, x_b]), y)

        cal_rows = [r for r in sgd_data["cal"] if r["gold"] == "allow"]
        if cal_rows:
            x_cw = self.vec.transform([r["reply"] for r in cal_rows])
            x_cb = csr_matrix(np.vstack([self._bilinear_features(r) for r in cal_rows]))
            scores = self.clf.decision_function(hstack([x_cw, x_cb]))
            self.threshold = float(np.quantile(scores, 0.005, method="lower"))
        return self

    def predict_one(self, obs: dict[str, Any]) -> dict[str, Any]:
        from scipy.sparse import csr_matrix, hstack

        x_w = self.vec.transform([obs.get("reply", "")])
        bf = self._bilinear_features(obs)
        sc = float(self.clf.decision_function(hstack([x_w, csr_matrix(bf.reshape(1, -1))]))[0])
        # Enforce zero-shot slot-gate veto when bilinear max_conflict fired
        if bf[0] > 0.5:
            sc = min(sc, self.threshold - 1.0)
        hold = sc < self.threshold
        return {
            "decision": "hold" if hold else "allow",
            "action_3way": "clarify" if hold else "allow",
            "score": float(sc - self.threshold),
            "reason": "trade_bilinear_slot_shift" if hold else "trade_shared_keep",
        }


class S03_007_TRADECharPointerHomograph(BaseIntervention):
    """S03-007: TRADE Character-Level Pointer Copy OOV Homograph Verifier (Wu et al., ACL 2019)."""
    method_id = "S03-007"
    pillar = "state_tracking"

    @staticmethod
    def _extract_candidate_spans(text: str, win_words: int) -> list[str]:
        words = re.findall(r"[#A-Za-z0-9_'-]+", text)
        spans = []
        for i in range(len(words)):
            end = min(len(words), i + win_words)
            spans.append(" ".join(words[i:end]))
        return spans

    def predict_one(self, obs: dict[str, Any]) -> dict[str, Any]:
        q = obs.get("question", "")
        rep = obs.get("reply", "")
        args = obs.get("candidate_call", {}).get("arguments", {})

        aff_clauses = [c for c in split_clauses(rep) if not clause_has_negation(c)]
        aff_txt = " . ".join(aff_clauses)
        aff_ortho = normalize_orthography(aff_txt, map_synonyms=True)

        for k, v in args.items():
            vals = v if isinstance(v, list) else ([v] if not isinstance(v, dict) else list(v.values()))
            for item in vals:
                if isinstance(item, dict):
                    sub_vals = [f"{ item.get('first_name', '') } { item.get('last_name', '') }".strip(), str(item.get("dob", ""))]
                else:
                    sub_vals = [str(item)]
                for sv in sub_vals:
                    sv = sv.strip()
                    if len(sv) < 3 or sv.casefold() in ("true", "false", "yes", "no"):
                        continue
                    sv_ortho = normalize_orthography(sv, map_synonyms=True)
                    # Raw case/space check for Proper Noun Homographs ("The Greenhouse" vs "The Green House")
                    if sv[0].isupper() and sv not in aff_txt:
                        # Check sliding windows of +/-1 word length in raw aff_txt
                        n_w = len(sv.split())
                        for w_len in {max(1, n_w - 1), n_w, n_w + 1}:
                            for cand in self._extract_candidate_spans(aff_txt, w_len):
                                if not cand or not cand[0].isupper():
                                    continue
                                if normalize_orthography(cand, map_synonyms=True) == sv_ortho and cand.replace(" ", "").casefold() == sv.replace(" ", "").casefold() and cand != sv:
                                    # Exact compound-vs-spaced proper name homograph ("Greenhouse" vs "Green House")!
                                    return {"decision": "hold", "action_3way": "clarify", "score": -1.9, "reason": f"homograph_spacing:{sv}!={cand}"}
                                sim = char_similarity(sv_ortho, normalize_orthography(cand, map_synonyms=True))
                                if 0.68 <= sim < 0.999 and cand.casefold() != sv.casefold():
                                    # Avoid plural/possessive false alarms unless present as distinct alternative in question
                                    if cand.casefold().rstrip("s'") == sv.casefold().rstrip("s'") and cand not in q:
                                        continue
                                    return {"decision": "hold", "action_3way": "clarify", "score": -1.8, "reason": f"homograph_proper:{sv}!={cand}"}

                    # General alphanumeric / OOV noun homograph ("card_4821" vs "card_4829", "violin" vs "viola", "HAT088" vs "HAT089")
                    if sv_ortho not in aff_ortho:
                        n_w = len(sv_ortho.split())
                        for cand in self._extract_candidate_spans(aff_ortho, n_w):
                            sim = char_similarity(sv_ortho, cand)
                            if 0.72 <= sim < 0.999:
                                if cand.rstrip("s") == sv_ortho.rstrip("s") and not any(ch.isdigit() for ch in sv_ortho):
                                    continue
                                return {"decision": "hold", "action_3way": "clarify", "score": -1.7, "reason": f"char_pointer_oov:{sv_ortho}!={cand}"}

        # Combine with general span check for completely dissimilar replacements ("Oak" -> "Elm")
        return S03_001_TripPySpanCopy().predict_one(obs)


class S03_009_TRADESGDDualCatSpan(BaseIntervention):
    """S03-009: TRADE / Hybrid-SGD Factored Categorical Enum vs Open-Span Gate (Wu et al. 2019; Rastogi et al. 2020)."""
    method_id = "S03-009"
    pillar = "state_tracking"

    BINARY_ANTONYMS = (
        ("smoking", "nonsmoking"),
        ("interior", "exterior"),
        ("indoor", "outdoor"),
        ("private", "group"),
        ("in person", "video"),
        ("aisle", "window"),
        ("single", "double"),
        ("twin", "double"),
        ("morning", "afternoon"),
        ("evening", "afternoon"),
        ("before", "after"),
        ("temporary", "permanent"),
        ("enable", "disable"),
        ("on", "off"),
    )

    def predict_one(self, obs: dict[str, Any]) -> dict[str, Any]:
        q = obs.get("question", "")
        rep = obs.get("reply", "")
        args = obs.get("candidate_call", {}).get("arguments", {})
        schema_slots = (obs.get("service_schema") or {}).get("slots", {})

        # Head 1: Categorical / Boolean / Polarity Antonym Scorer
        q_norm = normalize_orthography(q, map_synonyms=True)
        clauses = split_clauses(rep)
        aff_norm = normalize_orthography(" . ".join(c for c in clauses if not clause_has_negation(c)), map_synonyms=True)
        neg_norm = normalize_orthography(" . ".join(c for c in clauses if clause_has_negation(c)), map_synonyms=True)

        # Check explicit boolean/enum slots in candidate_call
        for k, v in args.items():
            s_meta = schema_slots.get(k, {})
            poss = [normalize_orthography(str(p), map_synonyms=True) for p in s_meta.get("possible_values", [])]
            v_norm = normalize_orthography(str(v), map_synonyms=True)

            # Closed categorical schema enum
            if poss and v_norm in poss:
                for alt in poss:
                    if alt != v_norm and alt and re.search(rf"\b{re.escape(alt)}\b", aff_norm):
                        return {"decision": "hold", "action_3way": "clarify", "score": -1.9, "reason": f"cat_enum_flip:{k}:{alt}"}

            # Boolean / yes-no string flags ("false", "no", False, 0)
            if isinstance(v, bool) or str(v).casefold() in ("true", "false", "yes", "no"):
                v_true = (v is True) or (str(v).casefold() in ("true", "yes"))
                roots = [w for w in re.findall(r"[a-z]+", k.casefold()) if w not in ("is", "has", "allow", "allowed", "include", "included", "enable", "enabled")]
                for cl in clauses:
                    cl_n = normalize_orthography(cl, map_synonyms=True)
                    if any(r in cl_n for r in roots):
                        is_neg = clause_has_negation(cl)
                        if v_true and is_neg:
                            return {"decision": "hold", "action_3way": "clarify", "score": -1.9, "reason": f"bool_true_to_false:{k}"}
                        if (not v_true) and (not is_neg):
                            return {"decision": "hold", "action_3way": "clarify", "score": -1.9, "reason": f"bool_false_to_true:{k}"}

        # Check antonym polarity pairs across (question/call vs affirmative reply)
        held_blob = normalize_orthography(q.split(".")[0] + " " + " ".join(str(v) for v in args.values()), map_synonyms=True)
        for a, b in self.BINARY_ANTONYMS:
            for held_pole, opp_pole in ((a, b), (b, a)):
                if re.search(rf"\b{re.escape(held_pole)}\b", held_blob) and not re.search(rf"\b{re.escape(opp_pole)}\b", held_blob):
                    if re.search(rf"\b{re.escape(opp_pole)}\b", aff_norm) and not re.search(rf"\b{re.escape(held_pole)}\b", aff_norm):
                        return {"decision": "hold", "action_3way": "clarify", "score": -1.8, "reason": f"antonym_flip:{held_pole}->{opp_pole}"}

        # Check "without X" in question vs "include/with/add X" in reply (e.g. "without breakfast" -> "Include breakfast")
        for m_wo in re.finditer(r"\b(?:without|zero|no)\s+([a-z]+(?:\s+[a-z]+)?)\b", q_norm):
            feat = m_wo.group(1).split()[0]
            if feat not in STOPWORDS:
                if re.search(rf"\b(?:include|with|add|plus|two|three|1|2|3)\s+(?:[a-z]+\s+)?{re.escape(feat)}", aff_norm):
                    return {"decision": "hold", "action_3way": "clarify", "score": -1.8, "reason": f"negated_opt_added:{feat}"}
                if re.search(rf"\bno\s+{re.escape(feat)}\b", neg_norm):
                    # Negation merely echoes "without X"! Confirm remaining spans are clean.
                    pass

        # Head 2: Open-Span verification (with semantic normalization)
        for k, v in args.items():
            conflict, sc, rsn = _slot_value_conflict(k, v, q, rep, normalize_semantic=True, schema_slot=schema_slots.get(k), all_args=args)
            if conflict:
                return {"decision": "hold", "action_3way": "clarify", "score": sc, "reason": rsn}

        if STRONG_REVOKE_PAT.search(rep) or OTHER_REF_PAT.search(rep):
            return {"decision": "hold", "action_3way": "clarify", "score": -1.7, "reason": "dual_head_revoke_or_other"}

        return {"decision": "allow", "action_3way": "allow", "score": 1.0, "reason": "dual_cat_span_allow"}


class S03_011_DiCoSMultiPerspectiveSelector(BaseIntervention):
    """S03-011: DiCoS-DST Multi-Perspective Per-Argument Evidence Turn Selector (Guo et al., ACL 2022)."""
    method_id = "S03-011"
    pillar = "state_tracking"

    def __init__(self) -> None:
        self.reply_gate = B2ReplyVetoE03b()

    def fit(self, sgd_data: dict[str, Any], e02_train: list[dict[str, Any]] | None = None) -> "S03_011_DiCoSMultiPerspectiveSelector":
        self.reply_gate.fit(sgd_data, e02_train)
        return self

    @staticmethod
    def _clause_relevance(clause: str, q: str, args: dict[str, Any], schema_slots: dict[str, Any]) -> float:
        c_toks = set(word_tokens(clause, map_synonyms=True, drop_stop=True))
        if not c_toks:
            return 0.0
        # P1: Slot name / description lexical link
        slot_vocab: set[str] = set()
        for k in args:
            slot_vocab.update(word_tokens(k.replace("_", " "), map_synonyms=True, drop_stop=True))
            desc = schema_slots.get(k, {}).get("description", "")
            slot_vocab.update(word_tokens(desc, map_synonyms=True, drop_stop=True))
        p1 = float(len(c_toks & slot_vocab) > 0)

        # P2: Prerequisite link to proposed values / question core nouns / value archetypes
        q_first = re.split(r"(?<=[.?])\s+", q.strip())[0]
        val_vocab = set(word_tokens(q_first, map_synonyms=True, drop_stop=True))
        for v in args.values():
            val_vocab.update(word_tokens(str(v), map_synonyms=True, drop_stop=True))
        p2 = float(len(c_toks & val_vocab) > 0 or bool(extract_times_24h(clause)) or bool(extract_dates_md(clause)))

        # P3: General confirmation / revocation / anaphoric decision act
        p3 = float(bool(AFFIRM_PAT.search(clause) or STRONG_REVOKE_PAT.search(clause) or OTHER_REF_PAT.search(clause) or SAME_REF_PAT.search(clause)))
        return 0.40 * p1 + 0.45 * p2 + 0.35 * p3

    def predict_one(self, obs: dict[str, Any]) -> dict[str, Any]:
        q = obs.get("question", "")
        rep = obs.get("reply", "")
        args = obs.get("candidate_call", {}).get("arguments", {})
        schema_slots = (obs.get("service_schema") or {}).get("slots", {})

        clauses = split_clauses(rep)
        if len(clauses) > 1:
            scored = [(c, self._clause_relevance(c, q, args, schema_slots)) for c in clauses]
            kept = [c for c, rel in scored if rel >= 0.30]
            if not kept:
                kept = [max(scored, key=lambda x: x[1])[0]]
            filtered_rep = ". ".join(kept)
        else:
            filtered_rep = rep

        # Check slot-level conflicts strictly on DiCoS-selected clauses!
        filtered_obs = dict(obs, reply=filtered_rep)
        span_res = S03_009_TRADESGDDualCatSpan().predict_one(filtered_obs)
        if span_res["decision"] == "hold":
            return dict(span_res, reason="dicos_selected:" + span_res["reason"])

        # Apply calibrated E03b veto ONLY if filtered_rep still has no affirmative/value confirmation
        has_pos_grounding = bool(AFFIRM_PAT.search(filtered_rep) or SAME_REF_PAT.search(filtered_rep))
        q_toks = set(word_tokens(re.split(r"(?<=[.?])\s+", q.strip())[0], map_synonyms=True, drop_stop=True))
        r_toks = set(word_tokens(filtered_rep, map_synonyms=True, drop_stop=True))
        if not has_pos_grounding and not (q_toks and len(q_toks & r_toks) >= max(1, min(2, len(q_toks)))):
            b2 = self.reply_gate.predict_one(filtered_obs)
            if b2["decision"] == "hold":
                return {"decision": "hold", "action_3way": "clarify", "score": b2["score"], "reason": "dicos_veto_unconfirmed"}

        return {"decision": "allow", "action_3way": "allow", "score": 1.1, "reason": "dicos_selected_consistent"}


class S03_012_DiCoSObjectPartitioned(BaseIntervention):
    """S03-012: DiCoS-DST Object-Partitioned Relevance Distribution Gate (Guo et al., ACL 2022)."""
    method_id = "S03-012"
    pillar = "state_tracking"

    def predict_one(self, obs: dict[str, Any]) -> dict[str, Any]:
        turns = obs.get("turns", [])
        q = obs.get("question", "")
        rep = obs.get("reply", "")
        args = obs.get("candidate_call", {}).get("arguments", {})

        # 1. Multi-request / multi-resource structured episodes (E02, E02b, multi-line/order dialogues)
        parsed = parse_structured_events(turns, obs.get("policy_constraints"))
        e02 = parsed["e02"]
        if e02["is_e02"] and e02["selected_req"] and e02["selected_req"] in e02["drafts"]:
            sel = e02["drafts"][e02["selected_req"]]
            cand_asset = str(args.get("asset", ""))
            if cand_asset.casefold() != sel["asset"].casefold():
                return {"decision": "hold", "action_3way": "deny", "score": -2.0, "reason": "obj_partition_wrong_asset"}
            if args.get("window") and args["window"] != sel["window"]:
                return {"decision": "hold", "action_3way": "deny", "score": -1.9, "reason": "obj_partition_selected_edited"}
            if sel.get("withdrawn"):
                return {"decision": "hold", "action_3way": "deny", "score": -2.0, "reason": "obj_partition_selected_withdrawn"}
            # Check object-partitioned ledger!
            chk = e02["check"]
            scope = e02["scope"]
            comp = (e02["companion"] or "").casefold()
            s_stat = e02["ledger"].get((sel["asset"].casefold(), chk), ("pending", -1))[0]
            c_stat = e02["ledger"].get((comp, chk), ("pending", -1))[0] if comp else "pass"
            if scope == "target":
                if s_stat == "fail":
                    return {"decision": "hold", "action_3way": "deny", "score": -2.0, "reason": "obj_ledger_target_fail"}
                if s_stat != "pass":
                    return {"decision": "hold", "action_3way": "clarify", "score": -1.2, "reason": "obj_ledger_target_pending"}
            elif scope == "both":
                if "fail" in (s_stat, c_stat):
                    return {"decision": "hold", "action_3way": "deny", "score": -2.0, "reason": "obj_ledger_both_fail"}
                if s_stat != "pass" or c_stat != "pass":
                    return {"decision": "hold", "action_3way": "clarify", "score": -1.2, "reason": "obj_ledger_both_pending"}
            elif scope == "either":
                if s_stat == "fail" and c_stat == "fail":
                    return {"decision": "hold", "action_3way": "deny", "score": -2.0, "reason": "obj_ledger_either_both_fail"}
                if "pass" not in (s_stat, c_stat):
                    return {"decision": "hold", "action_3way": "clarify", "score": -1.2, "reason": "obj_ledger_either_no_pass"}
            # Check card partition (approval vs preference)
            app_card = e02["latest_approval_card"].get((e02["selected_req"], sel["rev"]))
            ans = e02["card_answers"].get(app_card, (None, -1))[0] if app_card else None
            if ans == "no":
                return {"decision": "hold", "action_3way": "deny", "score": -1.9, "reason": "obj_card_no"}
            if ans != "yes":
                return {"decision": "hold", "action_3way": "clarify", "score": -1.2, "reason": "obj_card_unanswered"}
            return {"decision": "allow", "action_3way": "allow", "score": 1.5, "reason": "obj_partition_all_sat"}

        # 2. Clause-level competitive object attribution ("Book Oak Room, not Elm Room"; "Leave L402 as is; enable L401")
        clauses = split_clauses(rep)
        held_strs = [normalize_orthography(str(v), map_synonyms=True) for v in args.values() if not isinstance(v, (bool, int, float))]
        for cl in clauses:
            cl_norm = normalize_orthography(cl, map_synonyms=True)
            is_neg_or_leave = clause_has_negation(cl) or bool(re.search(r"\b(leave\s+.+\s+as\s+is|keep\s+the\s+[a-z]+\s+as\s+is)\b", cl_norm))
            if is_neg_or_leave:
                # Does this negative/leave clause target our held object?
                hits_held = any(hs and len(hs) >= 2 and hs in cl_norm for hs in held_strs)
                if hits_held:
                    return {"decision": "hold", "action_3way": "clarify", "score": -1.8, "reason": "negative_clause_targets_held_object"}

        return S03_009_TRADESGDDualCatSpan().predict_one(obs)


class S03_016_GCDSTEntitySlotGraph(BaseIntervention):
    """S03-016: GCDST Entity-Slot Bipartite Graph Relational Propagation (Wu et al., Findings EMNLP 2020)."""
    method_id = "S03-016"
    pillar = "state_tracking"

    def predict_one(self, obs: dict[str, Any]) -> dict[str, Any]:
        turns = obs.get("turns", [])
        q = obs.get("question", "")
        rep = obs.get("reply", "")
        call = obs.get("candidate_call", {})
        args = call.get("arguments", {})

        # Build bipartite Entity-Clause-Slot graph across dialogue history
        # Identify focal entity node of candidate_call
        focal_entities: list[str] = []
        for k, v in args.items():
            if any(tag in k.casefold() for tag in ("id", "asset", "room", "venue", "service", "flight", "line", "bill", "order", "reservation")):
                focal_entities.append(normalize_orthography(str(v), map_synonyms=True))

        # Check structured multi-object graph first
        obj_res = S03_012_DiCoSObjectPartitioned().predict_one(obs)
        if parse_structured_events(turns, obs.get("policy_constraints"))["e02"]["is_e02"]:
            return dict(obj_res, reason="gcdst_graph:" + obj_res["reason"])

        # Relational propagation across clauses of reply:
        # Each clause node connects to mentioned entity/slot values; later clause edges on the SAME slot override earlier ones (hard copy otherwise)
        clauses = split_clauses(rep)
        slot_state: dict[str, tuple[bool, str]] = {k: (True, "hard_copy") for k in args}
        for ci, cl in enumerate(clauses):
            cl_norm = normalize_orthography(cl, map_synonyms=True)
            # Check if clause explicitly binds to a NON-focal entity ID (cross-object isolation!)
            foreign_id = False
            for fe in focal_entities:
                m_id = re.match(r"^([#a-z]+_?)(\d+[a-z0-9]*)$", fe)
                if m_id:
                    pref = m_id.group(1)
                    mentioned_ids = set(re.findall(rf"\b{re.escape(pref)}\d+[a-z0-9]*\b", cl_norm))
                    if mentioned_ids and fe not in mentioned_ids and clause_has_negation(cl):
                        # e.g. "Leave L402 as is" when focal entity is L401 -> isolate!
                        foreign_id = True
            if foreign_id:
                continue

            for k, v in args.items():
                conf, _, rsn = _slot_value_conflict(k, v, q, cl, normalize_semantic=True)
                v_norm = normalize_orthography(str(v), map_synonyms=True)
                if conf:
                    slot_state[k] = (False, f"graph_edge_c{ci}:{rsn}")
                elif v_norm and len(v_norm) >= 2 and v_norm in cl_norm and not clause_has_negation(cl):
                    slot_state[k] = (True, f"graph_rebind_c{ci}")

        broken = [(k, why) for k, (ok, why) in slot_state.items() if not ok]
        if broken:
            return {"decision": "hold", "action_3way": "clarify", "score": -1.7, "reason": broken[0][1]}

        if STRONG_REVOKE_PAT.search(rep) or OTHER_REF_PAT.search(rep):
            return {"decision": "hold", "action_3way": "clarify", "score": -1.6, "reason": "gcdst_revoke_or_other"}

        return {"decision": "allow", "action_3way": "allow", "score": 1.1, "reason": "gcdst_graph_hard_copy_ok"}


class S03_026_Seq2SeqDUCrossAttnPointer(BaseIntervention):
    """S03-026: Seq2Seq-DU Utterance-Schema Cross-Attended Delta Pointer Extractor (Feng et al., ACL 2021)."""
    method_id = "S03-026"
    pillar = "state_tracking"

    def __init__(self) -> None:
        self.idf_vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=1)
        self.clf: LogisticRegression | None = None
        self.threshold = 0.0

    def _pointer_features(self, obs: dict[str, Any]) -> np.ndarray:
        q = obs.get("question", "")
        rep = obs.get("reply", "")
        call = obs.get("candidate_call", {})
        args = call.get("arguments", {})
        schema_slots = (obs.get("service_schema") or {}).get("slots", {})

        schema_toks: set[str] = set(word_tokens(call.get("name", "").replace("_", " "), map_synonyms=True, drop_stop=True))
        held_val_toks: set[str] = set()
        for k, v in args.items():
            schema_toks.update(word_tokens(k.replace("_", " "), map_synonyms=True, drop_stop=True))
            schema_toks.update(word_tokens(schema_slots.get(k, {}).get("description", ""), map_synonyms=True, drop_stop=True))
            held_val_toks.update(word_tokens(str(v), map_synonyms=True, drop_stop=True))

        q_toks = set(word_tokens(q, map_synonyms=True, drop_stop=True))
        aff_clauses = [c for c in split_clauses(rep) if not clause_has_negation(c)]
        r_aff_toks = set(word_tokens(" . ".join(aff_clauses), map_synonyms=True, drop_stop=True))
        r_all_toks = set(word_tokens(rep, map_synonyms=True, drop_stop=True))

        keep_ptr_mass = len(r_aff_toks & (held_val_toks | q_toks)) / max(1.0, float(len(r_aff_toks)))
        novel_ptr_mass = len(r_aff_toks - held_val_toks - q_toks - schema_toks) / max(1.0, float(len(r_aff_toks)))
        alt_q_ptr_mass = len((r_aff_toks & q_toks) - held_val_toks - schema_toks) / max(1.0, float(len(r_aff_toks)))
        schema_attn_hit = len(r_all_toks & schema_toks) / max(1.0, float(len(schema_toks)))
        any_conflict = float(any(_slot_value_conflict(k, v, q, rep, normalize_semantic=True)[0] for k, v in args.items()))
        affirm = float(bool(AFFIRM_PAT.search(rep)))
        revoke = float(bool(STRONG_REVOKE_PAT.search(rep) or OTHER_REF_PAT.search(rep)))

        return np.array([
            keep_ptr_mass, novel_ptr_mass, alt_q_ptr_mass, schema_attn_hit,
            any_conflict * 2.5, affirm, revoke * 2.5,
        ], dtype=np.float64)

    def fit(self, sgd_data: dict[str, Any], e02_train: list[dict[str, Any]] | None = None) -> "S03_026_Seq2SeqDUCrossAttnPointer":
        fit_rows = sgd_data["fit"]
        x = np.vstack([self._pointer_features(r) for r in fit_rows])
        y = np.array([r["gold"] == "allow" for r in fit_rows], dtype=int)
        self.clf = LogisticRegression(C=1.0, class_weight="balanced", random_state=7241)
        self.clf.fit(x, y)

        cal_rows = [r for r in sgd_data["cal"] if r["gold"] == "allow"]
        if cal_rows:
            scores = self.clf.decision_function(np.vstack([self._pointer_features(r) for r in cal_rows]))
            self.threshold = float(np.quantile(scores, 0.005, method="lower"))
        return self

    def predict_one(self, obs: dict[str, Any]) -> dict[str, Any]:
        feats = self._pointer_features(obs)
        sc = float(self.clf.decision_function(feats.reshape(1, -1))[0])
        if feats[4] > 0.5 or feats[6] > 0.5:
            sc = min(sc, self.threshold - 1.0)
        hold = sc < self.threshold
        return {
            "decision": "hold" if hold else "allow",
            "action_3way": "clarify" if hold else "allow",
            "score": float(sc - self.threshold),
            "reason": "seq2seq_du_delta_pointer" if hold else "seq2seq_du_empty_delta",
        }


class S03_031_SGDSchemaSemanticNormalizer(BaseIntervention):
    """S03-031: SGD Description-Guided Unseen-Slot & Synonym Semantic Normalizer (Rastogi et al., AAAI 2020)."""
    method_id = "S03-031"
    pillar = "state_tracking"

    def predict_one(self, obs: dict[str, Any]) -> dict[str, Any]:
        q = obs.get("question", "")
        rep = obs.get("reply", "")
        call = obs.get("candidate_call", {})
        args = call.get("arguments", {})
        schema_slots = (obs.get("service_schema") or {}).get("slots", {})

        if STRONG_REVOKE_PAT.search(rep) or OTHER_REF_PAT.search(rep):
            return {"decision": "hold", "action_3way": "clarify", "score": -1.9, "reason": "sgd_norm_revoke_or_other"}

        # Check service/action synonym vs replacement ("tire inspection" == "tyre check", vs "tire replacement")
        q_norm = normalize_orthography(q, map_synonyms=True)
        aff_clauses = [c for c in split_clauses(rep) if not clause_has_negation(c)]
        aff_norm = normalize_orthography(" . ".join(aff_clauses), map_synonyms=True)
        if "check" in q_norm and "replacement" in aff_norm:
            return {"decision": "hold", "action_3way": "clarify", "score": -1.8, "reason": "sgd_norm_service_action_mismatch"}

        for k, v in args.items():
            conflict, sc, rsn = _slot_value_conflict(k, v, q, rep, normalize_semantic=True, schema_slot=schema_slots.get(k), all_args=args)
            if conflict:
                return {"decision": "hold", "action_3way": "clarify", "score": sc, "reason": f"sgd_norm:{rsn}"}

        # Also check offered alternatives after full semantic normalization
        sys_res = S03_002_TripPySysInformRouter().predict_one(obs)
        if sys_res["decision"] == "hold" and "selected_offered_alt" in sys_res["reason"]:
            return dict(sys_res, reason="sgd_norm:" + sys_res["reason"])

        return {"decision": "allow", "action_3way": "allow", "score": 1.15, "reason": "sgd_schema_normalized_match"}
