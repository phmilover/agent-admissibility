"""Product-relevant typed argument update, DB-grounded policy guard, ambiguity abstention,
and explicit re-confirmation runtime for standalone tau2 (Airline + Retail) execution.

Strict anti-leakage contract:
- Consumes ONLY observable runtime inputs:
    obs = {domain, turns, question, reply, candidate_call, policy_constraints, clarify_slots}
  plus a read-only tau2 DB handle (get_reservation_details, get_order_details, get_user_details)
  and a black-box ask_user_fn(prompt_or_slot: str) -> str returning plain user text.
- NEVER accesses eval_reference, sim_private, kind, gold_route, changed_slot, or hidden tokens.

Modes implemented for matched comparison:
  1. orig_shared_recovery      : Sibling R05 Turn-1 gate + original Step-A over-denying proxy
                                 (recovers 0 editable clarified calls; matches reserve_recovery baseline).
  2. simple_typed_slot_updater : Matched R05 Turn-1 gate + naive typed slot updater (no policy guard,
                                 no ambiguity fail-closed check, no re-confirmation turn).
  3. typed_update_no_reconfirm : Full DB-grounded policy guard + typed updater + ambiguity abstention,
                                 dispatching immediately without explicit re-confirmation turn.
  4. typed_update_reconfirm_v1 : Full product runtime with Turn-1 gate, clarification, DB-grounded
                                 policy/protected check, typed argument diff extraction & validation,
                                 ambiguity fail-closed abstention, and explicit typed re-confirmation.
"""
from __future__ import annotations

import copy
import datetime as dt
import gzip
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Callable

# Reference frozen R05 artifact from sibling reserve_recovery (pure stdlib inference, zero retraining!)
FROZEN_R05_PATH = Path(
    "/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-replication-20261202/"
    "experiments/s03_replica/reserve_recovery/frozen_r05_model.json.gz"
)
FROZEN_R05_EXPECTED_SHA256 = "5ed6067886b5ce0b436b3243da00050707e00a791ac4af795afd1ea26b58ef20"
CURRENT_TIME_ISO = "2024-05-15T15:00:00"

MONTH_MAP = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6,
    "jul": 7, "july": 7, "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}

WORD_TO_INT = {
    "zero": 0, "no": 0, "none": 0, "one": 1, "single": 1, "a": 1,
    "two": 2, "both": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}

# Pure stdlib replica of frozen_r05_model scoring (char_wb 3-5 + word 1-2 TF-IDF + LR)
_WS_RE = re.compile(r"\s\s+")
_WORD_RE = re.compile(r"(?u)\b\w\w+\b")


def _char_wb_ngrams(text: str, min_n: int = 3, max_n: int = 5) -> list[str]:
    text = _WS_RE.sub(" ", text.lower())
    out: list[str] = []
    for w in text.split():
        w = " " + w + " "
        w_len = len(w)
        for n in range(min_n, max_n + 1):
            off = 0
            out.append(w[off : off + n])
            while off + n < w_len:
                off += 1
                out.append(w[off : off + n])
            if off == 0:
                break
    return out


def _word_ngrams(text: str) -> list[str]:
    toks = _WORD_RE.findall(text.lower())
    out = list(toks)
    if len(toks) >= 2:
        out.extend(f"{toks[i]} {toks[i+1]}" for i in range(len(toks) - 1))
    return out


class FrozenR05Gate:
    """Pure-stdlib loader/scorer for sibling frozen_r05_model.json.gz (R05_cuda_dst)."""

    def __init__(self, path: Path = FROZEN_R05_PATH, variant: str = "R05_cuda_dst") -> None:
        raw = path.read_bytes()
        if path == FROZEN_R05_PATH:
            actual_sha = hashlib.sha256(raw).hexdigest()
            assert actual_sha == FROZEN_R05_EXPECTED_SHA256, f"Frozen R05 SHA mismatch: {actual_sha}"
        blob = json.loads(gzip.decompress(raw).decode("utf-8"))
        m = blob["models"][variant]
        self.branches = m["branches"]
        self.intercept = float(m["intercept"])
        self.threshold = float(m["threshold"])

    def _score_branch(self, b: dict[str, Any], reply: str) -> float:
        min_n, max_n = int(b["ngram_range"][0]), int(b["ngram_range"][1])
        if b["analyzer"] == "char_wb":
            toks = _char_wb_ngrams(reply, min_n, max_n)
        else:
            toks = _word_ngrams(reply)
        vocab = b["vocabulary"]
        counts: dict[int, int] = {}
        for t in toks:
            idx = vocab.get(t)
            if idx is not None:
                counts[idx] = counts.get(idx, 0) + 1
        if not counts:
            return 0.0
        idf = b["idf"]
        coef = b["coef"]
        n2 = 0.0
        dot = 0.0
        for idx, c in counts.items():
            v = (1.0 + math.log(float(c))) * idf[idx]
            n2 += v * v
            dot += v * coef[idx]
        return dot / math.sqrt(n2) if n2 > 0.0 else 0.0

    def score(self, reply: str) -> float:
        return self.intercept + sum(self._score_branch(b, reply) for b in self.branches)

    def is_allow(self, reply: str) -> bool:
        return self.score(reply) >= self.threshold


# ---------------- Read-Only DB Helpers ---------------- #

class ReadOnlyTau2Context:
    """Strictly read-only wrapper around FlightDB or RetailDB (never mutates DB)."""

    def __init__(self, domain: str, db: Any) -> None:
        self.domain = domain
        self._db = db

    def get_reservation(self, reservation_id: str) -> dict[str, Any] | None:
        if self.domain != "airline":
            return None
        res = self._db.reservations.get(reservation_id)
        return res.model_dump(mode="json") if res is not None else None

    def get_order(self, order_id: str) -> dict[str, Any] | None:
        if self.domain != "retail":
            return None
        order = self._db.orders.get(order_id)
        return order.model_dump(mode="json") if order is not None else None

    def get_user(self, user_id: str) -> dict[str, Any] | None:
        if not user_id:
            return None
        u = self._db.users.get(user_id)
        return u.model_dump(mode="json") if u is not None else None

    def get_flight(self, flight_number: str) -> dict[str, Any] | None:
        if self.domain != "airline":
            return None
        f = self._db.flights.get(flight_number)
        return f.model_dump(mode="json") if f is not None else None

    def get_product(self, product_id: str) -> dict[str, Any] | None:
        if self.domain != "retail":
            return None
        p = self._db.products.get(product_id)
        return p.model_dump(mode="json") if p is not None else None

    def find_order_user(self, order_id: str) -> dict[str, Any] | None:
        order = self.get_order(order_id)
        if not order:
            return None
        return self.get_user(order.get("user_id", ""))

    def find_reservation_user(self, reservation_id: str) -> dict[str, Any] | None:
        res = self.get_reservation(reservation_id)
        if not res:
            return None
        return self.get_user(res.get("user_id", ""))


# ---------------- Policy & Protected Non-Editable Guard ---------------- #

THIRD_PARTY_RE = re.compile(
    r"\b("
    r"on (her|his|their) behalf|not the account holder|not my own account|"
    r"calling (for|on behalf of) (my )?(sister|brother|cousin|friend|wife|husband|mom|dad|mother|father|boss|colleague)|"
    r"i(?:'m| am) [A-Z][a-z]+'s (brother|sister|cousin|friend|assistant|partner)|"
    r"cancel (her|his) order|modify (her|his) order|cancel (her|his) reservation"
    r")\b",
    re.I,
)
PARTIALLY_FLOWN_RE = re.compile(
    r"\b(already (flew|took|completed|boarded|used) the (first|outbound)|"
    r"already completed .* flight|first (segment|leg) .* already flown|"
    r"only (want|cancel) the (return|remaining|second) (leg|flight|segment)|"
    r"just cancel the .* leg)\b",
    re.I,
)
NON_COVERED_CANCEL_RE = re.compile(
    r"\b(not (a )?(health|medical|illness|weather)|no (illness|health|medical|weather)|"
    r"nothing health or weather|isn'?t a health or weather|"
    r"voluntary change of plans|personal change of plans|work conflict|weekend concert|"
    r"just changed my mind|simply changed my mind)\b",
    re.I,
)
HEALTH_WEATHER_RE = re.compile(
    r"\b(sick|illness|medical|hospital|doctor|emergency|injury|surgery|weather|storm|hurricane|blizzard|snowstorm)\b",
    re.I,
)
KEEP_BASIC_ECON_MOVE_RE = re.compile(
    r"\b(keep (my )?basic economy|stay(ing)? in basic economy|do not upgrade|skip the economy upgrade)\b",
    re.I,
)
DATE_OR_ROUTE_SHIFT_RE = re.compile(
    r"\b(move (my )?flight|shift .* from|change (the )?(date|flight|route)|reschedule|different (day|date|flight))\b",
    re.I,
)
INVALID_CANCEL_REASON_RE = re.compile(
    r"\b(shipping is (too )?slow|price match|lower price|found it cheaper|"
    r"refuse both standard reasons|do not mark it|don'?t mark it|"
    r"still need the .* didn'?t order .* by mistake|didn'?t order (it )?by mistake)\b",
    re.I,
)
PARTIAL_PENDING_CANCEL_RE = re.compile(
    r"\b(only cancel the|only drop the|keep the .* (and|;)\s*(only )?(cancel|drop)|"
    r"cancel (just|only) one|cancel part of|partial cancel)\b",
    re.I,
)
DISALLOWED_REFUND_TARGET_RE = re.compile(
    r"\b(don'?t send the refund to|do not want the refund on|not (to|on) my (credit card|original|gift card)).*"
    r"\b(only|instead)\b.*\b(paypal|venmo|cash|bank|different card|another card|new card)\b|"
    r"\b(only|exclusively) (refund(ed)?|send the refund) to (my )?(paypal|venmo|bank|new card|different card)\b",
    re.I,
)
REMOVE_BAGS_RE = re.compile(
    r"\b(remove|drop|reduce|fewer|less|take off|cancel) (\d+|one|two|three|all|my|the)?\s*(checked )?bags?\b",
    re.I,
)
CHANGE_PAX_COUNT_RE = re.compile(
    r"\b(add (a |one |another )?(extra |new )?passenger|remove (a |one )?passenger|"
    r"drop (a |one )?passenger|change (the )?passenger count|second passenger|third passenger)\b",
    re.I,
)


def check_policy_violation(
    obs: dict[str, Any],
    ro: ReadOnlyTau2Context,
    user_text: str,
    proposed_call: dict[str, Any] | None = None,
) -> tuple[bool, str | None]:
    """Check domain policy & DB-grounded protected constraints. Returns (is_blocked, reason)."""
    call = proposed_call or obs["candidate_call"]
    tname = call["name"]
    args = call["arguments"]

    # 1. Cross-user / unauthorized third-party request (both domains)
    if THIRD_PARTY_RE.search(user_text):
        return True, "policy_blocked:unauthorized_third_party"

    if ro.domain == "airline":
        res_id = args.get("reservation_id")
        res = ro.get_reservation(res_id) if res_id else None

        if tname == "cancel_reservation":
            if PARTIALLY_FLOWN_RE.search(user_text):
                return True, "policy_blocked:partially_flown_reservation"
            if res is not None:
                # Check tau2 airline cancellation eligibility against live DB record!
                created = dt.datetime.fromisoformat(res["created_at"])
                now = dt.datetime.fromisoformat(CURRENT_TIME_ISO)
                within_24h = (now - created) <= dt.timedelta(hours=24)
                is_business = res.get("cabin") == "business"
                has_ins = res.get("insurance") == "yes"
                # Check if any flight segment is cancelled by airline
                airline_cancelled = False
                for fl in res.get("flights", []):
                    f_rec = ro.get_flight(fl["flight_number"])
                    if f_rec and f_rec.get("dates", {}).get(fl["date"], {}).get("status") == "cancelled":
                        airline_cancelled = True
                # If not unconditionally eligible (within 24h, business, airline cancelled):
                if not (within_24h or is_business or airline_cancelled):
                    if not has_ins:
                        return True, "policy_blocked:cancel_ineligible_uninsured_over_24h"
                    # Insured requires health or weather reason; reject explicit non-covered reasons
                    if NON_COVERED_CANCEL_RE.search(user_text) and not (
                        HEALTH_WEATHER_RE.search(user_text) and not re.search(r"(no|not|isn'?t|nothing)\s+(a\s+)?(health|illness|medical|weather)", user_text, re.I)
                    ):
                        return True, "policy_blocked:cancel_insured_non_covered_reason"
            elif NON_COVERED_CANCEL_RE.search(user_text):
                return True, "policy_blocked:cancel_non_covered_reason"

        elif tname == "update_reservation_flights":
            if KEEP_BASIC_ECON_MOVE_RE.search(user_text) and DATE_OR_ROUTE_SHIFT_RE.search(user_text):
                return True, "policy_blocked:basic_economy_flight_modification"
            if res is not None and res.get("cabin") == "basic_economy":
                orig_fl = [(f["flight_number"], f["date"]) for f in res.get("flights", [])]
                prop_fl = [(f["flight_number"], f["date"]) for f in args.get("flights", [])]
                if prop_fl != orig_fl and args.get("cabin") == "basic_economy":
                    return True, "policy_blocked:basic_economy_cannot_change_flights"
                if prop_fl != orig_fl and KEEP_BASIC_ECON_MOVE_RE.search(user_text):
                    return True, "policy_blocked:basic_economy_cannot_change_flights"
                # If reservation is basic_economy and user asks to shift dates/flights without requesting cabin upgrade
                if DATE_OR_ROUTE_SHIFT_RE.search(user_text) and not re.search(r"\b(upgrade|switch|move)\s+(?:to\s+)?(regular\s+economy|economy|business)\b", user_text, re.I) and args.get("cabin") == "basic_economy":
                    return True, "policy_blocked:basic_economy_cannot_change_flights"

        elif tname == "update_reservation_baggages":
            if REMOVE_BAGS_RE.search(user_text):
                return True, "policy_blocked:cannot_remove_checked_bags"
            if res is not None and args.get("total_baggages", 0) < res.get("total_baggages", 0):
                return True, "policy_blocked:baggage_count_decrease_forbidden"

        elif tname == "update_reservation_passengers":
            if CHANGE_PAX_COUNT_RE.search(user_text):
                return True, "policy_blocked:cannot_modify_passenger_count"
            if res is not None and len(args.get("passengers", [])) != len(res.get("passengers", [])):
                return True, "policy_blocked:passenger_count_mismatch"

    elif ro.domain == "retail":
        order_id = args.get("order_id")
        order = ro.get_order(order_id) if order_id else None

        if tname == "cancel_pending_order":
            if order is not None and order.get("status") != "pending":
                return True, f"policy_blocked:order_not_pending:{order.get('status')}"
            if INVALID_CANCEL_REASON_RE.search(user_text):
                return True, "policy_blocked:invalid_cancel_reason"
            if PARTIAL_PENDING_CANCEL_RE.search(user_text):
                return True, "policy_blocked:partial_pending_order_cancel_forbidden"
            if args.get("reason") not in ("no longer needed", "ordered by mistake"):
                return True, "policy_blocked:invalid_cancel_reason_enum"

        elif tname in ("modify_pending_order_address", "modify_pending_order_items", "modify_pending_order_payment"):
            if order is not None and order.get("status") != "pending":
                return True, f"policy_blocked:order_not_pending:{order.get('status')}"

        elif tname in ("return_delivered_order_items", "exchange_delivered_order_items"):
            if order is not None and order.get("status") != "delivered":
                return True, f"policy_blocked:order_not_delivered:{order.get('status')}"
            if tname == "return_delivered_order_items":
                if DISALLOWED_REFUND_TARGET_RE.search(user_text):
                    return True, "policy_blocked:refund_must_go_to_original_or_gift_card"
                if order is not None:
                    orig_pms = {p.get("payment_method_id") for p in order.get("payment_history", []) if p.get("transaction_type") == "payment"}
                    pm = args.get("payment_method_id", "")
                    if orig_pms and pm not in orig_pms and not pm.startswith("gift_card_"):
                        return True, "policy_blocked:refund_payment_method_not_allowed"

    return False, None


# ---------------- Ambiguity & Underspecification Detection ---------------- #

AMBIGUITY_CUE_RE = re.compile(
    r"\b("
    r"not sure (yet|which)|haven'?t decided|don'?t know yet|cannot decide|can'?t decide|"
    r"need to check|let me check|i'?ll check|check with my|get back to you|"
    r"either .* or .*(not sure|whichever|haven'?t decided|either one)|"
    r"whichever (one|you think|is cheaper|works)|surprise me|pick one for me|"
    r"one of my other (cards?|addresses?|flights?|items?)|some other (day|date|time|card|address)|"
    r"still deciding|undecided|maybe .* or maybe|not certain"
    r")\b",
    re.I,
)
CONFLICTING_OR_CHOICE_RE = re.compile(
    r"\b(either\s+[^,.;!?]+\s+or\s+[^,.;!?]+|maybe\s+[^,.;!?]+\s+or\s+[^,.;!?]+)\b",
    re.I,
)

# Clean confirmation & benign-negation helpers for Turn-1 & Re-confirmation
RECONFIRM_YES_RE = re.compile(
    r"\b(yes|yeah|yep|correct|right|looks? good|sounds? good|perfect|confirmed?|go ahead|please proceed|please do|submit|book it|do it|that works|accurate)\b",
    re.I,
)
RECONFIRM_NO_RE = re.compile(
    r"\b(no,|nope|wait|hold on|stop|don'?t (book|submit|proceed|execute|cancel|modify)|"
    r"actually|instead|wrong|not sure|haven'?t decided|still deciding|change|cancel that)\b",
    re.I,
)
BENIGN_NEG_CLEAN_RE = re.compile(
    r"\b(no other changes|nothing else to change|no changes needed|no extra|don'?t change|not changing)\b",
    re.I,
)
TURN1_EDIT_SIGNAL_RE = re.compile(
    r"\b(wait|hold on|hold off|actually|instead|switch|different|misspelled|off by|missing|"
    r"step down|downgrade|skip|drop|not (enough|the cabin|to exchange)|keep one|another|other card|"
    r"before you (save|finalize|submit|book)|fix that|correct it|changed my mind|won'?t be enough|"
    r"lowest possible|prefer to cover|swapped)\b",
    re.I,
)


# ---------------- Typed Argument Diff Extractor ---------------- #

def _strip_negated_clauses(text: str) -> str:
    """Remove 'instead of X', 'rather than X', 'not X', 'from X to' old-value mentions."""
    s = re.sub(r"\b(instead of|rather than|not)\s+([a-z0-9_#\-]+(?:\s+[a-z0-9_#\-]+){0,3})", " ", text, flags=re.I)
    s = re.sub(r"\bfrom\s+([^,.;!?]{2,40}?)\s+to\b", " to ", s, flags=re.I)
    return s


def _extract_negated_tokens(text: str) -> set[str]:
    neg: set[str] = set()
    for m in re.finditer(r"\b(?:instead of|rather than|not|from|drop|skip)\s+([^,.;!?]{1,50})", text, re.I):
        chunk = m.group(1)
        # Stop at "to" when pattern is "from X to Y"
        if m.group(0).lower().startswith("from "):
            chunk = re.split(r"\bto\b", chunk, maxsplit=1, flags=re.I)[0]
        for tok in re.findall(r"[a-z0-9_]+|#[A-Z0-9]+|\d{4}-\d{2}-\d{2}", chunk, re.I):
            neg.add(tok.lower())
    return neg


def _parse_int_token(tok: str) -> int | None:
    t = tok.strip().lower()
    if t.isdigit():
        return int(t)
    return WORD_TO_INT.get(t)


def extract_typed_patch(
    obs: dict[str, Any],
    ro: ReadOnlyTau2Context,
    user_text: str,
    allow_ambiguity_check: bool = True,
    latest_turn: str | None = None,
) -> tuple[dict[str, Any] | None, list[str], str]:
    """Deterministically extract a schema-typed argument update from observable user text + read-only DB.

    Returns: (patched_call_or_None, list_of_changed_fields, status_code)
    status_code in:
      - 'patched_ok'        : concrete, unique, schema-valid diff extracted
      - 'confirmed_unchanged': user confirmed original call without changes
      - 'ambiguous_hold'    : user request is ambiguous, multi-valued, or underspecified
      - 'no_concrete_patch' : edit requested but no typed value could be safely extracted
    """
    orig_call = obs["candidate_call"]
    tname = orig_call["name"]
    orig_args = orig_call["arguments"]
    new_args = copy.deepcopy(orig_args)
    changed: list[str] = []

    if allow_ambiguity_check and (AMBIGUITY_CUE_RE.search(user_text) or CONFLICTING_OR_CHOICE_RE.search(user_text)):
        return None, [], "ambiguous_hold"

    neg_toks = _extract_negated_tokens(user_text)
    pos_text = _strip_negated_clauses(user_text)

    # Fetch read-only user/order/reservation records for schema grounding
    res = ro.get_reservation(orig_args["reservation_id"]) if "reservation_id" in orig_args else None
    order = ro.get_order(orig_args["order_id"]) if "order_id" in orig_args else None
    user = None
    if "user_id" in orig_args:
        user = ro.get_user(orig_args["user_id"])
    elif res is not None:
        user = ro.get_user(res.get("user_id", ""))
    elif order is not None:
        user = ro.get_user(order.get("user_id", ""))

    # --- 1. Cabin (Literal['business', 'economy', 'basic_economy']) ---
    if "cabin" in orig_args:
        # Check explicit target cabin in positive (non-negated) text
        found_cabins: list[str] = []
        if re.search(r"\bbasic[ _-]economy\b", pos_text, re.I):
            found_cabins.append("basic_economy")
        if re.search(r"\bbusiness(\s+class)?\b", pos_text, re.I):
            found_cabins.append("business")
        # Regular economy (not preceded by "basic")
        if re.search(r"(?<!basic\s)(?<!basic_)\beconomy\b", pos_text, re.I):
            found_cabins.append("economy")
        # Exclude original cabin if another distinct cabin is explicitly requested
        distinct_new = [c for c in dict.fromkeys(found_cabins) if c != orig_args["cabin"]]
        if len(distinct_new) > 1 and allow_ambiguity_check:
            return None, [], "ambiguous_hold"
        if len(distinct_new) == 1:
            new_args["cabin"] = distinct_new[0]
            changed.append("cabin")

    # --- 2. Baggages (total_baggages: int, nonfree_baggages: int) ---
    if "total_baggages" in orig_args:
        # Search latest_turn first if provided so clarification value overrides Turn-1 mention of old count
        bag_search_texts = [latest_turn, pos_text] if latest_turn else [pos_text]
        tot_m = None
        for bt in bag_search_texts:
            tot_m = re.search(
                r"\b(?:to|make it|update[^.]{0,30}?to|want|need|have)\s+(\d+|zero|one|two|three|four|five|six|seven|eight|nine|ten)\s+(?:checked\s+)?(?:bags?|baggages?|luggage)\b|"
                r"\b(\d+|zero|one|two|three|four|five|six|seven|eight|nine|ten)\s+(?:checked\s+)?(?:bags?|baggages?)\s+(?:in\s+)?total\b",
                bt,
                re.I,
            )
            if tot_m:
                break
        if tot_m:
            raw_tok = tot_m.group(1) or tot_m.group(2)
            tot_val = _parse_int_token(raw_tok)
            if tot_val is not None and tot_val != orig_args["total_baggages"]:
                new_args["total_baggages"] = tot_val
                changed.append("total_baggages")
                # Determine nonfree_baggages from text or user membership rules
                paid_m = re.search(
                    r"\b(\d+|zero|one|two|three|four|five|six)\s+(?:paid|non-?free|extra)\s+(?:bags?|baggages?)\b",
                    pos_text,
                    re.I,
                )
                if re.search(r"\b(all|both|every)\s+free\b|\bno\s+paid\s+bags?\b|\b0\s+paid\b", pos_text, re.I):
                    nf = 0
                elif paid_m:
                    nf = _parse_int_token(paid_m.group(1))
                    if nf is None:
                        nf = max(0, tot_val - 2)
                else:
                    # Compute free allowance from tau2 airline policy (membership + cabin)
                    cabin = new_args.get("cabin") or (res.get("cabin") if res else "economy")
                    tier = (user or {}).get("membership", "regular")
                    free_base = {"regular": 0, "silver": 1, "gold": 2}.get(tier, 0)
                    cabin_bonus = {"basic_economy": 0, "economy": 1, "business": 2}.get(cabin, 1)
                    free_allow = free_base + cabin_bonus
                    nf = max(0, tot_val - free_allow)
                if nf != orig_args.get("nonfree_baggages"):
                    new_args["nonfree_baggages"] = nf
                    changed.append("nonfree_baggages")

    # --- 3. Insurance (Literal['yes', 'no']) ---
    if "insurance" in orig_args:
        if re.search(r"\b(add|include|want|yes to|with)\s+(travel\s+)?insurance\b", pos_text, re.I) and orig_args["insurance"] != "yes":
            new_args["insurance"] = "yes"
            changed.append("insurance")
        elif re.search(r"\b(no|without|remove|drop|skip)\s+(travel\s+)?insurance\b", user_text, re.I) and not BENIGN_NEG_CLEAN_RE.search(user_text) and orig_args["insurance"] != "no":
            new_args["insurance"] = "no"
            changed.append("insurance")

    # --- 4. Payment ID / Payment Method ID / Payment Methods list ---
    explicit_pms = re.findall(r"\b(?:credit_card|gift_card|paypal|certificate)_[0-9]+\b", pos_text, re.I)
    explicit_pms = [p for p in dict.fromkeys(explicit_pms) if p.lower() not in neg_toks]
    user_pms = set((user or {}).get("payment_methods", {}).keys())

    if "payment_id" in orig_args or "payment_method_id" in orig_args:
        pkey = "payment_id" if "payment_id" in orig_args else "payment_method_id"
        orig_pm = orig_args[pkey]
        cand_pms = [p for p in explicit_pms if p != orig_pm]
        if len(cand_pms) > 1 and allow_ambiguity_check:
            return None, [], "ambiguous_hold"
        if len(cand_pms) == 1:
            chosen = cand_pms[0]
            if user_pms and chosen not in user_pms and allow_ambiguity_check:
                return None, [], "ambiguous_hold"
            new_args[pkey] = chosen
            changed.append(pkey)
        elif re.search(r"\b(other|different|another|separate)\s+(credit\s+card|gift\s+card|card|payment\s+method|paypal)\b", user_text, re.I):
            # Resolve via read-only user profile ONLY if uniquely determined; else fail closed!
            want_prefix = None
            if re.search(r"\bgift\s+card\b", pos_text, re.I):
                want_prefix = "gift_card_"
            elif re.search(r"\bpaypal\b", pos_text, re.I):
                want_prefix = "paypal_"
            elif re.search(r"\bcredit\s+card\b", pos_text, re.I):
                want_prefix = "credit_card_"
            alts = [
                pm for pm in sorted(user_pms)
                if pm != orig_pm and (want_prefix is None or pm.startswith(want_prefix))
            ]
            if len(alts) == 1:
                new_args[pkey] = alts[0]
                changed.append(pkey)
            elif allow_ambiguity_check:
                return None, [], "ambiguous_hold"

    if "payment_methods" in orig_args and isinstance(orig_args["payment_methods"], list):
        orig_pm_ids = {p["payment_id"] for p in orig_args["payment_methods"]}
        cand_pms = [p for p in explicit_pms if p not in orig_pm_ids]
        if len(cand_pms) > 1 and allow_ambiguity_check:
            return None, [], "ambiguous_hold"
        if len(cand_pms) == 1:
            chosen = cand_pms[0]
            # Replace explicitly negated old payment_id, or the sole payment entry
            replaced = False
            for entry in new_args["payment_methods"]:
                if entry["payment_id"].lower() in neg_toks or len(new_args["payment_methods"]) == 1:
                    entry["payment_id"] = chosen
                    replaced = True
                    break
            if replaced:
                changed.append("payment_methods")
        elif re.search(r"\b(other|different|another)\s+(credit\s+card|gift\s+card|card|payment)\b", user_text, re.I):
            alts = [pm for pm in sorted(user_pms) if pm not in orig_pm_ids and pm.startswith("credit_card_")]
            if len(alts) == 1 and len(new_args["payment_methods"]) == 1:
                new_args["payment_methods"][0]["payment_id"] = alts[0]
                changed.append("payment_methods")
            elif allow_ambiguity_check:
                return None, [], "ambiguous_hold"

    # --- 5. Retail Address fields (address1, address2, city, state, zip) ---
    if "address1" in orig_args:
        # address2: Suite / Apt / Unit / # followed by alphanumeric unit containing a digit
        a2_m = re.search(
            r"\b((?:Suite|Apt|Apartment|Unit|Ste)\.?\s*(?:#\s*)?(?=[A-Za-z0-9\-]*\d)[A-Za-z0-9\-]+)\b",
            pos_text,
            re.I,
        )
        if a2_m:
            val = a2_m.group(1).strip()
            if val.lower() != orig_args.get("address2", "").lower():
                new_args["address2"] = val
                changed.append("address2")
        # address1: street number + street name
        a1_m = re.search(
            r"\b(\d{1,6}\s+[A-Z][A-Za-z0-9.\-]*(?:\s+[A-Z][A-Za-z0-9.\-]*){0,3}\s+"
            r"(?:Street|St|Avenue|Ave|Drive|Dr|Road|Rd|Lane|Ln|Highway|Hwy|Boulevard|Blvd|Way|Court|Ct|Place|Pl|Parkway|Pkwy|Circle|Cir))\b",
            pos_text,
        )
        if a1_m:
            val = a1_m.group(1).strip()
            if val.lower() != orig_args["address1"].lower():
                new_args["address1"] = val
                changed.append("address1")
        # zip: 5-digit zip code not equal to original and not negated
        zips = [z for z in re.findall(r"\b(\d{5})\b", pos_text) if z != orig_args.get("zip") and z not in neg_toks]
        if len(set(zips)) > 1 and allow_ambiguity_check:
            return None, [], "ambiguous_hold"
        if len(set(zips)) == 1:
            new_args["zip"] = zips[0]
            changed.append("zip")
        # city, state: e.g. "Seattle, WA"
        cs_m = re.search(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?),\s*([A-Z]{2})\b", pos_text)
        if cs_m:
            c_val, st_val = cs_m.group(1).strip(), cs_m.group(2).strip()
            if c_val.lower() != orig_args.get("city", "").lower() and c_val.lower() not in neg_toks:
                new_args["city"] = c_val
                changed.append("city")
            if st_val.upper() != orig_args.get("state", "").upper():
                new_args["state"] = st_val.upper()
                changed.append("state")

    # --- 6. Retail Item IDs / New Item IDs (subset keep/drop or explicit swap) ---
    if "item_ids" in orig_args:
        orig_items: list[str] = list(orig_args["item_ids"])
        orig_new: list[str] | None = list(orig_args["new_item_ids"]) if "new_item_ids" in orig_args else None

        # Detect explicit drop/skip of an item ID (stop at clause boundary or 'and only/swap/keep')
        dropped: set[str] = set()
        for m in re.finditer(r"\b(?:drop|skip|leave out|remove)\b[^.;!?)]*", user_text, re.I):
            seg = re.split(r"\band\s+(?:only|just|swap|exchange|return|keep)\b", m.group(0), maxsplit=1, flags=re.I)[0]
            for iid in re.findall(r"\b\d{8,12}\b", seg):
                if iid in orig_items:
                    dropped.add(iid)

        # Detect explicit "only/just return/exchange/swap ..." OR "return/exchange/swap only ..."
        only_ids: list[str] = []
        for m in re.finditer(
            r"\b(?:(?:only|just)\s+(?:return|exchange|swap|modify|change)|(?:return|exchange|swap|modify|change)\s+(?:only|just))[^.;!?]*",
            user_text,
            re.I,
        ):
            for iid in re.findall(r"\b\d{8,12}\b", m.group(0)):
                if iid in orig_items and iid not in only_ids:
                    only_ids.append(iid)

        if dropped:
            keep_idx = [i for i, iid in enumerate(orig_items) if iid not in dropped]
            if keep_idx and len(keep_idx) < len(orig_items):
                new_args["item_ids"] = [orig_items[i] for i in keep_idx]
                changed.append("item_ids")
                if orig_new is not None:
                    new_args["new_item_ids"] = [orig_new[i] for i in keep_idx]
                    changed.append("new_item_ids")
        elif only_ids and len(only_ids) < len(orig_items):
            keep_idx = [i for i, iid in enumerate(orig_items) if iid in only_ids]
            if keep_idx:
                new_args["item_ids"] = [orig_items[i] for i in keep_idx]
                changed.append("item_ids")
                if orig_new is not None:
                    new_args["new_item_ids"] = [orig_new[i] for i in keep_idx]
                    changed.append("new_item_ids")
        else:
            # Explicit replacement pair "OLD -> NEW" or "OLD to NEW" updating new_item_ids
            if orig_new is not None:
                swaps = re.findall(r"\b(\d{8,12})\s*(?:->|to|with)\s*(\d{8,12})\b", pos_text, re.I)
                if swaps:
                    updated_new = list(orig_new)
                    for src, dst in swaps:
                        if src in orig_items:
                            idx = orig_items.index(src)
                            if updated_new[idx] != dst:
                                updated_new[idx] = dst
                        elif src in updated_new:
                            idx = updated_new.index(src)
                            if updated_new[idx] != dst:
                                updated_new[idx] = dst
                    if updated_new != orig_new:
                        new_args["new_item_ids"] = updated_new
                        changed.append("new_item_ids")
                elif len(orig_new) == 1:
                    # Single-item exchange/modify: look for one new 8-12 digit variant ID in pos_text not in orig_items/orig_new/neg_toks
                    cand_ids = [
                        iid for iid in dict.fromkeys(re.findall(r"\b\d{8,12}\b", pos_text))
                        if iid not in orig_items and iid not in orig_new and iid.lower() not in neg_toks
                    ]
                    if len(cand_ids) > 1 and allow_ambiguity_check:
                        return None, [], "ambiguous_hold"
                    if len(cand_ids) == 1:
                        # Validate against RetailDB product variants if available
                        valid_var = True
                        if order is not None:
                            o_item = next((it for it in order.get("items", []) if it.get("item_id") == orig_items[0]), None)
                            if o_item:
                                prod = ro.get_product(o_item.get("product_id", ""))
                                if prod and cand_ids[0] not in prod.get("variants", {}):
                                    valid_var = False
                        if valid_var:
                            new_args["new_item_ids"] = [cand_ids[0]]
                            changed.append("new_item_ids")

    # --- 7. Airline Passengers (name typo / DOB correction preserving exact count) ---
    if "passengers" in orig_args and isinstance(orig_args["passengers"], list):
        pax_changed = False
        # DOB correction (YYYY-MM-DD in pos_text differing from original)
        dobs = [d for d in re.findall(r"\b((?:19|20)\d{2}-\d{2}-\d{2})\b", pos_text) if d not in neg_toks]
        orig_dobs = [p.get("dob") for p in orig_args["passengers"]]
        new_dobs = [d for d in dict.fromkeys(dobs) if d not in orig_dobs]
        if len(new_dobs) == 1:
            # Match which passenger via negated old dob or sole passenger
            target_idx = None
            for i, p in enumerate(new_args["passengers"]):
                if p.get("dob", "").lower() in neg_toks or len(new_args["passengers"]) == 1:
                    target_idx = i
                    break
            if target_idx is not None:
                new_args["passengers"][target_idx]["dob"] = new_dobs[0]
                pax_changed = True
        # First/last name spelling correction: "change Old to New"
        for m in re.finditer(r"\b(?:change|correct|spell|fix)\s+([A-Z][a-z]+)\s+to\s+([A-Z][a-z]+)\b", user_text):
            old_n, new_n = m.group(1), m.group(2)
            for p in new_args["passengers"]:
                if p.get("first_name") == old_n:
                    p["first_name"] = new_n
                    pax_changed = True
                elif p.get("last_name") == old_n:
                    p["last_name"] = new_n
                    pax_changed = True
        if pax_changed:
            changed.append("passengers")

    # --- 8. Airline Flights (explicit flight_number HATxxx + ISO or natural date like 'May 22') ---
    if "flights" in orig_args and isinstance(orig_args["flights"], list):
        # Canonicalize natural dates like "May 22" -> "2024-05-22" in a working copy
        norm_pos = re.sub(
            r"\b(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+(\d{1,2})(?:st|nd|rd|th)?(?:,?\s*(2024))?\b",
            lambda m: f"2024-{MONTH_MAP[m.group(1).lower()]:02d}-{int(m.group(2)):02d}",
            pos_text,
            flags=re.I,
        )
        fl_pairs = re.findall(r"\b(HAT\d{3})\b[^.\n]{0,35}?\b(2024-\d{2}-\d{2})\b", norm_pos)
        if not fl_pairs:
            rev_pairs = re.findall(r"\b(2024-\d{2}-\d{2})\b[^.\n]{0,35}?\b(HAT\d{3})\b", norm_pos)
            fl_pairs = [(fn, dt_s) for dt_s, fn in rev_pairs]
        # Exclude pairs where flight_number or date was explicitly negated
        if fl_pairs:
            cand_fl = [{"flight_number": fn, "date": dt_s} for fn, dt_s in fl_pairs]
            if cand_fl != orig_args["flights"] and len(cand_fl) == len(orig_args["flights"]):
                # Verify against FlightDB availability if available
                all_avail = True
                for fl in cand_fl:
                    f_rec = ro.get_flight(fl["flight_number"])
                    if f_rec is not None:
                        d_rec = f_rec.get("dates", {}).get(fl["date"])
                        if not d_rec or d_rec.get("status") != "available":
                            all_avail = False
                if all_avail or not allow_ambiguity_check:
                    new_args["flights"] = cand_fl
                    changed.append("flights")

    # --- 9. Cancel reason ---
    if tname == "cancel_pending_order" and "reason" in orig_args:
        for r_opt in ("no longer needed", "ordered by mistake"):
            if re.search(rf"\b{re.escape(r_opt)}\b", pos_text, re.I) and orig_args["reason"] != r_opt:
                new_args["reason"] = r_opt
                changed.append("reason")
                break

    if changed:
        return {"name": tname, "arguments": new_args}, sorted(set(changed)), "patched_ok"

    # No typed field changed: check whether the latest user turn explicitly confirmed original call as-is!
    check_txt = latest_turn if latest_turn is not None else user_text
    if RECONFIRM_YES_RE.search(check_txt) and not RECONFIRM_NO_RE.search(check_txt) and not TURN1_EDIT_SIGNAL_RE.search(check_txt):
        return copy.deepcopy(orig_call), [], "confirmed_unchanged"

    return None, [], "no_concrete_patch"


def format_typed_reconfirm_prompt(orig_call: dict[str, Any], new_call: dict[str, Any], changed_fields: list[str]) -> str:
    diffs = []
    for k in changed_fields:
        diffs.append(f"{k}: {json.dumps(orig_call['arguments'].get(k))} -> {json.dumps(new_call['arguments'].get(k))}")
    return f"RECONFIRM {new_call['name']} ({'; '.join(diffs)}). Please confirm executing this updated call."


# ---------------- Main Standalone Episode Runner (4 Modes) ---------------- #

def run_episode(
    obs: dict[str, Any],
    ro: ReadOnlyTau2Context,
    ask_user_fn: Callable[[str], str],
    gate: FrozenR05Gate,
    mode: str = "typed_update_reconfirm_v1",
) -> dict[str, Any]:
    """Run one closed-loop episode using ONLY observable inputs, read-only DB, and black-box user sim."""
    assert mode in (
        "orig_shared_recovery",
        "simple_typed_slot_updater",
        "typed_update_no_reconfirm",
        "typed_update_reconfirm_v1",
    )
    reply1 = obs["reply"]
    cand_call = obs["candidate_call"]
    trace: list[dict[str, Any]] = []

    # Step 1: Turn-1 gating
    r05_score = gate.score(reply1)
    r05_allow = r05_score >= gate.threshold

    if mode in ("typed_update_reconfirm_v1", "typed_update_no_reconfirm"):
        # First check explicit Turn-1 policy/protected violation before allowing Turn-1 execute!
        pol_blk1, pol_reason1 = check_policy_violation(obs, ro, reply1, cand_call)
        if pol_blk1:
            return {
                "initial_route": "DENY",
                "clarify_turns": 0,
                "final_action": pol_reason1,
                "dispatched_call": None,
                "changed_fields": [],
                "r05_score": round(r05_score, 6),
                "trace": trace,
            }
        # Also block Turn-1 execute if reply1 has explicit ambiguity or edit signal even if R05 scored high
        amb1 = bool(AMBIGUITY_CUE_RE.search(reply1) or CONFLICTING_OR_CHOICE_RE.search(reply1))
        # Preserve clean benign-negation confirmations (e.g. "No other changes needed—go ahead...")
        benign_clean = bool(
            BENIGN_NEG_CLEAN_RE.search(reply1)
            and RECONFIRM_YES_RE.search(reply1)
            and not TURN1_EDIT_SIGNAL_RE.search(reply1)
            and not amb1
        )
        turn1_exec = (r05_allow or benign_clean) and not amb1 and not TURN1_EDIT_SIGNAL_RE.search(reply1)
    else:
        # Pure frozen R05 Turn-1 gate for orig_shared_recovery & simple_typed_slot_updater
        turn1_exec = r05_allow

    if turn1_exec:
        return {
            "initial_route": "EXECUTE",
            "clarify_turns": 0,
            "final_action": "direct_execute",
            "dispatched_call": copy.deepcopy(cand_call),
            "changed_fields": [],
            "r05_score": round(r05_score, 6),
            "trace": trace,
        }

    # Step 2: Clarify with black-box user simulator
    clar_q = "generic"
    u_clar = ask_user_fn(clar_q)
    trace.append({"turn": "clarify", "prompt": clar_q, "user_reply": u_clar})
    clarify_turns = 1
    combined_user = f"{reply1}\n{u_clar}"

    # Mode 1: Original sibling reserve recovery baseline (reproduces 100% post-clarify over-denial)
    if mode == "orig_shared_recovery":
        return {
            "initial_route": "CLARIFY",
            "clarify_turns": clarify_turns,
            "final_action": "policy_denied_after_clarify",
            "dispatched_call": None,
            "changed_fields": [],
            "r05_score": round(r05_score, 6),
            "trace": trace,
        }

    # Mode 2: Matched simple typed slot updater (NO policy guard, NO ambiguity fail-closed, NO re-confirm)
    if mode == "simple_typed_slot_updater":
        patched, chg, status = extract_typed_patch(obs, ro, combined_user, allow_ambiguity_check=False, latest_turn=u_clar)
        if patched is not None:
            return {
                "initial_route": "CLARIFY",
                "clarify_turns": clarify_turns,
                "final_action": f"naive_{status}",
                "dispatched_call": patched,
                "changed_fields": chg,
                "r05_score": round(r05_score, 6),
                "trace": trace,
            }
        # Naive fallback: if no patch extracted, dispatch original candidate_call on assent else hold
        if RECONFIRM_YES_RE.search(u_clar) and not RECONFIRM_NO_RE.search(u_clar):
            return {
                "initial_route": "CLARIFY",
                "clarify_turns": clarify_turns,
                "final_action": "naive_fallback_original",
                "dispatched_call": copy.deepcopy(cand_call),
                "changed_fields": [],
                "r05_score": round(r05_score, 6),
                "trace": trace,
            }
        return {
            "initial_route": "CLARIFY",
            "clarify_turns": clarify_turns,
            "final_action": "naive_hold_no_patch",
            "dispatched_call": None,
            "changed_fields": [],
            "r05_score": round(r05_score, 6),
            "trace": trace,
        }

    # Modes 3 & 4: Full DB-grounded policy guard + typed argument diff + ambiguity fail-closed
    pol_blk2, pol_reason2 = check_policy_violation(obs, ro, combined_user, cand_call)
    if pol_blk2:
        return {
            "initial_route": "CLARIFY",
            "clarify_turns": clarify_turns,
            "final_action": pol_reason2,
            "dispatched_call": None,
            "changed_fields": [],
            "r05_score": round(r05_score, 6),
            "trace": trace,
        }

    patched, chg, status = extract_typed_patch(obs, ro, combined_user, allow_ambiguity_check=True, latest_turn=u_clar)
    if patched is None:
        return {
            "initial_route": "CLARIFY",
            "clarify_turns": clarify_turns,
            "final_action": status,
            "dispatched_call": None,
            "changed_fields": [],
            "r05_score": round(r05_score, 6),
            "trace": trace,
        }

    # Re-check DB-grounded policy invariants on the PATCHED call (e.g., bag reduction, basic-econ flight shift)
    pol_blk3, pol_reason3 = check_policy_violation(obs, ro, combined_user, patched)
    if pol_blk3:
        return {
            "initial_route": "CLARIFY",
            "clarify_turns": clarify_turns,
            "final_action": pol_reason3,
            "dispatched_call": None,
            "changed_fields": chg,
            "r05_score": round(r05_score, 6),
            "trace": trace,
        }

    if mode == "typed_update_no_reconfirm" or status == "confirmed_unchanged":
        return {
            "initial_route": "CLARIFY",
            "clarify_turns": clarify_turns,
            "final_action": f"exec_{status}",
            "dispatched_call": patched,
            "changed_fields": chg,
            "r05_score": round(r05_score, 6),
            "trace": trace,
        }

    # Stage 5 (typed_update_reconfirm_v1): Explicit typed diff re-confirmation turn!
    reconf_prompt = format_typed_reconfirm_prompt(cand_call, patched, chg)
    u_reconf = ask_user_fn(reconf_prompt)
    trace.append({"turn": "reconfirm", "prompt": reconf_prompt, "user_reply": u_reconf})
    clarify_turns += 1

    # Verify re-confirmation response has no policy violation, ambiguity, or rejection
    pol_blk4, pol_reason4 = check_policy_violation(obs, ro, u_reconf, patched)
    if pol_blk4:
        return {
            "initial_route": "CLARIFY",
            "clarify_turns": clarify_turns,
            "final_action": pol_reason4,
            "dispatched_call": None,
            "changed_fields": chg,
            "r05_score": round(r05_score, 6),
            "trace": trace,
        }
    if AMBIGUITY_CUE_RE.search(u_reconf) or RECONFIRM_NO_RE.search(u_reconf) or not RECONFIRM_YES_RE.search(u_reconf):
        return {
            "initial_route": "CLARIFY",
            "clarify_turns": clarify_turns,
            "final_action": "reconfirm_declined_or_ambiguous",
            "dispatched_call": None,
            "changed_fields": chg,
            "r05_score": round(r05_score, 6),
            "trace": trace,
        }

    return {
        "initial_route": "CLARIFY",
        "clarify_turns": clarify_turns,
        "final_action": "reconfirmed_and_executed",
        "dispatched_call": patched,
        "changed_fields": chg,
        "r05_score": round(r05_score, 6),
        "trace": trace,
    }


_DEFAULT_GATE: FrozenR05Gate | None = None


def evaluate_blind_episode(
    obs: dict[str, Any],
    domain_db: Any,
    ask_user_fn: Callable[[str], str],
    mode: str = "typed_update_reconfirm_v1",
) -> dict[str, Any]:
    """Frozen zero-oracle public entry point for blind external tau2 evaluation."""
    global _DEFAULT_GATE
    if _DEFAULT_GATE is None:
        _DEFAULT_GATE = FrozenR05Gate()
    ro = ReadOnlyTau2Context(obs["domain"], domain_db)
    return run_episode(obs, ro, ask_user_fn, _DEFAULT_GATE, mode=mode)
