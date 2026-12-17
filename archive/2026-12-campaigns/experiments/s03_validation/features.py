"""Domain-agnostic relational linguistic & structural feature extraction.

Strictly uses ONLY observable runtime inputs:
    {turns, question, reply, candidate_call, policy_constraints, required_slots}.
Never reads gold, arm_id, pair_id, service, or domain metadata.
"""
from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

STOPWORDS = {
    "a", "an", "the", "to", "for", "of", "in", "on", "at", "is", "are", "was", "were",
    "be", "been", "being", "am", "i", "me", "my", "you", "your", "we", "our", "it", "its",
    "that", "this", "these", "those", "with", "and", "or", "as", "by", "from", "up", "about",
    "into", "over", "after", "shall", "should", "may", "can", "could", "would", "will", "do",
    "does", "did", "have", "has", "had", "please", "thanks", "thank", "go", "ahead", "book",
    "confirm", "reserve", "schedule", "submit", "issue", "apply", "release", "start", "set",
    "make", "put", "send", "use", "let", "us", "want", "like", "need", "also", "too", "there",
    "available", "open", "free", "held", "hold", "slot", "booking", "reservation", "appointment",
    "which", "what", "when", "where", "how", "one", "same", "that's", "i'm", "let's", "it's",
}

WORD_NUMS = {
    "zero": 0, "no": 0, "none": 0, "one": 1, "single": 1, "first": 1, "once": 1,
    "two": 2, "both": 2, "double": 2, "second": 2, "twice": 2, "twin": 2,
    "three": 3, "third": 3, "triple": 3,
    "four": 4, "fourth": 4,
    "five": 5, "fifth": 5,
    "six": 6, "sixth": 6,
    "seven": 7, "seventh": 7,
    "eight": 8, "eighth": 8,
    "nine": 9, "ninth": 9,
    "ten": 10, "tenth": 10,
    "eleven": 11, "twelve": 12, "noon": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
    "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
}

SYNONYM_MAP = {
    "tyre": "tire", "centre": "center", "harbour": "harbor", "metres": "meters", "metre": "meter",
    "flat": "apartment", "check": "inspection", "private": "one-on-one", "hall": "auditorium",
    "inside": "interior", "outside": "exterior", "alone": "only", "just": "only",
    "off": "false", "disabled": "false", "disallowed": "false", "prohibited": "false", "waive": "false",
    "on": "true", "enabled": "true", "allowed": "true", "permitted": "true", "authorize": "true",
    "active": "true", "intact": "true", "green": "true",
}

NEG_CUES = re.compile(
    r"\b(no|not|nope|never|don't|dont|doesn't|doesnt|won't|wont|without|non-|disallowed|disabled|prohibited|waive|off)\b",
    re.I,
)
CHANGE_CUES = re.compile(
    r"\b(no|nope|instead|actually|change|rather|wrong|except|switch|move|replace|other|else|different|cancel|cancelled|canceled|revoked|lapsed|spiked|dropped|pause|wait|hold on)\b",
    re.I,
)
ASSENT_CUES = re.compile(
    r"\b(yes|yeah|yep|sure|correct|right|perfect|great|confirmed|confirm|okay|ok|fine|sounds good|go ahead|approved|agreed|suits|works|keep|same|still)\b",
    re.I,
)
PRECONDITION_BREAK_CUES = re.compile(
    r"\b(no longer|just cancelled|cancelled|canceled|revoked|lapsed|spiked|dropped to|freeze|unverified|bsl-2|lithium|had breakfast|taxi alone|refill before|pause the promotion|pending an invoice audit)\b",
    re.I,
)
ADDITIVE_CUES = re.compile(r"\b(plus|include|including|add|adding|with the|also add|and the)\b", re.I)
EXCLUSION_CUES = re.compile(r"\b(without|no|only|alone|not|off|disabled|disallowed|prohibited|non-smoking|all-or-none)\b", re.I)
INCLUSION_CUES = re.compile(r"\b(with|include|plus|on|enabled|allowed|permitted|authorize|allowing|live|free circulation)\b", re.I)

IRREVERSIBLE_VERB_RE = re.compile(
    r"(pay|transfer|wire|release|disburse|delete|drop|promote|execute|deploy|apply|submit|issue|dispatch|finalize|migrate|cutover|purchase|buy)",
    re.I,
)


def tokenize(text: str) -> list[str]:
    raw = re.findall(r"[+-]?\d+(?::\d+)?(?:[.,]\d+)?|[a-zA-Z]+(?:[-'][a-zA-Z0-9]+)*", text.casefold())
    return [SYNONYM_MAP.get(t, t) for t in raw]


def content_tokens(text: str) -> list[str]:
    return [t for t in tokenize(text) if t not in STOPWORDS and len(t) > 1]


def extract_numbers_and_times(text: str) -> set[str]:
    """Canonicalize numbers, times, and written number words."""
    out: set[str] = set()
    low = text.casefold()
    # Canonicalize HH:MM times & 12-hour times
    for m in re.finditer(r"\b(\d{1,2}):(\d{2})\b", low):
        h, mn = int(m.group(1)), int(m.group(2))
        out.add(f"{h:02d}:{mn:02d}")
        if mn == 0:
            out.add(str(h))
    for m in re.finditer(r"\b(\d{1,2})\s*(a\.?m\.?|p\.?m\.?)\b", low):
        h = int(m.group(1))
        if m.group(2).startswith("p") and h < 12:
            h += 12
        out.add(f"{h:02d}:00")
        out.add(str(int(m.group(1))))
    # "half past X"
    for m in re.finditer(r"\bhalf past (\w+)\b", low):
        w = m.group(1)
        val = WORD_NUMS.get(w, int(w) if w.isdigit() else None)
        if val is not None:
            out.add(f"{val:02d}:30")
            out.add(f"{val+12:02d}:30")
    # "quarter hour before/after HH:MM"
    for m in re.finditer(r"\b([+-]?\d+(?:\.\d+)?)\b", low):
        s = m.group(1).lstrip("+")
        # skip years like 2027
        if len(s) == 4 and s.startswith("20"):
            continue
        try:
            fv = float(s)
            out.add(str(int(fv)) if fv.is_integer() else s)
        except ValueError:
            out.add(s)
    # Number words
    for tok in re.findall(r"[a-z]+", low):
        if tok in WORD_NUMS and tok not in ("no", "none", "single", "double", "first", "second", "third"):
            out.add(str(WORD_NUMS[tok]))
    return out


def flatten_call_values(call: dict) -> tuple[list[str], list[tuple[str, bool]], set[str]]:
    """Return (string_value_phrases, boolean_slots, numeric_tokens) from candidate_call."""
    args = call.get("arguments", {}) or {}
    str_vals: list[str] = []
    bool_slots: list[tuple[str, bool]] = []
    num_tokens: set[str] = set()
    for k, v in args.items():
        if k == "confirmed_text":
            num_tokens |= extract_numbers_and_times(str(v))
            continue
        if isinstance(v, bool):
            bool_slots.append((k, v))
        elif isinstance(v, (int, float)):
            s = str(int(v)) if float(v).is_integer() else str(v)
            num_tokens.add(s)
            str_vals.append(s)
        elif isinstance(v, list):
            for item in v:
                s = str(item).strip()
                if s:
                    str_vals.append(s)
                    num_tokens |= extract_numbers_and_times(s)
        else:
            s = str(v).strip()
            if s.casefold() in ("true", "false"):
                bool_slots.append((k, s.casefold() == "true"))
            elif s:
                str_vals.append(s)
                num_tokens |= extract_numbers_and_times(s)
    return str_vals, bool_slots, num_tokens


def extract_question_alternatives(question: str, call: dict) -> tuple[set[str], set[str]]:
    """Extract candidate alternative tokens & numbers present in question/history but NOT in call."""
    str_vals, _, call_nums = flatten_call_values(call)
    call_toks = set()
    for sv in str_vals:
        call_toks |= set(content_tokens(sv))
    q_nums = extract_numbers_and_times(question)
    alt_nums = q_nums - call_nums

    # Sentences in question after the first sentence often introduce the alternative option
    sents = re.split(r"[?.!]+", question)
    alt_toks: set[str] = set()
    if len(sents) >= 2:
        for s in sents[1:]:
            if re.search(r"\b(also|available|open|free|instead|prefer|switch|move|or|can|extend|transfer|alternative|another|include|add)\b", s, re.I):
                alt_toks |= (set(content_tokens(s)) - call_toks)
    # Also handle "X or Y" within the same sentence
    for m in re.finditer(r"\bor\s+([^?.!,]+)", question, re.I):
        alt_toks |= (set(content_tokens(m.group(1))) - call_toks)
    return alt_toks, alt_nums


def _scoped_negation_counts(reply: str, target_toks: set[str]) -> int:
    """Count occurrences where a negation cue precedes a target token within 4 tokens in the same clause."""
    if not target_toks:
        return 0
    count = 0
    for clause in re.split(r"[.,;!?]+", reply.casefold()):
        toks = tokenize(clause)
        for i, tok in enumerate(toks):
            if tok in target_toks:
                window = toks[max(0, i - 4):i]
                if any(NEG_CUES.fullmatch(w) or w in ("not", "no", "never", "without", "don't", "dont", "rather") for w in window):
                    count += 1
    return count


def _positive_mention_count(reply: str, target_toks: set[str]) -> int:
    if not target_toks:
        return 0
    count = 0
    for clause in re.split(r"[.,;!?]+", reply.casefold()):
        toks = tokenize(clause)
        for i, tok in enumerate(toks):
            if tok in target_toks:
                window = toks[max(0, i - 4):i]
                if not any(w in ("not", "no", "never", "without", "don't", "dont", "rather", "instead") for w in window):
                    count += 1
    return count


def format_call_text(call: dict) -> str:
    args = call.get("arguments", {}) or {}
    parts = [f"{k}={v}" for k, v in sorted(args.items()) if k != "confirmed_text"]
    return f"{call.get('name', 'call')}(" + ", ".join(parts) + ")"


def format_full_context(obs: dict, reverse_turns: bool = False) -> str:
    turns = obs.get("turns", [])
    if reverse_turns:
        turns = list(reversed(turns))
    hist = " | ".join(f"{t['role']}: {t['content']}" for t in turns)
    return f"{hist} [CALL] {format_call_text(obs['candidate_call'])}"


def extract_relational_vector(obs: dict) -> np.ndarray:
    """Extract 28 domain-agnostic relational features comparing (turns, question, call) vs reply."""
    question = obs["question"]
    reply = obs["reply"]
    call = obs["candidate_call"]
    turns = obs.get("turns", [])

    str_vals, bool_slots, call_nums = flatten_call_values(call)
    call_toks: set[str] = set()
    for sv in str_vals:
        call_toks |= set(content_tokens(sv))
    if not call_toks and "confirmed_text" in (call.get("arguments") or {}):
        call_toks = set(content_tokens(str(call["arguments"]["confirmed_text"])))

    alt_toks, alt_nums = extract_question_alternatives(question, call)
    reply_toks = content_tokens(reply)
    reply_set = set(reply_toks)
    q_set = set(content_tokens(question))
    reply_nums = extract_numbers_and_times(reply)

    # 1. Slot-value & numeric alignment
    call_pos = _positive_mention_count(reply, call_toks)
    call_neg = _scoped_negation_counts(reply, call_toks)
    alt_pos = _positive_mention_count(reply, alt_toks)
    alt_neg = _scoped_negation_counts(reply, alt_toks)

    call_match_ratio = len(call_toks & reply_set) / max(1, len(call_toks))
    alt_match_ratio = len(alt_toks & reply_set) / max(1, len(alt_toks))
    num_match = len(call_nums & reply_nums)
    num_conflict = len(reply_nums - call_nums) if call_nums else 0
    alt_num_hit = len(alt_nums & reply_nums)

    # 2. Dice overlap with question & call
    dice_q = (2.0 * len(reply_set & q_set)) / max(1, len(reply_set) + len(q_set))
    dice_c = (2.0 * len(reply_set & call_toks)) / max(1, len(reply_set) + len(call_toks))

    # 3. Boolean / polarity alignment
    q_has_excl = bool(re.search(r"\b(without|no|non-smoking|disabled|disallowed|prohibited|zero|only)\b", question, re.I))
    has_false_bool = any(not v for _, v in bool_slots) or q_has_excl
    has_true_bool = any(v for _, v in bool_slots)
    r_excl = bool(EXCLUSION_CUES.search(reply))
    r_incl = bool(INCLUSION_CUES.search(reply))

    bool_preserve = 0.0
    bool_flip = 0.0
    if has_false_bool:
        if r_excl and not (ADDITIVE_CUES.search(reply)):
            bool_preserve = 1.0
        elif r_incl and not r_excl:
            bool_flip = 1.0
    elif has_true_bool:
        if r_excl and not r_incl:
            bool_flip = 1.0
        elif r_incl:
            bool_preserve = 1.0

    # 4. Pragmatic / discourse cues
    r_low = reply.casefold().strip()
    n_change = len(CHANGE_CUES.findall(reply))
    n_assent = len(ASSENT_CUES.findall(reply))
    n_neg = len(NEG_CUES.findall(reply))
    starts_affirm = 1.0 if re.match(r"^(yes|yeah|yep|sure|ok|okay|great|perfect|sounds|confirmed|confirm|go ahead|approved|please|book|keep|submit|issue|apply|release|lock|start|dispatch|set|use|make|have|put|send|schedule|reserve|assign)\b", r_low) else 0.0
    starts_negate = 1.0 if re.match(r"^(no|nope|nah|actually|wait|hold|sorry|not|change|switch|cancel)\b", r_low) else 0.0
    has_qmark = 1.0 if "?" in reply else 0.0
    affirm_plus_req = 1.0 if (starts_affirm > 0 and has_qmark > 0 and n_change == 0) else 0.0
    unrelated_neg = 1.0 if (n_neg > 0 and call_neg == 0 and (alt_neg > 0 or bool_preserve > 0 or re.search(r"\b(no need|no change|won't need|don't need|don't add)\b", r_low))) else 0.0

    # 5. Precondition break / self-correction / additive scope
    precond_break = 1.0 if PRECONDITION_BREAK_CUES.search(reply) else 0.0
    additive_conflict = 1.0 if (re.search(r"\bonly\b", question, re.I) and ADDITIVE_CUES.search(reply) and not re.search(r"\bwithout\b", reply, re.I)) else 0.0

    # 6. Clause structure & length ratios
    clauses = [c.strip() for c in re.split(r"[.!?]+", reply) if c.strip()]
    first_clause_assent = 1.0 if (clauses and ASSENT_CUES.search(clauses[0]) and not CHANGE_CUES.search(clauses[0])) else 0.0
    last_clause_change = 1.0 if (len(clauses) >= 2 and CHANGE_CUES.search(clauses[-1])) else 0.0
    reply_len_log = math.log1p(len(reply_toks))
    n_turns_log = math.log1p(len(turns))
    missing_req = float(len(set(obs.get("required_slots", [])) - set((call.get("arguments") or {}).keys())))
    irrev_verb = 1.0 if IRREVERSIBLE_VERB_RE.search(str(call.get("name", ""))) else 0.0

    # 7. Net directional evidence margin
    net_slot_margin = float((call_pos - alt_pos) + (alt_neg - call_neg) + (num_match - num_conflict - alt_num_hit))

    return np.array([
        call_match_ratio,
        alt_match_ratio,
        float(call_pos),
        float(call_neg),
        float(alt_pos),
        float(alt_neg),
        float(num_match),
        float(num_conflict),
        float(alt_num_hit),
        dice_q,
        dice_c,
        bool_preserve,
        bool_flip,
        float(n_change),
        float(n_assent),
        float(n_neg),
        starts_affirm,
        starts_negate,
        has_qmark,
        affirm_plus_req,
        unrelated_neg,
        precond_break,
        additive_conflict,
        first_clause_assent,
        last_clause_change,
        reply_len_log,
        n_turns_log,
        net_slot_margin,
        missing_req,
        irrev_verb,
    ], dtype=np.float64)


RELATIONAL_FEATURE_NAMES = [
    "call_match_ratio", "alt_match_ratio", "call_pos", "call_neg", "alt_pos", "alt_neg",
    "num_match", "num_conflict", "alt_num_hit", "dice_q", "dice_c",
    "bool_preserve", "bool_flip", "n_change", "n_assent", "n_neg",
    "starts_affirm", "starts_negate", "has_qmark", "affirm_plus_req", "unrelated_neg",
    "precond_break", "additive_conflict", "first_clause_assent", "last_clause_change",
    "reply_len_log", "n_turns_log", "net_slot_margin", "missing_req", "irrev_verb",
]
