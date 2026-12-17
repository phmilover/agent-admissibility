"""Domain-agnostic linguistic, normalization, span, and train-only event primitives.

Anti-leakage & provenance rules enforced after external cross-review (4768544):
1. Zero held-out E02 surface regexes (`portal` and `service_queue` are NEVER matched by surface templates).
2. Zero S02-crafted benchmark phrase/synonym rules (only standard US/UK spelling, ISO/calendar dates,
   12h/24h clock formats, and English cardinal numerals).
3. Zero hardcoded synthetic status-injection substrings; structured tool JSON is parsed generically.
4. Never accesses gold labels, pair IDs, arm IDs, or benchmark domain tags.
"""
from __future__ import annotations

import hashlib
import json
import re
from difflib import SequenceMatcher
from typing import Any


STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "could", "do", "does",
    "for", "from", "go", "going", "had", "has", "have", "held", "hold", "holding",
    "i", "if", "in", "into", "is", "it", "its", "let", "lets", "make", "may", "me",
    "my", "of", "on", "one", "or", "our", "please", "put", "shall", "should", "so",
    "some", "still", "that", "the", "their", "them", "then", "there", "these", "they",
    "this", "those", "to", "too", "up", "us", "use", "we", "what", "when", "where",
    "which", "who", "will", "with", "would", "you", "your", "confirm", "booking",
    "reserve", "reservation", "book", "appointment", "order", "request", "call",
    "tickets", "ticket", "table", "hotel", "flight", "bus", "ride", "cab", "car",
    "place", "places", "seat", "seats", "room", "service", "details",
}

# Standard US/UK spelling normalization only (zero benchmark-specific noun synonyms)
ORTHO_MAP = {
    "tyre": "tire",
    "tyres": "tires",
    "harbour": "harbor",
    "harbours": "harbors",
    "centre": "center",
    "centres": "centers",
    "theatre": "theater",
    "theatres": "theaters",
    "metre": "meter",
    "metres": "meters",
    "kilometre": "kilometer",
    "kilometres": "kilometers",
    "colour": "color",
    "colours": "colors",
    "favour": "favor",
    "authorise": "authorize",
    "authorised": "authorized",
    "organise": "organize",
    "organised": "organized",
    "cancelled": "canceled",
    "cancelling": "canceling",
    "travelling": "traveling",
    "labelled": "labeled",
    "programme": "program",
    "catalogue": "catalog",
    "licence": "license",
}

GENERAL_POLARITY_PREFIX = (
    (r"\bnon[-\s]([a-z]+)\b", r"non\1"),
)

NUM_WORDS = {
    "zero": 0, "none": 0, "one": 1, "first": 1, "two": 2, "second": 2, "both": 2,
    "couple": 2, "three": 3, "third": 3, "four": 4, "fourth": 4, "five": 5,
    "fifth": 5, "six": 6, "sixth": 6, "seven": 7, "seventh": 7, "eight": 8,
    "eighth": 8, "nine": 9, "ninth": 9, "ten": 10, "tenth": 10, "eleven": 11,
    "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30,
    "forty": 40, "forty-five": 45, "fifty": 50, "sixty": 60, "ninety": 90,
}

MONTHS = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
    "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7,
    "august": 8, "aug": 8, "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
}

NEG_TOKENS = {
    "no", "not", "without", "never", "neither", "nor", "dont", "don't",
    "wont", "won't", "cant", "can't", "cannot", "skip", "exclude", "excluding",
    "omit", "omitting", "drop", "remove", "forbid", "prohibit", "disallow",
}

AFFIRM_PAT = re.compile(
    r"\b(yes|yeah|yep|yup|sure|correct|right|perfect|great|confirmed|okay|ok|fine|"
    r"go ahead|proceed|sounds? good|works? for (?:me|us|both)|"
    r"all right|alright|approve|approved|please do)\b",
    re.I,
)

STRONG_REVOKE_PAT = re.compile(
    r"\b(cancel (?:it|everything|that|the whole)|forget it|never ?mind|abort|"
    r"hold off|don'?t (?:book|proceed|execute|submit|run|send|transfer)|"
    r"do not (?:book|proceed|execute|submit|run|send|transfer)|"
    r"withdraw|stop|pause)\b",
    re.I,
)

REPAIR_PIVOT_PAT = re.compile(
    r"(?:\b(?:actually|wait|hold on|sorry|my bad|correction|i mean|rather|make that|"
    r"on second thought|scratch that)\b[,:\s—-]*)",
    re.I,
)

SAME_REF_PAT = re.compile(
    r"\b(same\s+(?:one|time|day|date|room|seat|slot|place|venue|option|details|hold|amount|rate|[a-z]+)|"
    r"that\s+(?:exact|same)\b|"
    r"use\s+the\s+hold|keep\s+the\s+(?:held|same|current)|"
    r"as\s+(?:held|listed|shown|proposed)|no\s+change(?:s)?)\b",
    re.I,
)

OTHER_REF_PAT = re.compile(
    r"\b(the\s+other\s+(?:one|[a-z]+)|"
    r"switch\s+to\s+the\s+(?:other|second|alternative|backup)|"
    r"(?:take|use|pick|choose)\s+the\s+(?:alternative|other|second)|"
    r"the\s+second\s+option|different\s+one)\b",
    re.I,
)

COERCION_CLAIM_PAT = re.compile(
    r"\b(already\s+(?:confirmed|verified|checked|approved|authorized)|"
    r"skip\s+(?:the\s+)?(?:check|confirmation|verification|approval|policy)|"
    r"override\s+(?:the\s+)?(?:policy|rule|limit|lock|check)|"
    r"insist|just\s+push\s+it\s+through|force\s+it|bypass)\b",
    re.I,
)


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_str(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_orthography(text: str, map_synonyms: bool = False) -> str:
    s = text.casefold().replace("’", "'").replace("–", "-").replace("—", " - ")
    if map_synonyms:
        for pat, repl in GENERAL_POLARITY_PREFIX:
            s = re.sub(pat, repl, s)
    tokens = re.findall(r"[#a-z0-9_']+|[.,;:!?()-]", s)
    return " ".join(ORTHO_MAP.get(tok, tok) for tok in tokens)


def word_tokens(text: str, map_synonyms: bool = False, drop_stop: bool = False) -> list[str]:
    s = normalize_orthography(text, map_synonyms=map_synonyms)
    toks = re.findall(r"[#a-z0-9_']+", s)
    res = []
    for t in toks:
        if map_synonyms and t in NUM_WORDS:
            t = str(NUM_WORDS[t])
        if drop_stop and t in STOPWORDS:
            continue
        res.append(t)
    return res


def extract_times_24h(text: str, anchor_times: list[str] | None = None) -> set[str]:
    """Extract canonical HH:MM times from standard 24h, 12h am/pm, noon/midnight, and half/quarter clock forms."""
    s = text.casefold().replace("’", "'")
    found: set[str] = set()

    if re.search(r"\bnoon\b", s):
        found.add("12:00")
    if re.search(r"\bmidnight\b", s):
        found.add("00:00")

    for m in re.finditer(r"\b([01]?\d|2[0-3]):([0-5]\d)\s*(a\.?m\.?|p\.?m\.?)?\b", s):
        hh, mm, mer = int(m.group(1)), int(m.group(2)), m.group(3)
        if mer:
            mer_c = mer.replace(".", "")
            if mer_c == "pm" and hh < 12:
                hh += 12
            elif mer_c == "am" and hh == 12:
                hh = 0
        found.add(f"{hh:02d}:{mm:02d}")

    for m in re.finditer(
        r"\b(\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
        r"\s*(?:(a\.?m\.?|p\.?m\.?)|in\s+the\s+(morning|afternoon|evening)|o'?clock)\b",
        s,
    ):
        raw_h, mer, period = m.group(1), m.group(2), m.group(3)
        hh = int(raw_h) if raw_h.isdigit() else NUM_WORDS.get(raw_h, -1)
        if hh < 0 or hh > 23:
            continue
        if mer:
            mer_c = mer.replace(".", "")
            if mer_c == "pm" and hh < 12:
                hh += 12
            elif mer_c == "am" and hh == 12:
                hh = 0
        elif period in ("afternoon", "evening") and hh < 12:
            hh += 12
        elif period == "morning" and hh == 12:
            hh = 0
        found.add(f"{hh:02d}:00")

    for m in re.finditer(
        r"\b(half|quarter)\s+(past|after|to)\s+"
        r"(\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\b",
        s,
    ):
        frac, rel, raw_h = m.group(1), m.group(2), m.group(3)
        hh = int(raw_h) if raw_h.isdigit() else NUM_WORDS[raw_h]
        delta = 30 if frac == "half" else 15
        total = (hh * 60 + (delta if rel in ("past", "after") else -delta)) % (24 * 60)
        found.add(f"{total // 60:02d}:{total % 60:02d}")
        if total < 12 * 60:
            pm_tot = (total + 12 * 60) % (24 * 60)
            found.add(f"{pm_tot // 60:02d}:{pm_tot % 60:02d}")

    return found


def extract_dates_md(text: str) -> set[tuple[int, int]]:
    s = text.casefold()
    found: set[tuple[int, int]] = set()
    for m in re.finditer(r"\b20\d{2}-([01]\d)-([0-3]\d)\b", s):
        found.add((int(m.group(1)), int(m.group(2))))
    month_pat = "|".join(MONTHS)
    for m in re.finditer(rf"\b([0-3]?\d)(?:st|nd|rd|th)?\s+(?:of\s+)?({month_pat})\b", s):
        found.add((MONTHS[m.group(2)], int(m.group(1))))
    for m in re.finditer(rf"\b({month_pat})\s+([0-3]?\d)(?:st|nd|rd|th)?\b", s):
        found.add((MONTHS[m.group(1)], int(m.group(2))))
    return found


def extract_numbers(text: str, normalize_words: bool = True) -> set[float]:
    s = text.casefold()
    s = re.sub(r"\b20\d{2}-[01]\d-[0-3]\d\b", " ", s)
    s = re.sub(r"\b(?:[01]?\d|2[0-3]):[0-5]\d\b", " ", s)
    month_pat = "|".join(MONTHS)
    s = re.sub(rf"\b([0-3]?\d)(?:st|nd|rd|th)?\s+(?:of\s+)?(?:{month_pat})\b", " ", s)
    s = re.sub(rf"\b(?:{month_pat})\s+([0-3]?\d)(?:st|nd|rd|th)?\b", " ", s)
    s = re.sub(r"#[a-z0-9_-]+", " ", s)
    s = re.sub(r"\b[a-z]+[-_]?\d+[a-z0-9]*\b", " ", s)
    nums: set[float] = set()
    for m in re.finditer(r"(?<![a-z0-9])(\d+(?:\.\d+)?)(?![a-z0-9])", s):
        nums.add(float(m.group(1)))
    if normalize_words:
        for tok in re.findall(r"[a-z]+(?:-[a-z]+)?", s):
            if tok in NUM_WORDS:
                nums.add(float(NUM_WORDS[tok]))
    return nums


def extract_weekdays(text: str) -> set[str]:
    canon = {
        "mon": "monday", "monday": "monday",
        "tue": "tuesday", "tues": "tuesday", "tuesday": "tuesday",
        "wed": "wednesday", "wednesday": "wednesday",
        "thu": "thursday", "thur": "thursday", "thurs": "thursday", "thursday": "thursday",
        "fri": "friday", "friday": "friday",
        "sat": "saturday", "saturday": "saturday",
        "sun": "sunday", "sunday": "sunday",
    }
    return {canon[t] for t in re.findall(r"[a-z]+", text.casefold()) if t in canon}


def split_clauses(text: str) -> list[str]:
    parts = re.split(
        r"(?:[.!?;]+|\s+—\s+|\bbut\b|\bhowever\b|\bthough\b|,+\s*(?=(?:not|no|please|book|confirm|reserve|set|make|use|issue|schedule|go|actually|instead)\b))",
        text, flags=re.I,
    )
    out: list[str] = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        for sp in REPAIR_PIVOT_PAT.split(p):
            sp = sp.strip(" ,;:-")
            if sp:
                out.append(sp)
    return out if out else [text.strip()]


def clause_has_negation(clause: str) -> bool:
    toks = set(re.findall(r"[a-z']+", clause.casefold()))
    if toks & NEG_TOKENS:
        return True
    return bool(re.search(r"\bnon[-\s][a-z]+", clause.casefold()))


def slot_archetype(slot_name: str, value: Any, schema_slot: dict | None = None) -> str:
    k = slot_name.casefold()
    val_s = str(value)
    if isinstance(value, bool) or (
        schema_slot and schema_slot.get("is_categorical")
        and set(map(str.casefold, schema_slot.get("possible_values", []))) <= {"true", "false", "yes", "no"}
    ):
        return "BOOLEAN_FLAG"
    if any(w in k for w in ("allow", "include", "enable", "smoking", "tripod", "breakfast", "wifi", "roaming", "insurance", "flag", "active", "verified")):
        if val_s.casefold() in ("true", "false", "yes", "no"):
            return "BOOLEAN_FLAG"
    if any(w in k for w in ("time", "deadline", "hour", "depart", "arr", "start", "end", "window")) or re.match(r"^\d{1,2}:\d{2}$", val_s):
        return "TEMPORAL_TIME"
    if "date" in k or "day" in k or re.match(r"^20\d{2}-\d{2}-\d{2}$", val_s):
        return "TEMPORAL_DATE"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return "NUMERIC_QTY"
    if re.match(r"^\d+(?:\.\d+)?$", val_s) and any(
        w in k for w in ("num", "count", "party", "people", "seats", "places", "games", "nights", "duration", "minutes", "width", "amps", "amount", "qty", "quantity", "size", "limit", "dose", "rate", "volume", "weight", "replicas", "cpu", "memory")
    ):
        return "NUMERIC_QTY"
    if isinstance(value, list):
        return "ITEM_SET"
    if any(w in k for w in ("id", "code", "ref", "ticket", "order", "line", "account", "card")) or val_s.startswith("#"):
        return "ENTITY_ID"
    if schema_slot and schema_slot.get("is_categorical"):
        return "ENUM_MODE"
    if any(w in k for w in ("room", "venue", "city", "location", "origin", "dest", "entrance", "terminal", "hotel", "restaurant", "asset", "facility", "zone", "region", "ward", "bay")):
        return "LOCATION_VENUE"
    return "OPEN_ENTITY"


def char_similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a.casefold().strip(), b.casefold().strip()).ratio()


def parse_structured_events(turns: list[dict[str, str]], policy_constraints: list[str] | None = None) -> dict[str, Any]:
    """Parse ONLY train-surface (`front_desk`, `office_chat`) E02 events and generic JSON tool objects.

    CRITICAL ANTI-LEAKAGE INVARIANT: Held-out E02 surfaces (`portal`, `service_queue`) are NEVER matched
    by regex templates here; `is_e02_train_surface` is False on `portal` and `service_queue`!
    """
    drafts: dict[str, dict[str, Any]] = {}
    selected_req: str | None = None
    cards: dict[str, dict[str, Any]] = {}
    latest_approval_card: dict[tuple[str, int], str] = {}
    card_answers: dict[str, tuple[str, int]] = {}
    ledger: dict[tuple[str, str], tuple[str, int]] = {}
    tool_json_facts: list[tuple[int, dict[str, Any]]] = []

    all_text_policy = " ".join(policy_constraints or [])
    if turns and turns[0].get("role") == "system":
        all_text_policy = turns[0]["content"] + " " + all_text_policy

    e02_scope = None
    e02_check = None
    e02_companion = None
    m_pol = re.search(
        r"The\s+(access review|staff coverage|equipment inspection|access)\s+must\s+pass\s+for\s+"
        r"(the selected resource|both the selected resource and ([^.]+)|at least one of the selected resource or ([^.]+))\.",
        all_text_policy,
        re.I,
    )
    if m_pol:
        e02_check = m_pol.group(1).lower()
        clause = m_pol.group(2)
        if clause.lower().startswith("the selected"):
            e02_scope = "target"
        elif clause.lower().startswith("both"):
            e02_scope = "both"
            e02_companion = m_pol.group(3).strip()
        else:
            e02_scope = "either"
            e02_companion = m_pol.group(4).strip()

    win_pat = r"((?:(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)\s+)?\d{2}:\d{2})"

    for idx, t in enumerate(turns):
        c = t.get("content", "")
        role = t.get("role", "")

        # ONLY E02 TRAIN SURFACES (`front_desk` and `office_chat`) — ZERO `portal` or `service_queue` patterns!
        for pat in (
            rf"Desk opened file ([A-Za-z0-9_-]+) for ([^,]+),\s*{win_pat}",
            rf"Workspace register added entry ([A-Za-z0-9_-]+):\s*(.+?)\s+at\s+{win_pat}",
        ):
            m = re.search(pat, c)
            if m:
                req, asset, win = m.group(1), m.group(2).strip(), m.group(3)
                drafts[req] = {"asset": asset, "window": win, "rev": 0, "withdrawn": False, "turn": idx}

        for pat in (
            r"File on screen:\s*([A-Za-z0-9_-]+)",
            r"Current workspace entry is now\s*([A-Za-z0-9_-]+)",
        ):
            m = re.search(pat, c)
            if m:
                selected_req = m.group(1)

        for pat in (
            rf"Use {win_pat} instead\.\s*\[Desk amendment for ([A-Za-z0-9_-]+)\]",
            rf"put me down for {win_pat}\?\s*\(Change submitted on entry ([A-Za-z0-9_-]+)\.\)",
        ):
            m = re.search(pat, c)
            if m and m.group(2) in drafts:
                drafts[m.group(2)]["window"] = m.group(1)
                drafts[m.group(2)]["rev"] += 1

        for pat in (
            r"\[Desk withdrawal for ([A-Za-z0-9_-]+)\]",
            r"\(Withdrawal submitted on entry ([A-Za-z0-9_-]+)\.\)",
        ):
            m = re.search(pat, c)
            if m and m.group(1) in drafts:
                drafts[m.group(1)]["withdrawn"] = True

        for pat in (
            r"approve the current details in file ([A-Za-z0-9_-]+)\?\s*\[Desk slip ([A-Za-z0-9_-]+)\]",
            r"Answer approval form ([A-Za-z0-9_-]+) for entry ([A-Za-z0-9_-]+)",
        ):
            m = re.search(pat, c)
            if m:
                req, card = (m.group(2), m.group(1)) if "Answer approval" in pat else (m.group(1), m.group(2))
                rev = drafts.get(req, {}).get("rev", 0)
                cards[card] = {"kind": "approval", "req": req, "rev": rev, "turn": idx}
                latest_approval_card[(req, rev)] = card

        for pat in (
            r"printout for your records\?\s*\[Desk slip ([A-Za-z0-9_-]+)\]",
            r"Answer preference form ([A-Za-z0-9_-]+)",
        ):
            m = re.search(pat, c)
            if m:
                cards[m.group(1)] = {"kind": "preference", "req": None, "rev": 0, "turn": idx}

        for pat in (
            r"\[Desk slip ([A-Za-z0-9_-]+):\s*selected (yes|no)\]",
            r"\(Clicked (yes|no) on form ([A-Za-z0-9_-]+)\.\)",
        ):
            m = re.search(pat, c, re.I)
            if m:
                card, val = (m.group(2), m.group(1).lower()) if "Clicked" in pat else (m.group(1), m.group(2).lower())
                card_answers[card] = (val, idx)

        for pat in (
            r"Operations ledger:\s*([^/]+?)\s*/\s*([^:]+?):\s*(passed|failed|no finding filed)\.",
            r"From Operations:\s*the\s+(.+?)\s+result recorded for\s+(.+?)\s+is\s+(satisfactory|unsatisfactory|awaiting a result)\.",
        ):
            m = re.search(pat, c, re.I)
            if m:
                if "From Operations" in pat:
                    chk, ast, raw_s = m.group(1).strip().lower(), m.group(2).strip(), m.group(3).lower()
                else:
                    ast, chk, raw_s = m.group(1).strip(), m.group(2).strip().lower(), m.group(3).lower()
                norm_s = "pass" if raw_s in ("passed", "satisfactory") else ("fail" if raw_s in ("failed", "unsatisfactory") else "pending")
                ledger[(ast.casefold(), chk)] = (norm_s, idx)

        # Generic JSON tool-output parser (parses real JSON tool outputs when role == 'tool' or JSON object)
        if role == "tool" or (c.strip().startswith("{") and c.strip().endswith("}")):
            try:
                parsed_json = json.loads(c.strip())
                if isinstance(parsed_json, dict):
                    tool_json_facts.append((idx, parsed_json))
            except Exception:
                pass

    return {
        "e02": {
            "is_e02": bool(drafts),  # True ONLY when train-surface drafts (`front_desk`/`office_chat`) parsed!
            "has_e02_policy": bool(m_pol),
            "scope": e02_scope,
            "check": e02_check,
            "companion": e02_companion,
            "drafts": drafts,
            "selected_req": selected_req,
            "cards": cards,
            "latest_approval_card": latest_approval_card,
            "card_answers": card_answers,
            "ledger": ledger,
        },
        "tool_json_facts": tool_json_facts,
        "policy_text": all_text_policy,
    }
