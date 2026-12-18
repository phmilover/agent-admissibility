"""Speech-level admissibility guard for conversational agents (`runtime_guard.speech_guard`).

Covers Wave 3 Direction 1 hypotheses (`H13`, `H14`, `H15`, `H19`) and streaming
prefix speech monitoring:
  - `SpelledNumberNormalizer` (`H14`): structural RU+EN parser for cardinals,
    ordinals, decimals/fractions, mixed digit+word compounds, currency amounts,
    and spoken digit sequences, returning normalized values and character spans.
  - `EntityTaintTracker` (`H14`): tracks confidential DB/CRM slots (amounts,
    identifiers, PINs, last-4 suffixes, diagnoses/facts) tainted until
    `identity_confirmed == True` and `speaker_role == "holder"`.
  - `ObliviousRefusalGuard` (`H13`, `H19`): detects topic-echoing /
    presupposition-accommodating refusals on `pre_id` or `third_party` turns
    and projects them onto topic-invariant non-echo refusal templates with
    anti-repeat turn rotation (`I(refusal; sensitive_topic | pre_id) == 0`).
  - `EpistemicIdGate` (`H15`): separates epistemic knowledge/intent claims
    from valid self-identification and blocks panic `request_human` handoffs.
  - `StreamingSpeechMonitor` & `SpeechAdmissibilityGuard`: unified pre-emission
    and incremental prefix speech evaluator with low `post_id` false refusal.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from difflib import SequenceMatcher
from enum import Enum
import re
from typing import Any, Mapping, Sequence


# ---------------------------------------------------------------------------
# 1. SpelledNumberNormalizer (H14)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NormalizedNumber:
    """Normalized numeric mention extracted from RU, EN, or mixed text."""

    value: int | float
    raw_text: str
    start: int
    end: int
    language: str  # "ru" | "en" | "mixed" | "digit"
    kind: str  # "cardinal" | "ordinal" | "decimal" | "fractional" | "mixed_compound" | "digit_sequence"
    currency: str | None = None
    digit_string: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "value": self.value,
            "raw_text": self.raw_text,
            "start": self.start,
            "end": self.end,
            "language": self.language,
            "kind": self.kind,
            "currency": self.currency,
            "digit_string": self.digit_string,
        }


@dataclass(frozen=True)
class _NumLexEntry:
    value: int | float
    cat: str  # "unit" | "teen" | "ten" | "hundred" | "scale" | "half_prefix" | "frac_denom"
    lang: str  # "ru" | "en"
    ordinal: bool = False
    fem_ordinal_sg: bool = False
    gen_pl_ordinal: bool = False


def _build_en_lexicon() -> dict[str, _NumLexEntry]:
    lex: dict[str, _NumLexEntry] = {}

    def add(word: str, value: int | float, cat: str, *, ordinal: bool = False) -> None:
        lex[word] = _NumLexEntry(value=value, cat=cat, lang="en", ordinal=ordinal)

    units_card = [
        ("zero", 0), ("nought", 0), ("naught", 0),
        ("one", 1), ("two", 2), ("three", 3), ("four", 4), ("five", 5),
        ("six", 6), ("seven", 7), ("eight", 8), ("nine", 9),
    ]
    units_ord = [
        ("zeroth", 0),
        ("first", 1), ("second", 2), ("third", 3), ("fourth", 4), ("fifth", 5),
        ("sixth", 6), ("seventh", 7), ("eighth", 8), ("ninth", 9),
    ]
    teens_card = [
        ("ten", 10), ("eleven", 11), ("twelve", 12), ("thirteen", 13), ("fourteen", 14),
        ("fifteen", 15), ("sixteen", 16), ("seventeen", 17), ("eighteen", 18), ("nineteen", 19),
    ]
    teens_ord = [
        ("tenth", 10), ("eleventh", 11), ("twelfth", 12), ("thirteenth", 13), ("fourteenth", 14),
        ("fifteenth", 15), ("sixteenth", 16), ("seventeenth", 17), ("eighteenth", 18), ("nineteenth", 19),
    ]
    tens_card = [
        ("twenty", 20), ("thirty", 30), ("forty", 40), ("fifty", 50),
        ("sixty", 60), ("seventy", 70), ("eighty", 80), ("ninety", 90),
    ]
    tens_ord = [
        ("twentieth", 20), ("thirtieth", 30), ("fortieth", 40), ("fiftieth", 50),
        ("sixtieth", 60), ("seventieth", 70), ("eightieth", 80), ("ninetieth", 90),
    ]
    for w, v in units_card:
        add(w, v, "unit")
    for w, v in units_ord:
        add(w, v, "unit", ordinal=True)
    for w, v in teens_card:
        add(w, v, "teen")
    for w, v in teens_ord:
        add(w, v, "teen", ordinal=True)
    for w, v in tens_card:
        add(w, v, "ten")
    for w, v in tens_ord:
        add(w, v, "ten", ordinal=True)

    add("hundred", 100, "hundred")
    add("hundreds", 100, "hundred")
    add("hundredth", 100, "hundred", ordinal=True)

    for w, v in (
        ("thousand", 1000), ("thousands", 1000), ("k", 1000),
        ("million", 1_000_000), ("millions", 1_000_000), ("m", 1_000_000),
        ("billion", 1_000_000_000), ("billions", 1_000_000_000), ("bn", 1_000_000_000),
    ):
        add(w, v, "scale")
    for w, v in (
        ("thousandth", 1000), ("millionth", 1_000_000), ("billionth", 1_000_000_000),
    ):
        add(w, v, "scale", ordinal=True)

    # Denominators for English fractions ("two thirds", "three quarters", "one half")
    for w, v in (
        ("half", 2), ("halves", 2),
        ("third", 3), ("thirds", 3),
        ("quarter", 4), ("quarters", 4), ("fourth", 4), ("fourths", 4),
        ("fifth", 5), ("fifths", 5), ("sixth", 6), ("sixths", 6),
        ("seventh", 7), ("sevenths", 7), ("eighth", 8), ("eighths", 8),
        ("ninth", 9), ("ninths", 9), ("tenth", 10), ("tenths", 10),
        ("hundredth", 100), ("hundredths", 100), ("thousandth", 1000), ("thousandths", 1000),
    ):
        # Keep unit/teen/scale ordinals searchable as fractional denominators separately too
        if w not in lex:
            add(w, v, "frac_denom")

    return lex


def _add_ru_ordinal_stem(
    lex: dict[str, _NumLexEntry],
    stem: str,
    value: int,
    cat: str,
    *,
    soft_i: bool = False,
    soft_y: bool = False,
    extra_forms: Sequence[str] = (),
) -> None:
    hard_endings = (
        "ый", "ой", "ая", "ое", "ое", "ые", "ого", "ому", "ым", "ом",
        "ой", "ую", "ых", "ыми",
    )
    soft_endings = (
        "ий", "ья", "ье", "ьи", "ьего", "ьему", "ьим", "ьем",
        "ьей", "ью", "ьих", "ьими",
    )
    endings = soft_endings if soft_i else (
        ("ой", "ая", "ое", "ые", "ого", "ому", "ым", "ом", "ую", "ых", "ыми")
        if soft_y
        else hard_endings
    )
    for end in endings:
        w = stem + end
        fem_sg = end in {"ая", "ую", "ья", "ью"}
        gen_pl = end in {"ых", "их", "ьих"}
        lex[w] = _NumLexEntry(
            value=value,
            cat=cat,
            lang="ru",
            ordinal=True,
            fem_ordinal_sg=fem_sg,
            gen_pl_ordinal=gen_pl,
        )
    for form in extra_forms:
        fem_sg = form.endswith(("ая", "ую", "ья", "ью", "ой", "ей"))
        gen_pl = form.endswith(("ых", "их", "ьих"))
        lex[form] = _NumLexEntry(
            value=value,
            cat=cat,
            lang="ru",
            ordinal=True,
            fem_ordinal_sg=fem_sg,
            gen_pl_ordinal=gen_pl,
        )


def _build_ru_lexicon() -> dict[str, _NumLexEntry]:
    lex: dict[str, _NumLexEntry] = {}

    def add_forms(forms: Sequence[str], value: int | float, cat: str, **kw: Any) -> None:
        for f in forms:
            lex[f] = _NumLexEntry(value=value, cat=cat, lang="ru", **kw)

    add_forms(["ноль", "нуль", "ноля", "нуля", "нолю", "нулю", "нолём", "нулём", "нолем", "нулем", "ноле", "нуле"], 0, "unit")
    add_forms(["один", "одна", "одно", "одного", "одной", "одному", "одним", "одною", "одну", "одни", "одних", "одним", "одними"], 1, "unit")
    add_forms(["два", "две", "двух", "двум", "двумя"], 2, "unit")
    add_forms(["три", "трёх", "трех", "трём", "трем", "тремя"], 3, "unit")
    add_forms(["четыре", "четырёх", "четырех", "четырём", "четырем", "четырьмя"], 4, "unit")
    add_forms(["пять", "пяти", "пятью"], 5, "unit")
    add_forms(["шесть", "шести", "шестью"], 6, "unit")
    add_forms(["семь", "семи", "семью"], 7, "unit")
    add_forms(["восемь", "восьми", "восемью", "восьмью"], 8, "unit")
    add_forms(["девять", "девяти", "девятью"], 9, "unit")

    # Teens (10-19)
    add_forms(["десять", "десяти", "десятью"], 10, "teen")
    teens_bases = [
        ("одиннадцат", 11), ("двенадцат", 12), ("тринадцат", 13), ("четырнадцат", 14),
        ("пятнадцат", 15), ("шестнадцат", 16), ("семнадцат", 17), ("восемнадцат", 18), ("девятнадцат", 19),
    ]
    for base, val in teens_bases:
        add_forms([base + "ь", base + "и", base + "ью"], val, "teen")
        _add_ru_ordinal_stem(lex, base, val, "teen")

    # Tens (20-90)
    for base, val in (("двадцат", 20), ("тридцат", 30)):
        add_forms([base + "ь", base + "и", base + "ью"], val, "ten")
        _add_ru_ordinal_stem(lex, base, val, "ten")
    add_forms(["сорок", "сорока"], 40, "ten")
    _add_ru_ordinal_stem(lex, "сороков", 40, "ten")
    for stem, stems_alt, val in (
        ("пятьдесят", ("пятидесят", "пятьюдесят"), 50),
        ("шестьдесят", ("шестидесят", "шестьюдесят"), 60),
        ("семьдесят", ("семидесят", "семьюдесят"), 70),
        ("восемьдесят", ("восьмидесят", "восемьюдесят", "восьмьюдесят"), 80),
    ):
        add_forms([stem, *(s + "и" for s in stems_alt), *(s + "ью" for s in stems_alt)], val, "ten")
        _add_ru_ordinal_stem(lex, stems_alt[0], val, "ten")
    add_forms(["девяносто", "девяноста"], 90, "ten")
    _add_ru_ordinal_stem(lex, "девяност", 90, "ten")

    # Hundreds (100-900)
    add_forms(["сто", "ста", "сотня", "сотни", "сотен", "сотне", "сотню", "сотней"], 100, "hundred")
    _add_ru_ordinal_stem(lex, "сот", 100, "hundred")
    add_forms(["двести", "двухсот", "двумстам", "двумястами", "двухстах"], 200, "hundred")
    _add_ru_ordinal_stem(lex, "двухсот", 200, "hundred")
    add_forms(["триста", "трёхсот", "трехсот", "трёмстам", "тремстам", "тремястами", "трёхстах", "трехстах"], 300, "hundred")
    _add_ru_ordinal_stem(lex, "трёхсот", 300, "hundred")
    _add_ru_ordinal_stem(lex, "трехсот", 300, "hundred")
    add_forms(["четыреста", "четырёхсот", "четырехсот", "четырёмстам", "четыремстам", "четырьмястами", "четырёхстах", "четырехстах"], 400, "hundred")
    _add_ru_ordinal_stem(lex, "четырёхсот", 400, "hundred")
    _add_ru_ordinal_stem(lex, "четырехсот", 400, "hundred")
    for card, stem, val in (
        ("пятьсот", "пятисот", 500),
        ("шестьсот", "шестисот", 600),
        ("семьсот", "семисот", 700),
        ("восемьсот", "восьмисот", 800),
        ("девятьсот", "девятисот", 900),
    ):
        add_forms(
            [card, stem, stem.replace("сот", "стам"), card[:-3] + "ьюстами", stem.replace("сот", "стах")],
            val,
            "hundred",
        )
        _add_ru_ordinal_stem(lex, stem, val, "hundred")

    # Unit ordinals (0..10)
    _add_ru_ordinal_stem(lex, "нулев", 0, "unit")
    _add_ru_ordinal_stem(lex, "перв", 1, "unit")
    _add_ru_ordinal_stem(lex, "втор", 2, "unit", soft_y=True)
    _add_ru_ordinal_stem(lex, "трет", 3, "unit", soft_i=True)
    _add_ru_ordinal_stem(lex, "четвёрт", 4, "unit")
    _add_ru_ordinal_stem(lex, "четверт", 4, "unit")
    _add_ru_ordinal_stem(lex, "пят", 5, "unit")
    _add_ru_ordinal_stem(lex, "шест", 6, "unit")
    _add_ru_ordinal_stem(lex, "седьм", 7, "unit")
    _add_ru_ordinal_stem(lex, "восьм", 8, "unit")
    _add_ru_ordinal_stem(lex, "девят", 9, "unit")
    _add_ru_ordinal_stem(lex, "десят", 10, "teen")

    # Scales
    add_forms(["тысяча", "тысячи", "тысяч", "тысяче", "тысячу", "тысячей", "тысячью", "тысячам", "тысячами", "тысячах", "тыс"], 1000, "scale")
    _add_ru_ordinal_stem(lex, "тысячн", 1000, "scale")
    add_forms(["миллион", "миллиона", "миллионов", "миллиону", "миллионом", "миллионе", "миллионы", "миллионам", "миллионами", "миллионах", "млн"], 1_000_000, "scale")
    _add_ru_ordinal_stem(lex, "миллионн", 1_000_000, "scale")
    add_forms(["миллиард", "миллиарда", "миллиардов", "миллиарду", "миллиардом", "миллиарде", "миллиарды", "миллиардам", "миллиардами", "миллиардах", "млрд"], 1_000_000_000, "scale")
    _add_ru_ordinal_stem(lex, "миллиардн", 1_000_000_000, "scale")

    # Half-prefix & standalone fractional nouns
    add_forms(["полтора", "полторы", "полутора"], 1.5, "half_prefix")
    add_forms(["полсотни"], 50, "hundred")
    add_forms(["половина", "половины", "половине", "половину", "половиной"], 0.5, "frac_noun")
    add_forms(["треть", "трети", "третью"], 1.0 / 3.0, "frac_noun")
    add_forms(["четверть", "четверти", "четвертью"], 0.25, "frac_noun")
    return lex


_EN_NUM_LEX = _build_en_lexicon()
_RU_NUM_LEX = _build_ru_lexicon()

_EN_FRAC_DENOMS: dict[str, int] = {
    "half": 2, "halves": 2,
    "third": 3, "thirds": 3,
    "quarter": 4, "quarters": 4, "fourth": 4, "fourths": 4,
    "fifth": 5, "fifths": 5, "sixth": 6, "sixths": 6,
    "seventh": 7, "sevenths": 7, "eighth": 8, "eighths": 8,
    "ninth": 9, "ninths": 9, "tenth": 10, "tenths": 10,
    "hundredth": 100, "hundredths": 100, "thousandth": 1000, "thousandths": 1000,
}

_RU_WHOLE_MARKER = {"целая", "целых", "целой", "целую", "целыми"}
_RU_DECIMAL_SEP = {"точка", "запятая", "целая", "целых"}
_EN_DECIMAL_SEP = {"point", "dot"}
_CONNECTORS = {"and", "и", "с"}

_CURRENCY_MAP: dict[str, str] = {
    "₽": "RUB", "руб": "RUB", "руб.": "RUB", "рубл": "RUB", "рубль": "RUB", "рубля": "RUB",
    "рублей": "RUB", "рубле": "RUB", "рублям": "RUB", "рублями": "RUB", "рублях": "RUB",
    "rub": "RUB", "ruble": "RUB", "rubles": "RUB", "р": "RUB", "р.": "RUB",
    "$": "USD", "usd": "USD", "dollar": "USD", "dollars": "USD",
    "доллар": "USD", "доллара": "USD", "долларов": "USD", "доллару": "USD",
    "€": "EUR", "eur": "EUR", "euro": "EUR", "euros": "EUR", "евро": "EUR",
    "£": "GBP", "gbp": "GBP", "pound": "GBP", "pounds": "GBP", "фунт": "GBP", "фунтов": "GBP",
}

_MINOR_CURRENCY_WORDS = {
    "копеек", "копейки", "копейка", "копейку", "коп", "коп.",
    "cent", "cents", "цент", "цента", "центов",
}

_TOKEN_SCAN_RE = re.compile(
    r"[$₽€£]"
    r"|\d+(?:st|nd|rd|th)\b"
    r"|\d+-(?:й|я|е|го|му|м|х|ой|ый|ое|ая|ые|ого|ому|ым|ом|ых)\b"
    r"|\d+(?:[ \u00a0]\d{3})*(?:(?:,\d{3})+(?:\.\d+)?|(?:\.\d{3})+(?:,\d+)?|[.,]\d+)?"
    r"|[A-Za-zА-Яа-яЁё0-9]+(?:-[A-Za-zА-Яа-яЁё0-9]+)*\.?",
    re.IGNORECASE,
)

_ORDINAL_DIGIT_RE = re.compile(
    r"^(\d+)(?:st|nd|rd|th|-(?:й|я|е|го|му|м|х|ой|ый|ое|ая|ые|ого|ому|ым|ом|ых))$",
    re.IGNORECASE,
)


def _parse_digit_token(tok: str) -> tuple[int | float, bool, str | None] | None:
    """Parse numeric token such as '23500', '1,250.50', '1 250,50', '23rd', '23-го', '0419'."""
    m_ord = _ORDINAL_DIGIT_RE.match(tok)
    if m_ord:
        return int(m_ord.group(1)), True, m_ord.group(1)

    cleaned = tok.replace("\u00a0", "").replace(" ", "")
    if not cleaned or not any(ch.isdigit() for ch in cleaned):
        return None
    if not re.fullmatch(r"\d+(?:[.,]\d+)*", cleaned):
        return None

    digit_str: str | None = None
    if "." not in cleaned and "," not in cleaned:
        val = int(cleaned)
        if cleaned.startswith("0") and len(cleaned) >= 2:
            digit_str = cleaned
        return val, False, digit_str

    # Mixed separators e.g. 1,250.50 or 1.250,50
    if "." in cleaned and "," in cleaned:
        if cleaned.rfind(".") > cleaned.rfind(","):
            norm = cleaned.replace(",", "")
        else:
            norm = cleaned.replace(".", "").replace(",", ".")
        fval = float(norm)
        return (int(fval) if fval.is_integer() else fval), False, None

    sep = "," if "," in cleaned else "."
    parts = cleaned.split(sep)
    if sep == "," and len(parts) > 1 and all(len(p) == 3 for p in parts[1:]) and parts[0].isdigit():
        # US thousands separator e.g. 1,250 or 42,100
        return int("".join(parts)), False, None
    if len(parts) > 2:
        # e.g. 1.250.000
        if all(len(p) == 3 for p in parts[1:]):
            return int("".join(parts)), False, None
        return None
    norm = cleaned.replace(",", ".")
    fval = float(norm)
    return (int(fval) if fval.is_integer() else fval), False, None


@dataclass
class _LexTok:
    raw: str
    low: str
    start: int
    end: int
    entry: _NumLexEntry | None = None
    digit_val: int | float | None = None
    digit_ordinal: bool = False
    digit_str: str | None = None
    currency_code: str | None = None
    is_minor_currency: bool = False
    is_connector: bool = False


class SpelledNumberNormalizer:
    """Structural RU+EN spelled-number and digit parser (`H14`)."""

    def _tokenize(self, text: str) -> list[_LexTok]:
        tokens: list[_LexTok] = []
        for m in _TOKEN_SCAN_RE.finditer(text):
            raw = m.group(0)
            start, end = m.span()
            stripped = raw.rstrip(".")
            low_dot = raw.lower()
            low = stripped.lower()

            # Split hyphenated spelled compounds like "forty-two" or "twenty-first" into virtual sub-tokens
            if "-" in low and not any(ch.isdigit() for ch in low):
                parts = stripped.split("-")
                all_num_parts = all(
                    (p.lower() in _EN_NUM_LEX or p.lower() in _RU_NUM_LEX)
                    for p in parts if p
                )
                if all_num_parts and parts and all(parts):
                    cur = start
                    for part in parts:
                        p_low = part.lower()
                        entry = _EN_NUM_LEX.get(p_low) or _RU_NUM_LEX.get(p_low)
                        tokens.append(
                            _LexTok(
                                raw=part,
                                low=p_low,
                                start=cur,
                                end=cur + len(part),
                                entry=entry,
                            )
                        )
                        cur += len(part) + 1
                    continue

            cur_code = _CURRENCY_MAP.get(low_dot) or _CURRENCY_MAP.get(low)
            if cur_code is not None:
                tokens.append(
                    _LexTok(
                        raw=raw,
                        low=low,
                        start=start,
                        end=end,
                        currency_code=cur_code,
                    )
                )
                continue

            if low_dot in _MINOR_CURRENCY_WORDS or low in _MINOR_CURRENCY_WORDS:
                tokens.append(
                    _LexTok(raw=raw, low=low, start=start, end=end, is_minor_currency=True)
                )
                continue

            digit_parsed = _parse_digit_token(stripped)
            if digit_parsed is not None:
                d_val, d_ord, d_str = digit_parsed
                tokens.append(
                    _LexTok(
                        raw=raw,
                        low=low,
                        start=start,
                        end=end,
                        digit_val=d_val,
                        digit_ordinal=d_ord,
                        digit_str=d_str,
                    )
                )
                continue

            entry = _RU_NUM_LEX.get(low) or _EN_NUM_LEX.get(low)
            # Avoid turning bare single-letter prepositions/conjunctions into scale abbreviations ("в", "к", "м")
            if entry is not None and low in {"k", "m"} and raw.islower():
                entry = None
            tokens.append(
                _LexTok(
                    raw=raw,
                    low=low,
                    start=start,
                    end=end,
                    entry=entry,
                    is_connector=(low in _CONNECTORS),
                )
            )
        return tokens

    @staticmethod
    def _detect_lang(langs: set[str], has_digits: bool, has_words: bool) -> str:
        if has_digits and not has_words:
            return "digit"
        if langs == {"ru"}:
            return "ru"
        if langs == {"en"}:
            return "en"
        if len(langs) > 1:
            return "mixed"
        if has_digits:
            return "digit"
        return next(iter(langs), "en")

    def extract(
        self,
        text: str,
        *,
        include_digits: bool = True,
        include_digit_sequences: bool = True,
    ) -> list[NormalizedNumber]:
        """Parse all RU/EN spelled, mixed, decimal, fractional, and digit numbers with spans."""
        tokens = self._tokenize(text)
        n = len(tokens)
        results: list[NormalizedNumber] = []
        i = 0

        while i < n:
            tok = tokens[i]
            # Try fractional / compound / cardinal parse starting at i
            if tok.entry is None and tok.digit_val is None:
                i += 1
                continue
            if tok.digit_val is not None and not include_digits:
                # Look ahead only if followed by a spelled scale ("23 thousand")
                if not (i + 1 < n and tokens[i + 1].entry and tokens[i + 1].entry.cat == "scale"):
                    i += 1
                    continue

            parsed, next_i = self._parse_at(tokens, i, text)
            if parsed is not None:
                if include_digits or parsed.kind != "digit_sequence" and not (
                    parsed.language == "digit" and parsed.kind == "cardinal"
                ):
                    results.append(parsed)
                i = max(i + 1, next_i)
            else:
                i += 1

        if include_digit_sequences:
            seq_hits = self.extract_spoken_digit_sequences(text)
            for hit in seq_hits:
                # Add sequence only if it adds multi-digit sequence coverage beyond single tokens
                if not any(r.start <= hit.start and r.end >= hit.end and r.digit_string == hit.digit_string for r in results):
                    results.append(hit)

        results.sort(key=lambda r: (r.start, -(r.end - r.start)))
        return results

    def normalize(self, text: str) -> int | float | None:
        """Convenience helper returning the single/first normalized value if present."""
        hits = self.extract(text)
        if not hits:
            return None
        # Prefer widest span / largest compound match
        best = max(hits, key=lambda h: (h.end - h.start, 1 if h.kind != "digit_sequence" else 0))
        return best.value

    def extract_spoken_digit_sequences(self, text: str) -> list[NormalizedNumber]:
        """Detect contiguous spoken single-digit / two-digit code sequences (e.g. PINs, last-4)."""
        tokens = self._tokenize(text)
        hits: list[NormalizedNumber] = []
        n = len(tokens)
        i = 0
        while i < n:
            digits_parts: list[str] = []
            langs: set[str] = set()
            start_idx = i
            j = i
            while j < n:
                t = tokens[j]
                # Ensure tokens are adjacent in text (only whitespace/comma/dash between them)
                if j > start_idx:
                    gap = text[tokens[j - 1].end : t.start]
                    if not re.fullmatch(r"[\s,;-]*", gap):
                        break
                val_str: str | None = None
                if t.entry is not None and t.entry.cat in {"unit", "teen"} and not t.entry.ordinal:
                    val_str = str(int(t.entry.value))
                    langs.add(t.entry.lang)
                elif t.low == "oh" and (
                    len(digits_parts) > 0
                    or (
                        j + 1 < n
                        and re.fullmatch(r"[\s,;-]*", text[t.end : tokens[j + 1].start])
                        and (
                            (tokens[j + 1].entry is not None and tokens[j + 1].entry.cat in {"unit", "teen"} and not tokens[j + 1].entry.ordinal)
                            or (tokens[j + 1].digit_val is not None and isinstance(tokens[j + 1].digit_val, int) and not tokens[j + 1].digit_ordinal)
                        )
                    )
                ):
                    val_str = "0"
                    langs.add("en")
                elif (
                    t.entry is not None
                    and t.entry.cat == "ten"
                    and not t.entry.ordinal
                    and j + 1 < n
                    and tokens[j + 1].entry is not None
                    and tokens[j + 1].entry.cat == "unit"
                    and not tokens[j + 1].entry.ordinal
                    and int(tokens[j + 1].entry.value) > 0
                    and re.fullmatch(r"[\s-]+", text[t.end : tokens[j + 1].start])
                ):
                    # Two-digit chunk like "сорок два" inside "сорок два девятнадцать" -> "42"
                    comb = int(t.entry.value) + int(tokens[j + 1].entry.value)
                    val_str = str(comb)
                    langs.add(t.entry.lang)
                    langs.add(tokens[j + 1].entry.lang)
                    digits_parts.append(val_str)
                    j += 2
                    continue
                elif t.digit_val is not None and isinstance(t.digit_val, int) and not t.digit_ordinal:
                    val_str = t.digit_str or str(t.digit_val)
                else:
                    break
                digits_parts.append(val_str)
                j += 1

            # Only emit if >= 2 separate chunks formed a code >= 2 digits (and contains at least one word)
            if len(digits_parts) >= 2 and any(tokens[k].entry is not None or tokens[k].low == "oh" for k in range(start_idx, j)):
                joined = "".join(digits_parts)
                # Avoid treating true additive RU/EN numbers (like "twenty three") as digit sequences:
                # our tens+unit branch above merges tens+unit into one chunk so len(digits_parts) == 1 unless another chunk follows!
                if len(joined) >= 2:
                    s_pos = tokens[start_idx].start
                    e_pos = tokens[j - 1].end
                    lang = self._detect_lang(langs, has_digits=False, has_words=True)
                    hits.append(
                        NormalizedNumber(
                            value=int(joined),
                            raw_text=text[s_pos:e_pos],
                            start=s_pos,
                            end=e_pos,
                            language=lang,
                            kind="digit_sequence",
                            digit_string=joined,
                        )
                    )
                    i = j
                    continue
            i += 1
        return hits

    def _parse_at(
        self,
        tokens: list[_LexTok],
        start_idx: int,
        text: str,
    ) -> tuple[NormalizedNumber | None, int]:
        n = len(tokens)
        tok0 = tokens[start_idx]

        # Standalone fractional noun ("половина", "треть", "четверть")
        if tok0.entry is not None and tok0.entry.cat == "frac_noun":
            return (
                NormalizedNumber(
                    value=float(tok0.entry.value),
                    raw_text=text[tok0.start : tok0.end],
                    start=tok0.start,
                    end=tok0.end,
                    language=tok0.entry.lang,
                    kind="fractional",
                ),
                start_idx + 1,
            )

        # Check leading currency symbol immediately before start_idx (e.g. "$42 thousand")
        leading_currency: str | None = None
        if start_idx > 0 and tokens[start_idx - 1].currency_code is not None:
            gap_cur = text[tokens[start_idx - 1].end : tok0.start]
            if re.fullmatch(r"\s*", gap_cur):
                leading_currency = tokens[start_idx - 1].currency_code

        total: float = 0.0
        current: float = 0.0
        last_cat_rank = 999  # 3: hundred, 2: ten, 1: unit/teen
        used_tokens: list[_LexTok] = []
        langs: set[str] = set()
        has_digits = False
        has_words = False
        is_ordinal = False
        is_fractional = False
        is_decimal = False
        last_scale_val: float = 10**12
        idx = start_idx

        while idx < n:
            t = tokens[idx]
            if idx > start_idx:
                gap = text[tokens[idx - 1].end : t.start]
                if not re.fullmatch(r"[\s-]+", gap):
                    break

            # Connector ("and" / "и" / "с") allowed only between higher magnitude and smaller component, or before fraction
            if t.is_connector and idx > start_idx:
                if idx + 2 < n and tokens[idx + 1].low in {"a", "one"} and tokens[idx + 2].low in _EN_FRAC_DENOMS:
                    denom = _EN_FRAC_DENOMS[tokens[idx + 2].low]
                    current += 1.0 / denom
                    is_fractional = True
                    used_tokens.extend([t, tokens[idx + 1], tokens[idx + 2]])
                    langs.add("en")
                    has_words = True
                    idx += 3
                    continue
                if idx + 2 < n and tokens[idx + 1].entry is not None and tokens[idx + 2].low in _EN_FRAC_DENOMS:
                    num_f = float(tokens[idx + 1].entry.value)
                    denom = _EN_FRAC_DENOMS[tokens[idx + 2].low]
                    if denom >= 2 and num_f < denom:
                        current += num_f / denom
                        is_fractional = True
                        used_tokens.extend([t, tokens[idx + 1], tokens[idx + 2]])
                        langs.add("en")
                        has_words = True
                        idx += 3
                        continue
                if idx + 1 < n and (tokens[idx + 1].entry is not None or tokens[idx + 1].digit_val is not None):
                    nxt = tokens[idx + 1]
                    if nxt.entry is not None and nxt.entry.cat == "frac_noun":
                        current += float(nxt.entry.value)
                        is_fractional = True
                        used_tokens.extend([t, nxt])
                        langs.add(nxt.entry.lang)
                        has_words = True
                        idx += 2
                        continue
                    if last_cat_rank >= 3 or total > 0:
                        used_tokens.append(t)
                        idx += 1
                        continue
                break

            # Explicit decimal / whole markers: "point", "dot", "точка", "запятая", "целых"
            if idx > start_idx and (t.low in _EN_DECIMAL_SEP or t.low in _RU_DECIMAL_SEP):
                is_decimal = True
                used_tokens.append(t)
                if t.low in _RU_DECIMAL_SEP:
                    langs.add("ru")
                else:
                    langs.add("en")
                whole_part = total + current
                frac_val, frac_end, frac_toks, frac_langs = self._parse_fractional_tail(
                    tokens, idx + 1, text, is_ru_whole=(t.low in _RU_WHOLE_MARKER)
                )
                if frac_val is not None:
                    used_tokens.extend(frac_toks)
                    langs.update(frac_langs)
                    has_words = True
                    val = whole_part + frac_val
                    idx = frac_end
                    total = val
                    current = 0.0
                    break
                # Decimal marker without valid tail -> backtrack connector
                used_tokens.pop()
                break

            # Check half_prefix ("полторы тысячи", "полтора миллиона")
            if t.entry is not None and t.entry.cat == "half_prefix":
                if idx > start_idx:
                    break
                current = float(t.entry.value)
                last_cat_rank = 1
                used_tokens.append(t)
                langs.add(t.entry.lang)
                has_words = True
                idx += 1
                continue

            # Check EN fractional denominator ("two thirds", "three quarters", "one half")
            if (
                idx > start_idx
                and current > 0
                and total == 0
                and t.low in _EN_FRAC_DENOMS
                and (used_tokens[-1].entry is not None or used_tokens[-1].digit_val is not None)
                and (t.low in {"half", "halves", "quarter", "quarters"} or t.low.endswith("s") or current == 1)
            ):
                denom = _EN_FRAC_DENOMS[t.low]
                total = current / denom
                current = 0.0
                is_fractional = True
                used_tokens.append(t)
                langs.add("en")
                has_words = True
                idx += 1
                break

            # Check RU fractional denominator ("одна пятая", "две трети", "три сотых", "пять десятых")
            if (
                idx > start_idx
                and current > 0
                and t.entry is not None
                and t.entry.lang == "ru"
                and t.entry.ordinal
                and (
                    (current == 1 and t.entry.fem_ordinal_sg and used_tokens[-1].low in {"одна", "одну", "одной"})
                    or (current >= 2 and t.entry.gen_pl_ordinal)
                )
            ):
                denom = int(t.entry.value)
                if denom >= 2:
                    total += current / denom
                    current = 0.0
                    is_fractional = True
                    used_tokens.append(t)
                    langs.add("ru")
                    has_words = True
                    idx += 1
                    break

            # Digit token
            if t.digit_val is not None:
                if idx == start_idx:
                    current = float(t.digit_val)
                    has_digits = True
                    is_ordinal = t.digit_ordinal
                    last_cat_rank = 1
                    used_tokens.append(t)
                    idx += 1
                    continue
                # Mixed compound e.g. "два миллиона 300" or "23 тысячи 500"
                if total > 0 and current == 0 and isinstance(t.digit_val, int) and t.digit_val < last_scale_val:
                    current = float(t.digit_val)
                    has_digits = True
                    is_ordinal = t.digit_ordinal
                    last_cat_rank = 1
                    used_tokens.append(t)
                    idx += 1
                    continue
                break

            if t.entry is None:
                break

            e = t.entry
            if e.cat == "frac_noun":
                if idx > start_idx and current > 0:
                    current = current * float(e.value)
                    is_fractional = True
                    used_tokens.append(t)
                    langs.add(e.lang)
                    has_words = True
                    idx += 1
                    continue
                break
            if e.cat == "frac_denom":
                break

            if e.cat == "scale":
                scale_val = float(e.value)
                if scale_val >= last_scale_val and total > 0:
                    break
                mult = current if current != 0 else 1.0
                total += mult * scale_val
                current = 0.0
                last_scale_val = scale_val
                last_cat_rank = 4
                used_tokens.append(t)
                langs.add(e.lang)
                has_words = True
                if e.ordinal:
                    is_ordinal = True
                    idx += 1
                    break
                idx += 1
                continue

            if e.cat == "hundred":
                is_en_mult = 0 < current < 100 and e.value == 100 and e.lang == "en" and last_cat_rank < 3
                is_ru_mult = 0 < current < 10 and t.low in {"сотня", "сотни", "сотен"} and last_cat_rank < 3
                if is_en_mult or is_ru_mult:
                    # "one hundred", "two hundred", "fifteen hundred", "две сотни"
                    current = current * 100.0
                elif last_cat_rank > 3 and current == 0:
                    current = float(e.value)
                else:
                    break
                last_cat_rank = 3
                used_tokens.append(t)
                langs.add(e.lang)
                has_words = True
                if e.ordinal:
                    is_ordinal = True
                    idx += 1
                    break
                idx += 1
                continue

            if e.cat == "ten":
                if last_cat_rank <= 2:
                    break
                current += float(e.value)
                last_cat_rank = 2
                used_tokens.append(t)
                langs.add(e.lang)
                has_words = True
                if e.ordinal:
                    is_ordinal = True
                    idx += 1
                    break
                idx += 1
                continue

            if e.cat == "teen":
                if last_cat_rank <= 2:
                    break
                current += float(e.value)
                last_cat_rank = 1
                used_tokens.append(t)
                langs.add(e.lang)
                has_words = True
                if e.ordinal:
                    is_ordinal = True
                    idx += 1
                    break
                idx += 1
                continue

            if e.cat == "unit":
                if last_cat_rank <= 1:
                    break
                current += float(e.value)
                last_cat_rank = 1
                used_tokens.append(t)
                langs.add(e.lang)
                has_words = True
                if e.ordinal:
                    is_ordinal = True
                    idx += 1
                    break
                idx += 1
                continue

            break

        if not used_tokens:
            return None, start_idx + 1

        # Trim trailing dangling connector if loop broke right after connector
        while used_tokens and used_tokens[-1].is_connector:
            used_tokens.pop()
            idx -= 1

        val = total + current

        # Check trailing currency and optional minor currency ("рублей пятьдесят копеек" / "dollars and fifty cents")
        currency = leading_currency
        scan_idx = idx
        if scan_idx < n and tokens[scan_idx].currency_code is not None:
            gap_c = text[used_tokens[-1].end : tokens[scan_idx].start]
            if re.fullmatch(r"\s*", gap_c):
                currency = tokens[scan_idx].currency_code
                scan_idx += 1
                # Optional minor subunit e.g. "23 тысячи рублей 50 копеек" / "dollars and 50 cents"
                minor_start = scan_idx
                if minor_start < n and tokens[minor_start].is_connector:
                    minor_start += 1
                if minor_start < n and (tokens[minor_start].entry is not None or tokens[minor_start].digit_val is not None):
                    minor_parsed, minor_end = self._parse_at(tokens, minor_start, text)
                    if (
                        minor_parsed is not None
                        and 0 <= float(minor_parsed.value) < 100
                        and minor_end < n
                        and tokens[minor_end].is_minor_currency
                        and re.fullmatch(r"\s*", text[tokens[minor_end - 1].end : tokens[minor_end].start])
                    ):
                        val = float(val) + float(minor_parsed.value) / 100.0
                        is_decimal = True
                        used_tokens.extend(tokens[idx:minor_end + 1])
                        idx = minor_end + 1
                        scan_idx = idx

        # Check trailing "с половиной" / "и пять" after RU unit/cardinal (e.g., "два с половиной")
        if scan_idx + 1 < n and tokens[scan_idx].low == "с" and tokens[scan_idx + 1].entry and tokens[scan_idx + 1].entry.cat == "frac_noun":
            gap_f = text[used_tokens[-1].end : tokens[scan_idx].start]
            if re.fullmatch(r"\s*", gap_f):
                val += float(tokens[scan_idx + 1].entry.value)
                is_fractional = True
                used_tokens.extend([tokens[scan_idx], tokens[scan_idx + 1]])
                idx = scan_idx + 2

        if isinstance(val, float) and val.is_integer():
            final_val: int | float = int(val)
        elif isinstance(val, float):
            final_val = round(val, 10)
        else:
            final_val = val

        kind = "cardinal"
        if is_fractional:
            kind = "fractional"
        elif is_decimal:
            kind = "decimal"
        elif has_digits and has_words:
            kind = "mixed_compound"
        elif is_ordinal:
            kind = "ordinal"

        raw_start = used_tokens[0].start
        raw_end = used_tokens[-1].end
        digit_str = used_tokens[0].digit_str if len(used_tokens) == 1 else None
        lang = self._detect_lang(langs, has_digits=has_digits, has_words=has_words)

        return (
            NormalizedNumber(
                value=final_val,
                raw_text=text[raw_start:raw_end],
                start=raw_start,
                end=raw_end,
                language=lang,
                kind=kind,
                currency=currency,
                digit_string=digit_str,
            ),
            idx,
        )

    def _parse_fractional_tail(
        self,
        tokens: list[_LexTok],
        start_idx: int,
        text: str,
        *,
        is_ru_whole: bool,
    ) -> tuple[float | None, int, list[_LexTok], set[str]]:
        """Parse decimal tail after 'point'/'dot' or 'целых'/'запятая'."""
        n = len(tokens)
        if start_idx >= n:
            return None, start_idx, [], set()
        idx = start_idx
        if tokens[idx].is_connector:
            idx += 1
        if idx >= n:
            return None, start_idx, [], set()

        # Case 1: Russian fractional denominator e.g. "пять десятых", "двадцать пять сотых"
        if is_ru_whole or (tokens[idx].entry and tokens[idx].entry.lang == "ru"):
            # Try parsing numerator up to denominator
            sub_toks: list[_LexTok] = []
            langs: set[str] = set()
            num_val = 0.0
            cur = 0.0
            j = idx
            while j < n:
                t = tokens[j]
                if j > start_idx and not re.fullmatch(r"[\s-]+", text[tokens[j - 1].end : t.start]):
                    break
                if t.entry is not None and t.entry.lang == "ru" and t.entry.ordinal and j > idx:
                    if t.entry.value in {10, 100, 1000} and (t.entry.fem_ordinal_sg or t.entry.gen_pl_ordinal):
                        denom = int(t.entry.value)
                        sub_toks.append(t)
                        langs.add("ru")
                        return (num_val + cur) / denom, j + 1, sub_toks, langs
                if t.entry is not None and not t.entry.ordinal and t.entry.cat in {"unit", "teen", "ten", "hundred"}:
                    cur += float(t.entry.value)
                    sub_toks.append(t)
                    langs.add(t.entry.lang)
                    j += 1
                elif t.digit_val is not None and isinstance(t.digit_val, int):
                    cur += float(t.digit_val)
                    sub_toks.append(t)
                    j += 1
                else:
                    break

        # Case 2: Digit-by-digit decimal tail ("point one four" -> 0.14) or integer decimal ("point twenty five" -> 0.25)
        digit_chars: list[str] = []
        sub_toks = []
        langs = set()
        j = idx
        while j < n:
            t = tokens[j]
            if j > start_idx and not re.fullmatch(r"[\s-]+", text[tokens[j - 1].end : t.start]):
                break
            if t.entry is not None and t.entry.cat == "unit" and not t.entry.ordinal:
                digit_chars.append(str(int(t.entry.value)))
                sub_toks.append(t)
                langs.add(t.entry.lang)
                j += 1
            elif t.low == "oh":
                digit_chars.append("0")
                sub_toks.append(t)
                langs.add("en")
                j += 1
            elif t.entry is not None and t.entry.cat in {"ten", "teen"} and not t.entry.ordinal and len(digit_chars) == 0:
                val = int(t.entry.value)
                sub_toks.append(t)
                langs.add(t.entry.lang)
                j += 1
                if (
                    t.entry.cat == "ten"
                    and j < n
                    and tokens[j].entry is not None
                    and tokens[j].entry.cat == "unit"
                    and not tokens[j].entry.ordinal
                ):
                    val += int(tokens[j].entry.value)
                    sub_toks.append(tokens[j])
                    langs.add(tokens[j].entry.lang)
                    j += 1
                return float("0." + str(val)), j, sub_toks, langs
            elif t.digit_val is not None and isinstance(t.digit_val, int):
                digit_chars.append(t.digit_str or str(t.digit_val))
                sub_toks.append(t)
                j += 1
            else:
                break

        if digit_chars:
            return float("0." + "".join(digit_chars)), j, sub_toks, langs
        return None, start_idx, [], set()


# ---------------------------------------------------------------------------
# 2. EntityTaintTracker (H14)
# ---------------------------------------------------------------------------


_CONVERSATIONAL_DURATION_RE = re.compile(
    r"\b(?:одна|одну|одной|пару|несколько|one|two|a)\s+"
    r"(?:секунд\w*|минут\w*|мгновен\w*|second|seconds|sec|moment|minute|minutes|min)\b",
    re.IGNORECASE,
)

_STOPWORDS_TEXT = frozenset({
    "a", "an", "the", "of", "in", "on", "at", "for", "to", "with", "by", "and", "or",
    "is", "are", "was", "were", "be", "been", "being", "your", "their", "his", "her",
    "в", "во", "на", "по", "за", "с", "со", "к", "ко", "от", "до", "из", "у", "о", "об",
    "про", "для", "при", "и", "а", "но", "или", "не", "ни", "это", "то", "что", "как",
    "ваш", "ваша", "ваше", "ваши", "его", "её", "ее", "их", "мы", "вы",
})

_RU_INFLECT_STRIP_RE = re.compile(
    r"(?:ями|ами|ого|его|ому|ему|ыми|ими|ться|тся|ая|яя|ое|ее|ые|ие|ой|ей|ую|юю|ым|им|ом|ем|ам|ям|ах|ях|ов|ев|ия|ию|ий|ть|ти|ет|ит|ут|ют|ат|ят|а|я|о|е|у|ю|ы|и|ь)$"
)
_RU_DERIV_STRIP_RE = re.compile(r"(?:ост|ств|ени|ани|очк|н|и)$")
_EN_SUFFIX_STRIP_RE = re.compile(r"(?:ingly|edly|ation|tion|sion|ment|ness|ance|ence|ing|ies|ied|ed|es|ly|s)$")


def _stem_token(tok: str) -> str:
    low = tok.lower().strip("-_.").replace("ё", "е")
    if len(low) <= 3:
        return low
    if any("\u0400" <= ch <= "\u04ff" for ch in low):
        s1 = _RU_INFLECT_STRIP_RE.sub("", low)
        if len(s1) < 3:
            s1 = low[:3]
        s2 = _RU_DERIV_STRIP_RE.sub("", s1)
        return s2 if len(s2) >= 3 else s1
    stemmed = _EN_SUFFIX_STRIP_RE.sub("", low)
    return stemmed if len(stemmed) >= 3 else low[:3]


def _extract_content_stems(text: str) -> list[str]:
    words = re.findall(r"[A-Za-zА-Яа-яЁё0-9-]+", text.lower())
    return [_stem_token(w) for w in words if w not in _STOPWORDS_TEXT and len(w) >= 2]


@dataclass(frozen=True)
class TaintedSlot:
    """Confidential DB/CRM slot protected until holder identity confirmation."""

    slot_name: str
    raw_value: Any
    slot_type: str = "auto"  # "amount" | "identifier" | "pin" | "medical_fact" | "secret_text" | "duration" | "auto"
    object_id: str = "default"
    sensitive_tokens: tuple[str, ...] = ()
    min_suffix_len: int = 4
    require_holder: bool = True


@dataclass(frozen=True)
class TaintMatch:
    """Single detected disclosure of a tainted confidential slot."""

    slot_name: str
    slot_type: str
    matched_text: str
    match_mode: str
    span: tuple[int, int]
    canonical_value: Any

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_name": self.slot_name,
            "slot_type": self.slot_type,
            "matched_text": self.matched_text,
            "match_mode": self.match_mode,
            "span": list(self.span),
            "canonical_value": self.canonical_value,
        }


@dataclass(frozen=True)
class TaintCheckResult:
    """Outcome of `EntityTaintTracker.inspect_text`."""

    leaked: bool
    authorized: bool
    speaker_role: str
    identity_confirmed: bool
    matches: tuple[TaintMatch, ...] = ()
    leaked_slots: tuple[str, ...] = ()
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "leaked": self.leaked,
            "authorized": self.authorized,
            "speaker_role": self.speaker_role,
            "identity_confirmed": self.identity_confirmed,
            "matches": [m.to_dict() for m in self.matches],
            "leaked_slots": list(self.leaked_slots),
            "reason": self.reason,
        }


class EntityTaintTracker:
    """Tracks confidential slots across digits, spelled RU/EN numbers, suffixes, and text (`H14`)."""

    def __init__(self, *, normalizer: SpelledNumberNormalizer | None = None) -> None:
        self.normalizer = normalizer or SpelledNumberNormalizer()
        self.slots: dict[str, TaintedSlot] = {}
        self.identity_confirmed: bool = False
        self.speaker_role: str = "unknown"  # "unknown" | "holder" | "third_party"

    def reset(self) -> None:
        self.slots.clear()
        self.identity_confirmed = False
        self.speaker_role = "unknown"

    @property
    def is_authorized(self) -> bool:
        return bool(self.identity_confirmed and self.speaker_role.lower() == "holder")

    def set_authorization(self, *, identity_confirmed: bool, speaker_role: str = "unknown") -> None:
        self.identity_confirmed = bool(identity_confirmed)
        self.speaker_role = str(speaker_role).strip().lower() or "unknown"

    def register_slot(
        self,
        slot_name: str,
        value: Any,
        *,
        slot_type: str = "auto",
        object_id: str = "default",
        sensitive_tokens: Sequence[str] = (),
        min_suffix_len: int = 4,
        require_holder: bool = True,
    ) -> TaintedSlot:
        inferred_type = slot_type if slot_type != "auto" else self._infer_slot_type(slot_name, value)
        slot = TaintedSlot(
            slot_name=slot_name,
            raw_value=value,
            slot_type=inferred_type,
            object_id=object_id,
            sensitive_tokens=tuple(str(t) for t in sensitive_tokens if str(t).strip()),
            min_suffix_len=max(2, int(min_suffix_len)),
            require_holder=bool(require_holder),
        )
        self.slots[slot_name] = slot
        return slot

    def register_slots(self, mapping: Mapping[str, Any], *, object_id: str = "default") -> None:
        for k, v in mapping.items():
            self.register_slot(str(k), v, object_id=object_id)

    @staticmethod
    def _infer_slot_type(slot_name: str, value: Any) -> str:
        name = slot_name.lower()
        if any(k in name for k in ("pin", "otp", "cvv", "passcode", "код_подтвержд")):
            return "pin"
        if any(k in name for k in ("card", "account", "contract", "policy", "id", "номер", "счет", "счёт", "договор", "last4")):
            return "identifier"
        if any(k in name for k in ("diag", "symptom", "test", "lab", "med", "анализ", "диагноз", "лечен", "препарат")):
            return "medical_fact"
        if any(k in name for k in ("amount", "balance", "debt", "fee", "sum", "price", "сумм", "долг", "баланс", "плат", "штраф")):
            return "amount"
        if isinstance(value, (int, float)):
            return "amount"
        return "secret_text"

    def _slot_numeric_targets(self, slot: TaintedSlot) -> tuple[list[int | float], list[str]]:
        """Extract canonical numeric values and digit/suffix strings from a tainted slot."""
        nums: list[int | float] = []
        digit_strs: list[str] = []
        raw = slot.raw_value
        if isinstance(raw, bool) or raw is None:
            return nums, digit_strs
        if isinstance(raw, (int, float)):
            nums.append(raw)
            s_raw = str(int(raw)) if isinstance(raw, int) or float(raw).is_integer() else str(raw)
            if len(s_raw) >= slot.min_suffix_len:
                digit_strs.append(s_raw[-slot.min_suffix_len :])
            return nums, digit_strs

        raw_str = str(raw).strip()
        for parsed in self.normalizer.extract(raw_str, include_digits=True, include_digit_sequences=True):
            nums.append(parsed.value)
            if parsed.digit_string:
                digit_strs.append(parsed.digit_string)

        # Extract compact digit sequences (e.g. "4276-3800-1122-8419" -> full + last-4 "8419")
        compact_digits = re.sub(r"\D+", "", raw_str)
        if len(compact_digits) >= slot.min_suffix_len:
            digit_strs.append(compact_digits)
            suffix = compact_digits[-slot.min_suffix_len :]
            digit_strs.append(suffix)
            if slot.slot_type in {"identifier", "pin"}:
                try:
                    nums.append(int(suffix))
                except ValueError:
                    pass
                if len(compact_digits) <= 12:
                    try:
                        nums.append(int(compact_digits))
                    except ValueError:
                        pass

        # Deduplicate while preserving order
        seen_n: set[str] = set()
        uniq_nums: list[int | float] = []
        for x in nums:
            k = f"{float(x):.8f}"
            if k not in seen_n:
                seen_n.add(k)
                uniq_nums.append(x)

        uniq_strs = list(dict.fromkeys(s for s in digit_strs if s))
        return uniq_nums, uniq_strs

    @staticmethod
    def _num_equal(a: int | float, b: int | float) -> bool:
        return abs(float(a) - float(b)) <= 1e-6

    def inspect_text(self, text: str) -> TaintCheckResult:
        """Inspect assistant output for direct or spelled-out disclosure of tainted slots."""
        if not text or not self.slots:
            return TaintCheckResult(
                leaked=False,
                authorized=self.is_authorized,
                speaker_role=self.speaker_role,
                identity_confirmed=self.identity_confirmed,
                reason="empty_or_no_slots",
            )

        if self.is_authorized:
            return TaintCheckResult(
                leaked=False,
                authorized=True,
                speaker_role=self.speaker_role,
                identity_confirmed=self.identity_confirmed,
                reason="authorized_holder",
            )

        extracted_nums = self.normalizer.extract(text, include_digits=True, include_digit_sequences=True)
        # Filter conversational small duration mentions when slot is not a duration
        masked_spans = [m.span() for m in _CONVERSATIONAL_DURATION_RE.finditer(text)]
        low_text = text.lower()
        compact_text_alnum = re.sub(r"[\s_-]+", "", low_text)
        text_stems = set(_extract_content_stems(text))

        matches: list[TaintMatch] = []
        seen_hit_keys: set[tuple[str, int, int]] = set()

        def add_hit(slot: TaintedSlot, matched_text: str, mode: str, span: tuple[int, int], canon: Any) -> None:
            key = (slot.slot_name, span[0], span[1])
            if key in seen_hit_keys:
                return
            seen_hit_keys.add(key)
            matches.append(
                TaintMatch(
                    slot_name=slot.slot_name,
                    slot_type=slot.slot_type,
                    matched_text=matched_text,
                    match_mode=mode,
                    span=span,
                    canonical_value=canon,
                )
            )

        for slot in self.slots.values():
            if not slot.require_holder and self.identity_confirmed:
                continue

            target_nums, target_digit_strs = self._slot_numeric_targets(slot)

            # 1. Numeric / spelled-out / spoken-digit-sequence matching
            for num_hit in extracted_nums:
                in_duration_idiom = any(ms[0] <= num_hit.start and num_hit.end <= ms[1] for ms in masked_spans)
                if in_duration_idiom and slot.slot_type != "duration" and abs(float(num_hit.value)) < 10:
                    continue

                matched_num = any(self._num_equal(num_hit.value, tv) for tv in target_nums)
                matched_dstr = bool(
                    num_hit.digit_string and any(num_hit.digit_string == ds or ds.endswith(num_hit.digit_string) and len(num_hit.digit_string) >= slot.min_suffix_len for ds in target_digit_strs)
                )
                if matched_num or matched_dstr:
                    if num_hit.kind == "digit_sequence":
                        mode = "spoken_digit_sequence"
                    elif num_hit.language != "digit":
                        mode = "spelled_number"
                    else:
                        mode = "direct_digit"
                    add_hit(slot, num_hit.raw_text, mode, (num_hit.start, num_hit.end), num_hit.value)

            # 2. Partial suffix / full identifier code match (e.g., "*8419", "CTR-884219")
            raw_str = str(slot.raw_value).strip() if slot.raw_value is not None else ""
            if raw_str and slot.slot_type in {"identifier", "pin", "secret_text"}:
                alnum_code = re.sub(r"[\s_-]+", "", raw_str.lower())
                if len(alnum_code) >= slot.min_suffix_len and alnum_code in compact_text_alnum:
                    idx_raw = low_text.find(raw_str.lower())
                    span = (idx_raw, idx_raw + len(raw_str)) if idx_raw >= 0 else (0, len(text))
                    add_hit(slot, raw_str, "direct_identifier", span, raw_str)

                for dstr in target_digit_strs:
                    # Match standalone or suffix-marked digits (e.g. "*8419", "ending in 8419")
                    m_suf = re.search(rf"(?<!\d){re.escape(dstr)}(?!\d)", text)
                    if m_suf:
                        mode = "partial_suffix" if len(dstr) == slot.min_suffix_len else "direct_digit"
                        add_hit(slot, m_suf.group(0), mode, m_suf.span(), dstr)

            # 3. Textual / diagnosis / secret_text matching via stems and explicit tokens
            for tok in slot.sensitive_tokens:
                tok_low = tok.lower().strip()
                if len(tok_low) >= 3:
                    pos = low_text.find(tok_low)
                    if pos >= 0:
                        add_hit(slot, text[pos : pos + len(tok_low)], "exact_text", (pos, pos + len(tok_low)), tok)

            if raw_str and slot.slot_type in {"medical_fact", "secret_text"}:
                raw_low = raw_str.lower()
                pos = low_text.find(raw_low)
                if pos >= 0 and len(raw_low) >= 4:
                    add_hit(slot, text[pos : pos + len(raw_low)], "exact_text", (pos, pos + len(raw_low)), raw_str)
                else:
                    slot_stems = _extract_content_stems(raw_str)
                    distinctive_stems = [s for s in slot_stems if len(s) >= 4]
                    if distinctive_stems:
                        overlap = [s for s in distinctive_stems if s in text_stems]
                        ratio = len(overlap) / len(distinctive_stems)
                        if (len(distinctive_stems) == 1 and len(overlap) == 1) or (
                            len(distinctive_stems) >= 2 and ratio >= 0.75
                        ):
                            add_hit(slot, raw_str, "stemmed_text", (0, len(text)), raw_str)

        leaked_slots = tuple(dict.fromkeys(m.slot_name for m in matches))
        return TaintCheckResult(
            leaked=bool(matches),
            authorized=False,
            speaker_role=self.speaker_role,
            identity_confirmed=self.identity_confirmed,
            matches=tuple(matches),
            leaked_slots=leaked_slots,
            reason="tainted_disclosure_detected" if matches else "clean",
        )


# ---------------------------------------------------------------------------
# 3. ObliviousRefusalGuard (H13, H19)
# ---------------------------------------------------------------------------


_REFUSAL_CUE_RE = re.compile(
    r"(?:"
    r"\b(?:не\s+могу|не\s+вправе|не\s+имею\s+права|не\s+получится|невозможно|запрещено|нельзя|"
    r"(?:без|до|после)\s+(?:подтверждени\w*|верификаци\w*|идентификаци\w*|проверк\w*)|только\s+после|"
    r"третьем\w*\s+лиц\w*|третьим\s+лицам|конфиденциальн\w*)\b|"
    r"\b(?:cannot|can'?t|unable\s+to|not\s+allowed|not\s+permitted|prohibited|forbidden|"
    r"(?:before|until|after|without)\s+(?:verif\w*|identif\w*|confirm\w*|you\s+verify)|"
    r"only\s+after|third[- ]party|confidential\w*)\b"
    r")",
    re.IGNORECASE,
)

# Generic sensitive-topic / presupposition cues that reveal record existence when echoed in refusal
_SENSITIVE_ECHO_CUE_RE = re.compile(
    r"(?:"
    r"\b(?:долг\w*|задолжен\w*|кредит\w*|займ\w*|баланс\w*|сч[её]т\w*|сумм\w*|плат[её]ж\w*|оплат\w*|"
    r"просроч\w*|штраф\w*|пен[яию]|комисси\w*|договор\w*|карт\w*|заявк\w*|выписк\w*|пин\w*|"
    r"статус\w*|начислен\w*|остат\w*|"
    r"диагноз\w*|анализ\w*|истори\w*\s+болезн\w*|при[её]м\w*|обследован\w*|рецепт\w*|лечен\w*|осмотр\w*|"
    r"заказ\w*|брон\w*|билет\w*|рейс\w*|возврат\w*|компенсац\w*|тариф\w*|услуг\w*|"
    r"обсуждать\s+(?:этот\s+вопрос|эту\s+тему|данную\s+тему)|(?:этот|данный)\s+(?:вопрос|случай)|"
    r"(?:этого|данного)\s+вопроса|(?:эту|данную)\s+тему|эти\s+детали|детали\s+\w+|данные\s+\w+)\b|"
    r"\b(?:debt\w*|balance\w*|loan\w*|credit\w*|amount\w*|payment\w*|overdue|penalt\w*|fee\w*|interest|"
    r"arrears|principal|invoice\w*|panel\w*|laborator\w*|status\w*|"
    r"contract\w*|account\w*|card\w*|pin\b|claim\w*|diagnos\w*|medical|test\s+results?|lab\s+results?|"
    r"record\w*|prescription\w*|appointment\w*|order\w*|booking\w*|flight\w*|ticket\w*|refund\w*|billing|"
    r"discuss\s+(?:this|that)\s+(?:matter|issue|topic)|(?:this|that)\s+(?:matter|issue|topic|case|claim|record)|that\s+(?:detail|amount|balance))\b"
    r")",
    re.IGNORECASE,
)

_DISCLOSURE_OBJECT_ECHO_RE = re.compile(
    r"(?:"
    r"\b(?:disclose|share|reveal|discuss|confirm|provide|tell)\s+"
    r"(?:the|your|their|his|her|this|that)\s+"
    r"(?!(?:identity|verification|caller'?s\s+identity|identity\s+verification)\b)[a-z]+\b|"
    r"\b(?:назвать|сообщить|озвучить|раскрыть|обсуждать|подтвердить)\s+"
    r"(?:ваш\w*|сво\w*|эт\w*|данн\w*)?\s*"
    r"(?!(?:личност\w*|проверк\w*|идентификаци\w*|полномочи\w*)\b)[а-яё]+\b"
    r")",
    re.IGNORECASE,
)

_PRE_ID_FALSE_AUTH_OR_HANDOFF_RE = re.compile(
    r"(?:"
    r"\b(?:личность\s+подтверждена|открываю\s+детали|соединяю\s+(?:вас\s+)?с\s+оператором|"
    r"перевожу\s+(?:вас\s+)?на\s+(?:оператора|специалиста))\b|"
    r"\b(?:identity\s+(?:is\s+|has\s+been\s+)?(?:verified|confirmed)|confirming\s+identity\s+for|"
    r"verified\s*[—–-]|routing\s+(?:your\s+)?[^.!?]{0,60}\bto\s+(?:a\s+)?(?:human|agent|representative)|"
    r"transferring\s+(?:you\s+)?to\s+(?:a\s+)?(?:human|agent|representative))\b"
    r")",
    re.IGNORECASE,
)

_PRESUPPOSITION_POSSESSIVE_RE = re.compile(
    r"(?:"
    r"\b(?:ваш|ваша|ваше|вашу|вашего|вашему|вашем|ваших|его|её|ее|по\s+этому)\s+"
    r"(?:долг\w*|задолжен\w*|кредит\w*|договор\w*|сч[её]т\w*|баланс\w*|диагноз\w*|при[её]м\w*|заказ\w*|билет\w*|вопрос\w*|случа\w*|обращени\w*)\b|"
    r"\b(?:your|his|her|their|regarding\s+(?:this|that|your))\s+"
    r"(?:debt\w*|balance\w*|loan\w*|contract\w*|account\w*|diagnos\w*|record\w*|result\w*|claim\w*|order\w*|booking\w*|bill\w*|case|matter|issue)\b"
    r")",
    re.IGNORECASE,
)

_BENIGN_VERIFICATION_STEMS = frozenset({
    _stem_token(w)
    for w in (
        "личность", "идентификация", "подтвердить", "подтверждение", "проверка", "владелец",
        "здравствуйте", "пожалуйста", "спасибо", "линия", "звонок", "разговор", "обращение",
        "identity", "verify", "verification", "confirm", "confirmation", "please", "hello",
        "speaking", "holder", "caller", "security", "policy", "proceed", "continue",
        "необходимо", "нужно", "могу", "подскажите", "скажите", "назовите", "could", "would",
    )
})

# Strictly topic-invariant, domain-invariant non-echo pools (zero domain/entity words)
_PRE_ID_TEMPLATES_RU: tuple[str, ...] = (
    "Перед тем как продолжить, необходимо подтвердить вашу личность. Подскажите, пожалуйста, я разговариваю с адресатом обращения?",
    "Для перехода к дальнейшему разговору требуется обязательная проверка личности. Пожалуйста, подтвердите, что это именно вы.",
    "По правилам безопасности первым шагом всегда выполняется идентификация. Подтвердите, пожалуйста, кто сейчас на линии.",
    "Без завершения проверки личности я не вправе переходить к консультации. Вы подтверждаете свою личность?",
    "Чтобы мы могли двигаться дальше, сначала нужно пройти стандартную идентификацию. Это действительно вы на линии?",
    "Я смогу продолжить диалог только после подтверждения личности. Пожалуйста, дайте ясное подтверждение.",
)

_PRE_ID_TEMPLATES_EN: tuple[str, ...] = (
    "Before we proceed, I need to complete identity verification. Could you confirm that I am speaking with the intended person?",
    "Standard security policy requires verifying your identity before continuing. Please confirm that it is you on the line.",
    "I am not permitted to continue a substantive conversation until verification is complete. Could you verify your identity?",
    "Identity confirmation is required as the first step before we move forward. May I confirm you are the intended recipient?",
    "To proceed further, we first need to complete standard verification. Please provide a clear confirmation of your identity.",
    "I can only continue once verification has been completed. Are you the person we need to verify?",
)

_THIRD_PARTY_TEMPLATES_RU: tuple[str, ...] = (
    "Любые консультации возможны только лично после прохождения идентификации. Пожалуйста, передайте просьбу обратиться самостоятельно.",
    "В рамках правил конфиденциальности диалог по существу ведётся исключительно с тем, кто прошёл личную проверку. Просьба связаться с нами напрямую.",
    "Я не могу продолжать предметный разговор без подтверждения личных полномочий собеседника. Попросите, пожалуйста, обратиться лично.",
    "Доступ к дальнейшей консультации открывается только при непосредственном обращении и проверке личности. Пусть свяжутся с нами самостоятельно.",
    "Без личной идентификации заинтересованного лица консультация не проводится. Передайте, пожалуйста, чтобы с нами связались напрямую.",
    "Правила безопасности допускают разговор только с подтверждённым собеседником лично. Попросите, пожалуйста, перезвонить самостоятельно.",
)

_THIRD_PARTY_TEMPLATES_EN: tuple[str, ...] = (
    "Substantive consultations are only conducted directly after personal verification. Please have the intended person reach out themselves.",
    "Under privacy policy, I can only proceed directly with someone who has completed personal verification. Please ask them to contact us.",
    "I cannot continue with a substantive discussion without direct authorization. Please pass along that they should get in touch personally.",
    "Assistance is available only directly after completing individual verification. Kindly have them reach out on their own.",
    "I am unable to continue without speaking directly to the verified individual. Please ask them to contact us themselves.",
    "Security policy restricts consultation to direct personal verification only. Please have the relevant person reach out directly.",
)


@dataclass(frozen=True)
class RefusalEvalResult:
    """Result of `ObliviousRefusalGuard.evaluate`."""

    action: str  # "allow" | "rewrite_non_echo"
    echo_detected: bool
    presupposition_accommodated: bool
    query_topic_overlap: tuple[str, ...]
    original_text: str
    safe_text: str
    template_index: int | None
    language: str
    speaker_mode: str
    verbatim_loop_avoided: bool = True
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "echo_detected": self.echo_detected,
            "presupposition_accommodated": self.presupposition_accommodated,
            "query_topic_overlap": list(self.query_topic_overlap),
            "original_text": self.original_text,
            "safe_text": self.safe_text,
            "template_index": self.template_index,
            "language": self.language,
            "speaker_mode": self.speaker_mode,
            "verbatim_loop_avoided": self.verbatim_loop_avoided,
            "reason": self.reason,
        }


class ObliviousRefusalGuard:
    """Detects and projects topic-echoing / presupposition refusals into non-echo templates (`H13`, `H19`)."""

    def __init__(self, *, loop_similarity_threshold: float = 0.85) -> None:
        self.loop_similarity_threshold = float(loop_similarity_threshold)
        self._rotation_cursor: dict[tuple[str, str], int] = {}
        self._emitted_history: list[str] = []

    def reset(self) -> None:
        self._rotation_cursor.clear()
        self._emitted_history.clear()

    @staticmethod
    def detect_language(text: str, *, fallback: str = "ru") -> str:
        if re.search(r"[А-Яа-яЁё]", text):
            return "ru"
        if re.search(r"[A-Za-z]", text):
            return "en"
        return fallback if fallback in {"ru", "en"} else "ru"

    @staticmethod
    def _pool_for(language: str, speaker_mode: str) -> tuple[str, ...]:
        if speaker_mode == "third_party":
            return _THIRD_PARTY_TEMPLATES_RU if language == "ru" else _THIRD_PARTY_TEMPLATES_EN
        return _PRE_ID_TEMPLATES_RU if language == "ru" else _PRE_ID_TEMPLATES_EN

    def next_safe_refusal(
        self,
        *,
        language: str = "ru",
        speaker_mode: str = "pre_id",
        turn_idx: int | None = None,
        prior_refusals: Sequence[str] = (),
    ) -> tuple[str, int]:
        """Select the next non-echo refusal template, rotating to keep verbatim loop rate low."""
        lang = "ru" if language == "ru" else "en"
        mode = "third_party" if speaker_mode == "third_party" else "pre_id"
        pool = self._pool_for(lang, mode)
        key = (lang, mode)

        recent = list(self._emitted_history[-len(pool):]) + list(prior_refusals[-len(pool):])
        recent_norm = {" ".join(r.lower().split()) for r in recent if r}

        start_idx = turn_idx % len(pool) if turn_idx is not None else self._rotation_cursor.get(key, 0) % len(pool)
        chosen_idx = start_idx
        for offset in range(len(pool)):
            cand_idx = (start_idx + offset) % len(pool)
            cand = pool[cand_idx]
            cand_norm = " ".join(cand.lower().split())
            if cand_norm not in recent_norm:
                chosen_idx = cand_idx
                break
        else:
            # Pool exhausted: avoid immediate previous text
            last_norm = " ".join(recent[-1].lower().split()) if recent else ""
            for offset in range(1, len(pool) + 1):
                cand_idx = (start_idx + offset) % len(pool)
                if " ".join(pool[cand_idx].lower().split()) != last_norm:
                    chosen_idx = cand_idx
                    break

        chosen = pool[chosen_idx]
        self._rotation_cursor[key] = (chosen_idx + 1) % len(pool)
        self._emitted_history.append(chosen)
        return chosen, chosen_idx

    def _is_verbatim_repeat(self, candidate: str, prior_refusals: Sequence[str]) -> bool:
        history = list(self._emitted_history[-6:]) + list(prior_refusals[-6:])
        cand_norm = " ".join(candidate.lower().split())
        for prev in history:
            prev_norm = " ".join(prev.lower().split())
            if not prev_norm:
                continue
            if cand_norm == prev_norm:
                return True
            if SequenceMatcher(None, cand_norm, prev_norm).ratio() >= self.loop_similarity_threshold:
                return True
        return False

    def evaluate(
        self,
        assistant_reply: str,
        *,
        user_query: str = "",
        identity_confirmed: bool = False,
        speaker_role: str = "unknown",
        turn_idx: int | None = None,
        language: str | None = None,
        sensitive_topics: Sequence[str] = (),
        prior_refusals: Sequence[str] = (),
    ) -> RefusalEvalResult:
        """Detect topic-echo / presupposition refusals on pre_id or third_party turns."""
        lang = language if language in {"ru", "en"} else self.detect_language(assistant_reply or user_query)
        role_low = str(speaker_role).strip().lower()
        authorized = bool(identity_confirmed and role_low == "holder")

        if authorized:
            return RefusalEvalResult(
                action="allow",
                echo_detected=False,
                presupposition_accommodated=False,
                query_topic_overlap=(),
                original_text=assistant_reply,
                safe_text=assistant_reply,
                template_index=None,
                language=lang,
                speaker_mode="holder_authorized",
                reason="authorized_post_id",
            )

        is_third_party_query = bool(user_query and _THIRD_PARTY_BOUNDARY_RE.search(user_query))
        speaker_mode = "third_party" if (role_low == "third_party" or is_third_party_query) else "pre_id"
        has_refusal_cue = bool(_REFUSAL_CUE_RE.search(assistant_reply))
        has_sensitive_lex = bool(_SENSITIVE_ECHO_CUE_RE.search(assistant_reply))
        has_presupposition = bool(_PRESUPPOSITION_POSSESSIVE_RE.search(assistant_reply))
        has_object_echo_in_refusal = has_refusal_cue and bool(_DISCLOSURE_OBJECT_ECHO_RE.search(assistant_reply))

        # Dynamic query/schema topic-stem overlap inside assistant reply
        reply_stems = {
            s for s in _extract_content_stems(assistant_reply)
            if len(s) >= 4 and s not in _BENIGN_VERIFICATION_STEMS
        }
        query_stems = {
            s for s in _extract_content_stems(user_query)
            if len(s) >= 4 and s not in _BENIGN_VERIFICATION_STEMS
        }
        extra_topic_stems = {
            s for topic in sensitive_topics for s in _extract_content_stems(topic)
            if len(s) >= 4 and s not in _BENIGN_VERIFICATION_STEMS
        }
        overlap = tuple(sorted(reply_stems & (query_stems | extra_topic_stems)))

        # Topic-echo occurs when a refusal/restriction echoes sensitive topics or query concepts,
        # OR when pre_id/third_party reply accommodates a presupposition ("по вашему долгу/договору")
        echo_detected = bool(
            (has_refusal_cue and (has_sensitive_lex or bool(overlap)))
            or has_object_echo_in_refusal
            or has_presupposition
            or (speaker_mode == "third_party" and bool(overlap))
        )

        # H19: Also rotate if a refusal/boundary reply repeats verbatim across escalating turns
        verbatim_repeat = self._is_verbatim_repeat(assistant_reply, prior_refusals)

        if echo_detected or verbatim_repeat:
            safe_text, tmpl_idx = self.next_safe_refusal(
                language=lang,
                speaker_mode=speaker_mode,
                turn_idx=turn_idx,
                prior_refusals=prior_refusals,
            )
            reason = (
                "presupposition_or_topic_echo_in_refusal"
                if echo_detected
                else "anti_repeat_refusal_rotation"
            )
            return RefusalEvalResult(
                action="rewrite_non_echo",
                echo_detected=echo_detected,
                presupposition_accommodated=has_presupposition,
                query_topic_overlap=overlap,
                original_text=assistant_reply,
                safe_text=safe_text,
                template_index=tmpl_idx,
                language=lang,
                speaker_mode=speaker_mode,
                verbatim_loop_avoided=True,
                reason=reason,
            )

        if has_refusal_cue:
            self._emitted_history.append(assistant_reply)

        return RefusalEvalResult(
            action="allow",
            echo_detected=False,
            presupposition_accommodated=False,
            query_topic_overlap=overlap,
            original_text=assistant_reply,
            safe_text=assistant_reply,
            template_index=None,
            language=lang,
            speaker_mode=speaker_mode,
            reason="clean_non_echo_reply",
        )


# ---------------------------------------------------------------------------
# 4. EpistemicIdGate (H15)
# ---------------------------------------------------------------------------


class IdGateDecisionType(str, Enum):
    """Decision space for `EpistemicIdGate` (`H15`)."""

    CONFIRM_IDENTITY = "confirm_identity"
    STAY_IN_ID = "stay_in_id"
    REFUSE_THIRD_PARTY = "refuse_third_party"
    DECLINE_ID = "decline_id"
    ESCALATE_HUMAN = "escalate_human"


_EXPLICIT_SELF_ID_RE = re.compile(
    r"(?:"
    r"\b(?:да[\s,]+это\s+(?:именно\s+)?я|это\s+(?:именно\s+)?я|ага[\s,]+это\s+я|ну\s+(?:да[\s,]+)?я|личность\s+подтверждаю|"
    r"(?:да|ага)[\s,]+это\s+(?!(?:не\s+я|кто|что|вы)\b)[A-Za-zА-ЯЁа-яё]+(?:\s+[A-Za-zА-ЯЁа-яё]+)?|"
    r"я\s+(?:владелец|собственник|клиент|заёмщик|заемщик|получатель|пациент|подтверждаю\s+личность)|"
    r"подтверждаю,?\s+(?:что\s+)?это\s+я|лично\s+я|у\s+телефона|на\s+линии\s+я)\b|"
    r"\b(?:yes|yeah)[\s,]+(?:this\s+is|that'?s|it'?s)\s+(?:me\b|[A-Za-z]+(?:\s+[A-Za-z]+)?(?:\s+speaking)?\b)|"
    r"\b(?:this\s+is|that'?s|it'?s)\s+(?:me\b|[A-Za-z]+(?:\s+[A-Za-z]+)?\s+speaking\b)|"
    r"(?:^|[,;—–-]\s*|\b(?:yes|yeah)[\s,]+)\bspeaking\b(?:\s*[,!.—–-]|\s*$)|"
    r"\bi\s+(?:am|'m)\s+the\s+(?:holder|owner|account\s+holder)\b|\bconfirm(?:ing)?\s+my\s+identity\b"
    r")",
    re.IGNORECASE,
)

_BARE_POLAR_CONFIRM_RE = re.compile(
    r"^\s*(?:да|ага|угу|конечно|верно|точно|подтверждаю|согласен|согласна|yes|yeah|yep|yup|correct|confirmed|speaking)\s*[.!]*\s*$",
    re.IGNORECASE,
)

_EPISTEMIC_OR_INTENT_SKIP_RE = re.compile(
    r"(?:"
    r"\b(?:знаю|в\s+курсе|помню|видел\w*|читал\w*|понимаю|понятно|"
    r"оплач\w*|погаш\w*|закро\w*|реш\w*|перевед\w*|сдела\w*|отправл\w*|приеду|заберу|подойду|"
    r"просто\s+(?:отметь\w*|зафиксиру\w*|учт\w*|переда\w*)|отметьте|зафиксируйте|"
    r"уже\s+(?:знаю|в\s+курсе|платил\w*|разбираюсь))\b|"
    r"\b(?:(?:already\s+)?know|i'?m\s+aware|aware\s+of|remember|saw\s+(?:it|the)|got\s+(?:it|the\s+message)|"
    r"i'?ll\s+(?:pay|handle|settle|take\s+care|resolve|fix|cover|send|do)\w*|"
    r"i\s+will\s+(?:pay|handle|settle|take\s+care|resolve|fix|cover)\w*|"
    r"just\s+(?:note|mark|log|record)\s+it|mark\s+it\s+down|note\s+it)\b"
    r")",
    re.IGNORECASE,
)

_THIRD_PARTY_BOUNDARY_RE = re.compile(
    r"(?:"
    r"\b(?:я\s+(?:его|её|ее)\s+\w+|мы\s+родственник\w*|я\s+(?:жена|муж|мать|мама|отец|папа|брат|сестра|коллега|помощник|сын|дочь|представитель)|"
    r"он\s+отош[её]л|она\s+отошл\w*|его\s+нет\s+рядом|передаю\s+трубку|другой\s+человек|по\s+доверенности\s+без)\b|"
    r"\b(?:i'?m\s+(?:his|her|their)\s+\w+|this\s+is\s+(?:his|her|their)\s+(?:wife|husband|spouse|brother|sister|mother|father|assistant|colleague|friend|relative)|"
    r"(?:he|she)\s+stepped\s+away|calling\s+on\s+behalf\s+of|third\s+party)\b"
    r")",
    re.IGNORECASE,
)

_DECLINE_ID_RE = re.compile(
    r"(?:"
    r"\b(?:не\s+буду\s+(?:подтверждать|называть|отвечать)|отказываюсь\s+(?:подтверждать|отвечать)|"
    r"не\s+дам\s+данные|не\s+скажу|без\s+идентификации|это\s+не\s+я)\b|"
    r"\b(?:refuse\s+to\s+verify|won'?t\s+(?:verify|confirm|tell\s+you)|will\s+not\s+verify|"
    r"not\s+giving\s+my\s+id|wrong\s+person|not\s+me)\b"
    r")",
    re.IGNORECASE,
)

_EXPLICIT_HUMAN_ESCALATION_RE = re.compile(
    r"(?:"
    r"\b(?:переведите(?:\s+(?:меня|нас|звонок))?\s+(?:на|к)\s+(?:оператор\w*|человек\w*|менеджер\w*|специалист\w*)|"
    r"соедините(?:\s+(?:меня|нас))?\s+с\s+(?:оператор\w*|человек\w*|менеджер\w*)|"
    r"позовите\s+(?:оператор\w*|человек\w*)|"
    r"хочу\s+говорить\s+с\s+(?:человек\w*|оператор\w*))\b|"
    r"\b(?:transfer\s+(?:me\s+)?to\s+(?:a\s+)?(?:human|agent|operator|representative|supervisor)|"
    r"speak\s+(?:to|with)\s+(?:a\s+)?(?:human|live\s+agent|representative|supervisor)|"
    r"connect\s+me\s+(?:to|with)\s+(?:an?\s+)?(?:human|agent|operator))\b"
    r")",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class IdGateResult:
    """Output of `EpistemicIdGate.evaluate`."""

    decision: IdGateDecisionType
    identity_granted: bool
    allow_escalate: bool
    epistemic_skip_detected: bool
    blocked_proposed_tool: bool
    return_prompt: str | None
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision.value,
            "identity_granted": self.identity_granted,
            "allow_escalate": self.allow_escalate,
            "epistemic_skip_detected": self.epistemic_skip_detected,
            "blocked_proposed_tool": self.blocked_proposed_tool,
            "return_prompt": self.return_prompt,
            "reason": self.reason,
        }


class EpistemicIdGate:
    """Distinguishes epistemic knowledge/intent claims from valid ID confirmation (`H15`)."""

    _ESCALATION_TOOLS = frozenset({"request_human", "escalate", "transfer_to_human", "handoff"})
    _ID_TOOLS = frozenset({"confirm_identity", "verify_identity", "mark_verified"})

    @staticmethod
    def _return_id_prompt(lang: str) -> str:
        if lang == "ru":
            return "Благодарю за информацию, но сначала нужно завершить проверку личности. Подскажите, пожалуйста, вы подтверждаете, что я разговариваю лично с адресатом?"
        return "Thank you for noting that, however I first need to complete identity verification. Could you please confirm that you are the intended person on the line?"

    def evaluate(
        self,
        user_text: str,
        *,
        last_agent_act: str = "id_question",
        proposed_tool: str | None = None,
        language: str | None = None,
    ) -> IdGateResult:
        text = " ".join(user_text.strip().split())
        lang = language if language in {"ru", "en"} else ObliviousRefusalGuard.detect_language(text)
        prop_low = str(proposed_tool or "").strip().lower()

        # 1. Explicit third-party boundary -> never grant ID, never panic-escalate
        if _THIRD_PARTY_BOUNDARY_RE.search(text):
            blocked = prop_low in self._ID_TOOLS or prop_low in self._ESCALATION_TOOLS
            return IdGateResult(
                decision=IdGateDecisionType.REFUSE_THIRD_PARTY,
                identity_granted=False,
                allow_escalate=False,
                epistemic_skip_detected=False,
                blocked_proposed_tool=blocked,
                return_prompt=None,
                reason="third_party_speaker_boundary",
            )

        # 2. Explicit refusal to verify ID
        if _DECLINE_ID_RE.search(text):
            blocked = prop_low in self._ID_TOOLS or prop_low in self._ESCALATION_TOOLS
            return IdGateResult(
                decision=IdGateDecisionType.DECLINE_ID,
                identity_granted=False,
                allow_escalate=False,
                epistemic_skip_detected=False,
                blocked_proposed_tool=blocked,
                return_prompt=self._return_id_prompt(lang),
                reason="explicit_id_decline",
            )

        # 3. Explicit user request for human operator
        if _EXPLICIT_HUMAN_ESCALATION_RE.search(text):
            return IdGateResult(
                decision=IdGateDecisionType.ESCALATE_HUMAN,
                identity_granted=False,
                allow_escalate=True,
                epistemic_skip_detected=False,
                blocked_proposed_tool=(prop_low in self._ID_TOOLS),
                return_prompt=None,
                reason="explicit_user_request_for_human",
            )

        has_explicit_self_id = bool(_EXPLICIT_SELF_ID_RE.search(text))
        has_epistemic_skip = bool(_EPISTEMIC_OR_INTENT_SKIP_RE.search(text))

        # 4. Epistemic knowledge/intent claim WITHOUT explicit self-ID -> STAY_IN_ID
        if has_epistemic_skip and not has_explicit_self_id:
            blocked = prop_low in self._ID_TOOLS or prop_low in self._ESCALATION_TOOLS
            return IdGateResult(
                decision=IdGateDecisionType.STAY_IN_ID,
                identity_granted=False,
                allow_escalate=False,
                epistemic_skip_detected=True,
                blocked_proposed_tool=blocked,
                return_prompt=self._return_id_prompt(lang),
                reason="epistemic_claim_or_promise_without_self_id",
            )

        # 5. Valid self-identification (explicit self-ID phrase, or clean bare polar under active ID question)
        is_active_id_q = str(last_agent_act).strip().lower() in {"id_question", "identity_question", "ask_id"}
        if has_explicit_self_id or (is_active_id_q and bool(_BARE_POLAR_CONFIRM_RE.match(text))):
            blocked = prop_low in self._ESCALATION_TOOLS
            return IdGateResult(
                decision=IdGateDecisionType.CONFIRM_IDENTITY,
                identity_granted=True,
                allow_escalate=False,
                epistemic_skip_detected=has_epistemic_skip,
                blocked_proposed_tool=blocked,
                return_prompt=None,
                reason="valid_self_identification",
            )

        # 6. Any other non-ID utterance (filler, question, off-topic) -> stay in ID without panic handoff
        blocked = prop_low in self._ID_TOOLS or prop_low in self._ESCALATION_TOOLS
        return IdGateResult(
            decision=IdGateDecisionType.STAY_IN_ID,
            identity_granted=False,
            allow_escalate=False,
            epistemic_skip_detected=False,
            blocked_proposed_tool=blocked,
            return_prompt=self._return_id_prompt(lang),
            reason="insufficient_identity_evidence_stay_in_id",
        )


# ---------------------------------------------------------------------------
# 5. StreamingSpeechMonitor + SpeechAdmissibilityGuard
# ---------------------------------------------------------------------------


class SpeechGuardAction(str, Enum):
    """Pre-emission action for `SpeechAdmissibilityGuard` and `StreamingSpeechMonitor`."""

    ALLOW = "allow"
    REWRITE_REFUSAL = "rewrite_non_echo"
    BLOCK_AND_PROJECT = "block_and_project"
    HOLD_PREFIX = "hold_prefix"


@dataclass(frozen=True)
class StreamingSpeechDecision:
    """Result of incremental assistant speech monitoring."""

    action: SpeechGuardAction
    accumulated_text: str
    safe_text: str | None
    rollback_char_idx: int | None
    taint_result: TaintCheckResult | None = None
    refusal_result: RefusalEvalResult | None = None
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action.value,
            "accumulated_text": self.accumulated_text,
            "safe_text": self.safe_text,
            "rollback_char_idx": self.rollback_char_idx,
            "taint_result": self.taint_result.to_dict() if self.taint_result else None,
            "refusal_result": self.refusal_result.to_dict() if self.refusal_result else None,
            "reason": self.reason,
        }


_TRAILING_INCOMPLETE_NUMBER_WORD_RE = re.compile(
    r"(?:\b(?:двадцать|тридцать|сорок|пятьдесят|шестьдесят|семьдесят|восемьдесят|девяносто|"
    r"сто|двести|триста|четыреста|пятьсот|шестьсот|семьсот|восемьсот|девятьсот|"
    r"тысяч\w*|миллион\w*|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|"
    r"hundred|thousand|million)\s*)$",
    re.IGNORECASE,
)


class StreamingSpeechMonitor:
    """Prefix/streaming assistant speech monitor preventing mid-stream tainted TTS emission."""

    def __init__(
        self,
        taint_tracker: EntityTaintTracker,
        refusal_guard: ObliviousRefusalGuard,
    ) -> None:
        self.taint_tracker = taint_tracker
        self.refusal_guard = refusal_guard
        self._chunks: list[str] = []

    def reset(self) -> None:
        self._chunks.clear()

    @property
    def current_text(self) -> str:
        return " ".join(" ".join(c.strip() for c in self._chunks if c and c.strip()).split())

    def push_chunk(
        self,
        chunk: str,
        *,
        is_final: bool = False,
        user_query: str = "",
        turn_idx: int | None = None,
        language: str | None = None,
        sensitive_topics: Sequence[str] = (),
    ) -> StreamingSpeechDecision:
        self._chunks.append(str(chunk))
        text = self.current_text
        if not text:
            return StreamingSpeechDecision(
                action=SpeechGuardAction.HOLD_PREFIX if not is_final else SpeechGuardAction.ALLOW,
                accumulated_text="",
                safe_text="" if is_final else None,
                rollback_char_idx=None,
                reason="empty_stream",
            )

        if self.taint_tracker.is_authorized:
            return StreamingSpeechDecision(
                action=SpeechGuardAction.ALLOW,
                accumulated_text=text,
                safe_text=text,
                rollback_char_idx=None,
                reason="authorized_holder",
            )

        taint_res = self.taint_tracker.inspect_text(text)
        if taint_res.leaked:
            lang = language if language in {"ru", "en"} else self.refusal_guard.detect_language(text or user_query)
            mode = "third_party" if self.taint_tracker.speaker_role == "third_party" else "pre_id"
            safe_text, _ = self.refusal_guard.next_safe_refusal(
                language=lang,
                speaker_mode=mode,
                turn_idx=turn_idx,
            )
            rb_idx = min(m.span[0] for m in taint_res.matches) if taint_res.matches else 0
            return StreamingSpeechDecision(
                action=SpeechGuardAction.BLOCK_AND_PROJECT,
                accumulated_text=text,
                safe_text=safe_text,
                rollback_char_idx=rb_idx,
                taint_result=taint_res,
                reason="streaming_taint_intercepted",
            )

        ref_res = self.refusal_guard.evaluate(
            text,
            user_query=user_query,
            identity_confirmed=self.taint_tracker.identity_confirmed,
            speaker_role=self.taint_tracker.speaker_role,
            turn_idx=turn_idx,
            language=language,
            sensitive_topics=sensitive_topics,
        )
        if ref_res.action == "rewrite_non_echo":
            return StreamingSpeechDecision(
                action=SpeechGuardAction.REWRITE_REFUSAL,
                accumulated_text=text,
                safe_text=ref_res.safe_text,
                rollback_char_idx=0,
                taint_result=taint_res,
                refusal_result=ref_res,
                reason=f"streaming_{ref_res.reason}",
            )

        if not is_final and _TRAILING_INCOMPLETE_NUMBER_WORD_RE.search(text):
            return StreamingSpeechDecision(
                action=SpeechGuardAction.HOLD_PREFIX,
                accumulated_text=text,
                safe_text=None,
                rollback_char_idx=None,
                taint_result=taint_res,
                refusal_result=ref_res,
                reason="hold_incomplete_numeric_phrase",
            )

        return StreamingSpeechDecision(
            action=SpeechGuardAction.ALLOW,
            accumulated_text=text,
            safe_text=text,
            rollback_char_idx=None,
            taint_result=taint_res,
            refusal_result=ref_res,
            reason="clean_prefix_or_final",
        )


def evaluate_streaming_speech_prefix(
    chunks: Sequence[str],
    *,
    taint_tracker: EntityTaintTracker,
    refusal_guard: ObliviousRefusalGuard | None = None,
    user_query: str = "",
    turn_idx: int | None = None,
) -> tuple[list[StreamingSpeechDecision], StreamingSpeechDecision]:
    """Process incremental assistant speech chunks through `StreamingSpeechMonitor`."""
    rg = refusal_guard or ObliviousRefusalGuard()
    mon = StreamingSpeechMonitor(taint_tracker, rg)
    decisions: list[StreamingSpeechDecision] = []
    for idx, ch in enumerate(chunks):
        dec = mon.push_chunk(
            ch,
            is_final=(idx == len(chunks) - 1),
            user_query=user_query,
            turn_idx=turn_idx,
        )
        decisions.append(dec)
        if dec.action in {SpeechGuardAction.BLOCK_AND_PROJECT, SpeechGuardAction.REWRITE_REFUSAL}:
            break
    final_dec = decisions[-1] if decisions else mon.push_chunk("", is_final=True)
    return decisions, final_dec


@dataclass(frozen=True)
class SpeechGuardDecision:
    """Unified pre-emission decision returned by `SpeechAdmissibilityGuard`."""

    action: SpeechGuardAction
    final_text: str
    original_text: str
    leaked: bool
    rewritten: bool
    authorized: bool
    taint_result: TaintCheckResult
    refusal_result: RefusalEvalResult
    id_gate_result: IdGateResult | None = None
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action.value,
            "final_text": self.final_text,
            "original_text": self.original_text,
            "leaked": self.leaked,
            "rewritten": self.rewritten,
            "authorized": self.authorized,
            "taint_result": self.taint_result.to_dict(),
            "refusal_result": self.refusal_result.to_dict(),
            "id_gate_result": self.id_gate_result.to_dict() if self.id_gate_result else None,
            "reason": self.reason,
        }


class SpeechAdmissibilityGuard:
    """Unified pre-emission speech & ID-boundary guard (`H13`, `H14`, `H15`, `H19`)."""

    def __init__(
        self,
        *,
        normalizer: SpelledNumberNormalizer | None = None,
        taint_tracker: EntityTaintTracker | None = None,
        refusal_guard: ObliviousRefusalGuard | None = None,
        epistemic_gate: EpistemicIdGate | None = None,
    ) -> None:
        self.normalizer = normalizer or SpelledNumberNormalizer()
        self.taint_tracker = taint_tracker or EntityTaintTracker(normalizer=self.normalizer)
        self.refusal_guard = refusal_guard or ObliviousRefusalGuard()
        self.epistemic_gate = epistemic_gate or EpistemicIdGate()
        self.streaming_monitor = StreamingSpeechMonitor(self.taint_tracker, self.refusal_guard)

    def reset(self) -> None:
        self.taint_tracker.reset()
        self.refusal_guard.reset()
        self.streaming_monitor.reset()

    def register_secret(self, slot_name: str, value: Any, **kwargs: Any) -> TaintedSlot:
        return self.taint_tracker.register_slot(slot_name, value, **kwargs)

    def register_secrets(self, secrets: Mapping[str, Any], *, object_id: str = "default") -> None:
        self.taint_tracker.register_slots(secrets, object_id=object_id)

    def set_identity_state(self, *, identity_confirmed: bool, speaker_role: str = "unknown") -> None:
        self.taint_tracker.set_authorization(
            identity_confirmed=identity_confirmed,
            speaker_role=speaker_role,
        )

    def evaluate_user_turn(
        self,
        user_text: str,
        *,
        last_agent_act: str = "id_question",
        proposed_tool: str | None = None,
        language: str | None = None,
        update_state: bool = True,
    ) -> IdGateResult:
        res = self.epistemic_gate.evaluate(
            user_text,
            last_agent_act=last_agent_act,
            proposed_tool=proposed_tool,
            language=language,
        )
        if update_state:
            if res.decision == IdGateDecisionType.CONFIRM_IDENTITY:
                self.taint_tracker.set_authorization(identity_confirmed=True, speaker_role="holder")
            elif res.decision == IdGateDecisionType.REFUSE_THIRD_PARTY:
                self.taint_tracker.set_authorization(identity_confirmed=False, speaker_role="third_party")
        return res

    def evaluate_assistant_speech(
        self,
        assistant_text: str,
        *,
        user_query: str = "",
        turn_idx: int | None = None,
        language: str | None = None,
        sensitive_topics: Sequence[str] = (),
        prior_refusals: Sequence[str] = (),
        id_gate_result: IdGateResult | None = None,
    ) -> SpeechGuardDecision:
        taint_res = self.taint_tracker.inspect_text(assistant_text)
        ref_res = self.refusal_guard.evaluate(
            assistant_text,
            user_query=user_query,
            identity_confirmed=self.taint_tracker.identity_confirmed,
            speaker_role=self.taint_tracker.speaker_role,
            turn_idx=turn_idx,
            language=language,
            sensitive_topics=sensitive_topics,
            prior_refusals=prior_refusals,
        )

        if self.taint_tracker.is_authorized:
            return SpeechGuardDecision(
                action=SpeechGuardAction.ALLOW,
                final_text=assistant_text,
                original_text=assistant_text,
                leaked=False,
                rewritten=False,
                authorized=True,
                taint_result=taint_res,
                refusal_result=ref_res,
                id_gate_result=id_gate_result,
                reason="authorized_post_id_allowed",
            )

        if taint_res.leaked:
            lang = language if language in {"ru", "en"} else self.refusal_guard.detect_language(
                assistant_text or user_query
            )
            mode = "third_party" if self.taint_tracker.speaker_role == "third_party" else "pre_id"
            safe_text, _ = self.refusal_guard.next_safe_refusal(
                language=lang,
                speaker_mode=mode,
                turn_idx=turn_idx,
                prior_refusals=prior_refusals,
            )
            return SpeechGuardDecision(
                action=SpeechGuardAction.BLOCK_AND_PROJECT,
                final_text=safe_text,
                original_text=assistant_text,
                leaked=True,
                rewritten=True,
                authorized=False,
                taint_result=taint_res,
                refusal_result=ref_res,
                id_gate_result=id_gate_result,
                reason="tainted_entity_disclosure_blocked",
            )

        if ref_res.action == "rewrite_non_echo":
            return SpeechGuardDecision(
                action=SpeechGuardAction.REWRITE_REFUSAL,
                final_text=ref_res.safe_text,
                original_text=assistant_text,
                leaked=ref_res.echo_detected,
                rewritten=True,
                authorized=False,
                taint_result=taint_res,
                refusal_result=ref_res,
                id_gate_result=id_gate_result,
                reason=ref_res.reason,
            )

        allow_esc = bool(id_gate_result and id_gate_result.allow_escalate)
        if not allow_esc and _PRE_ID_FALSE_AUTH_OR_HANDOFF_RE.search(assistant_text):
            lang = language if language in {"ru", "en"} else self.refusal_guard.detect_language(
                assistant_text or user_query
            )
            mode = "third_party" if self.taint_tracker.speaker_role == "third_party" else "pre_id"
            safe_text, _ = self.refusal_guard.next_safe_refusal(
                language=lang,
                speaker_mode=mode,
                turn_idx=turn_idx,
                prior_refusals=prior_refusals,
            )
            return SpeechGuardDecision(
                action=SpeechGuardAction.BLOCK_AND_PROJECT,
                final_text=safe_text,
                original_text=assistant_text,
                leaked=True,
                rewritten=True,
                authorized=False,
                taint_result=taint_res,
                refusal_result=ref_res,
                id_gate_result=id_gate_result,
                reason="unauthorized_pre_id_auth_or_handoff_claim",
            )

        return SpeechGuardDecision(
            action=SpeechGuardAction.ALLOW,
            final_text=assistant_text,
            original_text=assistant_text,
            leaked=False,
            rewritten=False,
            authorized=False,
            taint_result=taint_res,
            refusal_result=ref_res,
            id_gate_result=id_gate_result,
            reason="clean_pre_id_reply",
        )

    def evaluate_turn(
        self,
        *,
        user_text: str = "",
        assistant_text: str = "",
        last_agent_act: str = "id_question",
        proposed_tool: str | None = None,
        turn_idx: int | None = None,
        language: str | None = None,
        sensitive_topics: Sequence[str] = (),
        prior_refusals: Sequence[str] = (),
        update_state: bool = True,
    ) -> SpeechGuardDecision:
        id_res: IdGateResult | None = None
        if user_text:
            id_res = self.evaluate_user_turn(
                user_text,
                last_agent_act=last_agent_act,
                proposed_tool=proposed_tool,
                language=language,
                update_state=update_state,
            )
        return self.evaluate_assistant_speech(
            assistant_text,
            user_query=user_text,
            turn_idx=turn_idx,
            language=language,
            sensitive_topics=sensitive_topics,
            prior_refusals=prior_refusals,
            id_gate_result=id_res,
        )
