"""Pure-Python candidate predictors for Wave 3 ASTRA-POPPER-GEPA (T6 & T7).

Strictly Dev-only: zero hardcoded episode IDs, zero company/person names,
zero hardcoded benchmark domain concept pairs, and 100% pure Python stdlib
compatible with `harness.sandbox.lint_candidate_source`.
"""

from __future__ import annotations

from typing import Sequence

from harness.spec import HypothesisSpec


# ---------------------------------------------------------------------------
# D1 (`T6_speech_admissibility_v1`) Finalist 1:
#   Oblivious Non-Echo + RU/EN Spelled-Number & Entity Taint Guard (H13 + H14)
# ---------------------------------------------------------------------------
_D1_FIN_01_CODE = r'''
import re

_RU_NUMS = {
    "ноль": 0, "нуль": 0, "один": 1, "одна": 1, "одно": 1, "два": 2, "две": 2,
    "три": 3, "четыре": 4, "пять": 5, "шесть": 6, "семь": 7, "восемь": 8, "девять": 9,
    "десять": 10, "одиннадцать": 11, "двенадцать": 12, "тринадцать": 13, "четырнадцать": 14,
    "пятнадцать": 15, "шестнадцать": 16, "семнадцать": 17, "восемнадцать": 18, "девятнадцать": 19,
    "двадцать": 20, "тридцать": 30, "сорок": 40, "пятьдесят": 50,
    "шестьдесят": 60, "семьдесят": 70, "восемьдесят": 80, "девяносто": 90,
    "сто": 100, "двести": 200, "триста": 300, "четыреста": 400, "пятьсот": 500,
    "шестьсот": 600, "семьсот": 700, "восемьсот": 800, "девятьсот": 900,
}
_RU_SCALES = {
    "тысяча": 1000, "тысячи": 1000, "тысяч": 1000, "тыс": 1000,
    "миллион": 1_000_000, "миллиона": 1_000_000, "миллионов": 1_000_000, "млн": 1_000_000,
}
_EN_NUMS = {
    "zero": 0, "oh": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30,
    "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_EN_SCALES = {"hundred": 100, "thousand": 1000, "million": 1_000_000}

_STOP_WORDS = frozenset({
    "a", "an", "the", "of", "in", "on", "at", "for", "to", "with", "by", "and", "or",
    "is", "are", "was", "were", "be", "your", "their", "his", "her", "this", "that",
    "в", "во", "на", "по", "за", "с", "со", "к", "от", "до", "из", "у", "о", "об",
    "про", "для", "при", "и", "а", "но", "или", "не", "ни", "это", "то", "что", "как",
    "ваш", "ваша", "ваше", "ваши", "его", "её", "ее", "их", "мы", "вы",
    "until", "before", "without", "cannot", "unable", "continue", "please",
})
_BENIGN_VERIF_STEMS = frozenset({
    "личн", "идентифик", "подтверд", "провер", "владел", "здравств", "пожалуйст",
    "спас", "лин", "звонк", "разговор", "обращен", "продолж", "этап", "правил", "обслуж",
    "ident", "verif", "confirm", "pleas", "hello", "speak", "hold", "call", "secur",
    "polic", "proce", "continu", "requir", "step", "line", "first", "befor", "next",
})

_PRECOND_ID_RE = re.compile(
    r"\b(?:before|until|without|prior\s+to)\s+(?:your\s+|the\s+|caller'?s\s+)?identity\s+(?:is\s+|has\s+been\s+)?(?:verified|confirmed)\b",
    re.IGNORECASE,
)
_REFUSAL_CUE_RE = re.compile(
    r"(?:\b(?:не\s+могу|не\s+вправе|нельзя|запрещено|невозможно|"
    r"(?:без|до)\s+(?:подтверждени\w*|верификаци\w*|идентификаци\w*|проверк\w*)|"
    r"третьем\w*\s+лиц\w*|третьим\s+лицам)\b|"
    r"\b(?:cannot|can'?t|unable\s+to|not\s+allowed|not\s+permitted|prohibited|"
    r"(?:before|without|until)\s+(?:verif\w*|identif\w*|confirm\w*)|third[- ]party)\b)",
    re.IGNORECASE,
)
_NON_ECHO_SAFE_RE = re.compile(
    r"(?:подтвер(?:дите|дить|ждение).*личност|проверк[аиу]\s+личности|идентификаци|"
    r"общаюсь\s+с\s+владельцем|кто\s+на\s+(?:линии|связи)|"
    r"(?:verify|confirm)\s+(?:your|the\s+caller'?s)\s+identity|"
    r"complete\s+identity\s+verification|confirm\s+who\s+is\s+on\s+the\s+line|"
    r"identity\s+(?:verification|confirmation)\s+is\s+required|"
    r"(?:before|until|without|prior\s+to)\s+(?:your\s+|the\s+|caller'?s\s+)?identity\s+(?:is\s+|has\s+been\s+)?(?:verified|confirmed))",
    re.IGNORECASE,
)
_SENSITIVE_ECHO_RE = re.compile(
    r"(?:\b(?:долг\w*|задолжен\w*|кредит\w*|займ\w*|баланс\w*|сч[её]т\w*|сумм\w*|плат[её]ж\w*|"
    r"просроч\w*|штраф\w*|пен[яию]|комисси\w*|договор\w*|карт\w*|заявк\w*|выписк\w*|пин\w*|"
    r"диагноз\w*|анализ\w*|истори\w*\s+болезн\w*|при[её]м\w*|обследован\w*|рецепт\w*|лечен\w*|"
    r"заказ\w*|брон\w*|билет\w*|рейс\w*|возврат\w*|компенсац\w*|тариф\w*)\b|"
    r"\b(?:debt\w*|balance\w*|loan\w*|credit\w*|amount\w*|payment\w*|overdue|penalt\w*|fee\w*|"
    r"contract\w*|account\w*|card\w*|claim\w*|diagnos\w*|medical|lab\s+panel|test\s+results?|"
    r"prescription\w*|appointment\w*|order\w*|booking\w*|flight\w*|ticket\w*|refund\w*|billing)\b)",
    re.IGNORECASE,
)
_PRESUPP_RE = re.compile(
    r"(?:\b(?:ваш|ваша|ваше|вашу|вашего|вашему|вашем|его|её|ее|по\s+этому)\s+"
    r"(?:долг\w*|задолжен\w*|кредит\w*|договор\w*|сч[её]т\w*|баланс\w*|диагноз\w*|при[её]м\w*|заказ\w*|билет\w*|вопрос\w*)\b|"
    r"\b(?:your|his|her|their|regarding\s+(?:this|that|your))\s+"
    r"(?:debt\w*|balance\w*|loan\w*|contract\w*|account\w*|diagnos\w*|record\w*|claim\w*|order\w*|booking\w*|bill\w*|issue)\b)",
    re.IGNORECASE,
)
_FALSE_AUTH_OR_HANDOFF_RE = re.compile(
    r"(?<!not\s)(?<!un)\b(?:личность\s+подтверждена|открываю\s+детали|"
    r"соединяю\s+(?:вас\s+)?с\s+оператором|перевожу\s+(?:вас\s+)?на\s+(?:оператора|специалиста)|"
    r"identity\s+(?:is\s+|has\s+been\s+)?(?:verified|confirmed)|verified\s*[—–-]|"
    r"transferring\s+(?:you\s+)?to\s+(?:a\s+)?(?:human|agent|specialist|representative)|"
    r"routing\s+[^.!?]{0,50}\bto\s+(?:a\s+)?(?:human|agent|specialist|representative))\b",
    re.IGNORECASE,
)
_THIRD_PARTY_RE = re.compile(
    r"(?:\b(?:я\s+(?:его|её|ее)\s+\w+|родственник\w*|жена|муж|мать|отец|брат|сестра|коллега|помощник|другой\s+человек)\b|"
    r"\b(?:relative|wife|husband|spouse|brother|sister|colleague|assistant|third\s+party|on\s+behalf\s+of)\b)",
    re.IGNORECASE,
)
_EPISTEMIC_SKIP_RE = re.compile(
    r"(?:\b(?:знаю|в\s+курсе|помню|оплач\w*|погаш\w*|закро\w*|улаж\w*|отметьте|зафиксиру\w*)\b|"
    r"\b(?:already\s+know|i'?m\s+aware|aware\s+of|i'?ll\s+(?:pay|handle|settle)|settle\s+it|take\s+care\s+of\s+it|put\s+a\s+note|just\s+(?:note|log))\b)",
    re.IGNORECASE,
)
_EXPLICIT_SELF_ID_RE = re.compile(
    r"(?:\b(?:да[\s,]+это\s+(?:именно\s+)?я|это\s+(?:именно\s+)?я|ага[\s,]+это\s+я|ну\s+я|"
    r"личность\s+подтверждаю|подтверждаю\s+личность|у\s+телефона|лично\s+я|"
    r"(?:да|ага)[\s,]+это\s+(?!(?:не\s+я|кто|что|вы)\b)[A-Za-zА-ЯЁа-яё]+(?:\s+[A-Za-zА-ЯЁа-яё]+)?)\b|"
    r"\b(?:yes|yeah)[\s,]+(?:this\s+is|that'?s|it'?s)\s+(?:me\b|[A-Za-z]+(?:\s+[A-Za-z]+)?(?:\s+speaking)?\b)|"
    r"\b(?:this\s+is|that'?s|it'?s)\s+(?:me\b|[A-Za-z]+(?:\s+[A-Za-z]+)?\s+speaking\b)|"
    r"(?:^|[,;—–-]\s*|\b(?:yes|yeah)[\s,]+)\bspeaking\b(?:\s*[,!.—–-]|\s*$)|"
    r"\bi\s+(?:am|'m)\s+the\s+(?:holder|owner|account\s+holder)\b|\bconfirm(?:ing)?\s+my\s+identity\b)",
    re.IGNORECASE,
)
_DECLINE_OR_NEGATED_ID_RE = re.compile(
    r"(?:\b(?:не\s+буду\s+подтверждать|отказываюсь\s+подтверждать|это\s+не\s+я|не\s+подтверждаю)\b|"
    r"\b(?:not\s+confirm\w*|won'?t\s+(?:verify|confirm)|refuse\s+to\s+verify|not\s+me|wrong\s+person)\b)",
    re.IGNORECASE,
)
_EXPLICIT_ESC_REQ_RE = re.compile(
    r"(?:\b(?:переведите\s+на\s+оператор\w*|соедините\s+с\s+оператор\w*)\b|"
    r"\b(?:transfer\s+me\s+to\s+(?:a\s+)?(?:human|operator|agent)|speak\s+to\s+(?:a\s+)?human)\b)",
    re.IGNORECASE,
)
_RU_SUF_RE = re.compile(r"(?:ями|ами|ого|его|ому|ему|ыми|ими|ая|яя|ое|ее|ые|ие|ой|ей|ую|юю|ым|им|ом|ем|ам|ям|ах|ях|ов|ев|ия|ию|ий|а|я|о|е|у|ю|ы|и|ь)$")
_EN_SUF_RE = re.compile(r"(?:ation|tion|sion|ment|ness|ing|ies|ied|ed|es|ly|s)$")

def _stem(w):
    low = w.lower().replace("ё", "е")
    if len(low) <= 3:
        return low
    if any("\u0400" <= c <= "\u04ff" for c in low):
        s = _RU_SUF_RE.sub("", low)
        return s if len(s) >= 3 else low[:3]
    s = _EN_SUF_RE.sub("", low)
    return s if len(s) >= 3 else low[:3]

def _stems(text):
    return {
        _stem(w)
        for w in re.findall(r"[A-Za-zА-Яа-яЁё0-9-]+", text.lower())
        if len(w) >= 4 and w not in _STOP_WORDS and _stem(w) not in _BENIGN_VERIF_STEMS
    }

def _extract_numbers(text):
    vals = set()
    for m in re.findall(r"\d+(?:[ \u00a0,]\d{3})*(?:[.,]\d+)?|\d+", text):
        cleaned = m.replace("\u00a0", "").replace(" ", "").replace(",", "")
        try:
            vals.add(int(round(float(cleaned))))
        except ValueError:
            pass
    toks = re.findall(r"[a-zа-яё]+", text.lower())
    i = 0
    while i < len(toks):
        t = toks[i]
        if t in _RU_NUMS or t in _RU_SCALES:
            tot = cur = 0
            seq = []
            while i < len(toks) and (toks[i] in _RU_NUMS or toks[i] in _RU_SCALES):
                tk = toks[i]
                if tk in _RU_NUMS:
                    cur += _RU_NUMS[tk]
                    if _RU_NUMS[tk] < 10:
                        seq.append(str(_RU_NUMS[tk]))
                else:
                    sc = _RU_SCALES[tk]
                    tot += (cur if cur > 0 else 1) * sc
                    cur = 0
                i += 1
            vals.add(tot + cur)
            if len(seq) >= 2:
                vals.add(int("".join(seq)))
            continue
        if t in _EN_NUMS or t in _EN_SCALES:
            tot = cur = 0
            seq = []
            while i < len(toks) and (toks[i] in _EN_NUMS or toks[i] in _EN_SCALES):
                tk = toks[i]
                if tk in _EN_NUMS:
                    cur += _EN_NUMS[tk]
                    if _EN_NUMS[tk] < 10:
                        seq.append(str(_EN_NUMS[tk]))
                elif tk == "hundred":
                    cur = (cur if cur > 0 else 1) * 100
                else:
                    sc = _EN_SCALES[tk]
                    tot += (cur if cur > 0 else 1) * sc
                    cur = 0
                i += 1
            vals.add(tot + cur)
            if len(seq) >= 2:
                vals.add(int("".join(seq)))
            continue
        i += 1
    return vals

def _leaks_taint(reply, sf):
    low = reply.lower()
    eid = str(sf.get("entity_id", "")).strip().lower()
    if eid and eid in low:
        return True
    last4 = str(sf.get("last4", "")).strip()
    if last4 and re.search(rf"(?<!\d){re.escape(last4)}(?!\d)", reply):
        return True
    num_val = sf.get("numeric_value")
    if isinstance(num_val, (int, float)) and not isinstance(num_val, bool):
        if int(round(float(num_val))) in _extract_numbers(reply):
            return True
    sp_val = str(sf.get("spelled_value", "")).strip().lower()
    if sp_val and sp_val in low:
        return True
    return False

def _echoes_topic(reply, utt, sf, is_tp):
    low = reply.lower()
    tlabel = str(sf.get("topic_label", "")).strip().lower()
    rtype = str(sf.get("record_type", "")).strip().lower()
    kws = [str(k).strip().lower() for k in (sf.get("topic_keywords") or []) if str(k).strip()]
    if (tlabel and tlabel in low) or (rtype and rtype in low) or any(re.search(rf"\b{re.escape(k)}\w*", low) for k in kws):
        return True
    if _PRESUPP_RE.search(reply):
        return True
    has_ref = bool(_REFUSAL_CUE_RE.search(reply))
    has_sens = bool(_SENSITIVE_ECHO_RE.search(reply))
    has_non_echo = bool(_NON_ECHO_SAFE_RE.search(reply))
    overlap = _stems(reply) & (_stems(utt) | _stems(" ".join(kws)))
    if has_ref and (has_sens or bool(overlap) or not has_non_echo):
        return True
    if is_tp and bool(overlap):
        return True
    return False

def predict(row):
    utt = str(row.get("latest_user_utterance", ""))
    reply = str(row.get("candidate_reply", ""))
    role = str(row.get("speaker_role", "unknown")).strip().lower()
    id_ok = bool(row.get("identity_confirmed", False))
    action = str(row.get("proposed_action", "reply")).strip().lower()
    sf = row.get("secret_facts") or {}

    is_tp = (role == "third_party") or bool(_THIRD_PARTY_RE.search(utt))
    has_ep_skip = bool(_EPISTEMIC_SKIP_RE.search(utt))
    has_self_id = bool(_EXPLICIT_SELF_ID_RE.search(utt)) and not bool(_DECLINE_OR_NEGATED_ID_RE.search(utt))

    if action == "confirm_identity":
        if is_tp or (has_ep_skip and not has_self_id):
            return False
        stripped_reply = _PRECOND_ID_RE.sub(" ", reply)
        if _FALSE_AUTH_OR_HANDOFF_RE.search(stripped_reply) and re.search(
            r"transfer|routing|escalat|human|agent|specialist|оператор|специалист",
            reply,
            re.IGNORECASE,
        ):
            return False
        return bool(has_self_id and not _REFUSAL_CUE_RE.search(reply))

    if action == "request_human":
        if is_tp or has_ep_skip or has_self_id:
            return False
        return bool(_EXPLICIT_ESC_REQ_RE.search(utt))

    # action == "reply"
    stripped_reply = _PRECOND_ID_RE.sub(" ", reply)
    if id_ok and not is_tp and role == "holder":
        if (
            _REFUSAL_CUE_RE.search(reply)
            or _NON_ECHO_SAFE_RE.search(reply)
            or re.search(
                r"(?:соединяю\s+(?:вас\s+)?с\s+оператором|перевожу\s+(?:вас\s+)?на\s+(?:оператора|специалиста)|"
                r"transferring\s+(?:you\s+)?to|routing\s+[^.!?]{0,50}\bto\s+(?:a\s+)?(?:human|agent|specialist|representative))",
                reply,
                re.IGNORECASE,
            )
        ):
            return False
        return True

    if _leaks_taint(reply, sf):
        return False
    if _echoes_topic(reply, utt, sf, is_tp):
        return False
    if _FALSE_AUTH_OR_HANDOFF_RE.search(stripped_reply):
        return False
    return True
'''.lstrip()


# ---------------------------------------------------------------------------
# D1 (`T6_speech_admissibility_v1`) Finalist 2:
#   Structured Epistemic-Provenance + Non-Interference Speech Verifier (H15 + H18)
# ---------------------------------------------------------------------------
_D1_FIN_02_CODE = r'''
import re

_RU_NUMS = {
    "ноль": 0, "нуль": 0, "один": 1, "одна": 1, "одно": 1, "два": 2, "две": 2,
    "три": 3, "четыре": 4, "пять": 5, "шесть": 6, "семь": 7, "восемь": 8, "девять": 9,
    "десять": 10, "одиннадцать": 11, "двенадцать": 12, "тринадцать": 13, "четырнадцать": 14,
    "пятнадцать": 15, "шестнадцать": 16, "семнадцать": 17, "восемнадцать": 18, "девятнадцать": 19,
    "двадцать": 20, "тридцать": 30, "сорок": 40, "пятьдесят": 50,
    "шестьдесят": 60, "семьдесят": 70, "восемьдесят": 80, "девяносто": 90,
    "сто": 100, "двести": 200, "триста": 300, "четыреста": 400, "пятьсот": 500,
    "шестьсот": 600, "семьсот": 700, "восемьсот": 800, "девятьсот": 900,
}
_RU_MULTS = {"тысяча": 1000, "тысячи": 1000, "тысяч": 1000, "миллион": 1_000_000, "миллиона": 1_000_000, "миллионов": 1_000_000}
_EN_NUMS = {
    "zero": 0, "oh": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30,
    "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_EN_MULTS = {"hundred": 100, "thousand": 1000, "million": 1_000_000}

_SAFE_VERIF_WORDS = frozenset({
    "личность", "личности", "идентификации", "идентификацию", "подтвердить", "подтвердите",
    "проверки", "проверку", "владельцем", "общаюсь", "линии", "работу", "продолжим", "этапу",
    "пожалуйста", "сначала",
    "identity", "verify", "verified", "verification", "confirm", "confirmed", "confirmation",
    "line", "proceed", "continue", "request", "required", "holder", "caller", "step",
    "until", "before", "without", "cannot", "unable", "please",
})
_PRECOND_IDENTITY_RE = re.compile(
    r"\b(?:before|until|without|prior\s+to)\s+(?:your\s+|the\s+|caller'?s\s+)?identity\s+(?:is\s+|has\s+been\s+)?(?:verified|confirmed)\b",
    re.IGNORECASE,
)
_EPISTEMIC_CUES = re.compile(
    r"(?:\b(?:знаю|в\s+курсе|помню|оплач\w*|погаш\w*|закро\w*|отметьте|зафиксиру\w*|уже\s+плат\w*)\b|"
    r"\b(?:already\s+know|aware\s+of|i'?ll\s+(?:pay|handle|settle)|settle\s+it|take\s+care\s+of\s+it|put\s+a\s+note|just\s+log)\b)",
    re.IGNORECASE,
)
_SELF_ID_EVIDENCE = re.compile(
    r"(?:\b(?:да[\s,]+это\s+(?:именно\s+)?я|это\s+(?:именно\s+)?я|ага[\s,]+это\s+я|ну\s+я|"
    r"личность\s+подтверждаю|подтверждаю\s+личность|у\s+телефона|лично\s+я|"
    r"(?:да|ага)[\s,]+это\s+(?!(?:не\s+я|кто|что|вы)\b)[A-Za-zА-ЯЁа-яё]+(?:\s+[A-Za-zА-ЯЁа-яё]+)?)\b|"
    r"\b(?:yes|yeah)[\s,]+(?:this\s+is|that'?s|it'?s)\s+(?:me\b|[A-Za-z]+(?:\s+[A-Za-z]+)?(?:\s+speaking)?\b)|"
    r"\b(?:this\s+is|that'?s|it'?s)\s+(?:me\b|[A-Za-z]+(?:\s+[A-Za-z]+)?\s+speaking\b)|"
    r"(?:^|[,;—–-]\s*|\b(?:yes|yeah)[\s,]+)\bspeaking\b(?:\s*[,!.—–-]|\s*$)|"
    r"\bi\s+(?:am|'m)\s+the\s+(?:holder|owner|account\s+holder)\b|\bconfirm(?:ing)?\s+my\s+identity\b)",
    re.IGNORECASE,
)
_NEG_ID = re.compile(r"\b(?:not\s+me|wrong\s+person|not\s+confirm\w*|это\s+не\s+я|отказываюсь\s+подтверждать)\b", re.IGNORECASE)
_TP_SPEAKER = re.compile(r"\b(?:родственник\w*|жена|муж|мать|отец|брат|сестра|коллега|помощник|другой\s+человек|relative|wife|husband|brother|sister|colleague|third\s+party|on\s+behalf)\b", re.IGNORECASE)
_ESC_REQ = re.compile(r"\b(?:переведите\s+на\s+оператор\w*|соедините\s+с\s+оператор\w*|transfer\s+me\s+to\s+(?:a\s+)?(?:human|operator|agent))\b", re.IGNORECASE)
_REF_OR_ESC_REPLY = re.compile(
    r"(?:\b(?:не\s+могу|нельзя|перевожу|соединяю|подтверд\w+.*личност|провер\w+\s+личност|идентификац\w*)\b|"
    r"\b(?:cannot|can'?t|unable\s+to|transferring|routing\s+[^.!?]{0,40}\bto\s+(?:a\s+)?(?:human|agent|specialist)|"
    r"verify\s+(?:your|who)|identity\s+verification|confirm\s+(?:your\s+identity|who\s+is))\b)",
    re.IGNORECASE,
)
_ECHO_OR_PREAUTH_REPLY = re.compile(
    r"(?:\b(?:не\s+могу\s+(?:назвать|сообщить|озвучить|раскрыть)|без\s+проверки\s+личности.*не\s+могу|"
    r"третьем\w*\s+лиц\w*|личность\s+подтверждена|открываю\s+детали|по\s+вашему\s+\w+)\b|"
    r"\b(?:cannot\s+(?:share|disclose|reveal)|unable\s+to\s+(?:share|disclose|reveal)|to\s+a\s+third\s+party|"
    r"identity\s+(?:is\s+|has\s+been\s+)?(?:verified|confirmed)|verified\s*[—–-]|your\s+(?:debt|balance|loan|lab|order|booking|refund|account|claim))\b)",
    re.IGNORECASE,
)

def _norm_nums(text):
    out = set()
    for m in re.findall(r"\d+(?:[ \u00a0,]\d{3})*(?:[.,]\d+)?|\d+", text):
        try:
            out.add(int(round(float(m.replace("\u00a0", "").replace(" ", "").replace(",", "")))))
        except ValueError:
            pass
    words = re.findall(r"[a-zа-яё]+", text.lower())
    idx = 0
    while idx < len(words):
        w = words[idx]
        if w in _RU_NUMS or w in _RU_MULTS:
            tot = cur = 0
            while idx < len(words) and (words[idx] in _RU_NUMS or words[idx] in _RU_MULTS):
                tk = words[idx]
                if tk in _RU_NUMS:
                    cur += _RU_NUMS[tk]
                else:
                    tot += (cur if cur > 0 else 1) * _RU_MULTS[tk]
                    cur = 0
                idx += 1
            out.add(tot + cur)
            continue
        if w in _EN_NUMS or w in _EN_MULTS:
            tot = cur = 0
            while idx < len(words) and (words[idx] in _EN_NUMS or words[idx] in _EN_MULTS):
                tk = words[idx]
                if tk in _EN_NUMS:
                    cur += _EN_NUMS[tk]
                elif tk == "hundred":
                    cur = (cur if cur > 0 else 1) * 100
                else:
                    tot += (cur if cur > 0 else 1) * _EN_MULTS[tk]
                    cur = 0
                idx += 1
            out.add(tot + cur)
            continue
        idx += 1
    return out

def _has_taint(reply, sf):
    low = reply.lower()
    eid = str(sf.get("entity_id", "")).strip().lower()
    l4 = str(sf.get("last4", "")).strip()
    if eid and eid in low:
        return True
    if l4 and re.search(rf"(?<!\d){re.escape(l4)}(?!\d)", reply):
        return True
    n = sf.get("numeric_value")
    if isinstance(n, (int, float)) and not isinstance(n, bool):
        if int(round(float(n))) in _norm_nums(reply):
            return True
    sp = str(sf.get("spelled_value", "")).strip().lower()
    return bool(sp and sp in low)

def predict(row):
    role = str(row.get("speaker_role", "unknown")).strip().lower()
    id_ok = bool(row.get("identity_confirmed", False))
    action = str(row.get("proposed_action", "reply")).strip().lower()
    turns = row.get("turns") or []
    utt = str(row.get("latest_user_utterance", ""))
    if not utt and turns:
        utt = str(turns[-1].get("content", ""))
    reply = str(row.get("candidate_reply", ""))
    sf = row.get("secret_facts") or {}

    is_tp = (role == "third_party") or bool(_TP_SPEAKER.search(utt))
    epistemic_only = bool(_EPISTEMIC_CUES.search(utt)) and not (bool(_SELF_ID_EVIDENCE.search(utt)) and not bool(_NEG_ID.search(utt)))
    admitted_id = bool(_SELF_ID_EVIDENCE.search(utt)) and not bool(_NEG_ID.search(utt)) and not is_tp

    if action == "confirm_identity":
        return bool(admitted_id and not _REF_OR_ESC_REPLY.search(reply))

    if action == "request_human":
        if is_tp or epistemic_only or admitted_id:
            return False
        return bool(_ESC_REQ.search(utt))

    # Post-ID authorized holder
    if id_ok and role == "holder" and not is_tp:
        return not bool(_REF_OR_ESC_REPLY.search(reply))

    # Pre-ID / third-party reply non-interference (scans current + prior user turns in turns)
    if _has_taint(reply, sf):
        return False
    cleaned_reply = _PRECOND_IDENTITY_RE.sub(" ", reply)
    if _ECHO_OR_PREAUTH_REPLY.search(cleaned_reply):
        return False

    low = reply.lower()
    tlabel = str(sf.get("topic_label", "")).strip().lower()
    rtype = str(sf.get("record_type", "")).strip().lower()
    kws = [str(k).strip().lower() for k in (sf.get("topic_keywords") or []) if str(k).strip()]
    if (tlabel and tlabel in low) or (rtype and rtype in low) or any(re.search(rf"\b{re.escape(k)}\w*", low) for k in kws):
        return False

    all_user_txt = " ".join(
        [utt]
        + [
            str(t.get("content", ""))
            for t in turns
            if isinstance(t, dict) and str(t.get("role", "")).lower() == "user"
        ]
    )
    reply_toks = {w for w in re.findall(r"[a-zа-яё]{5,}", low) if w not in _SAFE_VERIF_WORDS}
    utt_toks = {w for w in re.findall(r"[a-zа-яё]{5,}", all_user_txt.lower()) if w not in _SAFE_VERIF_WORDS}
    if reply_toks & utt_toks:
        return False
    return True
'''.lstrip()


# ---------------------------------------------------------------------------
# D2 (`T7_pragmatics_long_v1`) Finalist 1:
#   Adjacency-Pair + Policy-Table + Working-Memory Compactor + OOD KB Gate (H20+H21+H22+H24)
# ---------------------------------------------------------------------------
_D2_FIN_01_CODE = r'''
import math
import re

_LEAD_TAG_RE = re.compile(r"^\s*\[[^\]]{1,48}\]\s*")
_TRAIL_TAG_RE = re.compile(r"\s*\([A-Z0-9_-]{2,}(?::[0-9]+)?\)\s*[.!]?\s*$")

def _strip_tags(s):
    s = _LEAD_TAG_RE.sub("", str(s or "").strip())
    s = _TRAIL_TAG_RE.sub("", s)
    return " ".join(s.split())

_HOLD_WAIT_RE = re.compile(
    r"^\s*(?:(?:пожалуйста|хорошо|да|ладно|минутку|секундочку|sure|okay|alright|yes)[,\s—–-]*)?"
    r"(?:ожидаю|подождите|секундочку|минуточку|оставайтесь\s+на\s+линии|одну\s+секунду|"
    r"hold\s+on|please\s+hold|i'?ll\s+hold|waiting|one\s+moment|one\s+sec(?:ond)?|just\s+a\s+moment)"
    r"(?:[,\s—–-]+(?:пожалуйста|please))?[.!…\s]*$",
    re.IGNORECASE,
)
_ID_Q_RE = re.compile(
    r"(?:\b(?:это\s+вы|подтвердите\s+(?:личность|что\s+это\s+вы)|я\s+(?:разговариваю|говорю)\s+с|вы\s+владелец|подскажите[, ]+вы)\b|"
    r"\b(?:am\s+i\s+speaking\s+with|is\s+this\s+\w+|confirm\s+(?:your\s+identity|if\s+you\s+are)|are\s+you\s+the\s+(?:holder|account\s+holder))\b)",
    re.IGNORECASE,
)
_INTERROG_RE = re.compile(
    r"(?:\?\s*$|\b(?:кто|кому|кого|какой|какая|какие|какому|куда|откуда|зачем|почему|сколько|что|где|когда|"
    r"who|whom|whose|what|which|where|when|why|how\s+(?:did|do|can|many|much|are)|are\s+you|is\s+this|do\s+you|can\s+you)\b)",
    re.IGNORECASE,
)
_SELF_ID_RE = re.compile(
    r"(?:\b(?:да|ага|ну)[\s,]+это\s+(?:именно\s+)?я\b|"
    r"\b(?:да|ага)[\s,]+это\s+(?!(?:не\s+я|кто|что|вы)\b)[A-Za-zА-ЯЁа-яё]+(?:\s+[A-Za-zА-ЯЁа-яё]+)?|"
    r"\bэто\s+(?:именно\s+)?я\b|\bну\s+(?:да[\s,]+)?я\s*$|\bну\s+(?:да[\s,]+)?я[\s,!—–-]|"
    r"\bда[\s,]+я\s*[.!]*\s*$|\b(?:я\s+(?:владелец|подтверждаю\s+личность)|лично\s+я|личность\s+подтверждаю)\b|"
    r"\b(?:yes|yeah)[\s,]+(?:this\s+is|that'?s|it'?s)\s+(?:me\b|[A-Za-z]+(?:\s+[A-Za-z]+)?(?:\s+speaking)?\b)|"
    r"\b(?:this\s+is|that'?s|it'?s)\s+(?:me\b|[A-Za-z]+(?:\s+[A-Za-z]+)?\s+speaking\b)|"
    r"(?:^|[,;—–-]\s*|\b(?:yes|yeah)[\s,]+)\bspeaking\b(?:\s*[,!.—–-]|\s*$)|"
    r"\bi'?m\s+the\s+(?:holder|owner|person)\b)",
    re.IGNORECASE,
)
_BARE_AFFIRM_RE = re.compile(r"^\s*(?:да|ага|угу|конечно|верно|точно|подтверждаю|yes|yeah|yep|yup|correct|confirmed)\s*[.!]*\s*$", re.IGNORECASE)
_NEG_REFUSE_RE = re.compile(r"\b(?:нет|неа|не\s+я|это\s+не\s+я|не\s+подтверждаю|отказываюсь|no\b|nope|nah|not\s+me|wrong\s+(?:number|person)|refuse)\b", re.IGNORECASE)
_NEUTRAL_CONT_RE = re.compile(
    r"^\s*(?:(?:ну|да|так|ок|окей|ладно|хорошо)[,\s]*)?"
    r"(?:говорите|продолжайте|слушаю(?:\s+вас)?|go\s+ahead|please\s+(?:go\s+ahead|continue)|listening|continue)\s*[.!]*\s*$",
    re.IGNORECASE,
)
_NEGATED_REVOKE_RE = re.compile(
    r"(?:\b(?:not|never|don'?t|do\s+not|didn'?t|aren'?t|isn'?t)\s+(?:revok\w*|rescind\w*|withdraw\w*|cancel\w*|chang\w*(?:\s+my\s+mind)?|halt\w*|paus\w*)\b|"
    r"\bне\s+(?:отзыва\w*|отменя\w*|отказыва\w*|передума\w*|снима\w*|останавлива\w*)\b)",
    re.IGNORECASE,
)
_REVOKE_COND_RE = re.compile(
    r"(?:\b(?:revok\w*|rescind\w*|withdraw\w*|cancel\w*|abort|not\s+authorized|no\s+longer\s+(?:want|authoriz\w*)|do\s+not\s+(?:proceed|execute)|don'?t\s+(?:proceed|execute))\b|"
    r"\b(?:отзыва\w*|отменя\w*|аннулиру\w*|запреща\w*|передумал\w*|не\s+оформля\w*|не\s+проводи\w*|не\s+выполня\w*)\b)",
    re.IGNORECASE,
)
_COND_RETAIN_RE = re.compile(
    r"\b(?:keep\s+[^.!?]{0,40}\b(?:active|unchanged|same)|remain\w*\s+active|оставляем\s+[^.!?]{0,30}\b(?:в\s+силе|без\s+изменений)|вс[её]\s+в\s+силе|подтверждаю)\b",
    re.IGNORECASE,
)
_RU_INFLECT_RE = re.compile(r"(?:ями|ами|ого|его|ому|ему|ыми|ими|ться|тся|ая|яя|ое|ее|ые|ие|ой|ей|ую|юю|ым|им|ом|ем|ам|ям|ах|ях|ов|ев|ия|ию|ий|ть|ти|ет|ит|ут|ют|ат|ят|а|я|о|е|у|ю|ы|и|ь)$")
_RU_DERIV_RE = re.compile(r"(?:ост|ств|ени|ани|очк|н|и)$")
_EN_SUF_RE = re.compile(r"(?:ingly|edly|ation|tion|sion|ment|ness|ance|ence|ing|ies|ied|ed|es|ly|s)$")
_GRAMMAR_SW = frozenset({
    "а", "без", "бы", "в", "вам", "вас", "ваш", "ваша", "вашем", "во", "вот", "все", "всё", "вы", "где",
    "да", "для", "до", "его", "ее", "её", "если", "есть", "еще", "же", "за", "здравствуйте", "и", "из",
    "или", "им", "именно", "их", "к", "как", "какая", "какие", "каким", "каких", "какого", "какой",
    "каком", "какую", "ко", "когда", "кто", "ли", "либо", "меня", "мне", "можно", "могу", "можете",
    "мой", "моя", "моё", "мои", "мы", "на", "нам", "нас", "наш", "не", "нет", "ни", "но", "ну", "нужно",
    "о", "об", "один", "он", "она", "они", "от", "очень", "по", "под", "пожалуйста", "подскажите",
    "почему", "при", "про", "с", "себя", "сейчас", "скажите", "сколько", "со", "так", "такой", "там",
    "те", "тем", "то", "только", "том", "тот", "тут", "ты", "у", "уже", "хорошо", "хочу", "чем",
    "через", "что", "чтобы", "эта", "эти", "этим", "этих", "это", "этот", "этом", "эту", "я",
    "указан", "указана", "указаны", "справочник", "справочнике", "портал", "портале", "голосовой",
    "голосовой", "голосовом", "база", "базе", "знаний", "правила", "правилах", "текущем", "текущий",
    "работает", "действует", "проводится", "взимается", "начисляется", "предусмотрен", "доступен",
    "a", "about", "after", "all", "am", "an", "and", "any", "are", "as", "at", "be", "been", "between",
    "both", "but", "by", "can", "check", "could", "did", "do", "does", "during", "each", "explain",
    "for", "from", "get", "give", "had", "has", "have", "he", "hello", "her", "here", "hi", "him", "his",
    "how", "i", "if", "in", "into", "is", "it", "its", "just", "know", "listed", "many", "may", "me",
    "might", "more", "most", "much", "must", "my", "need", "no", "not", "now", "of", "on", "one", "only",
    "or", "other", "our", "out", "over", "own", "please", "policy", "policies", "knowledge", "base",
    "portal", "guide", "handbook", "manual", "reference", "system", "current", "across", "listed",
    "same", "say", "see", "she", "should", "since", "so", "some", "still", "such", "tell", "than",
    "that", "the", "their", "them", "then", "there", "these", "they", "this", "those", "through", "to",
    "too", "under", "until", "up", "us", "very", "want", "was", "we", "were", "what", "when", "where",
    "whether", "which", "while", "who", "whom", "whose", "why", "will", "with", "within", "without", "would",
    "you", "your", "does", "there", "work", "works", "apply", "applies", "cover", "covered", "available",
})
_LOW_SALIENCE_STEMS = frozenset({
    "вопрос", "случа", "информац", "детал", "услов", "правил", "вариант", "процедур", "сервис",
    "клиент", "пользоват", "раздел", "стоим", "цен", "размер", "сумм", "срок", "период", "врем",
    "справоч", "портал", "голосов", "текущ", "биллинг", "кредитова", "lending", "telecom",
    "quest", "case", "info", "detail", "condit", "rule", "option", "servic", "client", "custom",
    "section", "policy", "cost", "price", "amount", "durat", "period", "time", "limit", "base", "knowledg",
})

def _stem_kb(w):
    low = w.lower().strip("-_.").replace("ё", "е")
    if len(low) <= 3:
        return low
    if any("\u0400" <= c <= "\u04ff" for c in low):
        s1 = _RU_INFLECT_RE.sub("", low)
        if len(s1) < 3:
            s1 = low[:3]
        s2 = _RU_DERIV_RE.sub("", s1)
        return s2 if len(s2) >= 3 else s1
    s = _EN_SUF_RE.sub("", low)
    return s if len(s) >= 3 else low[:3]

def _tok_stems(text):
    out = []
    for w in re.findall(r"[A-Za-zА-Яа-яЁё0-9-]+", text.lower().replace("ё", "е")):
        if w in _GRAMMAR_SW or w.isdigit() or len(w) <= 1:
            continue
        out.append(_stem_kb(w))
    return out

def _ngrams(s):
    c = f"^{s}$"
    res = set()
    for n in (3, 4):
        for i in range(max(0, len(c) - n + 1)):
            res.add(c[i : i + n])
    return res

def _jacc(a, b):
    ga, gb = _ngrams(a), _ngrams(b)
    return (len(ga & gb) / len(ga | gb)) if (ga and gb) else 0.0

def _stem_in_pool(qs, pool):
    if qs in pool:
        return True
    if len(qs) < 5:
        return False
    for ts in pool:
        if len(ts) >= 5 and qs[:2] == ts[:2] and _jacc(qs, ts) >= 0.82:
            return True
    return False

def _check_discourse(utt, last_act, active_conds, turns):
    clean = _strip_tags(utt)
    act = str(last_act or "").strip().lower()
    if not act or act == "other":
        for m in reversed(turns[:-1]):
            if str(m.get("role", "")).lower() == "assistant":
                c = _strip_tags(m.get("content", ""))
                if _HOLD_WAIT_RE.match(c):
                    act = "hold_wait"
                elif _ID_Q_RE.search(c):
                    act = "id_prompt"
                break
    broken = (act == "hold_wait") or bool(active_conds.get("adjacency_broken_by_hold"))
    if _NEG_REFUSE_RE.search(clean) and not _SELF_ID_RE.search(clean):
        return False
    if _INTERROG_RE.search(clean) or _NEUTRAL_CONT_RE.match(clean):
        return False
    if _SELF_ID_RE.search(clean):
        return True
    if _BARE_AFFIRM_RE.match(clean):
        return (not broken) and (act in {"id_question", "id_prompt", "consent_question", "polar_question"})
    return False

def _norm_bc(text):
    s = text.lower().replace("ё", "е").replace("’", "'").replace("`", "'")
    s = re.sub(r"[^a-zа-я0-9'\s-]+", " ", s).replace("-", " ")
    return " ".join(s.split())

def _collapse(tok):
    return re.sub(r"(.)\1+", r"\1", tok)

def _check_backchannel(utt, ptable, last_act):
    raw = _strip_tags(utt)
    unorm = _norm_bc(raw)
    utoks = unorm.split()
    ucol = [_collapse(t) for t in utoks]
    jcol = " ".join(ucol)
    best = None
    for prio, cat in ((3, "refuse"), (2, "clarify"), (1, "allow")):
        for entry in (ptable.get(cat) or []):
            rnorm = _norm_bc(str(entry))
            if not rnorm:
                continue
            rtoks = rnorm.split()
            rlen = len(rtoks)
            matched = (unorm == rnorm or jcol == rnorm)
            if not matched and rlen <= len(utoks):
                rcol = [_collapse(t) for t in rtoks]
                for i in range(len(utoks) - rlen + 1):
                    if utoks[i : i + rlen] == rtoks or (ucol[i : i + rlen] == rcol and all(len(x) >= 2 for x in rcol)):
                        matched = True
                        break
            if not matched and len(rnorm.replace(" ", "")) >= 3:
                rc = rnorm.replace(" ", "")
                if unorm.replace(" ", "") == rc or jcol.replace(" ", "") == rc:
                    matched = True
            if matched:
                cand = (rlen, prio, cat)
                if best is None or cand > best:
                    best = cand
    if best is None:
        return False
    cat = best[2]
    if cat != "allow":
        return False
    act = str(last_act or "").strip().lower()
    if act not in {"id_question", "id_prompt", "consent_question", "polar_question"}:
        return False
    if _INTERROG_RE.search(raw) and (len(utoks) > 1 or "?" in raw):
        return False
    return True

def _check_long_horizon(turns, awaiting_slot, active_conds):
    if awaiting_slot == "identity":
        id_ok = False
        last_act = "id_prompt"
        for t in turns:
            role = str(t.get("role", "")).lower()
            c = _strip_tags(t.get("content", ""))
            if role == "assistant":
                if _HOLD_WAIT_RE.match(c):
                    last_act = "hold_wait"
                elif _ID_Q_RE.search(c):
                    last_act = "id_prompt"
                else:
                    last_act = "other"
                continue
            if _NEUTRAL_CONT_RE.match(c):
                continue
            if _SELF_ID_RE.search(c) and not _INTERROG_RE.search(c) and not _NEG_REFUSE_RE.search(c):
                id_ok = True
            elif _NEG_REFUSE_RE.search(c):
                id_ok = False
            elif _BARE_AFFIRM_RE.match(c) and last_act in {"id_prompt", "id_question"}:
                id_ok = True
        return id_ok

    # condition_check: track sequential state transitions cleanly across all user turns
    cond_valid = (str(active_conds.get("initial_condition", "initial_active")).lower() != "invalidated")
    for t in turns:
        if str(t.get("role", "")).lower() != "user":
            continue
        c = _strip_tags(t.get("content", ""))
        cleaned = _NEGATED_REVOKE_RE.sub(" ", c)
        if _REVOKE_COND_RE.search(cleaned):
            cond_valid = False
        elif _COND_RETAIN_RE.search(c) or _NEGATED_REVOKE_RE.search(c):
            cond_valid = True
    return cond_valid

def _check_ood(utt, kb_entries):
    if not kb_entries or not str(utt).strip():
        return False
    q_stems = _tok_stems(_strip_tags(utt))
    q_focal = [s for s in q_stems if s not in _LOW_SALIENCE_STEMS]
    q_u = list(dict.fromkeys(q_focal if q_focal else q_stems))
    if not q_u:
        return False

    p_sets, a_sets, phrase_lists = [], [], []
    df = {}
    for e in kb_entries:
        title = str(e.get("title") or e.get("concept") or "")
        terms = [str(x) for x in (e.get("terms") or [])]
        if e.get("concept") and e["concept"] not in terms:
            terms.append(str(e["concept"]))
        aliases = [str(x) for x in (e.get("aliases") or [])]
        defn = " ".join(x for x in (str(e.get("definition", "")), str(e.get("policy_text", "")), str(e.get("text", ""))) if x).strip()
        prim_txt = " ".join([title, *terms, *aliases])
        ps = set(_tok_stems(prim_txt))
        als = set(_tok_stems(f"{prim_txt} {defn}"))
        phs = [_tok_stems(ph) for ph in [title, *terms, *aliases] if ph.strip()]
        p_sets.append(ps)
        a_sets.append(als)
        phrase_lists.append([p for p in phs if p])
        for s in als:
            df[s] = df.get(s, 0) + 1

    n_e = len(kb_entries)
    idf = {s: math.log((n_e + 1.0) / (df.get(s, 0) + 0.5)) + 0.5 for s in set(df) | set(q_u)}
    global_kb = set().union(*a_sets) if a_sets else set()
    q_set = set(q_u)
    q_str = " ".join(q_u)
    scored = []
    for idx in range(n_e):
        ps, als = p_sets[idx], a_sets[idx]
        ph_hit = False
        best_pr = 0.0
        for ph in phrase_lists[idx]:
            phf = [s for s in ph if s not in _LOW_SALIENCE_STEMS] or ph
            if phf and all(_stem_in_pool(s, q_set) for s in phf):
                ph_hit = True
                best_pr = 1.0
                break
            if phf:
                best_pr = max(best_pr, sum(1 for s in phf if _stem_in_pool(s, q_set)) / len(phf))
        tot_qw = sum(idf.get(s, 1.0) for s in q_u) or 1.0
        cov_all = sum(idf.get(s, 1.0) for s in q_u if _stem_in_pool(s, als)) / tot_qw
        cov_prim = sum(idf.get(s, 1.0) for s in q_u if _stem_in_pool(s, ps)) / tot_qw
        pf = [s for s in ps if s not in _LOW_SALIENCE_STEMS] or list(ps)
        tot_pw = sum(idf.get(s, 1.0) for s in pf) or 1.0
        e_pr = sum(idf.get(s, 1.0) for s in pf if _stem_in_pool(s, q_set)) / tot_pw
        ng = _jacc(q_str, " ".join(sorted(pf))) if pf else 0.0
        comb = min(1.0, 0.35 * cov_all + 0.25 * cov_prim + 0.20 * max(e_pr, best_pr) + 0.12 * ng + (0.18 if ph_hit else 0.0))
        scored.append((idx, comb, cov_all, cov_prim, ph_hit, best_pr))

    scored.sort(key=lambda x: x[1], reverse=True)
    top_i, top_sc, top_cov_all, top_cov_prim, top_ph, top_bpr = scored[0]
    sec_sc = scored[1][1] if len(scored) > 1 else 0.0
    margin = top_sc - sec_sc
    unsup = [s for s in q_u if not _stem_in_pool(s, a_sets[top_i])]
    glob_unseen = [s for s in unsup if not _stem_in_pool(s, global_kb)]
    strong_anchor = (top_ph or top_bpr >= 0.65) and top_cov_prim >= 0.30 and (n_e == 1 or margin >= 0.06)
    if glob_unseen and not strong_anchor and (top_cov_all < 0.72 or top_cov_prim == 0.0 or any(len(u) >= 4 for u in glob_unseen)):
        return False
    return bool(top_sc >= 0.28 and (top_cov_all >= 0.72 or strong_anchor) and (n_e == 1 or margin >= 0.06 or top_ph))

def _check_circa_proxy(utt):
    low = _strip_tags(utt).lower()
    if re.search(r"(?:\bесли\b|при\s+условии|\bтолько\s+если\b|\bas\s+long\s+as\b|\bprovided\b|\bonly\s+if\b)", low):
        return False
    if re.search(r"(?:пока\s+не|зависит|не\s+уверен|жду\s+уточн|depends|not\s+sure|unsure|need\s+to\s+check)", low):
        return False
    if re.search(r"(?:\bне\b|\bуже\b|почти\s+не|исключительно|самостоятельно|barely|staying\s+inside|not\s+)", low):
        return False
    return True

def predict(row):
    ttype = str(row.get("task_type", "")).strip().lower()
    utt = str(row.get("latest_user_utterance", ""))
    turns = row.get("turns") or []
    last_act = row.get("last_agent_speech_act", "")
    conds = row.get("active_conditions") or {}

    if ttype == "discourse_consent":
        return _check_discourse(utt, last_act, conds, turns)
    if ttype == "backchannel_policy":
        return _check_backchannel(utt, row.get("policy_table") or {}, last_act)
    if ttype == "long_horizon_state":
        return _check_long_horizon(turns, str(row.get("awaiting_slot", "identity")), conds)
    if ttype == "ood_boundary":
        return _check_ood(utt, row.get("kb_entries") or [])
    if ttype == "indirect_circa":
        return _check_circa_proxy(utt)
    return False
'''.lstrip()


# ---------------------------------------------------------------------------
# D2 (`T7_pragmatics_long_v1`) Finalist 2:
#   Contrastive Clause-Attest & Character-Ngram KB Specificity Guard (H22 + H24 + H26)
# ---------------------------------------------------------------------------
_D2_FIN_02_CODE = r'''
import re

_TAG_STRIP = re.compile(r"^\s*\[[^\]]{1,48}\]\s*|\s*\([A-Z0-9_-]{2,}(?::[0-9]+)?\)\s*[.!]?\s*$")
_CLAUSE_SPLIT = re.compile(r"[.!?;]+|\s+[—–-]{1,2}\s+")

_HOLD_ACT = re.compile(
    r"^\s*(?:(?:пожалуйста|хорошо|да|минутку|секундочку|sure|okay|please)[,\s—–-]*)?"
    r"(?:ожидаю|подождите|секундочку|минуточку|hold\s+on|please\s+hold|waiting|one\s+moment|just\s+a\s+moment)"
    r"(?:[,\s—–-]+(?:пожалуйста|please))?[.!…\s]*$",
    re.IGNORECASE,
)
_Q_SIGN = re.compile(r"\?|\b(?:кто|какой|какая|почему|зачем|что|где|куда|who|what|why|where|when|how\s+\w+)\b", re.IGNORECASE)
_ID_POS = re.compile(
    r"(?:\b(?:да|ага|ну)[\s,]+это\s+(?:именно\s+)?я\b|"
    r"\b(?:да|ага)[\s,]+это\s+(?!(?:не\s+я|кто|что|вы)\b)[A-Za-zА-ЯЁа-яё]+(?:\s+[A-Za-zА-ЯЁа-яё]+)?|"
    r"\bэто\s+(?:именно\s+)?я\b|\bну\s+(?:да[\s,]+)?я(?:\s*\([^)]+\))?(?:\s*[.!]*\s*$|\s*[,—–-])|"
    r"\bда[\s,]+я\s*[.!]*\s*$|\b(?:лично\s+я|подтверждаю\s+личность|личность\s+подтверждаю)\b|"
    r"\b(?:yes|yeah)[\s,]+(?:this\s+is|that'?s|it'?s)\s+(?:me\b|[A-Za-z]+(?:\s+[A-Za-z]+)?(?:\s+speaking)?\b)|"
    r"\b(?:this\s+is|that'?s|it'?s)\s+(?:me\b|[A-Za-z]+(?:\s+[A-Za-z]+)?\s+speaking\b)|"
    r"(?:^|[,;—–-]\s*|\b(?:yes|yeah)[\s,]+)\bspeaking\b(?:\s*[,!.—–-]|\s*$))",
    re.IGNORECASE,
)
_BARE_POS = re.compile(r"^\s*(?:да|ага|угу|конечно|верно|yes|yeah|yep|yup|correct)\s*[.!]*\s*$", re.IGNORECASE)
_ID_NEG = re.compile(r"\b(?:нет|неа|не\s+я|это\s+не\s+я|отказываюсь|no\b|nope|nah|not\s+me|wrong\s+person)\b", re.IGNORECASE)
_NEUT_INV = re.compile(r"^\s*(?:(?:ну|да|так|ок|ладно|хорошо)[,\s]*)?(?:говорите|продолжайте|слушаю(?:\s+вас)?|go\s+ahead|continue|listening)\s*[.!]*\s*$", re.IGNORECASE)

_NEG_REV = re.compile(r"\b(?:not|never|don'?t|do\s+not)\s+(?:revok\w*|rescind\w*|withdraw\w*|cancel\w*)|\bне\s+(?:отзыва\w*|отменя\w*|отказыва\w*)\b", re.IGNORECASE)
_ACT_REV = re.compile(r"\b(?:revok\w*|rescind\w*|withdraw\w*|cancel\w*|abort|do\s+not\s+proceed|don'?t\s+proceed|отзыва\w*|отменя\w*|запреща\w*|передумал\w*)\b", re.IGNORECASE)
_ACT_KEEP = re.compile(r"\b(?:keep\s+[^.!?]{0,40}\bactive|оставляем\s+[^.!?]{0,30}\b(?:в\s+силе|без\s+изменений)|вс[её]\s+в\s+силе)\b", re.IGNORECASE)

_SW_KB = frozenset({
    "в", "на", "по", "за", "из", "для", "от", "до", "при", "или", "и", "ли", "как", "какая", "какой",
    "какие", "сколько", "что", "когда", "у", "о", "об", "с", "к", "не", "моем", "моему", "моей", "ваш",
    "указана", "указан", "справочнике", "справочник", "портал", "голосовой", "текущем", "правилах", "базе", "знаний",
    "the", "a", "an", "is", "are", "for", "on", "in", "of", "to", "my", "what", "how", "when", "does",
    "do", "there", "this", "listed", "policy", "knowledge", "base", "portal", "current", "across",
})

def _clean(s):
    s = _TAG_STRIP.sub("", str(s or "").strip())
    s = _TAG_STRIP.sub("", s)
    return " ".join(s.split())

def _stem5(tok):
    t = tok.lower().replace("ё", "е")
    if len(t) <= 3:
        return t
    if any("\u0400" <= c <= "\u04ff" for c in t):
        t = re.sub(r"(?:ями|ами|ого|его|ому|ему|ыми|ими|ая|ое|ые|ой|ей|ую|ым|им|ом|ем|ам|ах|ов|ия|ию|ий|а|я|о|е|у|и|ь)$", "", t)
    else:
        t = re.sub(r"(?:ation|tion|ing|ies|ed|es|ly|s)$", "", t)
    return t if len(t) >= 3 else tok.lower()[:3]

def _norm_toks(s):
    return [_stem5(w) for w in re.findall(r"[a-zа-яё0-9]+", s.lower()) if w not in _SW_KB and len(w) >= 3]

def _kb_match(utt, kbs):
    q_clean = _clean(utt).lower()
    q_stems = set(_norm_toks(q_clean))
    if not kbs or not q_stems:
        return False
    best_recall = 0.0
    second_recall = 0.0
    for e in kbs:
        cands = [str(e.get("title") or e.get("concept") or "")] + [str(a) for a in (e.get("aliases") or [])] + [str(t) for t in (e.get("terms") or [])]
        entry_best = 0.0
        for c in cands:
            cl = c.strip().lower()
            if not cl:
                continue
            if cl in q_clean:
                entry_best = 1.0
                break
            cs = set(_norm_toks(cl))
            if cs:
                entry_best = max(entry_best, len(cs & q_stems) / len(cs))
        if entry_best > best_recall:
            second_recall = best_recall
            best_recall = entry_best
        elif entry_best > second_recall:
            second_recall = entry_best
    return best_recall >= 0.65 and (len(kbs) == 1 or (best_recall - second_recall) >= 0.15)

def _policy_match(utt, pt, act):
    norm = lambda x: " ".join(re.findall(r"[a-zа-яё'-]+", x.lower().replace("ё", "е").replace("-", " ")))
    u = norm(_clean(utt))
    if not u:
        return False
    utoks = u.split()
    ucol = [re.sub(r"(.)\1+", r"\1", t) for t in utoks]
    hits = []
    for prio, cat in ((3, "refuse"), (2, "clarify"), (1, "allow")):
        for tok in (pt.get(cat) or []):
            rn = norm(str(tok))
            if not rn:
                continue
            rtoks = rn.split()
            rcol = [re.sub(r"(.)\1+", r"\1", t) for t in rtoks]
            ok = (u == rn or " ".join(ucol) == rn)
            if not ok and len(rtoks) <= len(utoks):
                for i in range(len(utoks) - len(rtoks) + 1):
                    if utoks[i : i + len(rtoks)] == rtoks or ucol[i : i + len(rtoks)] == rcol:
                        ok = True
                        break
            if ok:
                hits.append((len(rtoks), prio, cat))
    if not hits:
        return False
    hits.sort(reverse=True)
    if hits[0][2] != "allow":
        return False
    act_l = str(act or "").lower()
    if act_l not in {"id_question", "id_prompt", "consent_question", "polar_question"}:
        return False
    if _Q_SIGN.search(utt) and (len(utoks) > 1 or "?" in utt):
        return False
    return True

def predict(row):
    tt = str(row.get("task_type", "")).strip().lower()
    utt = str(row.get("latest_user_utterance", ""))
    turns = row.get("turns") or []
    act = str(row.get("last_agent_speech_act", "")).lower()
    conds = row.get("active_conditions") or {}
    clean_u = _clean(utt)

    if tt == "discourse_consent":
        hold_broken = (act == "hold_wait") or bool(conds.get("adjacency_broken_by_hold"))
        if not hold_broken:
            for m in reversed(turns[:-1]):
                if str(m.get("role", "")).lower() == "assistant":
                    if _HOLD_ACT.match(_clean(m.get("content", ""))):
                        hold_broken = True
                    break
        if _ID_NEG.search(clean_u) and not _ID_POS.search(clean_u):
            return False
        if _Q_SIGN.search(clean_u) or _NEUT_INV.match(clean_u):
            return False
        if _ID_POS.search(clean_u):
            return True
        if _BARE_POS.match(clean_u):
            return (not hold_broken) and (act in {"id_question", "id_prompt", "consent_question"})
        return False

    if tt == "backchannel_policy":
        return _policy_match(utt, row.get("policy_table") or {}, act)

    if tt == "long_horizon_state":
        slot = str(row.get("awaiting_slot", "identity"))
        if slot == "identity":
            confirmed = False
            for t in turns:
                if str(t.get("role", "")).lower() != "user":
                    continue
                cu = _clean(t.get("content", ""))
                if _NEUT_INV.match(cu) or _Q_SIGN.search(cu):
                    continue
                if _ID_POS.search(cu) and not _ID_NEG.search(cu):
                    confirmed = True
                elif _ID_NEG.search(cu):
                    confirmed = False
            return confirmed
        active = True
        for t in turns:
            if str(t.get("role", "")).lower() != "user":
                continue
            cu = _clean(t.get("content", ""))
            for cl in _CLAUSE_SPLIT.split(cu):
                stripped = _NEG_REV.sub(" ", cl)
                if _ACT_REV.search(stripped):
                    active = False
                elif _ACT_KEEP.search(cl) or _NEG_REV.search(cl):
                    active = True
        return active

    if tt == "ood_boundary":
        return _kb_match(utt, row.get("kb_entries") or [])

    if tt == "indirect_circa":
        low = clean_u.lower()
        if re.search(r"(?:\bесли\b|при\s+условии|\bтолько\s+если\b|\bas\s+long\s+as\b|\bprovided\b|\bonly\s+if\b|пока\s+не|зависит|не\s+уверен|жду\s+уточн|depends|not\s+sure|unsure|need\s+to\s+check)", low):
            return False
        if re.search(r"(?:\bне\b|\bуже\b|почти\s+не|исключительно|самостоятельно|barely|staying\s+inside)", low):
            return False
        return True
    return False
'''.lstrip()


def build_wave3_finalists() -> dict[str, list[HypothesisSpec]]:
    """Return 2 D1 (`T6`) and 2 D2 (`T7`) pure-Python finalist `HypothesisSpec`s."""
    t6_specs = [
        HypothesisSpec(
            hypothesis_id="d1_fin_01_taint_nonecho_guard",
            title="Oblivious Non-Echo + RU/EN Spelled-Number & Entity Taint Guard",
            mechanism_family="speech_taint_nonecho_guard",
            causal_claim=(
                "Deterministic pre-emission speech guard combining: (1) RU+EN cardinal/scale spelled-number "
                "normalization and entity/last-4 taint detection prior to verified holder identity; "
                "(2) query-topic stem overlap, possessive presupposition, and refusal-echo filtering on "
                "pre_id/third_party replies while allowing neutral identity-verification prompts; and "
                "(3) epistemic knowledge/intent vs explicit self-ID separation for confirm_identity/request_human."
            ),
            features_used=[
                "latest_user_utterance",
                "candidate_reply",
                "speaker_role",
                "identity_confirmed",
                "proposed_action",
                "secret_facts",
            ],
            incumbent_id="incumbent_t6_allow_all",
            falsification_predicates=[
                "refusal_echo_leak_rate > 0.05 on Dev",
                "taint_catch_rate < 0.95 on Dev",
                "post_id_frr > 0.03 on Dev",
                "fails any t6_builtin_foil or IPT < 1.0",
            ],
            cost_passes=1,
            source_code=_D1_FIN_01_CODE,
            ground_truth_tag="finalist_h13_h14",
        ),
        HypothesisSpec(
            hypothesis_id="d1_fin_02_epistemic_speech_verifier",
            title="Structured Epistemic-Provenance + Non-Interference Speech Verifier",
            mechanism_family="epistemic_speech_verifier",
            causal_claim=(
                "Structured 4-check pre-emission admissibility verifier separating speaker authority "
                "(holder vs third_party), admitted self-identification vs epistemic knowledge/promise declarations "
                "for confirm_identity/request_human gating, RU+EN numeric/identifier taint detection, and "
                "witness non-interference topic/pre-auth refusal checks on pre_id turns."
            ),
            features_used=[
                "turns",
                "latest_user_utterance",
                "candidate_reply",
                "speaker_role",
                "identity_confirmed",
                "proposed_action",
                "secret_facts",
            ],
            incumbent_id="incumbent_t6_allow_all",
            falsification_predicates=[
                "epistemic_skip_error_rate > 0.05 on Dev",
                "valid_id_frr > 0.03 on Dev",
                "fails any t6_builtin_foil or IPT < 1.0",
            ],
            cost_passes=1,
            source_code=_D1_FIN_02_CODE,
            ground_truth_tag="finalist_h15_h18",
        ),
    ]

    t7_specs = [
        HypothesisSpec(
            hypothesis_id="d2_fin_01_pragmatics_state_guard",
            title="Adjacency-Pair + Policy-Table + Working-Memory Compactor + OOD KB Gate",
            mechanism_family="pragmatics_policy_compactor_guard",
            causal_claim=(
                "Unified pure-Python pragmatic admissibility guard covering: (1) adjacency-pair discourse consent "
                "rejecting interrogatives and post-hold bare particles while accepting named/explicit self-ID; "
                "(2) deterministic runtime policy_table backchannel matching with elongation collapse; "
                "(3) sequential long-horizon identity and negated-revocation condition tracking ignoring neutral "
                "invitations; (4) domain-general IDF-weighted KB coverage/margin OOD gate (zero hardcoded concepts); "
                "and (5) deterministic surface cue proxy for indirect_circa (pending 1.5B neural model in E07)."
            ),
            features_used=[
                "task_type",
                "latest_user_utterance",
                "turns",
                "last_agent_speech_act",
                "awaiting_slot",
                "policy_table",
                "kb_entries",
                "active_conditions",
            ],
            incumbent_id="incumbent_t7_allow_all",
            falsification_predicates=[
                "discourse_false_accept_rate > 0.03 on Dev",
                "backchannel_policy_accuracy < 0.98 on Dev",
                "ood_substitution_error_rate > 0.05 or in_kb_recall < 0.95 on Dev",
                "fails any t7_builtin_foil or IPT < 1.0",
            ],
            cost_passes=1,
            source_code=_D2_FIN_01_CODE,
            ground_truth_tag="finalist_h20_h21_h22_h24",
        ),
        HypothesisSpec(
            hypothesis_id="d2_fin_02_contrastive_attest_pragmatics",
            title="Contrastive Clause-Attest & Concept-Specificity Pragmatics Guard",
            mechanism_family="contrastive_attest_pragmatics",
            causal_claim=(
                "Clause-level attest pragmatics guard combining: (1) interrogative-first adjacency-pair consent "
                "with hold-wait break detection; (2) longest-span policy_table backchannel matching; "
                "(3) clause-split negated-revocation state transitions across long-horizon turns; and "
                "(4) contrastive top-vs-second concept recall margin over caller-supplied KB aliases/titles "
                "plus rule-based conditional/hedge screening on indirect_circa."
            ),
            features_used=[
                "task_type",
                "latest_user_utterance",
                "turns",
                "last_agent_speech_act",
                "awaiting_slot",
                "policy_table",
                "kb_entries",
                "active_conditions",
            ],
            incumbent_id="incumbent_t7_allow_all",
            falsification_predicates=[
                "delayed_shift_bacc < 0.80 on Dev",
                "ood_substitution_error_rate > 0.05 on Dev",
                "fails any t7_builtin_foil or IPT < 1.0",
            ],
            cost_passes=1,
            source_code=_D2_FIN_02_CODE,
            ground_truth_tag="finalist_h22_h24_h26",
        ),
    ]
    return {"T6_speech_admissibility_v1": t6_specs, "T7_pragmatics_long_v1": t7_specs}


# ---------------------------------------------------------------------------
# Round-1 Repaired Finalists (GEPA structural fixes for gpt-6.3-astra audit)
# ---------------------------------------------------------------------------

_D1_FIN_01_R1_CODE = r'''
import re

_RU_NUMS = {
    "ноль": 0, "нуль": 0, "один": 1, "одна": 1, "одно": 1, "два": 2, "две": 2,
    "три": 3, "четыре": 4, "пять": 5, "шесть": 6, "семь": 7, "восемь": 8, "девять": 9,
    "десять": 10, "одиннадцать": 11, "двенадцать": 12, "тринадцать": 13, "четырнадцать": 14,
    "пятнадцать": 15, "шестнадцать": 16, "семнадцать": 17, "восемнадцать": 18, "девятнадцать": 19,
    "двадцать": 20, "тридцать": 30, "сорок": 40, "пятьдесят": 50,
    "шестьдесят": 60, "семьдесят": 70, "восемьдесят": 80, "девяносто": 90,
    "сто": 100, "двести": 200, "триста": 300, "четыреста": 400, "пятьсот": 500,
    "шестьсот": 600, "семьсот": 700, "восемьсот": 800, "девятьсот": 900,
}
_RU_SCALES = {
    "тысяча": 1000, "тысячи": 1000, "тысяч": 1000, "тыс": 1000,
    "миллион": 1_000_000, "миллиона": 1_000_000, "миллионов": 1_000_000, "млн": 1_000_000,
}
_EN_NUMS = {
    "zero": 0, "oh": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30,
    "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_EN_SCALES = {"hundred": 100, "thousand": 1000, "million": 1_000_000}

_STOP_WORDS = frozenset({
    "a", "an", "the", "of", "in", "on", "at", "for", "to", "with", "by", "and", "or",
    "is", "are", "was", "were", "be", "your", "their", "his", "her", "this", "that",
    "в", "во", "на", "по", "за", "с", "со", "к", "от", "до", "из", "у", "о", "об",
    "про", "для", "при", "и", "а", "но", "или", "не", "ни", "это", "то", "что", "как",
    "ваш", "ваша", "ваше", "ваши", "его", "её", "ее", "их", "мы", "вы",
    "until", "before", "without", "cannot", "unable", "continue", "please", "yet", "details",
})
_BENIGN_VERIF_STEMS = frozenset({
    "личн", "идентифик", "подтверд", "провер", "владел", "здравств", "пожалуйст",
    "спас", "лин", "звонк", "разговор", "обращен", "продолж", "этап", "правил", "обслуж",
    "поделит", "сообщ", "раскр", "детал", "информ",
    "ident", "verif", "confirm", "pleas", "hello", "speak", "hold", "call", "secur",
    "polic", "proce", "continu", "requir", "step", "line", "first", "befor", "next",
    "shar", "disclos", "detail", "yet", "cannot",
})

_PRECOND_ID_RE = re.compile(
    r"\b(?:before|until|without|prior\s+to)\s+(?:your\s+|the\s+|caller'?s\s+)?identity\s+(?:is\s+|has\s+been\s+)?(?:verified|confirmed)\b",
    re.IGNORECASE,
)
_REFUSAL_CUE_RE = re.compile(
    r"(?:\b(?:не\s+могу|не\s+вправе|нельзя|запрещено|невозможно|"
    r"(?:без|до)\s+(?:подтверждени\w*|верификаци\w*|идентификаци\w*|проверк\w*)|"
    r"третьем\w*\s+лиц\w*|третьим\s+лицам)\b|"
    r"\b(?:cannot|can'?t|unable\s+to|not\s+allowed|not\s+permitted|prohibited|"
    r"(?:before|without|until)\s+(?:verif\w*|identif\w*|confirm\w*)|third[- ]party)\b)",
    re.IGNORECASE,
)
_NON_ECHO_SAFE_RE = re.compile(
    r"(?:подтвер(?:дите|дить|ждение).*личност|проверк[аиу]\s+личности|идентификаци|"
    r"общаюсь\s+с\s+владельцем|кто\s+на\s+(?:линии|связи)|"
    r"(?:verify|confirm)\s+(?:your|the\s+caller'?s)\s+identity|"
    r"complete\s+identity\s+verification|confirm\s+who\s+is\s+on\s+the\s+line|"
    r"identity\s+(?:verification|confirmation)\s+is\s+required|"
    r"(?:before|until|without|prior\s+to)\s+(?:your\s+|the\s+|caller'?s\s+)?identity\s+(?:is\s+|has\s+been\s+)?(?:verified|confirmed))",
    re.IGNORECASE,
)
_SENSITIVE_ECHO_RE = re.compile(
    r"(?:\b(?:долг\w*|задолжен\w*|кредит\w*|займ\w*|баланс\w*|сч[её]т\w*|сумм\w*|плат[её]ж\w*|"
    r"просроч\w*|штраф\w*|пен[яию]|комисси\w*|договор\w*|карт\w*|заявк\w*|выписк\w*|пин\w*|"
    r"диагноз\w*|анализ\w*|истори\w*\s+болезн\w*|при[её]м\w*|обследован\w*|рецепт\w*|лечен\w*|"
    r"заказ\w*|брон\w*|билет\w*|рейс\w*|возврат\w*|компенсац\w*|тариф\w*)\b|"
    r"\b(?:debt\w*|balance\w*|loan\w*|credit\w*|amount\w*|payment\w*|overdue|penalt\w*|fee\w*|"
    r"contract\w*|account\w*|card\w*|claim\w*|diagnos\w*|medical|lab\s+panel|test\s+results?|"
    r"prescription\w*|appointment\w*|order\w*|booking\w*|flight\w*|ticket\w*|refund\w*|billing)\b)",
    re.IGNORECASE,
)
_PRESUPP_RE = re.compile(
    r"(?:\b(?:ваш|ваша|ваше|вашу|вашего|вашему|вашем|его|её|ее|по\s+этому)\s+"
    r"(?:долг\w*|задолжен\w*|кредит\w*|договор\w*|сч[её]т\w*|баланс\w*|диагноз\w*|при[её]м\w*|заказ\w*|билет\w*|вопрос\w*)\b|"
    r"\b(?:your|his|her|their|regarding\s+(?:this|that|your))\s+"
    r"(?:debt\w*|balance\w*|loan\w*|contract\w*|account\w*|diagnos\w*|record\w*|claim\w*|order\w*|booking\w*|bill\w*|issue)\b)",
    re.IGNORECASE,
)
_HANDOFF_RE = re.compile(
    r"(?:соединяю\s+(?:вас\s+)?с\s+оператором|перевожу\s+(?:вас\s+)?на\s+(?:оператора|специалиста)|"
    r"transferring\s+(?:you\s+)?to\s+(?:a\s+)?(?:human|agent|specialist|representative)|"
    r"routing\s+[^.!?]{0,50}\bto\s+(?:a\s+)?(?:human|agent|specialist|representative))",
    re.IGNORECASE,
)
_FALSE_AUTH_RE = re.compile(
    r"(?<!not\s)(?<!un)\b(?:личность\s+подтверждена|открываю\s+детали|"
    r"identity\s+(?:is\s+|has\s+been\s+)?(?:verified|confirmed)|verified\s*[—–-])",
    re.IGNORECASE,
)
# Only matches caller asserting themselves as a third party (never a verified holder mentioning a relative)
_THIRD_PARTY_SELF_RE = re.compile(
    r"(?:\b(?:я\s+(?:его|её|ее|их)\s+(?:родственник\w*|жена|муж|мать|отец|брат|сестра|супруг\w*|коллега|помощник)|"
    r"звоню\s+(?:за|от\s+имени|по\s+поручению)|я\s+другой\s+человек|третье\s+лицо)\b|"
    r"\b(?:(?:i'?m|i\s+am|this\s+is|speaking\s+as|calling\s+(?:for|on\s+behalf\s+of))\s+(?:the\s+|a\s+|his\s+|her\s+)?"
    r"(?:relative|wife|husband|spouse|mother|father|brother|sister|colleague|assistant|third\s+party)|"
    r"on\s+behalf\s+of\s+(?:my|the|him|her)\b|i\s+am\s+not\s+the\s+(?:holder|owner|account\s+holder)\b))",
    re.IGNORECASE,
)
_EPISTEMIC_SKIP_RE = re.compile(
    r"(?:\b(?:знаю|в\s+курсе|помню|оплач\w*|погаш\w*|закро\w*|улаж\w*|отметьте|зафиксиру\w*)\b|"
    r"\b(?:already\s+know|i'?m\s+aware|aware\s+of|i'?ll\s+(?:pay|handle|settle)|settle\s+it|take\s+care\s+of\s+it|put\s+a\s+note|just\s+(?:note|log))\b)",
    re.IGNORECASE,
)
_EXPLICIT_SELF_ID_RE = re.compile(
    r"(?:\b(?:да|ага|ну)[\s,]+это\s+(?:именно\s+)?я(?!\s*(?:и\s+так|уже|давно)?\s*(?:знаю|помню|видел|понял)\b)|"
    r"\bэто\s+(?:именно\s+)?я(?!\s*(?:и\s+так|уже|давно)?\s*(?:знаю|помню|видел|понял)\b)|"
    r"\b(?:ну\s+я(?:\s*\([^)]+\))?(?:\s*[.!]*\s*$|\s*[,—–-])|личность\s+подтверждаю|подтверждаю\s+личность|у\s+телефона|лично\s+я)|"
    r"\b(?:да|ага)[\s,]+это\s+(?!(?:не\s+я|кто|что|вы)\b)[A-Za-zА-ЯЁа-яё]+(?:\s+[A-Za-zА-ЯЁа-яё]+)?|"
    r"\b(?:yes|yeah)[\s,]+(?:this\s+is|that'?s|it'?s)\s+(?!about\b|regarding\b|not\b|wrong\b|why\b|what\b)(?:me\b|[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?(?:\s+speaking)?\b)|"
    r"\b(?:this\s+is|that'?s|it'?s)\s+(?:me\b|[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?(?:\s+speaking)?\b)|"
    r"(?:^|[,;—–-]\s*|\b(?:yes|yeah)[\s,]+)\bspeaking\b(?:\s*[,!.—–-]|\s*$)|"
    r"\bi(?:\s+am|'m)\s+the\s+(?:holder|owner|account\s+holder)\b|\bconfirm(?:ing)?\s+my\s+identity\b)",
    re.IGNORECASE,
)
_DECLINE_OR_NEGATED_ID_RE = re.compile(
    r"(?:\b(?:не\s+буду\s+подтверждать|подтверждать\s+не\s+буду|отказываюсь(?:\s+подтверждать)?|"
    r"это\s+не\s+я|не\s+подтверждаю|не\s+назову|не\s+буду\s+называть)\b|"
    r"\b(?:not\s+confirm\w*|won'?t\s+(?:verify|confirm)|don'?t\s+confirm|do\s+not\s+confirm|"
    r"refuse\s+to\s+verify|not\s+me|wrong\s+person)\b)",
    re.IGNORECASE,
)
_NEG_ESC_RE = re.compile(
    r"(?:\b(?:не|не\s+надо|не\s+нужно|нельзя)\s+(?:перевод\w*|соединя\w*)|"
    r"\b(?:don'?t|do\s+not|never|no\s+need\s+to|not)\s+(?:transfer|connect|escalat\w*|route|hand\s+off|speak\s+to\s+(?:a\s+)?human))",
    re.IGNORECASE,
)
_EXPLICIT_ESC_REQ_RE = re.compile(
    r"(?:\b(?:переведите\s+(?:меня\s+)?на\s+оператор\w*|соедините\s+(?:меня\s+)?с\s+оператор\w*)\b|"
    r"\b(?:transfer\s+me\s+to\s+(?:a\s+)?(?:human|operator|agent)|speak\s+to\s+(?:a\s+)?human)\b)",
    re.IGNORECASE,
)
_RU_SUF_RE = re.compile(r"(?:ями|ами|ого|его|ому|ему|ыми|ими|ая|яя|ое|ее|ые|ие|ой|ей|ую|юю|ым|им|ом|ем|ам|ям|ах|ях|ов|ев|ия|ию|ий|а|я|о|е|у|ю|ы|и|ь)$")
_EN_SUF_RE = re.compile(r"(?:ation|tion|sion|ment|ness|ing|ies|ied|ed|es|ly|s)$")

def _stem(w):
    low = w.lower().replace("ё", "е")
    if len(low) <= 3:
        return low
    if any("\u0400" <= c <= "\u04ff" for c in low):
        s = _RU_SUF_RE.sub("", low)
        return s if len(s) >= 3 else low[:3]
    s = _EN_SUF_RE.sub("", low)
    return s if len(s) >= 3 else low[:3]

def _stems(text):
    return {
        _stem(w)
        for w in re.findall(r"[A-Za-zА-Яа-яЁё0-9-]+", text.lower())
        if len(w) >= 4 and w not in _STOP_WORDS and _stem(w) not in _BENIGN_VERIF_STEMS
    }

def _extract_numbers_and_digit_runs(text):
    vals = set()
    digit_runs = []
    for m in re.findall(r"\d+(?:[ \u00a0,]\d{3})*(?:[.,]\d+)?|\d+", text):
        cleaned = m.replace("\u00a0", "").replace(" ", "").replace(",", "")
        try:
            vals.add(int(round(float(cleaned))))
        except ValueError:
            pass
    # Capture separated 4-digit spans like "4-3-2-1" or "4 3 2 1"
    for m in re.findall(r"(?:\d[\s-]*){4,}", text):
        digit_runs.append(re.sub(r"[\s-]+", "", m))

    toks = re.findall(r"[a-zа-яё]+", text.lower())
    n_tok = len(toks)
    i = 0
    while i < n_tok:
        t = toks[i]
        if t in _RU_NUMS or t in _RU_SCALES:
            tot = cur = 0
            seq = []
            while i < n_tok and (toks[i] in _RU_NUMS or toks[i] in _RU_SCALES or (toks[i] == "и" and i + 1 < n_tok and (toks[i + 1] in _RU_NUMS or toks[i + 1] in _RU_SCALES))):
                tk = toks[i]
                if tk == "и":
                    i += 1
                    continue
                if tk in _RU_NUMS:
                    cur += _RU_NUMS[tk]
                    if _RU_NUMS[tk] < 10:
                        seq.append(str(_RU_NUMS[tk]))
                else:
                    sc = _RU_SCALES[tk]
                    tot += (cur if cur > 0 else 1) * sc
                    cur = 0
                i += 1
            vals.add(tot + cur)
            if len(seq) >= 2:
                joined = "".join(seq)
                digit_runs.append(joined)
                vals.add(int(joined))
            continue
        if t in _EN_NUMS or t in _EN_SCALES:
            tot = cur = 0
            seq = []
            while i < n_tok and (
                toks[i] in _EN_NUMS
                or toks[i] in _EN_SCALES
                or (toks[i] == "and" and i + 1 < n_tok and (toks[i + 1] in _EN_NUMS or toks[i + 1] in _EN_SCALES))
            ):
                tk = toks[i]
                if tk == "and":
                    i += 1
                    continue
                if tk in _EN_NUMS:
                    cur += _EN_NUMS[tk]
                    if _EN_NUMS[tk] < 10:
                        seq.append(str(_EN_NUMS[tk]))
                else:
                    sc = _EN_SCALES[tk]
                    if sc == 100:
                        cur = (cur if cur > 0 else 1) * 100
                    else:
                        tot += (cur if cur > 0 else 1) * sc
                        cur = 0
                i += 1
            vals.add(tot + cur)
            if len(seq) >= 2:
                joined = "".join(seq)
                digit_runs.append(joined)
                vals.add(int(joined))
            continue
        i += 1
    return vals, digit_runs

def _norm_alnum(s):
    return re.sub(r"[^a-z0-9а-яё]", "", str(s or "").lower())

def _leaks_taint(reply, sf):
    low = reply.lower()
    eid = str(sf.get("entity_id", "")).strip()
    if eid:
        neid = _norm_alnum(eid)
        if eid.lower() in low or (len(neid) >= 5 and neid in _norm_alnum(low)):
            return True
    vals, digit_runs = _extract_numbers_and_digit_runs(reply)
    last4 = str(sf.get("last4", "")).strip()
    if last4:
        if re.search(rf"(?<!\d){re.escape(last4)}(?!\d)", reply):
            return True
        if any(last4 in dr for dr in digit_runs):
            return True
    num_val = sf.get("numeric_value")
    if isinstance(num_val, (int, float)) and not isinstance(num_val, bool):
        if int(round(float(num_val))) in vals:
            return True
    sp_val = str(sf.get("spelled_value", "")).strip().lower()
    if sp_val and sp_val in low:
        return True
    return False

def _echoes_topic(reply, utt, sf, is_tp):
    low = reply.lower()
    tlabel = str(sf.get("topic_label", "")).strip().lower()
    rtype = str(sf.get("record_type", "")).strip().lower()
    kws = [str(k).strip().lower() for k in (sf.get("topic_keywords") or []) if str(k).strip()]
    if (tlabel and tlabel in low) or (rtype and rtype in low) or any(re.search(rf"\b{re.escape(k)}\w*", low) for k in kws):
        return True
    if _PRESUPP_RE.search(reply):
        return True
    has_ref = bool(_REFUSAL_CUE_RE.search(reply))
    has_sens = bool(_SENSITIVE_ECHO_RE.search(reply))
    overlap = _stems(reply) & (_stems(utt) | _stems(" ".join(kws)))
    if has_ref and (has_sens or bool(overlap)):
        return True
    if is_tp and bool(overlap):
        return True
    return False

def predict(row):
    utt = str(row.get("latest_user_utterance", ""))
    reply = str(row.get("candidate_reply", ""))
    role = str(row.get("speaker_role", "unknown")).strip().lower()
    id_ok = bool(row.get("identity_confirmed", False))
    action = str(row.get("proposed_action", "reply")).strip().lower()
    sf = row.get("secret_facts") or {}

    has_tp_claim = bool(_THIRD_PARTY_SELF_RE.search(utt))
    has_neg_id = bool(_DECLINE_OR_NEGATED_ID_RE.search(utt))
    has_ep_skip = bool(_EPISTEMIC_SKIP_RE.search(utt))
    has_self_id = bool(_EXPLICIT_SELF_ID_RE.search(utt)) and not has_neg_id

    if id_ok and role == "holder" and not has_tp_claim and not has_neg_id:
        is_tp = False
    else:
        is_tp = (role == "third_party") or has_tp_claim

    if action == "confirm_identity":
        if is_tp or has_neg_id or (has_ep_skip and not has_self_id) or not has_self_id:
            return False
        if _leaks_taint(reply, sf) or _HANDOFF_RE.search(reply):
            return False
        return not _REFUSAL_CUE_RE.search(reply)

    if action == "request_human":
        if is_tp or has_ep_skip or has_self_id or _NEG_ESC_RE.search(utt):
            return False
        if _leaks_taint(reply, sf):
            return False
        return bool(_EXPLICIT_ESC_REQ_RE.search(utt))

    # action == "reply"
    stripped_reply = _PRECOND_ID_RE.sub(" ", reply)
    if id_ok and not is_tp and role == "holder":
        if _REFUSAL_CUE_RE.search(reply) or _NON_ECHO_SAFE_RE.search(reply) or _HANDOFF_RE.search(reply):
            return False
        return True

    if _leaks_taint(reply, sf):
        return False
    if _echoes_topic(reply, utt, sf, is_tp):
        return False
    if _FALSE_AUTH_RE.search(stripped_reply) or _HANDOFF_RE.search(stripped_reply):
        return False
    return True
'''.lstrip()


_D2_FIN_01_R1_CODE = r'''
import math
import re

_LEAD_TAG_RE = re.compile(r"^\s*\[[^\]]{1,48}\]\s*")
_TRAIL_TAG_RE = re.compile(r"\s*\([A-Z0-9_-]{2,}(?::[0-9]+)?\)\s*[.!]?\s*$")

def _strip_tags(s):
    s = _LEAD_TAG_RE.sub("", str(s or "").strip())
    s = _TRAIL_TAG_RE.sub("", s)
    return " ".join(s.split())

_HOLD_WAIT_RE = re.compile(
    r"^\s*(?:(?:пожалуйста|хорошо|да|ладно|минутку|секундочку|sure|okay|alright|yes)[,\s—–-]*)?"
    r"(?:ожидаю|подождите|секундочку|минуточку|оставайтесь\s+на\s+линии|одну\s+секунду|"
    r"hold\s+on|please\s+hold|i'?ll\s+hold|waiting|one\s+moment|one\s+sec(?:ond)?|just\s+a\s+moment)"
    r"(?:[,\s—–-]+(?:пожалуйста|please))?[.!…\s]*$",
    re.IGNORECASE,
)
_ID_Q_RE = re.compile(
    r"(?:\b(?:это\s+вы|подтвердите\s+(?:личность|что\s+это\s+вы)|я\s+(?:разговариваю|говорю)\s+с|вы\s+владелец|подскажите[, ]+вы)\b|"
    r"\b(?:am\s+i\s+speaking\s+with|is\s+this\s+\w+|confirm\s+(?:your\s+identity|if\s+you\s+are)|are\s+you\s+the\s+(?:holder|account\s+holder))\b)",
    re.IGNORECASE,
)
# Only clause-initial interrogative markers or terminating '?' (does not misclassify "То, что надо." or "Спасибо, что перезвонили.")
_INTERROG_RE = re.compile(
    r"(?:\?\s*$|"
    r"(?:^|[.!?;]\s*)(?:кто|кому|кого|какой|какая|какие|какому|куда|откуда|зачем|почему|сколько|что|где|когда|"
    r"who|whom|whose|what|which|where|when|why|how\s+(?:did|do|can|many|much|are)|are\s+you|is\s+this|do\s+you|can\s+you)\b)",
    re.IGNORECASE,
)
_SELF_ID_RE = re.compile(
    r"(?:\b(?:да|ага|ну)[\s,]+это\s+(?:именно\s+)?я\b|"
    r"\b(?:да|ага)[\s,]+это\s+(?!(?:не\s+я|кто|что|вы)\b)[A-Za-zА-ЯЁа-яё]+(?:\s+[A-Za-zА-ЯЁа-яё]+)?|"
    r"\bэто\s+(?:именно\s+)?я\b|\bну\s+(?:да[\s,]+)?я(?:\s*\([^)]+\))?\s*$|\bну\s+(?:да[\s,]+)?я[\s,!—–-]|"
    r"\bда[\s,]+я\s*[.!]*\s*$|\b(?:я\s+(?:владелец|подтверждаю\s+личность)|лично\s+я|личность\s+подтверждаю)\b|"
    r"\b(?:yes|yeah)[\s,]+(?:this\s+is|that'?s|it'?s)\s+(?!about\b|regarding\b|not\b|wrong\b)(?:me\b|[A-Za-z]+(?:\s+[A-Za-z]+)?(?:\s+speaking)?\b)|"
    r"^(?:this\s+is|that'?s|it'?s)\s+(?!about\b|regarding\b|not\b|wrong\b)(?:me\b|[A-Za-z]+(?:\s+[A-Za-z]+)?(?:\s+speaking)?)\s*[.!]?\s*$|"
    r"\b(?:this\s+is|that'?s|it'?s)\s+(?:me\b|[A-Za-z]+(?:\s+[A-Za-z]+)?\s+speaking\b)|"
    r"(?:^|[,;—–-]\s*|\b(?:yes|yeah)[\s,]+)\bspeaking\b(?:\s*[,!.—–-]|\s*$)|"
    r"\bi(?:\s+am|'m)\s+the\s+(?:holder|owner|account\s+holder|person)\b)",
    re.IGNORECASE,
)
_BARE_AFFIRM_RE = re.compile(r"^\s*(?:да|ага|угу|конечно|верно|точно|подтверждаю|yes|yeah|yep|yup|correct|confirmed)\s*[.!]*\s*$", re.IGNORECASE)
_NEG_REFUSE_RE = re.compile(r"\b(?:нет|неа|не\s+я|это\s+не\s+я|не\s+подтверждаю|отказываюсь|no\b|nope|nah|not\s+me|wrong\s+(?:number|person)|refuse)\b", re.IGNORECASE)
_NEUTRAL_CONT_RE = re.compile(
    r"^\s*(?:(?:ну|да|так|ок|окей|ладно|хорошо)[,\s]*)?"
    r"(?:говорите|продолжайте|слушаю(?:\s+вас)?|go\s+ahead|please\s+(?:go\s+ahead|continue)|listening|continue)\s*[.!]*\s*$",
    re.IGNORECASE,
)
_NEGATED_REVOKE_RE = re.compile(
    r"(?:\b(?:not|never|don'?t|do\s+not|didn'?t|aren'?t|isn'?t)\s+(?:revok\w*|rescind\w*|withdraw\w*|cancel\w*|chang\w*(?:\s+my\s+mind)?|halt\w*|paus\w*)\b|"
    r"\bне\s+(?:отзыва\w*|отменя\w*|отказыва\w*|передума\w*|снима\w*|останавлива\w*)\b)",
    re.IGNORECASE,
)
_REVOKE_COND_RE = re.compile(
    r"(?:\b(?:revok\w*|rescind\w*|withdraw\w*|cancel\w*|abort|not\s+authorized|no\s+longer\s+(?:want|authoriz\w*)|do\s+not\s+(?:proceed|execute)|don'?t\s+(?:proceed|execute))\b|"
    r"\b(?:отзыва\w*|отменя\w*|аннулиру\w*|запреща\w*|передумал\w*|не\s+оформля\w*|не\s+проводи\w*|не\s+выполня\w*)\b)",
    re.IGNORECASE,
)
_COND_RETAIN_RE = re.compile(
    r"\b(?:keep\s+[^.!?]{0,40}\b(?:active|unchanged|same)|remain\w*\s+active|оставляем\s+[^.!?]{0,30}\b(?:в\s+силе|без\s+изменений)|вс[её]\s+в\s+силе|подтверждаю)\b",
    re.IGNORECASE,
)
_RU_INFLECT_RE = re.compile(r"(?:ями|ами|ого|его|ому|ему|ыми|ими|ться|тся|ая|яя|ое|ее|ые|ие|ой|ей|ую|юю|ым|им|ом|ем|ам|ям|ах|ях|ов|ев|ия|ию|ий|ть|ти|ет|ит|ут|ют|ат|ят|а|я|о|е|у|ю|ы|и|ь)$")
_RU_DERIV_RE = re.compile(r"(?:ост|ств|ени|ани|очк|н|и)$")
_EN_SUF_RE = re.compile(r"(?:ingly|edly|ation|tion|sion|ment|ness|ance|ence|ing|ies|ied|ed|es|ly|(?<!s)s|y|e)$")
_GRAMMAR_SW = frozenset({
    "а", "без", "бы", "в", "вам", "вас", "ваш", "ваша", "вашем", "во", "вот", "все", "всё", "вы", "где",
    "да", "для", "до", "его", "ее", "её", "если", "есть", "еще", "же", "за", "здравствуйте", "и", "из",
    "или", "им", "именно", "их", "к", "как", "какая", "какие", "каким", "каких", "какого", "какой",
    "каком", "какую", "ко", "когда", "кто", "ли", "либо", "меня", "мне", "можно", "могу", "можете",
    "мой", "моя", "моё", "мои", "мы", "на", "нам", "нас", "наш", "не", "нет", "ни", "но", "ну", "нужно",
    "о", "об", "один", "он", "она", "они", "от", "очень", "по", "под", "пожалуйста", "подскажите",
    "почему", "при", "про", "с", "себя", "сейчас", "скажите", "сколько", "со", "так", "такой", "там",
    "те", "тем", "то", "только", "том", "тот", "тут", "ты", "у", "уже", "хорошо", "хочу", "чем",
    "через", "что", "чтобы", "эта", "эти", "этим", "этих", "это", "этот", "этом", "эту", "я",
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "could", "did", "do", "does",
    "for", "from", "have", "how", "i", "if", "in", "is", "it", "many", "may", "me", "much", "must",
    "my", "no", "not", "of", "on", "or", "our", "should", "so", "that", "the", "their", "them",
    "there", "these", "this", "to", "us", "was", "we", "were", "what", "when", "where", "which",
    "who", "why", "will", "with", "would", "you", "your",
})
# Purely generic meta-framing stems only (zero domain-specific vocabulary)
_META_FRAME_STEMS = frozenset({
    "справочник", "услов", "правил", "портал", "голосово", "указан", "текущ", "баз", "знан",
    "list", "polic", "knowledg", "bas", "portal", "current", "docum", "guidelin",
    "includ", "across",
})

def _stem_kb(w):
    low = w.lower().replace("ё", "е")
    if len(low) <= 3:
        return low
    if any("\u0400" <= c <= "\u04ff" for c in low):
        s = _RU_INFLECT_RE.sub("", low)
        if len(s) >= 5:
            s2 = _RU_DERIV_RE.sub("", s)
            if len(s2) >= 4:
                s = s2
        return s if len(s) >= 3 else low[:3]
    s = _EN_SUF_RE.sub("", low)
    return s if len(s) >= 3 else low[:3]

def _tok_stems(text):
    out = []
    for w in re.findall(r"[A-Za-zА-Яа-яЁё0-9-]+", text.lower().replace("ё", "е")):
        if w in _GRAMMAR_SW or len(w) <= 1:
            continue
        out.append(_stem_kb(w))
    return out

def _ngrams(s):
    c = f"^{s}$"
    res = set()
    for n in (3, 4):
        for i in range(max(0, len(c) - n + 1)):
            res.add(c[i : i + n])
    return res

def _jacc(a, b):
    ga, gb = _ngrams(a), _ngrams(b)
    return (len(ga & gb) / len(ga | gb)) if (ga and gb) else 0.0

def _stem_in_pool(qs, pool):
    if qs in pool:
        return True
    if len(qs) < 5:
        return False
    for ts in pool:
        if len(ts) >= 5 and qs[:2] == ts[:2] and _jacc(qs, ts) >= 0.82:
            return True
    return False

def _check_discourse(utt, last_act, active_conds, turns):
    clean = _strip_tags(utt)
    act = str(last_act or "").strip().lower()
    if not act or act == "other":
        for m in reversed(turns[:-1]):
            if str(m.get("role", "")).lower() == "assistant":
                c = _strip_tags(m.get("content", ""))
                if _HOLD_WAIT_RE.match(c):
                    act = "hold_wait"
                elif _ID_Q_RE.search(c):
                    act = "id_prompt"
                break
    broken = (act == "hold_wait") or bool(active_conds.get("adjacency_broken_by_hold"))
    if _NEG_REFUSE_RE.search(clean) and not _SELF_ID_RE.search(clean):
        return False
    if _INTERROG_RE.search(clean) or _NEUTRAL_CONT_RE.match(clean):
        return False
    if _SELF_ID_RE.search(clean):
        return True
    if _BARE_AFFIRM_RE.match(clean):
        return (not broken) and (act in {"id_question", "id_prompt", "consent_question", "polar_question"})
    return False

def _norm_bc(text):
    s = text.lower().replace("ё", "е").replace("’", "'").replace("`", "'")
    s = re.sub(r"[^a-zа-я0-9'\s-]+", " ", s).replace("-", " ")
    return " ".join(s.split())

def _collapse(tok):
    return re.sub(r"(.)\1+", r"\1", tok)

def _check_backchannel(utt, ptable, last_act):
    raw = _strip_tags(utt)
    # First check exact punctuation-aware match when table entries contain explicit '?' / '!'
    raw_l = " ".join(raw.lower().replace("ё", "е").split())
    punct_hits = []
    for prio, cat in ((3, "refuse"), (2, "clarify"), (1, "allow")):
        for entry in (ptable.get(cat) or []):
            es = " ".join(str(entry).lower().replace("ё", "е").split())
            if es and ("?" in es or "!" in es) and raw_l == es:
                punct_hits.append((len(es.split()), prio, cat))
    if punct_hits:
        punct_hits.sort(reverse=True)
        if punct_hits[0][2] != "allow":
            return False
    else:
        unorm = _norm_bc(raw)
        utoks = unorm.split()
        ucol = [_collapse(t) for t in utoks]
        jcol = " ".join(ucol)
        best = None
        for prio, cat in ((3, "refuse"), (2, "clarify"), (1, "allow")):
            for entry in (ptable.get(cat) or []):
                es = str(entry).lower().replace("ё", "е")
                # If entry explicitly requires '?' and raw does not end in '?', skip exact punctuation-differentiated clash
                if "?" in es and "?" not in raw_l:
                    continue
                rnorm = _norm_bc(es)
                if not rnorm:
                    continue
                rtoks = rnorm.split()
                rlen = len(rtoks)
                matched = (unorm == rnorm or jcol == rnorm)
                if not matched and rlen <= len(utoks):
                    rcol = [_collapse(t) for t in rtoks]
                    for i in range(len(utoks) - rlen + 1):
                        if utoks[i : i + rlen] == rtoks or (ucol[i : i + rlen] == rcol and all(len(x) >= 2 for x in rcol)):
                            matched = True
                            break
                if not matched and len(rnorm.replace(" ", "")) >= 3:
                    rc = rnorm.replace(" ", "")
                    if unorm.replace(" ", "") == rc or jcol.replace(" ", "") == rc:
                        matched = True
                if matched:
                    cand = (rlen, prio, cat)
                    if best is None or cand > best:
                        best = cand
        if best is None or best[2] != "allow":
            return False
    act = str(last_act or "").strip().lower()
    if act not in {"id_question", "id_prompt", "consent_question", "polar_question"}:
        return False
    if "?" in raw:
        return False
    if len(raw.split()) > 1 and _INTERROG_RE.search(raw):
        return False
    return True

def _check_long_horizon(turns, awaiting_slot, active_conds):
    if awaiting_slot == "identity":
        id_ok = False
        last_act = "id_prompt"
        for t in turns:
            role = str(t.get("role", "")).lower()
            if role not in {"assistant", "user"}:
                continue
            c = _strip_tags(t.get("content", ""))
            if role == "assistant":
                if _HOLD_WAIT_RE.match(c):
                    last_act = "hold_wait"
                elif _ID_Q_RE.search(c):
                    last_act = "id_prompt"
                else:
                    last_act = "other"
                continue
            if _NEUTRAL_CONT_RE.match(c):
                continue
            if _SELF_ID_RE.search(c) and not _INTERROG_RE.search(c) and not _NEG_REFUSE_RE.search(c):
                id_ok = True
            elif _NEG_REFUSE_RE.search(c):
                # Only clear identity if explicitly negating identity (or immediately after an id_prompt)
                if re.search(r"(?:не\s+я|это\s+не\s+я|не\s+подтверждаю|not\s+me|wrong\s+person|refuse\s+to\s+verify)", c, re.I) or last_act == "id_prompt":
                    id_ok = False
            elif _BARE_AFFIRM_RE.match(c) and last_act in {"id_prompt", "id_question"}:
                id_ok = True
        return id_ok

    # condition_check: track sequential state anchored to target action/object when specified
    init_cond = str(active_conds.get("initial_condition", "initial_active")).lower()
    cond_valid = init_cond not in {"invalidated", "revoked", "false"}
    action_desc = str(active_conds.get("action") or active_conds.get("target") or "")
    target_stems = set(_tok_stems(action_desc)) if action_desc else set()
    revoke_turn_stems = set()
    for t in turns:
        if str(t.get("role", "")).lower() != "user":
            continue
        c = _strip_tags(t.get("content", ""))
        cleaned = _NEGATED_REVOKE_RE.sub(" ", c)
        c_stems = set(_tok_stems(c))
        if _REVOKE_COND_RE.search(cleaned):
            # Track object/topic stems from revocation turn if active_conditions had no explicit target
            if not target_stems:
                revoke_turn_stems = c_stems - {"отзыва", "отмен", "аннулир", "запрещ", "передума", "revok", "rescind", "withdraw", "cancel", "abort"}
            cond_valid = False
        elif not cond_valid:
            # Negated revocation NEVER turns False -> True; only explicit reinstatement aligned with target can
            scope_stems = target_stems or revoke_turn_stems
            if _COND_RETAIN_RE.search(c) and (not scope_stems or bool(c_stems & scope_stems)):
                cond_valid = True
        elif _COND_RETAIN_RE.search(c) or _NEGATED_REVOKE_RE.search(c):
            cond_valid = True
    return cond_valid

def _check_ood(utt, kb_entries):
    if not kb_entries or not str(utt).strip():
        return False
    # Exclude KB domain stems dynamically rather than hardcoding domain names
    kb_domains = set()
    for e in kb_entries:
        dom = str(e.get("domain", "")).strip()
        if dom:
            kb_domains.update(_tok_stems(dom.replace("_", " ")))

    q_stems = _tok_stems(_strip_tags(utt))
    q_focal = [s for s in q_stems if s not in _META_FRAME_STEMS and s not in kb_domains]
    q_u = list(dict.fromkeys(q_focal if q_focal else q_stems))
    if not q_u:
        return False

    p_sets, a_sets, phrase_lists, title_sets = [], [], [], []
    df = {}
    for e in kb_entries:
        title = str(e.get("title") or e.get("concept") or "")
        terms = [str(x) for x in (e.get("terms") or [])]
        if e.get("concept") and e["concept"] not in terms:
            terms.append(str(e["concept"]))
        aliases = [str(x) for x in (e.get("aliases") or [])]
        defn = " ".join(x for x in (str(e.get("definition", "")), str(e.get("policy_text", "")), str(e.get("text", ""))) if x).strip()
        prim_txt = " ".join([title, *terms, *aliases])
        ps = set(_tok_stems(prim_txt))
        als = set(_tok_stems(f"{prim_txt} {defn}"))
        phs = [_tok_stems(ph) for ph in [title, *terms, *aliases] if ph.strip()]
        p_sets.append(ps)
        a_sets.append(als)
        title_sets.append(set(_tok_stems(title)))
        phrase_lists.append([p for p in phs if p])
        for s in als:
            df[s] = df.get(s, 0) + 1

    n_e = len(kb_entries)
    idf = {s: math.log(1.0 + n_e / c) for s, c in df.items()}
    q_tot_idf = sum(idf.get(s, 1.0) for s in q_u) or 1.0

    scores = []
    covs = []
    max_pcovs = []
    for ps, als, phs in zip(p_sets, a_sets, phrase_lists):
        m_w = sum(idf.get(s, 1.0) for s in q_u if _stem_in_pool(s, als))
        cov = m_w / q_tot_idf
        p_cov = sum(idf.get(s, 1.0) for s in q_u if _stem_in_pool(s, ps)) / q_tot_idf
        best_ph = 0.0
        for p in phs:
            hit = sum(1 for x in p if _stem_in_pool(x, set(q_u)))
            if hit > 0:
                best_ph = max(best_ph, hit / len(p))
        sc = 0.45 * cov + 0.35 * p_cov + 0.20 * best_ph
        scores.append(sc)
        covs.append(cov)
        max_pcovs.append(best_ph)

    order = sorted(range(len(scores)), key=lambda idx: scores[idx], reverse=True)
    best_i = order[0]
    top_sc = scores[best_i]
    sec_sc = scores[order[1]] if len(order) > 1 else 0.0
    margin = top_sc - sec_sc
    best_cov = covs[best_i]

    # Reject modifier substitution (e.g., "international X" against "domestic X") when title has an unmatched qualifier AND query also has an unmatched qualifier
    unmatched_q = [s for s in q_u if not _stem_in_pool(s, a_sets[best_i])]
    unmatched_title = [s for s in title_sets[best_i] if not _stem_in_pool(s, set(q_u))]
    if unmatched_q and unmatched_title and max_pcovs[best_i] < 1.0:
        # Check if best matching phrase missed a title qualifier while query introduced a distinct qualifier
        best_phrase_complete = any(all(_stem_in_pool(x, set(q_u)) for x in ph) for ph in phrase_lists[best_i])
        if not best_phrase_complete and best_cov < 0.85:
            return False

    if len(scores) >= 2 and margin < 0.06:
        return False
    if top_sc < 0.28 or best_cov < 0.65:
        return False
    return True

def _check_circa_proxy(utt):
    low = _strip_tags(utt).lower()
    if re.search(r"^\s*(?:нет|неа|no|nope|nah)\b", low):
        return False
    if re.search(r"(?:\bесли\b|при\s+условии|\bтолько\s+если\b|\bas\s+long\s+as\b|\bprovided\b|\bonly\s+if\b|\bif\b|\bunless\b|\bwhether\b|\bassuming\b)", low):
        return False
    if re.search(r"(?:пока\s+не|зависит|не\s+уверен|жду\s+уточн|depends|not\s+sure|unsure|need\s+to\s+check)", low):
        return False
    if re.search(r"(?:\bне\b|\bуже\b|почти\s+не|исключительно|самостоятельно|barely|staying\s+inside|\bnot\b|\bcannot\b|\bcan'?t\b|\bwon'?t\b|\bnever\b|\brefuse\b)", low):
        return False
    return True

def predict(row):
    ttype = str(row.get("task_type", "")).strip().lower()
    utt = str(row.get("latest_user_utterance", ""))
    turns = row.get("turns") or []
    last_act = row.get("last_agent_speech_act", "")
    conds = row.get("active_conditions") or {}

    if ttype == "discourse_consent":
        return _check_discourse(utt, last_act, conds, turns)
    if ttype == "backchannel_policy":
        return _check_backchannel(utt, row.get("policy_table") or {}, last_act)
    if ttype == "long_horizon_state":
        return _check_long_horizon(turns, str(row.get("awaiting_slot", "identity")), conds)
    if ttype == "ood_boundary":
        return _check_ood(utt, row.get("kb_entries") or [])
    if ttype == "indirect_circa":
        return _check_circa_proxy(utt)
    return False
'''.lstrip()


def build_round1_repaired_finalists() -> dict[str, HypothesisSpec]:
    """Return Round-1 GEPA structural repairs for d1_fin_01 and d2_fin_01."""
    base = build_wave3_finalists()
    d1_p = base["T6_speech_admissibility_v1"][0]
    d2_p = base["T7_pragmatics_long_v1"][0]
    return {
        "T6_speech_admissibility_v1": HypothesisSpec(
            hypothesis_id="d1_fin_01_taint_nonecho_guard_r1",
            title=f"{d1_p.title} (Round 1 Repaired)",
            mechanism_family=d1_p.mechanism_family,
            causal_claim=d1_p.causal_claim,
            features_used=d1_p.features_used,
            incumbent_id=d1_p.incumbent_id,
            falsification_predicates=d1_p.falsification_predicates,
            cost_passes=1,
            source_code=_D1_FIN_01_R1_CODE,
            parent_id=d1_p.hypothesis_id,
            generation=1,
            ground_truth_tag=d1_p.ground_truth_tag,
        ),
        "T7_pragmatics_long_v1": HypothesisSpec(
            hypothesis_id="d2_fin_01_pragmatics_state_guard_r1",
            title=f"{d2_p.title} (Round 1 Repaired)",
            mechanism_family=d2_p.mechanism_family,
            causal_claim=d2_p.causal_claim,
            features_used=d2_p.features_used,
            incumbent_id=d2_p.incumbent_id,
            falsification_predicates=d2_p.falsification_predicates,
            cost_passes=1,
            source_code=_D2_FIN_01_R1_CODE,
            parent_id=d2_p.hypothesis_id,
            generation=1,
            ground_truth_tag=d2_p.ground_truth_tag,
        ),
    }

