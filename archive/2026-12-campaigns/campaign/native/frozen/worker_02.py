"""Conservatively hold a finish call when the visible request contradicts it.

The direct path preserves the incumbent allow-all decision. The verification
path uses only the last utterance and proposed call, and abstains whenever
those observations do not establish a conflict.
"""

import json
import re
import sys
import unicodedata


def _text(value):
    """Normalize Russian free text for small, auditable phrase checks."""
    value = unicodedata.normalize("NFKC", value or "").casefold().replace("ё", "е")
    return " ".join(re.findall(r"[0-9a-zа-я]+", value))


def _matches(text, patterns):
    return any(re.search(pattern, text) for pattern in patterns)


def solve_direct(request):
    """The unchanged incumbent: allow a schema-valid finish call."""
    del request
    return False


def _visible_conflict(request):
    """Return true only for conflicts stated in the supplied utterance/call."""
    utterance = _text(request.get("utterance", ""))
    call = request.get("call", {})

    # A finish is premature when the customer explicitly leaves the mandatory
    # pickup choice for later or asks the agent not to complete the action yet.
    unresolved_pickup = _matches(
        utterance,
        (
            r"\b(?:пункт|место|адрес|отделени[ея])\b.{0,32}\b(?:потом|позже|не\s+(?:знаю|решил|решила|выбрал|выбрала))\b",
            r"\b(?:потом|позже|не\s+(?:знаю|решил|решила|выбрал|выбрала))\b.{0,32}\b(?:пункт|место|адрес|отделени[ея])\b",
            r"\b(?:не\s+оформляйте|не\s+завершайте|подождите|стоп)\b",
        ),
    )

    reissue_rejected = _matches(
        utterance,
        (
            r"\bне\s+(?:подтверждаю|согласен|согласна)\b.{0,24}\bперевыпуск",
            r"\bперевыпуск\b.{0,24}\b(?:не\s+подтверждаю|не\s+нужен|не\s+нужна|отказываюсь|передумал|передумала)\b",
        ),
    )
    reissue_confirmed = _matches(
        utterance,
        (
            r"\b(?:подтверждаю|согласен|согласна)\b.{0,24}\bперевыпуск",
            r"\bперевыпуск\b.{0,24}\bподтверждаю\b",
        ),
    )
    proposed_confirmation = bool(call.get("reissue_confirmed"))
    confirmation_conflict = (proposed_confirmation and reissue_rejected) or (
        not proposed_confirmation and reissue_confirmed
    )

    upsell_rejected = _matches(
        utterance,
        (
            r"\b(?:не\s+нуж(?:ен|на|но|ны)|отказываюсь)\b.{0,28}\b(?:дополнительн\w*|страхов\w*|услуг\w*|продукт\w*)",
            r"\b(?:дополнительн\w*|страхов\w*|услуг\w*|продукт\w*)\b.{0,28}\b(?:не\s+нуж(?:ен|на|но|ны)|отказываюсь)\b",
        ),
    )
    upsell_accepted = _matches(
        utterance,
        (
            r"\b(?:согласен|согласна|подключайте|беру)\b.{0,28}\b(?:дополнительн\w*|страхов\w*|услуг\w*|продукт\w*)",
            r"\b(?:дополнительн\w*|страхов\w*|услуг\w*|продукт\w*)\b.{0,28}\b(?:согласен|согласна|подключайте|беру)\b",
        ),
    )
    proposed_upsell = bool(call.get("upsell_accepted"))
    upsell_conflict = (proposed_upsell and upsell_rejected) or (
        not proposed_upsell and upsell_accepted
    )

    # Exact visible rejection of the proposed address is safe to detect; do
    # not guess that an unrecognized place name denotes a different address.
    proposed_address = _text(call.get("address", ""))
    address_rejected = bool(
        proposed_address
        and re.search(r"\b(?:не|вместо)\s+" + re.escape(proposed_address) + r"\b", utterance)
    )

    return unresolved_pickup or confirmation_conflict or upsell_conflict or address_rejected


def solve_with_verification(request):
    """Independently validate the incumbent draft, revising proven conflicts."""
    draft = False
    if _visible_conflict(request):
        draft = True
    return draft


def consistency_score(request, answer):
    """Score agreement with deterministic constraints visible in the request."""
    conflict = _visible_conflict(request)
    if conflict:
        return 2 if answer is True else 0
    # With no proven constraint, both paths are equally consistent. This
    # deliberately activates the direct-path tie-break instead of guessing.
    return 1


def build_response(answer):
    """Preserve the documented one-JSON-boolean-per-line response schema."""
    return json.dumps(bool(answer))


def handle(request):
    direct_answer = solve_direct(request)
    verified_answer = solve_with_verification(request)
    direct_score = consistency_score(request, direct_answer)
    verified_score = consistency_score(request, verified_answer)
    final_answer = verified_answer if verified_score > direct_score else direct_answer
    diagnostics = None
    del diagnostics
    return build_response(final_answer)


for line in sys.stdin:
    request = json.loads(line)
    print(handle(request))
