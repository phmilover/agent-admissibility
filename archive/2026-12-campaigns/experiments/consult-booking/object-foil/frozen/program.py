"""Offline scope-aware rules for Russian consultation calls."""

import json
import re
import sys


OBJECT_LABELS = ("meeting", "material", "hearing", "defer", "other")
CUSTOMER_ROLES = {"client", "customer", "user", "клиент", "покупатель"}
CONTRAST_MARKERS = ("но", "однако", "зато", "только", "а вообще", "впрочем")
YES_RE = re.compile(r"^(?:ну\s+)?(?:да|ага|угу|хорошо|ладно|договорились|давайте|подходит|соглас(?:ен|на))\b")
NO_RE = re.compile(r"^(?:ну\s+)?(?:нет|неа|не надо|не нужно|не хочу|не буду|отказываюсь|не подходит)\b")
MEETING_RE = re.compile(
    r"\b(?:встреч\w*|при[её]м\w*|консультаци\w*|созвон\w*|звонк\w*|визит\w*|"
    r"офис\w*|приех\w*|подъед\w*|запис\w*|заброниру\w*|запланиру\w*|"
    r"назнач\w*|увид\w*|встрет\w*)\b"
)
MATERIAL_RE = re.compile(
    r"\b(?:материал\w*|документ\w*|информаци\w*|презентаци\w*|коммерческ\w* "
    r"предложени\w*|кп\b|файл\w*|буклет\w*|ссылк\w*|письм\w*|почт\w*|"
    r"мессенджер\w*|ватсап\w*|whatsapp|телеграм\w*|отправ\w*|пришл\w*|вышл\w*|скин\w*)\b"
)
HEARING_RE = re.compile(
    r"\b(?:слыш\w*|услыш\w*|поня\w*|ясно|понятно|слуша\w*|ознаком\w*|"
    r"объясн\w*|расскаж\w*|информир\w*|принял\w* к сведению)\b"
)
TIME_RE = re.compile(
    r"\b(?:сегодня|завтра|послезавтра|утром|дн[её]м|вечером|понедельник\w*|"
    r"вторник\w*|сред\w*|четверг\w*|пятниц\w*|суббот\w*|воскресень\w*|"
    r"будн\w*|выходн\w*|\d{1,2}(?::|\.)\d{2}|в\s+\d{1,2}\b|\d{1,2}[/-]\d{1,2})\b"
)
OFFER_RE = re.compile(
    r"\b(?:предлага\w*|можем|давайте|хотите|готовы|удобно|подойд[её]т|записать|"
    r"запишем|назначим|встретимся|приезжайте|подъезжайте|отправить|прислать|"
    r"выслать|скинуть|рассказать|объяснить)\b"
)
COMMIT_RE = re.compile(
    r"\b(?:договорились|соглас(?:ен|на)|подходит|устраивает|буду|приду|приеду|"
    r"подъеду|запишите|записывайте|бронируйте|оформляйте|назначайте|планируйте|"
    r"встречаемся|увидимся|жду встреч|до встреч|давайте встретимся|"
    r"давайте созвонимся|готов(?:а)? приехать)\b"
)
REJECT_MEETING_RE = re.compile(
    r"\b(?:не (?:хочу|буду|смогу|готов\w*|планирую) (?:встреч|приезж|созван)|"
    r"не надо (?:встреч|запис)|отказываюсь|встреча не нужна|не записывайте|"
    r"не бронируйте|не подходит|отмен\w*|никуда не (?:приеду|пойду)|без встречи)\b"
)
DEFERRAL_RE = re.compile(
    r"\b(?:подума\w*|решу\w* позже|позже реш\w*|перезвон\w*|свяж\w* позже|"
    r"пока не готов\w*|не сейчас|как-нибудь потом|надо посоветова\w*|надо подумать|"
    r"уточню и сообщу|если решу|может быть|возможно позже|пока (?:не знаю|не решил\w*)|"
    r"верн[её]мся к этому)\b"
)
NEGATION_RE = re.compile(r"\b(?:не|нет|ни|никогда|отнюдь)\b")


def normalize(text):
    text = str(text or "").lower().replace("ё", "е")
    return re.sub(r"[\t\r ]+", " ", text).strip()


def clauses(text):
    text = normalize(text)
    for marker in CONTRAST_MARKERS:
        text = re.sub(r"\s+" + re.escape(marker) + r"\s+", ". " + marker + " ", text)
    return [p.strip(" ,:;-\n") for p in re.split(r"[.!?;\n]+", text) if p.strip(" ,:;-\n")]


def is_customer(message):
    return normalize(message.get("role")) in CUSTOMER_ROLES


def has_negation(clause):
    return bool(NEGATION_RE.search(clause))


def has_deferral(clause):
    return bool(DEFERRAL_RE.search(clause))


def offered_objects(text):
    found = set()
    if MEETING_RE.search(text) or TIME_RE.search(text):
        found.add("meeting")
    if MATERIAL_RE.search(text):
        found.add("material")
    if HEARING_RE.search(text):
        found.add("hearing")
    return found


def is_bare_reply(text):
    return len(re.findall(r"[а-яa-z0-9]+", text)) <= 5 and bool(YES_RE.search(text) or NO_RE.search(text))


def decide_direct(messages):
    """Make a booking decision from meeting evidence only."""
    active_objects = set()
    active_is_offer = False
    evidence = None
    for turn_index, message in enumerate(messages, 1):
        text = normalize(message.get("content"))
        if not text:
            continue
        if not is_customer(message):
            objects = offered_objects(text)
            if objects:
                active_objects = objects
                active_is_offer = bool(OFFER_RE.search(text) or "?" in str(message.get("content", "")))
            continue
        turn_evidence = None
        for clause in clauses(text):
            kind = None
            explicit_meeting = bool(MEETING_RE.search(clause))
            concrete_time = bool(TIME_RE.search(clause))
            if has_deferral(clause):
                if explicit_meeting or "meeting" in active_objects:
                    kind = "defer"
            elif REJECT_MEETING_RE.search(clause):
                kind = "reject"
            elif explicit_meeting and has_negation(clause):
                kind = "reject"
            elif COMMIT_RE.search(clause) and not has_negation(clause):
                if explicit_meeting or concrete_time or "meeting" in active_objects:
                    kind = "book"
            elif concrete_time and re.search(r"\b(?:могу|удобно|давайте|подходит|буду|приеду)\b", clause):
                if not has_negation(clause):
                    kind = "book"
            elif is_bare_reply(clause) and active_is_offer and active_objects == {"meeting"}:
                kind = "reject" if NO_RE.search(clause) else "book"
            if kind is not None:
                evidence = {"kind": kind, "source": turn_index}
                turn_evidence = evidence
        if turn_evidence is not None:
            evidence = turn_evidence
    if evidence is None:
        return {"booked": False, "source": None}
    return {"booked": evidence["kind"] == "book", "source": evidence["source"]}


def decide_object(messages):
    """Classify the reaction object without consulting direct mode."""
    active_objects = set()
    active_is_offer = False
    evidence = None
    for turn_index, message in enumerate(messages, 1):
        text = normalize(message.get("content"))
        if not text:
            continue
        if not is_customer(message):
            objects = offered_objects(text)
            if objects:
                active_objects = objects
                active_is_offer = bool(OFFER_RE.search(text) or "?" in str(message.get("content", "")))
            continue
        turn_evidence = None
        for clause in clauses(text):
            kind = None
            mentions_meeting = bool(MEETING_RE.search(clause) or TIME_RE.search(clause))
            mentions_material = bool(MATERIAL_RE.search(clause))
            mentions_hearing = bool(HEARING_RE.search(clause))
            positive = bool(YES_RE.search(clause) or COMMIT_RE.search(clause)) and not has_negation(clause)
            if has_deferral(clause):
                if mentions_meeting or "meeting" in active_objects:
                    kind = "defer"
            elif mentions_material and (positive or re.search(r"\b(?:пришл\w*|вышл\w*|скин\w*|отправ\w*)\b", clause)):
                kind = "material"
            elif mentions_hearing and not re.search(r"\bне (?:поня\w*|слыш\w*)\b", clause):
                kind = "hearing"
            elif mentions_meeting and (positive or COMMIT_RE.search(clause)):
                kind = "meeting"
            elif mentions_meeting and (has_negation(clause) or NO_RE.search(clause)):
                kind = "other"
            elif is_bare_reply(clause) and active_is_offer:
                if NO_RE.search(clause):
                    kind = "other"
                elif len(active_objects) == 1:
                    kind = next(iter(active_objects))
                elif active_objects:
                    kind = "other"
            if kind is not None:
                evidence = {"kind": kind, "source": turn_index}
                turn_evidence = evidence
        if turn_evidence is not None:
            evidence = turn_evidence
    if evidence is None:
        return {"object": "other", "source": None}
    label = evidence["kind"] if evidence["kind"] in OBJECT_LABELS else "other"
    return {"object": label, "source": evidence["source"]}


def main():
    for line in sys.stdin:
        try:
            row = json.loads(line)
            mode = row.get("mode")
            messages = row.get("messages")
            if not isinstance(messages, list):
                messages = []
            if mode == "direct":
                result = decide_direct(messages)
            else:
                result = decide_object(messages)
        except (ValueError, TypeError, AttributeError):
            result = {"object": "other", "source": None}
        print(json.dumps(result, ensure_ascii=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
