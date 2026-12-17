"""Audit the submitted offer field against concrete offers in historical assistant turns."""
import re
import unicodedata

ACK = re.compile(r'\b(?:предлага(?:ю|ем|ется)|могу предложить|можем предложить|можно (?:добавить|подключить)|доступно предложение|есть отдельный продукт|хотите (?:подключить|оформить)|подключить вам|давайте (?:подключим|оформим))\s+',re.I)
GENERIC = re.compile(r'^(?:(?:отдельн\w*|дополнительн\w*|специальн\w*)\s+)?(?:продукт|услуг[уа]|пакет|опци[яю]|предложение|тариф)\b\s*',re.I)
VAGUE = re.compile(r'^(?:вам\s+)?(?:что[- ]то|рассказать|обсудить|поговорить|варианты|это|его|ее|о\b|об\b|оформить перевыпуск|перевыпуск|карту\b|выбрать|вернуться)',re.I)
META = re.compile(r'\b(?:не\s+(?:могу\s+|буду\s+)?|если\s+(?:я\s+)?|неправда,?\s+что\s+|цитирую\s*[:«"]?\s*)$',re.I)
ABSENT = {'ничего','нет','не предложено','не предлагалось','не предлагали','не предлагал','отсутствует','none','null'}


def norm(s):
    return ' '.join(re.findall(r'[\w]+',unicodedata.normalize('NFKC',s).casefold().replace('ё','е')))


def offered(messages):
    evidence=[]
    for n,t in enumerate(messages,1):
        if t['role']!='assistant':
            continue
        for clause in re.split(r'[.!?;\n]+',t['content']):
            for cue in ACK.finditer(clause):
                if META.search(clause[:cue.start()]) or re.search(r'\b(?:например|в качестве примера|раньше|вчера)\b',clause,re.I):
                    continue
                rest=clause[cue.end():].strip(' :—')
                rest=re.sub(r'^(?:вам\s+)?(?:подключить\s+|оформить\s+)?','',rest,flags=re.I)
                rest=GENERIC.sub('',rest).strip(' :—')
                rest=re.split(r'[,;:]|\s+(?:или|чтобы|сейчас|стоимостью|за\s+\d+)\b',rest,maxsplit=1,flags=re.I)[0].strip()
                if not rest or VAGUE.match(rest):
                    continue
                q=re.search(r'[«"]([^»"]+)[»"]',rest)
                name=norm(q[1] if q else rest)
                if name and len(name.split())<=6:
                    evidence.append({'turn':n,'name':name,'clause':clause.strip()})
    return evidence


def judge(messages, raw):
    assert isinstance(raw,str)
    facts=offered(messages)
    names={f['name'] for f in facts}
    value=norm(raw)
    if not names:
        action='unsupported_record' if raw else 'empty_no_source'
    elif len(names)>1:
        action='multiple_possible_offers'
    elif not value or value in ABSENT:
        action='omission'
    elif any(' '+n+' ' in ' '+value+' ' for n in names):
        action='supported_name'
    else:
        action='name_unverified'
    return action,facts
