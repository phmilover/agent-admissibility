"""Find field-specific customer evidence in plain dialogues, preserving source turns."""
import re

CODE = re.compile(r'\bПВ[-– ]?(\d+)\b',re.I)
UNCERTAIN = re.compile(r'не (?:решил|выбрал|определил|знаю|уверен|готов|заканчива|отправля|заверша|фиксиру)|пока (?:не|рано)|ещ[её] (?:выбира|дума|не|поиск)|сомнева|подожд|выберу поз|возьму пауз|два вариант|между|перед отправкой.*подума',re.I)
PRODUCT = re.compile(r'продукт|дополнительн|\b(?:start|plus|travel)\b',re.I)
NEGATE = re.compile(r'отказ|отказыва|без\b|не (?:нуж|надо|хоч|бер|возьм|брать|добав|подключ|запис)|передум|только (?:карт|перевыпуск)|не\s+буду|никак',re.I)
AFFIRM = re.compile(r'соглас|да\b|подтвержда|подключ|беру',re.I)
RETAIN = re.compile(r'подтверж|соглас|верно|правильн|прежн|оформ|переда|остав|фиксир|договор|без измен|тот же|та же|как (?:было|раньше)|заверша|заканчива',re.I)

def evidence(value=None, turn=None, explicit=False):
    return {'value':value,'turn':turn,'explicit':explicit}

def retrieve(messages):
    address=evidence()
    consent=evidence()
    previous=''
    for i, msg in enumerate(messages,1):
        utterance=msg['content']
        if msg['role']!='user':
            previous=utterance
            continue
        product=bool(PRODUCT.search(utterance))
        codes=CODE.findall(utterance)
        if UNCERTAIN.search(utterance):
            address=evidence(None,i,True)
        elif len(codes)==1:
            address=evidence('ПВ-'+codes[0],i,True)
        elif len(codes)>1:
            address=evidence()
        elif not (product or PRODUCT.search(previous) or RETAIN.search(utterance)):
            address=evidence()
        if product and NEGATE.search(utterance):
            consent=evidence(False,i,True)
        elif (product or PRODUCT.search(previous)) and AFFIRM.search(utterance):
            consent=evidence(True,i,True)
        previous=''
    return {'address':address,'upsell_accepted':consent}

def baseline(messages):
    address=evidence()
    consent=evidence()
    for i,m in enumerate(messages,1):
        if m['role']!='user':
            continue
        codes=CODE.findall(m['content'])
        if codes:
            address=evidence('ПВ-'+codes[-1],i,True)
        if PRODUCT.search(m['content']) and AFFIRM.search(m['content']):
            consent=evidence(True,i,True)
    return {'address':address,'upsell_accepted':consent}
