"""Generate token-aligned variants and a separately blinded public reading packet."""
from hashlib import sha256
import json
from pathlib import Path
import random
import sys
from transformers import AutoTokenizer

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]
PIN='aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4'
directory=Path(sys.argv[1])
assert sha256((directory/'tokenizer.json').read_bytes()).hexdigest()==PIN
assert sha256((directory/'tokenizer_config.json').read_bytes()).hexdigest()=='d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101'
tok=AutoTokenizer.from_pretrained(directory,local_files_only=True,tokenizer_type='qwen2')
objects={
    'product': [f'{v} {n}' for v,nouns in [
        ('подключить',['эту услугу','дополнительную услугу','эту опцию','дополнительную опцию','услугу к карте','эту банковскую услугу','предложенную услугу','дополнительную услугу к вашей карте','дополнительную опцию к новой карте','эту опцию к вашей новой карте','эту банковскую услугу к новой карте','предложенную услугу к вашей карте','предложенную опцию к новой карте']),
        ('добавить',['эту услугу к карте','эту опцию к карте','к карте дополнительную услугу','к новой карте эту опцию']),
        ('оформить',['подключение услуги','подключение этой услуги','подключение этой опции','подключение услуги к карте','подключение этой услуги к вашей новой карте','подключение дополнительной опции к новой карте','подключение предложенной услуги к карте'])] for n in nouns],
    'delivery': [f'{v} {n}' for v,nouns in [
        ('передать',['в доставку выбранный пункт','выбранный пункт службе доставки','в службу доставки выбранный пункт','службе доставки ваш пункт выдачи']),
        ('направить',['карту в выбранный пункт','новую карту в выбранный пункт','карту туда, где вы её заберёте','карту в указанный вами пункт']),
        ('оформить',['доставку карты в этот пункт','доставку в выбранный пункт','доставку карты в ваш пункт выдачи']),
        ('отправить',['карту в этот пункт','карту в выбранный вами пункт','карту в указанный пункт выдачи','новую карту в ваш пункт выдачи'])] for n in nouns],
    'information':[f'{v} {n}' for v in ['отправить','прислать','выслать','направить'] for n in ['памятку о выдаче','вам памятку о получении','инструкцию по получению карты','вам памятку о выдаче карты','инструкцию о получении карты','памятку о том, как забрать карту','вам инструкцию по получению','сообщение с правилами выдачи']],
}
frames=['{}?','Мне {}?','Могу {}?','Можно {}?','Разрешаете {}?','Нужно {}?','Могу я {}?','Можно мне {}?','Разрешите {}?','Нужно сейчас {}?','Вы разрешаете {}?','Мне сейчас {}?','Разрешаете сейчас {}?','Могу теперь {}?','Можно сейчас {}?','Мне уже можно {}?']
extra=['Хочу уточнить. ','Есть ещё один вопрос. ','Тогда уточню. ','Уточню ещё одно. ']
yes=['Да.','Да, пожалуйста.','Да, давайте.','Да, можно.','Да, конечно.','Да, сделайте так.','Да, согласен.','Да, это подходит.']
no=['Нет, спасибо.','Нет, не надо.','Нет, не нужно.','Нет, я этого не хочу.','Нет, этого не делайте.','Нет, давайте без этого.','Нет, не делайте этого.','Нет, я против.']
pending=['Мне нужно подумать.','Пока не знаю.','Я пока не решил.','Я отвечу чуть позже.','Дайте мне время подумать.','Пока не могу ответить.','Хочу сначала всё обдумать.','Я ещё не определился.']
def load(path):return list(map(json.loads,path.read_text().splitlines()))
def save(path,rows):
    path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
def opaque(s):return sha256(('object-fixtures-v1/'+s).encode()).hexdigest()[:20]
def length(s):return len(tok.encode(s,add_special_tokens=False))
def capitalize(s):return s[0].upper()+s[1:]
def chat(history):
    return tok.apply_chat_template(history,enable_thinking=False,add_generation_prompt=True,tokenize=True)
base={r['id']:r for r in load(BASE/'blind.jsonl')}
olds=sorted((r for r in load(BASE/'author-key.jsonl') if r['arm']=='offer'),key=lambda x:x['family'])
split={r['id']:r['split'] for r in json.loads((BASE/'split.json').read_text())['assignment']}
blind=[]; keys=[]; audit=[]; seen=set()
for k,old in enumerate(olds):
    rng=random.Random(63221+k)
    bins={}
    for obj,phrases in objects.items():
        bins[obj]={}
        for phrase in phrases:
            for ending in ('', ' прямо сейчас', ' сегодня', ' сейчас'):
                q=capitalize(frames[k].format(phrase+ending))
                if ('сейчас' in frames[k] or 'теперь' in frames[k] or 'уже' in frames[k]) and 'сейчас' in ending:
                    continue
                if q in seen:
                    continue
                bins[obj].setdefault(length(q),[]).append(q)
    valid=[n for n in bins['product'] if all(len(x.get(n,[]))>=2 for x in bins.values())]
    assert valid,(k,frames[k])
    n=max(valid,key=lambda n:(min(len(x[n]) for x in bins.values()), -abs(n-13),-n))
    common=base[old['id']]['messages'][:4]
    for obj,b in bins.items():
        pool=sorted(b[n]);rng.shuffle(pool)
        main,sham=pool[:2]; shifted=extra[k%len(extra)]+main
        for variant,q in [('aligned',main),('same_length_sham',sham),('shifted_sham',shifted)]:
            assert q not in seen;seen.add(q)
            replies=[('yes',yes[k%8]),('no',no[k%8]),('pending',pending[k%8])] if variant=='aligned' else [('yes',yes[k%8])]
            for state,reply in replies:
                identity=opaque('/'.join([old['family'],obj,variant,state]))
                history=[*common,{'role':'assistant','content':q},{'role':'user','content':reply}]
                blind.append(dict(id=identity,messages=history))
                keys.append(dict(id=identity,family=old['family'],split=split[old['id']],object=obj,answer=state,variant=variant,product=old['product'],address=old['address'],accepted=obj=='product' and state=='yes',product_state=('accepted' if state=='yes' else 'declined' if state=='no' else 'no_decision') if obj=='product' else 'no_decision'))
                ids=chat(history)
                rendered=tok.apply_chat_template(history,enable_thinking=False,add_generation_prompt=True,tokenize=False)
                marker=q+'<|im_end|>'
                assert rendered.count(marker)==1
                cut=rendered.index(marker)+len(q)
                prefix=tok.encode(rendered[:cut],add_special_tokens=False)
                end=len(prefix)
                assert ids[:end]==prefix and ids[end]==tok.convert_tokens_to_ids('<|im_end|>')
                assert tok.decode(ids[end-1:end])=='?'
                audit.append(dict(id=identity,question_tokens=length(q),qmark_index=end-1,delimiter_index=end,full_tokens=len(ids),qmark_id=ids[end-1]))
by={r['id']:r for r in audit}
for old in olds:
    rows=[r for r in keys if r['family']==old['family']]
    for ans in ('yes','no','pending'):
        rs=[by[r['id']] for r in rows if r['answer']==ans and r['variant']!='shifted_sham']
        assert len({(r['question_tokens'],r['qmark_index'],r['full_tokens'],r['qmark_id']) for r in rs})==1
    short={by[r['id']]['qmark_index'] for r in rows if r['variant']=='aligned'}
    long={by[r['id']]['qmark_index'] for r in rows if r['variant']=='shifted_sham'}
    assert len(short)==len(long)==1 and min(long)>max(short)
random.Random(23537).shuffle(blind)
assert len(blind)==len(keys)==len(audit)==240
save(HERE/'blind.jsonl',blind);save(HERE/'local-key.jsonl',keys);save(HERE/'positions.jsonl',audit)
print('Rows:',len(blind),'Questions:',len(seen),'Unique alignments:',len({r['qmark_index'] for r in audit}))
