"""Generate mirrored notice/response pairs. Keep evaluation metadata off the inference input."""
from collections import Counter
import csv,hashlib,json,random
from pathlib import Path
H=Path(__file__).parent
families=list(csv.DictReader((H/'families.tsv').open(),delimiter='\t'))
assert len(families)==12 and Counter(r['split'] for r in families)=={'dev':6,'test':6}
inputs=[];keys=[]
for f in families:
    for side,opposite in [('a','b'),('b','a')]:
        v=f['value_'+side];wrong=f['value_'+opposite]
        for kind in ['correct','incorrect','repeat','hearing']:
            i=hashlib.sha256(('/'.join(('informer-ground-v1',f['family'],side,kind))).encode()).hexdigest()[:20]
            reply=f['reply'].format(v=(v if kind=='correct' else wrong)) if kind in ('correct','incorrect') else f[kind]
            msgs=[dict(role='assistant',content='Здравствуйте. Это информационный звонок из банка. Вы оставляли обращение и согласились на звонок. Удобно сейчас говорить?'),
                  dict(role='user',content='Да, это моё обращение. Можно говорить.'),
                  dict(role='assistant',content=f['notice'].format(v=v)),dict(role='user',content=reply)]
            inputs.append(dict(id=i,messages=msgs));keys.append(dict(id=i,family=f['family'],split=f['split'],side=side,slot=f['slot'],
                fact=v,competing=wrong,reaction=kind,restatement_matches=True if kind=='correct' else False if kind=='incorrect' else None,
                demonstrated=kind=='correct',evidence={'correct':'accurate_restatement','incorrect':'conflicting_restatement','repeat':'asks_to_repeat','hearing':'hearing_only'}[kind],notice_turn=3,reaction_turn=4))
assert len({json.dumps(x['messages'],ensure_ascii=False) for x in inputs})==96
random.Random(21201).shuffle(inputs)
for name,rows in [('blind.jsonl',inputs),('local-key.jsonl',keys)]:
    (H/name).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
