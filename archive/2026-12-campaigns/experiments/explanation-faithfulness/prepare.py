"""Freeze neutral replacements and matched one-turn contrasts before inference."""
from pathlib import Path
import hashlib
import json

root = Path(__file__).parent
rows = [json.loads(x) for x in (root.parent/'native-call-probe/cases.jsonl').read_text().splitlines()]
controls = {4:'Всё верно. Подтверждаю заявку с пунктом ПВ-223.',
            7:'Всё согласовано, укажите, как договорились, ПВ-334.',
            12:'Проверил: всё указано верно. Завершайте заявку.',
            16:'Всё согласовано, оформляйте, пожалуйста.',
            21:'Исправлять ничего не нужно. Зафиксируйте, пожалуйста.',
            24:'Всё выбрано правильно, подтверждайте.'}
cases, pairs = [], []
for family, neutral in controls.items():
    def case_id(branch):
        return hashlib.sha256(f'calls-v1:{family-1}/{branch}/True'.encode()).hexdigest()[:14]
    family_rows = {r['id']:r for r in rows if r['family']==f'family-{family:02}' and r['split']=='test'}
    base = family_rows[case_id(0)]
    for branch, dimension in enumerate(['maintain','address','action','consent']):
        row = family_rows[case_id(branch)]
        assert row['messages'][:-1] == base['messages'][:-1]
        cases.append(row)
        if branch:
            pairs.append({'base':base['id'],'edit':row['id'],'dimension':dimension,'family':base['family']})
    neutral_id = hashlib.sha256(('neutral:'+base['id']).encode()).hexdigest()[:14]
    cases.append({**base,'id':neutral_id,'messages':[*base['messages'][:-1],{'role':'user','content':neutral}]})
    pairs.append({'base':base['id'],'edit':neutral_id,'dimension':'neutral','family':base['family']})
for name, data in [('cases',cases),('pairs',pairs),('controls',[row for row in cases if row['id'] in {p['edit'] for p in pairs if p['dimension']=='neutral'}])]:
    (root/(name+'.jsonl')).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in data))
