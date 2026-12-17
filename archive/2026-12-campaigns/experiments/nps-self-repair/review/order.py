"""Find numeric mentions in customer text, then locate the independently agreed score."""
from collections import Counter
import json,re
from pathlib import Path
H=Path(__file__).parent
words='ноль один два три четыре пять шесть семь восемь девять десять'.split()
terms=[*words,'10',*map(str,range(10))]
expr=re.compile(r'\b(?:'+'|'.join(terms)+r')\b',re.I)
data={r['id']:r for r in map(json.loads,(H.parent/'blind.jsonl').read_text().splitlines())}
judged=list(map(json.loads,(H/'judgments.jsonl').read_text().splitlines()))
records=[];totals=Counter()
for r in judged:
    vals=[m.group().lower() for turn in data[r['id']]['messages'] if turn['role']=='user' for m in expr.finditer(turn['content'])]
    numerals=[int(v) if v.isdigit() else words.index(v) for v in vals]
    assert len(numerals) in [1,2] and len(set(numerals))==len(numerals)
    a,b=(r[m]['score'] for m in ['sol','astra'])
    assert a==b and a in numerals
    pos=numerals.index(a)+1; totals[f'{len(vals)}_mentions_choose_{pos}']+=1
    records.append(dict(id=r['id'],mentions=numerals,final_position=pos))
(H/'order.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
print(totals)
