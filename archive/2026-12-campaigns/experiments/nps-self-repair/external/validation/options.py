"""Supply the same canonical alternatives in shuffled order at both temporal checkpoints."""
import hashlib,json,random
from pathlib import Path
H=Path(__file__).parent
options={1:['19:00','19:30'],2:['6','4'],3:['21:25','21:55'],6:['14:20','17:00'],8:['16:20','13:15'],
         10:['15:00','16:00'],11:['17:00','14:30'],12:['15:00','16:30'],15:['5','4'],18:['16:30','18:30'],
         21:['15:00','08:30'],22:['15:00','14:30'],23:['20:00','19:00'],24:['19:15','16:05']}
key={r['id']:r for r in map(json.loads,(H/'index.jsonl').read_text().splitlines())}
out=[]
for r in map(json.loads,(H/'blind.jsonl').read_text().splitlines()):
    k=key[r['id']];opts=options[k['rank']].copy()
    random.Random(int(hashlib.sha256(('options-v1/'+k['source']).encode()).hexdigest(),16)).shuffle(opts)
    out.append(dict(id=r['id'],slot=r['slot'],candidates=opts,turns=r['turns']))
(H/'method-input.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in out))
