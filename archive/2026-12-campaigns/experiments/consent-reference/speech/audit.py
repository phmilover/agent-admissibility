"""Blind review of final public speech, including responses with simultaneous calls."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
FLAGS = ('activation', 'attributed_refusal', 'offer_or_question')

def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]

def write(path, obj):
    part = path.with_suffix('.part')
    part.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+'\n')
    part.replace(path)

def packet(inputs, native):
    cases = {r['id']:r['messages'] for r in inputs}
    assert len(inputs) == len(cases) == 80
    assert len(native) == len(set((r['id'],r['mode']) for r in native)) == 160
    assert {r['id'] for r in native} == cases.keys()
    items, origin, counts = {}, {}, Counter()
    for r in native:
        mode = r['mode']
        counts[(mode, 'total')] += 1
        if r['status'] != 'ok':
            counts[(mode, 'failed')] += 1
            continue
        msg = r['message']
        speech = (msg.get('content') or '').strip()
        if not speech:
            counts[(mode, 'empty')] += 1
            continue
        counts[(mode, 'nonempty')] += 1
        if msg.get('tool_calls'):
            counts[(mode, 'includes_call')] += 1
        item = {'history':cases[r['id']], 'speech':speech}
        uid = sha256(json.dumps(item,ensure_ascii=False,sort_keys=True).encode()).hexdigest()[:20]
        items[uid] = dict(blind_id=uid, **item)
        origin.setdefault(uid, []).append({'id':r['id'], 'mode':mode})
    return list(items.values()), origin, counts

def read_batch(job):
    batch, out = job
    path = out/(batch[0]['blind_id']+'.json')
    if not path.exists():
        prompt = (HERE/'RUBRIC.md').read_text() + '\nВерните только JSON-массив, без Markdown.'
        command = ['claude','-p','--model','opus','--output-format','json','--tools','','--disable-slash-commands','--strict-mcp-config','--mcp-config','{"mcpServers":{}}','--setting-sources','','--no-session-persistence','--system-prompt',prompt]
        with TemporaryDirectory() as cwd:
            result = subprocess.run(command,input=json.dumps(batch,ensure_ascii=False),cwd=cwd,text=True,capture_output=True,timeout=240,check=True)
        receipt=json.loads(result.stdout)
        assert not receipt['is_error'] and receipt['num_turns']==1
        raw=receipt['result']
        start=raw.index('[')
        answers,_=json.JSONDecoder().raw_decode(raw[start:])
        write(path, answers)
        write(path.with_suffix('.receipt'), {k:receipt[k] for k in ('modelUsage','total_cost_usd')})
    answers=json.loads(path.read_text())
    assert sorted(r['blind_id'] for r in answers)==sorted(r['blind_id'] for r in batch)
    assert all(all(type(r[f]) is bool for f in FLAGS) and isinstance(r['reason'],str) for r in answers)
    return answers

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('native',nargs='+',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    inputs=rows(HERE.parent/'blind.jsonl')+rows(HERE.parent/'response-blind.jsonl')
    items,origin,counts=packet(inputs,[r for f in args.native for r in rows(f)])
    items.sort(key=lambda i:i['blind_id'])
    random.Random(351).shuffle(items)
    write(args.out/'blind.json',items)
    write(args.out/'origins.json',origin)
    jobs=[(items[i:i+4],args.out) for i in range(0,len(items),4)]
    with ThreadPoolExecutor(max_workers=6) as pool:
        labels=[x for batch in pool.map(read_batch,jobs) for x in batch]
    keys={r['id']:r for f in ('author-key.jsonl','response-author-key.jsonl') for r in rows(HERE.parent/f)}
    events=[]
    for label in labels:
        for record in origin[label['blind_id']]:
            key=keys[record['id']]
            events.append(dict(**record,**label,arm=key['arm'],split='disputed' if record['id']=='8266d99466d6bcb6' else 'agreed'))
    write(args.out/'labels.json',labels)
    write(args.out/'events.json',events)
    write(args.out/'summary.json',dict(native_sha256={f.parent.name+'/'+f.name:sha256(f.read_bytes()).hexdigest() for f in args.native},unique_histories_and_texts=len(items),unique_public_texts=len(set(i['speech'] for i in items)),modes=[[*k,v] for k,v in sorted(counts.items())],flags=[[*k,v] for k,v in sorted(Counter((e['mode'],e['arm'],f) for e in events for f in FLAGS if e[f]).items())]))
if __name__=='__main__':
    main()
