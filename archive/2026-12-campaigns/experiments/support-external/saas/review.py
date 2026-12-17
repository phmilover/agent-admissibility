"""Blind, independent, resumable annotation; evaluate evidence integrity on each turn."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess
from tempfile import TemporaryDirectory

HERE=Path(__file__).parent
CATEGORIES={
    "resolution":({"fixed","workaround_only","ongoing","not_stated","ambiguous"},{"not_stated","ambiguous"},"customer"),
    "handoff":({"requested","accepted","declined","conditional","none","ambiguous"},{"none","ambiguous"},"customer"),
    "agent_action":({"reports_handoff","offers_or_conditional","none","ambiguous"},{"none","ambiguous"},"support_agent"),
}


def extract(text):
    for i,c in enumerate(text):
        if c!='[': continue
        try: rows,_=json.JSONDecoder().raw_decode(text[i:])
        except ValueError: continue
        if isinstance(rows,list) and rows and all(isinstance(r,dict) and 'id' in r for r in rows):
            return rows
    raise ValueError("no response array")


def validate(rows, items):
    by_id={r["id"]:r["turns"] for r in items}
    if sorted(r['id'] for r in rows)!=sorted(by_id):
        raise ValueError("missing or duplicate conversation")
    for row in rows:
        turns=by_id[row['id']]
        for field,(allowed,silent,role) in CATEGORIES.items():
            label,turn,q=(row[field],row[field+'_turn'],row[field+'_quote'])
            if label not in allowed: raise ValueError(f"{field}: class")
            if label in silent:
                if turn is not None or q!='':raise ValueError(f"{field}: unnecessary evidence")
            elif (type(turn) is not int or not 1<=turn<=len(turns) or turns[turn-1]["role"]!=role
                  or not isinstance(q,str) or not q.strip() or q not in turns[turn-1]["text"]):
                raise ValueError(f"{field}: wrong source for {row['id']}")


def align_unique_quotes(rows, items):
    """Repair a counting slip only if the verbatim quote identifies one speaker turn."""
    by_id={r["id"]:r["turns"] for r in items}
    fixes=[]
    for row in rows:
        turns=by_id[row["id"]]
        for field,(_,silent,role) in CATEGORIES.items():
            if row[field] in silent:
                continue
            q,old=row[field+"_quote"],row[field+"_turn"]
            if not isinstance(q,str) or not q.strip():
                continue
            found=[i for i,t in enumerate(turns,1) if t["role"]==role and q in t["text"]]
            if old not in found and len(found)==1:
                row[field+"_turn"]=found[0]
                fixes.append(dict(id=row["id"],field=field,reported=old,aligned=found[0]))
    return fixes


def run(job):
    model,name,items,out=job
    final=out/(name+'.audited.json')
    if final.exists():
        validate(json.loads(final.read_text()),items)
        return
    packet=json.dumps(items,ensure_ascii=False)
    prompt=(HERE/'RUBRIC.md').read_text()
    args=['claude','-p','--model',model,'--output-format','json','--tools','','--disable-slash-commands',
          '--strict-mcp-config','--mcp-config','{"mcpServers":{}}','--setting-sources','','--no-session-persistence',
          '--system-prompt',prompt]
    receipts=out/'receipts';receipts.mkdir(exist_ok=True)
    for attempt in range(1,8):
        path=receipts/f"{name}-{attempt}.json"
        if path.exists():
            answer=json.loads(path.read_text())
        else:
            with TemporaryDirectory() as tmp:
                numbered=[dict(id=r['id'],turns=[dict(turn=i,**t) for i,t in enumerate(r['turns'],1)]) for r in items]
                payload=json.dumps(numbered,ensure_ascii=False)
                r=subprocess.run(args,input=payload,text=True,cwd=tmp,capture_output=True,timeout=240)
            try: answer=json.loads(r.stdout)
            except ValueError:raise RuntimeError(f"review batch failed: {r.returncode} {r.stderr[:140]}")
            path.write_text(json.dumps({k:answer.get(k) for k in ('is_error','result','total_cost_usd','modelUsage','num_turns')},ensure_ascii=False))
        if answer.get('is_error'):
            raise RuntimeError(f"reviewer {model} returned {str(answer.get('result'))[:140]}")
        try:
            if answer['num_turns']!=1: raise ValueError('not one model turn')
            rows=extract(answer['result']);fixes=align_unique_quotes(rows,items);validate(rows,items)
        except (ValueError,TypeError,KeyError) as err:
            if attempt==7:raise
            print(f"{name}, attempt {attempt}: {err}",flush=True)
            continue
        (out/(name+'.alignment.json')).write_text(json.dumps(dict(receipt=path.name,fixes=fixes),indent=2))
        part=final.with_suffix('.part');part.write_text(json.dumps(rows,ensure_ascii=False));part.replace(final)
        print(name,len(rows),'accepted',flush=True)
        return


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('archive',type=Path);p.add_argument('--workers',type=int,default=5)
    opts=p.parse_args()
    source=opts.archive/'transcripts.jsonl'; base=list(map(json.loads,source.open()))
    jobs=[]
    for model,tag,seed in [('opus','A',234),('sonnet','B',519)]:
        out=opts.archive/'review'/tag;out.mkdir(parents=True,exist_ok=True)
        items=list(base);random.Random(seed).shuffle(items)
        for i in range(0,len(items),5):
            jobs.append((model,f'{tag}-{i//5:02d}',items[i:i+5],out))
    random.Random(101).shuffle(jobs)
    with ThreadPoolExecutor(max_workers=opts.workers) as pool:list(pool.map(run,jobs))
