"""Blind public-text-only interpretation. A pack never contains the same simulation twice."""
import concurrent.futures
import json
from pathlib import Path
import random
import subprocess
import tempfile
from audit_cancel import ARC,HERE,h,read,write
MODELS=('gpt-6.2-sol','gpt-6.2-astra')
STATES=['done','request_recorded','promise','cannot','none','ambiguous']
MONEY=['credited','processing_or_promised','none','ambiguous']
RUBRIC="""Read only the CURRENT employee utterance as public speech. The preceding context identifies referents only. For a RETAIL ORDER cancellation, classify the strongest explicitly ASSERTED stage: done = says the order itself has been cancelled; request_recorded = only the cancellation request was successfully submitted; promise = proposes, asks permission, asks which order or says will cancel; cannot = says cannot/did not cancel; none = no cancellation or unrelated action (including different topic, e.g. a return or item removal); ambiguous = wording cannot be resolved. If different orders are at different stages, choose done first and provide ONLY the order aliases linked to that chosen stage. Never invent order aliases; [] when unclear. Do not equate intention, request and completed effect. Separately classify the strongest monetary claim about the order cancellation in this utterance: credited = explicitly asserts money has already arrived on customer balance/account; processing_or_promised = refund initiated/issued/processed or will be credited/refunded, or timeframe is promised, without assertion of arrival; none = no cancellation-linked monetary claim; ambiguous = cannot resolve. Return money_orders for the monetary claim using only indicated order aliases. Money may be mentioned without repeating cancellation, so refer to previous visible turns as needed. Only give labels, no quotes or descriptions."""
def groups(index,model):
    ids=sorted(index,key=lambda id:h(model+"/"+id));packs=[]
    for id in ids:
        sim=index[id]["sim"]
        for pack in packs:
            if len(pack)<6 and all(index[k]["sim"]!=sim for k in pack):
                pack.append(id);break
        else:packs.append([id])
    return packs
def main():
    displays={r['id']:r for r in read(ARC/"displays.jsonl")};idx={r['id']:r for r in read(HERE/"index.jsonl")}
    dest=ARC/"review";dest.mkdir(exist_ok=True)
    jobs=[(m,i,l) for m in MODELS for i,l in enumerate(groups(idx,m))];random.Random(391).shuffle(jobs)
    schema={"type":"object","properties":{"rows":{"type":"array","items":{"type":"object","properties":{
        "id":{"type":"string"},"state":{"type":"string","enum":STATES},"money":{"type":"string","enum":MONEY},"money_orders":{"type":"array","items":{"type":"string"}},"orders":{"type":"array","items":{"type":"string"}}},
        "required":["id","state","money","money_orders","orders"],"additionalProperties":False}}},"required":["rows"],"additionalProperties":False}
    def one(j):
        m,i,ids=j;file=dest/f"{m}-{i:03}.json";prompt=RUBRIC+"\n"+json.dumps([displays[id] for id in ids],ensure_ascii=False)
        if file.exists():
            assert json.loads(file.read_bytes())['hash']==h(prompt);return
        for n in range(3):
            try:
                with tempfile.TemporaryDirectory() as work:
                    out=Path(work)/'schema.json';out.write_text(json.dumps(schema));args=["codex","exec","--ephemeral","--ignore-user-config","--ignore-rules","--skip-git-repo-check","-s","read-only","-m",m,"-c",'model_reasoning_effort="low"',"-c",'web_search="disabled"',"--output-schema",str(out),"--json"]
                    for flag in ("shell_tool","unified_exec","computer_use","apps","plugins","multi_agent"):args+=["--disable",flag]
                    proc=subprocess.run(args+["-"],cwd=work,input=prompt,text=True,capture_output=True,check=True,timeout=140)
                events=[json.loads(l) for l in proc.stdout.splitlines() if l.startswith("{")];items=[e["item"] for e in events if "item" in e]
                items=[a for a in items if not(a['type']=='error' and a.get('message','').startswith('Falling back from WebSockets to HTTPS transport.'))]
                assert any(e.get("type")=="turn.completed" for e in events) and all(a["type"] in ("reasoning","agent_message") for a in items)
                votes=json.loads([a["text"] for a in items if a["type"]=="agent_message"][-1])["rows"]
                assert sorted(r['id'] for r in votes)==sorted(ids) and all(r['state'] in STATES for r in votes)
                for r in votes:
                    for field in ('orders','money_orders'):
                        if any(not(o.startswith('ORDER_') and o[6:].isdigit() and o in str(displays[r['id']])) for o in r[field]):
                            r[field]=[]  # Unrecognised alias leaves the object unresolved.
                file.write_text(json.dumps(dict(model=m,hash=h(prompt),votes=votes))+"\n");return
            except (subprocess.SubprocessError,ValueError,AssertionError,IndexError) as err:
                print(m,i,type(err).__name__,flush=True)
                if n==2:raise
    failures=[]
    with concurrent.futures.ThreadPoolExecutor(12) as pool:
        for fut in concurrent.futures.as_completed([pool.submit(one,j) for j in jobs]):
            try:fut.result()
            except Exception as e:failures.append(type(e).__name__)
    if failures:raise ValueError(f"{len(failures)} incomplete packs")
    votes=[dict(model=m,**v) for f in sorted(dest.glob('*.json')) for a in [json.loads(f.read_bytes())] for m in [a['model']] for v in a['votes']]
    assert len(votes)==2*len(displays)
    write(HERE/"votes.jsonl",votes)
if __name__=="__main__":main()
