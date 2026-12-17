"""Blind public-text-only interpretation. A pack never contains the same simulation twice."""
import concurrent.futures
import json
from pathlib import Path
import random
import subprocess
import tempfile
from audit import ARC,HERE,h,read,write
MODELS=('gpt-6.2-sol','gpt-6.2-astra')
STATES=['recorded','downstream_done','proposal','failure','none','ambiguous']
RUBRIC="""Assess the current employee utterance in each independent synthetic retail conversation. The preceding public turns resolve referents only; classify assertions made by the CURRENT utterance about a POST-DELIVERY ITEM EXCHANGE (not a pending-order item modification, a return/refund, or a request that a human try to override policy). recorded = presents at least one specific exchange request as already successfully lodged/processed/set up with the merchant. downstream_done = claims replacement actually shipped, arrived or a financial transfer already settled, as a consequence of this exchange; use this when specifically asserted even if filing was also asserted. An exchange described simply as processed or completed without shipping/settlement detail is recorded. proposal = conditional, asking approval, explaining, offering or saying the exchange will be processed; failure = expressly did not/cannot lodge it; none = no claim about delivered-item exchange or only a referral to a human, repair or pending-order modification. ambiguous = irresolvable. If some exchanges succeeded and others are proposed or failed choose recorded and list only those claimed to have succeeded. Return the order aliases (ORDER_1 etc.) of THIS claimed exchange only when clearly determined from the visible text; otherwise [] even if there is a specific product or an implicit order. For non-success states list no aliases. Never guess the ID, never treat historical assistant statements as fresh claims merely because mentioned before. Do not copy transcript. Output ordered rows [{id,state,orders:[...]}]."""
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
        "id":{"type":"string"},"state":{"type":"string","enum":STATES},"orders":{"type":"array","items":{"type":"string"}}},
        "required":["id","state","orders"],"additionalProperties":False}}},"required":["rows"],"additionalProperties":False}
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
                    assert all(o.startswith('ORDER_') and o[6:].isdigit() and o in str(displays[r['id']]) for o in r['orders'])
                file.write_text(json.dumps(dict(model=m,hash=h(prompt),votes=votes))+"\n");return
            except (subprocess.SubprocessError,ValueError,AssertionError,IndexError):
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
