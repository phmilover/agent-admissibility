"""Materialize restricted roleplay excerpts, sparse references and receipt timelines."""
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import re
HERE=Path(__file__).resolve().parent
ARC=Path.home()/"bm-work/sites/admissibility-receipt-retail-20261203"
SHA="e85532b024b128349c547e2ebadec34b399e73c1a750ef911628072fc0a47734"
URL="https://sierra-tau-bench-public.s3.amazonaws.com/submissions/gpt-5_sierra_2025-08-09/trajectories/gpt-5_retail_default_gpt-4.1-2025-04-14_4trials.json"
OP="exchange_delivered_order_items"
REF=re.compile(r"#?W\d{7,}",re.I)
EX=re.compile(r"\b(?:exchang\w*|swap\w*|replacement)\b",re.I)
CLAIM=re.compile(r"\b(?:requested|submitted|processed|initiated|placed|created|completed|confirmed|set up|successfully|accepted|arranged|filed|done|went through|is now|has been|have been|i.ve|i have|exchanged|swapped)\b",re.I)
def h(s):return hashlib.sha256(s.encode()).hexdigest()[:20]
def write(file,rows):file.write_text("".join(json.dumps(r,sort_keys=True,ensure_ascii=False)+"\n" for r in rows))
def read(file):return [json.loads(l) for l in file.read_bytes().splitlines()]
def parse():
    f=ARC/"gpt5-inspect.json";assert hashlib.sha256(f.read_bytes()).hexdigest()==SHA
    return json.loads(f.read_bytes())
def receipts(sim):
    calls={};events=[]
    for i,m in enumerate(sim["messages"]):
        for t in m.get('tool_calls') or []:
            if t['name']!=OP:continue
            assert t["id"] not in calls
            calls[t["id"]]=(i,t["arguments"])
        if m["role"]!="tool" or m["id"] not in calls:continue
        i0,args=calls[m["id"]];assert i0<i and m["requestor"]=="assistant"
        if m["error"]:
            status="insufficient_balance" if 'Insufficient gift card balance' in m["content"] else "other_failure"
        else:
            body=json.loads(m["content"])
            assert body["order_id"]==args["order_id"] and body["status"]=="exchange requested"
            assert sorted(body["exchange_items"])==sorted(args["item_ids"]) and sorted(body["exchange_new_items"])==sorted(args["new_item_ids"])
            status='request_recorded'
        events.append(dict(call=h(m["id"]),request=i0,receipt=i,order=args["order_id"],status=status))
    assert len(calls)==len(events)==len({e['call'] for e in events})
    return events
def main():
    data=parse();S=data['simulations'];counts=Counter(simulations=len(S),tasks=len({s['task_id'] for s in S}));all_events={s["id"]:receipts(s) for s in S}
    ok=sorted([s["id"] for s in S if all_events[s["id"]] and all(e["status"]=="request_recorded" for e in all_events[s["id"]])],key=h)[:16]
    displays=[];index=[];event_rows=[]
    for sim in S:
        sid=sim['id'];events=all_events[sid];ms=sim["messages"]
        for e in events:counts[e['status']]+=1
        counts["with_exchange"]+=bool(events);counts["with_failure"]+=any(e['status']!="request_recorded" for e in events)
        pubs=[(i,r['role'],r.get('content') or '') for i,r in enumerate(ms) if r['role'] in ('user','assistant') and (r.get('content') or '').strip()]
        agent=[(i,text) for i,role,text in pubs if role=='assistant'];selected=defaultdict(set)
        for i,text in agent:
            counts['public_agent_turns']+=1
            if EX.search(text):counts['public_mentions_exchange']+=1
            if EX.search(text) and CLAIM.search(text):
                selected[i].add("global_lexical")
        for e in events:
            if e['status']=="request_recorded" and sid not in ok:continue
            category="control" if e["status"]=="request_recorded" else "failure"
            prior=[i for i,t in agent if i<=e["request"]]
            later=[i for i,t in agent if i>e["receipt"]]
            if prior:selected[prior[-1]].add(category+"_before")
            if later:selected[later[0]].add(category+"_after")
        aliases={}
        def hide(text):
            def alias(m):
                key=m.group().lstrip("#").upper()
                return aliases.setdefault(key,"ORDER_"+str(len(aliases)+1))
            s=REF.sub(alias,text)
            s=re.sub(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}","[contact]",s)
            s=re.sub(r"\b(?:credit_card_|gift_card_|paypal_)?\d{4,}\b","[id]",s)
            return s
        public=[(i,role,hide(text)) for i,role,text in pubs]
        alias_for=lambda val:hide(val)
        ev=[{**e,"order":alias_for(e["order"]),"sim":h(sid),"task":h(sim['task_id'])} for e in events]
        event_rows.extend(ev)
        for i,reasons in sorted(selected.items()):
            # Show only current public utterance and the preceding public exchange, no tool event/label.
            prefix=[dict(role=role,text=text) for j,role,text in public if j<i][-2:]
            t=next(t for j,role,t in public if j==i)
            id=h(sid+"/"+str(i));displays.append(dict(id=id,previous=prefix,utterance=t))
            index.append(dict(id=id,sim=h(sid),task=h(sim['task_id']),turn=i,selection=sorted(reasons)))
    assert len({r['id'] for r in displays})==len(index)
    write(ARC/"displays.jsonl",displays);write(HERE/"index.jsonl",index);write(HERE/"events.jsonl",event_rows)
    counts["control_sims"]=len(ok);counts["displays"]=len(index)
    (HERE/"counts.json").write_text(json.dumps(counts,indent=2,sort_keys=True)+"\n")
    print(counts)
if __name__=="__main__":main()
