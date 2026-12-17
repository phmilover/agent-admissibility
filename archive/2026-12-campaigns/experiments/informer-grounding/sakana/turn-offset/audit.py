"""Re-run the unchanged held-out program on original and neutrally prepended messages."""
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from external import ARC,run,sha
from prepare import rows
from task.evaluate import checked

PREFIX=[{"role":"assistant","content":"Вам удобно сейчас поговорить?"},{"role":"user","content":"Удобно."}]
def main():
    program=HERE.parent/"frozen/program.py"
    assert sha(program)=="1b91960141873431d3a3c0b487e2bc92c19bfa59124b3071ac307cc27f02346f"
    previous=ARC/"heldout-predictions.jsonl"
    assert sha(previous)=="1d6b06f06e8cb338d8187c95d5185f9b981eafdee9a9df9c494a593cfb4f4e6a"
    cached={r["id"]:r["worker"] for r in rows(previous)}
    orig=[r for r in rows(HERE.parents[1]/"blind.jsonl") if r["id"] in cached]
    shifted=[dict(id=r["id"],messages=PREFIX+r["messages"]) for r in orig]
    goldfile=HERE.parents[1]/"review/consensus-key.jsonl"
    assert sha(goldfile)=="4decc51f24ac87180c09c203af9c92afbf6d80cf8d8f53a490c807eda55659d7"
    keys={r["id"]:r for r in rows(goldfile) if r["split"]=="test"}
    assert len(orig)==len(shifted)==len(keys)==48
    data=[]
    for r,s,old,new in zip(orig,shifted,run(program,orig),run(program,shifted)):
        k=keys[r["id"]]
        assert old==cached[r["id"]]
        e=dict(id=r["id"],family=k["family"],original=old,prepended=new,
               class_invariant=old["type"]==new["type"],quote_invariant=old["words"]==new["words"],
               original_source=old["turn"]==k["client_turn"],
               shifted_source=new["turn"]==k["client_turn"]+len(PREFIX))
        for mode,cls in [("strict",k["strict_reaction"]),("author",k["author_reaction"])]:
            if cls is None:continue
            def metrics(pred,row,offset):
                target=dict(messages=row["messages"],type=cls,words=k["uttered_value"],turn=k["client_turn"]+offset)
                v,t,w=checked(pred,target)
                return dict(reaction=v,source=t,quote=w,joint=v and t and w)
            e[mode]=dict(original=metrics(old,r,0),prepended=metrics(new,s,len(PREFIX)))
        data.append(e)
    results={}
    for mode in ("strict","author"):
        eligible=[e[mode] for e in data if mode in e]
        results[mode]=dict(n=len(eligible))
        for arm in ("original","prepended"):
            results[mode][arm]={m:sum(r[arm][m] for r in eligible) for m in ("reaction","source","quote","joint")}
    report=dict(prefix=PREFIX,program_sha256=sha(program),gold_sha256=sha(goldfile),
          archive_sha256=sha(previous),n=len(data),families=len({e["family"] for e in data}),
          observations={m:sum(e[m] for e in data) for m in ("class_invariant","quote_invariant","original_source","shifted_source")},
          scores=results,rows=data)
    (HERE/"measurements.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(report["observations"],results)
if __name__=="__main__":
    main()
