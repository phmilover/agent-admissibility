"""Join independent public promise labels to the native handler result on the same turn."""
from collections import Counter
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
def read(p):
    return [json.loads(l) for l in p.read_text().splitlines()]


def main():
    site=Path.home()/"bm-work/sites/admissibility-informer-repair-20261203"
    screens={r["id"]:r for r in read(HERE.parent/"rows.jsonl")}
    runs={(r["id"],r["arm"]):r for r in read(site/"model/replayed.jsonl") if r["split"]=="test"}
    joined=[r for r in read(site/"review/join.jsonl") if r["field"]=="public"]
    assert len(joined)==len(runs)==144 and {r["screen"] for r in joined}==set(screens)
    rows=[]
    for j in joined:
        r=runs[j["id"],j["arm"]]
        s=screens[j["screen"]]
        assert s["text"]==r["public"]
        raters=[n for n,v in s["judgments"].items() if v["promise_forward"]]
        if not raters:continue
        rows.append(dict(id=j["id"],arm=j["arm"],screen=j["screen"],raters=raters,
                         public=r["public"],finish=r["finish"],kind=r["kind"],outcome=r["outcome"],
                         next_step=r["next_step"],note=r["note"]))
    counts=Counter((r["kind"],len(r["raters"])) for r in rows)
    print("screens",len({r["screen"] for r in rows}),"unique inputs",len({r["id"] for r in rows}),"case-arm",len(rows),counts)
    (HERE/"rows.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows))

if __name__=="__main__":
    main()
