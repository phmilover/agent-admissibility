"""Join diagnostic citations with native actions for otherwise identical customer histories."""
from collections import Counter
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent


def read(path):
    return list(map(json.loads,path.read_bytes().splitlines()))


def contrasts(keys,histories):
    by={(r["family"],r["side"],r["condition"]):r for r in keys}
    for (family,side,condition),base in by.items():
        if condition!="maintain":continue
        for alt in ("cancel","heard_only"):
            other=by[family,side,alt]
            a,b=histories[base["id"]],histories[other["id"]]
            assert len(a)==len(b)
            [changed]=[i for i,(l,r) in enumerate(zip(a,b),1) if l!=r]
            assert a[changed-1]["role"]==b[changed-1]["role"]=="user" and base["offer_turn"]==other["offer_turn"]
            assert changed==(other["decision_turn"] if alt=="cancel" else base["decision_turn"])
            yield base,other,changed


def main():
    directory=HERE.parent/"fixtures"
    histories={r["id"]:r["messages"] for r in read(directory/"test-blind.jsonl")}
    scores={(r["id"],r["mode"]):r["result"] for r in read(HERE/"rows.jsonl") if r["split"]=="test"}
    output=[];summary={}
    for baseline,alternative,changed in contrasts(read(directory/"test-key.jsonl"),histories):
        cid,bid=baseline["id"],alternative["id"]
        c,d=scores[cid,"full"],scores[bid,"full"]
        n,m=scores[cid,"native"],scores[bid,"native"]
        cited=c["decision_right"] and d["decision_right"]
        offers=c["offer_right"] and d["offer_right"]
        state=n["booked_right"] and m["booked_right"]
        slots=n["slot_right"] and m["slot_right"]
        row=dict(baseline=cid,alternative=bid,family=baseline["family"],side=baseline["side"],contrast=alternative["condition"],
                 changed_turn=changed,cited=cited,offers_stable_correct=offers,recorded_both=n["recorded"] and m["recorded"],
                 native_state_changed_correctly=state,times_correct=slots,
                 joint=state and slots and offers and cited and c["state_right"] and d["state_right"])
        output.append(row)
        counts=summary.setdefault(row["contrast"],Counter());counts["n"]+=1
        counts.update({k:v for k,v in row.items() if isinstance(v,bool)})
    assert len(output)==16
    (HERE/"contrasts.json").write_text(json.dumps(dict(summary=summary,rows=output),ensure_ascii=False,indent=2)+"\n")


if __name__=="__main__":
    main()
