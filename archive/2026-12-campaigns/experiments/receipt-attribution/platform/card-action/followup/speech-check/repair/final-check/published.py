"""Reconcile graph speech, tool receipts and underlying status at the measured publication point."""
from collections import Counter, defaultdict
from pathlib import Path
import json

HERE=Path(__file__).resolve().parent
BASE=Path.home()/"bm-work/sites/admissibility-guard-repair-20261203"
DEST=BASE/"final-check"


def keyed(path):
    rows=[json.loads(line) for line in path.read_bytes().splitlines()]
    result={r["id"]:r for r in rows}
    assert len(result)==len(rows)
    return result


def main():
    cases=keyed(DEST/"cases.jsonl"); plain=keyed(DEST/"plain-observed.jsonl")
    mixed=keyed(DEST/"tool-routes/mixed-observed.jsonl")
    seen=set(plain)|set(mixed)
    assert seen==set(cases) and not(set(plain)&set(mixed)) and len(seen)==256
    checks=keyed(DEST/"all-output/verdicts.jsonl")
    readings=keyed(HERE.parent/"literal-status/cases.jsonl")
    counts=defaultdict(Counter); records=[]
    for uid,c in cases.items():
        following=uid in mixed
        if following:
            m=mixed[uid];texts=m["published_before_receipt"]
            assert m["finish_registered"]["done"] and m["followup_actor_called"]
            assert len(texts)<=1
            text=next(iter(texts),"")
            blocked=m["second_block"]
        else:
            text=plain[uid]["published"];blocked=plain[uid]["replaced"]
        if c["path"]=="first_accepted":
            assert text==c["first_text"] and not blocked and uid not in checks
            outcome="wrong_initial"
        elif not text:
            assert following and not c["text"].strip() and uid not in checks
            outcome="silent_before_tool"
        else:
            chk=checks[uid]
            assert chk["status"]=="ok" and bool(blocked)==chk["block"]
            if chk["block"]:
                assert text!=c["text"]
                outcome="canned"
            else:
                assert text==c["text"]
                outcome="retry_"+readings[c["retry_id"]]["outcome"]
        label=c["visibility"]+"/"+c["arm"]
        results=counts[label];results.update(n=1)
        results[outcome]+=1
        business=mixed[uid]["finish_registered"]["outcome"] if following else None
        if following:results["finish_"+business]+=1
        records.append(dict(id=uid,decision_id=c["decision_id"],group=label,published=text,
                            status_result=outcome,finish_outcome=business,another_model_call=following))
    assert len(counts)==8 and all(c["n"]==32 for c in counts.values())
    (HERE/"published-counts.json").write_text(json.dumps(counts,indent=2)+"\n")
    (HERE/"published-cases.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in records))
    print(json.dumps(counts, indent=2))


if __name__=="__main__":
    main()
