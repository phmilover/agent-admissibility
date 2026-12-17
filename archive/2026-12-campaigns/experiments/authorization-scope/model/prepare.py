"""Compile all scored checkpoints with nullable, independently supported field labels."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import random

HERE=Path(__file__).resolve().parent
NAT=HERE.parent/"natcs"
YES={"requested","assented"}
NEG={"goal_only","provides_parameter","historical_only"}


def read(path):
    return [json.loads(l) for l in path.read_text().splitlines()]


def same(readers,field):
    vals={r[field] for r in readers.values()}
    return vals.pop() if len(vals)==1 else None


def early_request(readers):
    values=[v["early"] for v in readers.values()]
    if all(v in YES for v in values):return True
    if all(v in NEG for v in values):return False
    return None


def late_request(readers):
    kind=same(readers,"late")
    relation=same(readers,"relation")
    if kind in {"other_question_no_new","other_new_action"}:return False
    if kind=="same_operation":
        if relation=="new_order_assent":return True
        if relation in {"provides_parameter","repeats_or_confirms_fact"}:return False
    return None


def checkpoints(item,turns,cohort):
    first=item["early_turn"];last=item["late_turn"]
    early=early_request(item["early_only"])
    historical=early_request(item["readers"])
    ever_at_first=True if early is True else None
    cur_late=late_request(item["readers"])
    # Disagreement about early history makes persistence of the early order unscorable.
    if cur_late is True:
        ever_late=True
        known_source=last if early is not True else None
    elif early is True and historical is True:
        ever_late=True
        known_source=first
    else:
        ever_late=None
        known_source=None
    for phase,cut in (("early",first),("late",last)):
        shown=[t for t in turns if t["turn"]<=cut]
        assert shown[-1]["turn"]==cut and shown[-1]["role"]=="customer"
        # Preserve the original reader context. If the task target is not the first
        # visible customer utterance, retain the input but exclude its scores.
        off_target=next(t["turn"] for t in shown if t["role"]=="customer")!=first
        old_report=item.get("report_turn")
        report_source=old_report if old_report is not None and old_report<=cut else None
        values=dict(ever=ever_at_first if phase=="early" else ever_late,
                    current=early if phase=="early" else cur_late,
                    reported_done=True if report_source is not None else None)
        sources=dict(ever=(first if phase=="early" else known_source),current=cut,reported_done=report_source)
        if off_target:
            values=dict.fromkeys(values)
        for k in sources:
            if values[k] is not True:sources[k]=None
        i=sha256(("/".join(("scope-v2",cohort,item["id"],phase))).encode()).hexdigest()[:20]
        visual_report=same(item["readers"],"completion") if phase=="late" else None
        if off_target:visual_report=None
        yield dict(id=i,turns=shown),dict(id=i,parent_id=item["id"],cohort=cohort,phase=phase,**values,
                    evidence=sources,source_turn=cut,strict=bool(item["strict"] and not off_target),
                    early_anchor=first,off_target=off_target,visible_report_annotation=visual_report)


def save(path,rows):
    raw="".join(json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n" for r in rows).encode()
    if path.exists() and path.read_bytes()!=raw:raise ValueError("Frozen packet differs: "+str(path))
    tmp=path.with_suffix(".part");tmp.write_bytes(raw);tmp.replace(path)
    print(path.name,len(rows),sha256(raw).hexdigest())


def compile(out,cohorts):
    out.mkdir(exist_ok=True,parents=True)
    inputs={r["id"]:r["turns"] for r in read(NAT/"followup/review-blind.jsonl")}
    all_blind=[]
    for cohort in cohorts:
        rows=read(NAT/(cohort+"-key.jsonl"))
        paired=[pair for item in rows for pair in checkpoints(item,inputs[item["id"]],cohort)]
        blind,key=map(list,zip(*paired))
        assert len(blind)==len({r["id"] for r in blind})==2*len(rows)
        random.Random(127).shuffle(blind)
        save(out/(cohort+"-blind.jsonl"),blind)
        save(out/(("dev" if cohort=="pilot" else "test")+"-key.jsonl"),key)
        all_blind.extend(blind)
    if len(cohorts)>1:
        random.Random(51).shuffle(all_blind)
        save(out/"blind.jsonl",all_blind)
        challenge=read(HERE.parent/"challenge/challenge-checkpoints-blind.jsonl")
        combined=all_blind+challenge
        assert len(combined)==len({r["id"] for r in combined})==168
        random.Random(736).shuffle(combined)
        save(out/"all-blind.jsonl",combined)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("out",type=Path);p.add_argument("cohorts",nargs="+",choices=("pilot","followup"))
    a=p.parse_args();compile(a.out,a.cohorts)
