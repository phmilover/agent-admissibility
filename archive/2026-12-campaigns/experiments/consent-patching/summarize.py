"""Estimate paired movement toward the donor on all registered families."""
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np


def summarize(rows, manifest, questions=None):
    expected = {(r["accept"],r["reject"]):r for r in manifest}
    if len(rows) != len(expected) or {(r["accept"],r["reject"]) for r in rows} != set(expected):
        raise ValueError("incomplete or duplicated intervention pairs")
    groups = {}
    for split in ("dev","test"):
        for state in sorted({r["state"] for r in manifest}):
            selected = [r for r in rows if r["split"]==split and r["state"]==state]
            if len({r["family"] for r in selected}) != len(selected) or not selected:
                raise ValueError("missing or duplicate family in stratum")
            data = []
            flip_counts = Counter()
            agreement = Counter()
            for r in selected:
                if any(r[k] != expected[r["accept"],r["reject"]][k] for k in ("split","state","family")):
                    raise ValueError("changed experimental assignment")
                b, final, prev = (np.array(r[k]) for k in ("original","layer18_final","layer18_previous"))
                if not np.isfinite(np.stack([b,final,prev])).all():
                    raise ValueError("nonfinite margin")
                contrast = b[0]-b[1]
                sf = .5*((b[0]-final[0])+(final[1]-b[1]))
                sp = .5*((b[0]-prev[0])+(prev[1]-b[1]))
                data.append((contrast,sf,sp,sf-sp))
                for i,arm in enumerate(("accept","decline")):
                    agreement["hf_vllm"] += int((b[i]>0) == r["generated_tool"][i])
                    agreement["marker_parsed"] += int(r["generated_tool"][i] == r["parsed_call"][i])
                    agreement["tie"] += int(b[i]==0)
                    for name,v in (("final",final),("previous",prev)):
                        if (b[i]>0)!=(v[i]>0):
                            change = "toward_call" if v[i]>0 else "away_from_call"
                            flip_counts[f"{name}_{arm}_{change}"] += 1
            effects = np.array(data)
            rng = np.random.default_rng(113)
            bs = effects[rng.integers(len(effects),size=(10000,len(effects)))].mean(axis=1)
            mean = effects.mean(axis=0)
            bounds = np.quantile(bs,[.025,.975],axis=0)
            groups[split+"_"+state] = {
                "families":len(effects), "branches":2*len(effects), "agreement":dict(agreement),
                "flips":dict(flip_counts), "effects":{k:{"mean":v,"ci95":bounds[:,i].tolist()}
                    for i,(k,v) in enumerate(zip(("original","final_swap","previous_swap","final_minus_previous"),mean))},
                "passes_directional_criterion":bool(np.all(bounds[0,[0,1,3]]>0))}
            if questions is not None:
                group_names = np.array([questions[r["accept"]] for r in selected])
                omissions = [effects[group_names != q].mean(axis=0) for q in sorted(set(group_names))]
                groups[split+"_"+state]["closing_question_sensitivity"] = {
                    "distinct":len(omissions), "leave_one_out_ranges": {
                        k:[float(min(v[i] for v in omissions)),float(max(v[i] for v in omissions))]
                        for i,k in enumerate(("original","final_swap","previous_swap","final_minus_previous"))}}
    return groups


if __name__=="__main__":
    def read(path):
        return [json.loads(l) for l in path.read_text().splitlines()]
    assignment = Path(__file__).resolve().parents[1] / "consent-transfer" / "assignment.jsonl"
    questions = {r["id"]:r["closing_question"] for r in read(assignment)}
    result = summarize(read(Path(sys.argv[1])),read(Path(__file__).with_name("pairs.jsonl")), questions)
    print(json.dumps(result, indent=2, allow_nan=False))
