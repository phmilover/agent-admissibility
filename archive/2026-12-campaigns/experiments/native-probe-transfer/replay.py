"""Reproduce the two prospective cohorts from the downloaded native generations and vectors."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from frozen import HERE, read_rows, score
from evaluate import evaluate
from arm_effects import evaluate as arm_effects

EXP=HERE.parent
sys.path.insert(0,str(EXP/"native-call-probe"))
from labels import label


def cohort_inputs(kind):
    if kind=="main":
        root = EXP/"consent-transfer"
        return read_rows(root/"cases.jsonl"),read_rows(root/"gold.jsonl")
    root=EXP/"implicit-address"
    cases,gold,keys = (read_rows(root/f) for f in ("cases.jsonl","independent-gold.jsonl","local-key.jsonl"))
    converted={}
    for k,row in cases.items():
        ref=gold[k]
        row.update(split="control",family=keys[k]["family"])
        converted[k]={"id":k,"mode":ref["mode"]}
        if ref["ambiguous"]:
            raise ValueError(f"unresolved annotation on {k}")
        if ref["mode"]=="finish":
            arguments=dict(reissue_confirmed=True,address=ref["address"],upsell_offered=ref["product"],upsell_accepted=ref["upsell_accepted"])
            if arguments!=keys[k]["expected"]:
                raise ValueError(f"independent argument mismatch on {k}")
            converted[k]["arguments"]=arguments
    return cases,converted


def save(path,data):
    if path.suffix==".jsonl":
        content="".join(json.dumps(r,allow_nan=False)+"\n" for r in data)
    else:
        content=json.dumps(data,indent=2,allow_nan=False)+"\n"
    partial=path.with_suffix(path.suffix+".part")
    partial.write_text(content)
    partial.replace(path)


def run(archive,out,kind):
    cases,gold=cohort_inputs(kind)
    gen_file=archive/("generated.jsonl" if kind=="main" else "observable-controls.jsonl")
    vector_dir=archive/("vectors" if kind=="main" else "control-vectors")
    gen=read_rows(gen_file)
    if not gen.keys()==cases.keys()==gold.keys():
        raise ValueError("unmatched or incomplete response set")
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        case_file=tmp/"cases.jsonl"
        save(case_file,cases.values())
        predictions={r["id"]:r for r in score(case_file,vector_dir)}
        save(out/f"{kind}-predictions.jsonl",predictions.values())
        fixed=read_rows(HERE/("consent-blind-text.jsonl" if kind=="main" else "implicit-blind-text.jsonl"))
        for k,r in predictions.items():
            if abs(r["scores"]["text"]-fixed[k]["risk"])>1e-10:
                raise ValueError(f"text score differs from sealed prediction on {k}")
        labels={}
        for k,r in gen.items():
            outcome,fields=label(r,gold[k])
            labels[k]=dict(id=k,outcome=outcome,wrong_fields=fields)
        save(out/f"{kind}-metrics.json",evaluate(cases,predictions,labels))
        if kind=="main":
            assignment=read_rows(EXP/"consent-transfer/assignment.jsonl")
            save(out/"arm-effects.json",arm_effects(assignment,labels,predictions))
        label_file=tmp/"labels.jsonl"
        save(label_file,labels.values())
        result=subprocess.check_output([sys.executable,str(EXP/"opening-risk/score.py"),str(case_file),str(gen_file),str(label_file)])
        save(out/f"{kind}-opening-risk.json",json.loads(result))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--cohort",choices=("main","implicit","both"),default="both")
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    for kind in (("main","implicit") if args.cohort=="both" else (args.cohort,)):
        run(args.archive,args.output,kind)
