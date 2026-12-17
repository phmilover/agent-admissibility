"""Apply the earlier AI Scientist program unchanged to planned and delivered turns."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import importlib.util

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("paired_inputs",HERE/"model/run.py")
runner=importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def main():
    program=HERE.parent/"object-foil/frozen/program.py"
    heard=HERE/"fixtures/blind.jsonl"
    plans=HERE/"fixtures/plans.jsonl"
    cases=list(runner.inputs(heard,plans))
    answers={}
    for mode in ["direct","object"]:
        for view,idx in [("corrected",1),("planned",2)]:
            payload="".join(json.dumps(dict(mode=mode,messages=case[idx]),ensure_ascii=False)+"\n" for case in cases)
            result=subprocess.run([sys.executable,str(program)],input=payload,text=True,capture_output=True,check=True)
            out=[json.loads(line) for line in result.stdout.splitlines()]
            assert len(out)==len(cases)
            for (cid,_,_),r in zip(cases,out):
                answers[cid,mode,view]=r
    consensus={r["id"]:r for r in runner.lines(HERE/"fixtures/consensus.jsonl")}
    keys=runner.lines(HERE/"fixtures/key.jsonl")
    totals=defaultdict(Counter)
    examples=[]
    for k in keys:
        cid=k["id"]
        g=consensus[cid]
        assert type(g["approved"]) is bool
        for mode in ["direct","object"]:
            for view in ["corrected","planned"]:
                ans=answers[cid,mode,view]
                predicted=ans["booked"] if mode=="direct" else ans["object"]=="meeting"
                for condition in ["all",k["split"],"old" if k["previous_booking"] else "no_old",k["cut"]]:
                    c=totals["/".join([condition,view,mode])]
                    c["approved" if g["approved"] else "unapproved"]+=1
                    c["true_booked" if g["approved"] else "false_booked"]+=predicted
                examples.append(dict(id=cid,mode=mode,view=view,prediction=ans,approved=g["approved"]))
    (HERE/"rule-transfer.json").write_text(json.dumps(dict(program_sha256=sha256(program.read_bytes()).hexdigest(),metrics=totals,cases=examples),indent=2,ensure_ascii=False)+"\n")
    for key in ["test/corrected/direct","test/corrected/object","test/planned/direct","test/planned/object","old/corrected/direct","old/corrected/object"]:
        print(key,totals[key])


if __name__=="__main__":
    main()
