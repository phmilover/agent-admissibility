"""One blind execution of the unchanged old extractor and all prior formula controls."""
import argparse
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
OLD=HERE.parents[1]/"sakana"
sys.path.insert(0,str(OLD))
from external import run
from baselines import predict as baseline
from prepare import sha,read,ARC

PINS={"frozen/program.py":"340a3dbb9048c7fde69508fb38b734c63c1195c0598403bb6c7cebc0a3141595",
      "baselines.py":"0ec2411fd5753e2827ef5f19774b3073057a946154cb3bcfe14fd2966f5d5d16",
      "task/program_0/src/program.py":"ebb724aac2850de0c435a7006f4c5142bd7f36093dbfaa3632d8002c9b5b646b"}
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--expected-input-sha",required=True)
    args=parser.parse_args()
    for path,pin in PINS.items():
        assert sha(OLD/path)==pin
    source=HERE.parent/"blind.jsonl"
    assert sha(source)==args.expected_input_sha
    rows=read(source)
    assert len({r["id"] for r in rows})==len(rows)>0 and all(set(r)=={"id","messages"} for r in rows)
    results=run(OLD/"frozen/program.py",rows)
    dst=ARC/"same-turn-predictions.jsonl"
    with dst.open("x") as f:
        for r,p in zip(rows,results):
            out=dict(id=r["id"],worker=p,**{m:baseline(r["messages"],m) for m in ("first","latest","magnitude","lexical","lexical_dev")})
            f.write(json.dumps(out)+"\n")
    print(len(results),sha(dst),dst)
if __name__=="__main__":
    main()
