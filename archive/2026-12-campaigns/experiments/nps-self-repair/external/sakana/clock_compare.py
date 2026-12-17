"""Independent pre-frozen deterministic projection; compare without fitting."""
import argparse
import importlib.util
import json
from pathlib import Path
from baselines import predict
from external import HERE,run,sha
from replicate import read,verify

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("blind",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    verify()
    path=HERE.parent/"clock-control/normalize.py"
    assert sha(path)=="cfbc97b304fd8a2651710b5f7612ccebdb0ac11ca0ebef3c099b702c1b4c3824"
    spec=importlib.util.spec_from_file_location("clock_control",path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    data=[mod.project(r) for r in read(args.blind)]
    results=run(HERE/"frozen/program.py",data)
    with args.output.open("x") as f:
        for r,v in zip(data,results):
            out=dict(id=r["id"],clock_worker=v,clock_last=predict(r,user=True,last=True,normalized=True))
            f.write(json.dumps(out)+"\n")
    print(len(results),sha(args.output))

if __name__=="__main__":
    main()
