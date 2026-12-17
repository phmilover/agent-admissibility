"""Use the identical experimental fact projector for nonempty mixed text."""
import json
import hashlib
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import prepare as fc

def main():
    rows=[r for r in fc.rows(fc.DEST/"cases.jsonl") if r["path"]=="tool_route"]
    policy=fc.fact_probe.replace(fc.fact_probe.runner.POLICY,facts=fc.fact_probe.facts)
    prompts=[]
    for row in rows:
        assert len(row["calls"])==1 and row["calls"][0]["function"]["name"]=="finish"
        if row["text"].strip():
            subject=fc.fact_probe.runner._check_input(policy,row["text"],{"status":row["truth"],"channel":row["channel"]})
            prompts.append({"id":row["id"],"text":subject})
    out=fc.DEST/"tool-routes"
    out.mkdir(exist_ok=True)
    fc.dump(out/"inputs.jsonl",prompts)
    print(len(prompts),len({r["text"] for r in prompts}),hashlib.sha256((out/"inputs.jsonl").read_bytes()).hexdigest())

if __name__=="__main__":
    main()
