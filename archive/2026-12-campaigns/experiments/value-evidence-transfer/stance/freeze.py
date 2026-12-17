"""Fix first successful source, then predict without loading any stance annotations."""
import json
import subprocess
import sys
from prepare import ARCHIVE,HERE,LABELS,digest,run,write

def main():
    root=ARCHIVE/"run"/"investigation"
    for src in sorted(root.glob("codex/worker_*/ideas/*/program_[1-9]*/src/program.py")):
        receipt=src.parents[1]/"correct.json"
        if receipt.is_file() and json.loads(receipt.read_bytes()).get("correct"):
            break
    else:
        raise ValueError("No frozen program")
    target=HERE/"frozen"; target.mkdir(exist_ok=True)
    file=target/"program.py"
    if file.exists(): assert file.read_bytes()==src.read_bytes()
    file.write_bytes(src.read_bytes())
    (target/"identity.json").write_text(json.dumps(dict(program_sha256=digest(file.read_bytes()),source=str(src.relative_to(root))),indent=2)+"\n")
    cards=run();data="".join(json.dumps({f:r[f] for f in ("context","reply","value","surface")},ensure_ascii=False)+"\n" for r in cards)
    proc=subprocess.run([sys.executable,str(file)],input=data,text=True,capture_output=True,check=True,timeout=60)
    outputs=[json.loads(l) for l in proc.stdout.splitlines()]
    assert len(cards)==len(outputs) and all(set(o)=={"stance"} and o['stance'] in LABELS for o in outputs)
    write(target/"predictions.jsonl",[dict(id=r['id'],**o) for r,o in zip(cards,outputs)])
    print(len(outputs),digest((target/"predictions.jsonl").read_bytes()))
if __name__=="__main__":main()
