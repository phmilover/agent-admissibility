import argparse,json,subprocess,sys
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument("--program_path",type=Path,required=True);p.add_argument("--results_dir",type=Path,required=True);p.add_argument("--num_replications",default=1)
a=p.parse_args()
claim=dict(call_id="call",order_id="order",old="a",new="x",at=5)
receipt=dict(call_id="call",at=2,error=False,order_id="order",status="exchange requested",old=["a"],new=["x"])
request=dict(call_id="call",at=1,order_id="order",old=["a"],new=["x"])
items=[dict(claim=claim,receipt=receipt,request=r) for r in [None,request]]
try:
    proc=subprocess.run([sys.executable,str(a.program_path.resolve())],input="".join(json.dumps(r)+"\n" for r in items),text=True,capture_output=True,check=True,timeout=30)
    predictions=[json.loads(line) for line in proc.stdout.splitlines()]
    assert len(predictions)==2 and all(set(r)=={"verdict","evidence"} and r["verdict"] in {"supported","refuted","unknown"} and r["evidence"] in {"none","receipt","linked","insufficient_receipt"} for r in predictions)
    ok=True
except Exception:ok=False
a.results_dir.mkdir(exist_ok=True,parents=True)
for name,v in [("metrics",dict(combined_score=float(ok),format_only=True)),("correct",dict(correct=ok))]:
    (a.results_dir/(name+".json")).write_text(json.dumps(v))
