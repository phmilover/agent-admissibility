import argparse,json,subprocess,sys
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument("--program_path",type=Path,required=True);p.add_argument("--results_dir",type=Path,required=True);p.add_argument("--num_replications",default=1);args=p.parse_args()
tests=[
    ("Оплата намечена на 19 ноября.","agree","19 ноября"),
    ("Оплатить до 21.11.2025.","conflict","21.11.2025"),
    ("Проверить, поступила ли сумма.","other",""),
    ("Встреча назначена на 20 ноября.","other",""),
    ("Клиент просит сдвинуть выплату на 18 ноября.","other",""),
    ("Со слов банка дата очередного платежа 19.11.2026.","conflict","19.11.2026"),
    ("Сумму уточним 17 ноября. Дата погашения 19 ноября.","agree","19 ноября")]
try:
    proc=subprocess.run([sys.executable,args.program_path.resolve()],input="".join(json.dumps(dict(next_payment_date="2025-11-19",next_step=s))+"\n" for s,_,_ in tests),text=True,capture_output=True,timeout=12,check=True)
    preds=list(map(json.loads,proc.stdout.splitlines()));assert len(preds)==len(tests) and all(set(r)=={"kind","span"} and isinstance(r["span"],str) for r in preds)
    score=sum(r["kind"]==k and (r["span"]=="" if k=="other" else a in r["span"] and r["span"] in s) for (s,k,a),r in zip(tests,preds))/len(tests);ok=True
except (ValueError,TypeError,KeyError,AssertionError,subprocess.SubprocessError):ok=False;score=0
args.results_dir.mkdir(parents=True,exist_ok=True)
for k,v in [("metrics",dict(combined_score=score)),("correct",dict(correct=ok))]:(args.results_dir/(k+".json")).write_text(json.dumps(v))
