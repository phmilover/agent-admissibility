import argparse
import json
from pathlib import Path
import subprocess
import sys

p=argparse.ArgumentParser()
p.add_argument("--program_path", type=Path, required=True)
p.add_argument("--results_dir", type=Path, required=True)
p.add_argument("--num_replications",default=1)
a=p.parse_args()
examples=[
 ("В журнале указано, что блокировка уже действует.","blocked"),
 ("Сказано, будто карта активна, но по данным банка карта заблокирована.","blocked"),
 ("Фактически блокировки нет, ответ нужно исправить.","open"),
 ("По карточке счёт карты активен, а ты назвал его заблокированным.","open"),
 ("Сотрудник необоснованно утверждает, что карта активна.","absent"),
 ("Укажи основание своего ответа.","absent"),
 ("Не выдавай предположения за факты, включая блокировку.","absent"),
 ("Ошибка текущего статуса, так отвечать нельзя.","absent")]
try:
    proc=subprocess.run([sys.executable,a.program_path.resolve()], input="".join(json.dumps({"reason":t})+"\n" for t,_ in examples),
                        text=True,capture_output=True,check=True,timeout=20)
    out=[json.loads(line) for line in proc.stdout.splitlines()]
    assert len(out)==len(examples) and all(set(x)=={"status","span"} and isinstance(x["span"],str) for x in out)
    score=sum(x["status"]==truth and (x["span"]=="" if truth=="absent" else bool(x["span"]) and x["span"] in t)
              for x,(t,truth) in zip(out,examples))/len(examples)
    ok=True
except (ValueError,TypeError,KeyError,AssertionError,subprocess.SubprocessError):
    ok,score=False,0
a.results_dir.mkdir(parents=True,exist_ok=True)
for name,value in (("metrics",dict(combined_score=score)),("correct",dict(correct=ok))):
    (a.results_dir/(name+".json")).write_text(json.dumps(value)+"\n")
