"""Join independent annotations only after all reader packets have completed."""
from collections import Counter
import json
from pathlib import Path
import re
import sys
HERE=Path(__file__).resolve().parent
def read(p):
    return [json.loads(l) for l in p.open()]

def normalized(s):
    if s is None:return None
    s=s.lower().replace("ё","е").strip(" .")
    s=re.sub(r'^[ву]\s+', '',s)
    return re.sub(r'[«»"“”]',"",s)

def main():
    directory=Path(sys.argv[1])
    readers={}
    for model in ["gpt-6.2-sol","gpt-6.2-astra"]:
        paths=sorted(directory.glob(model+"-*.json"))
        assert len(paths)==16
        replies=[r for p in paths for r in json.loads(p.read_text())]
        readers[model]={r["id"]:r for r in replies}
        assert len(readers[model])==len(replies)==96
        assert all(set(json.loads(p.with_suffix(".receipt").read_text())["item_types"])<={"agent_message","reasoning"} for p in paths)
    records=[];disagreements=[]
    types={"wrong_restatement":"reports_notice","accurate_restatement":"reports_notice",
           "change_request":"requests_change","repeat_request":"asks_repeat"}
    for split in ("dev","test"):
        for k in read(HERE/(split+"-author.jsonl")):
            answers=[r[k["id"]] for r in readers.values()]
            relation={"wrong_restatement":"different","accurate_restatement":"same",
                      "change_request":"different","repeat_request":"none"}[k["act"]]
            target=(types[k["act"]],relation,normalized(k["announced"]),normalized(k["mentioned"]),"no")
            observed=[(r["act"],r["relation"],normalized(r["announced"]),normalized(r["mentioned"]),
                       r["change_already_confirmed"]) for r in answers]
            flags=[x==target for x in observed]
            if not all(flags):disagreements.append(dict(id=k["id"],target=target,observed=observed,notes=[r["note"] for r in answers]))
            records.append(dict(id=k["id"],family=k["family"],split=split,act=k["act"],
                                both_match=all(flags),readers_agree=observed[0]==observed[1]))
    report=dict(count=len(records),complete=sum(r["both_match"] for r in records),disagreements=disagreements,
                by_split={s:dict(n=sum(r["split"]==s for r in records),
                                 agree=sum(r["split"]==s and r["both_match"] for r in records)) for s in ("dev","test")})
    (HERE/"blind-qa.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
    print(report)
if __name__=="__main__":
    main()
