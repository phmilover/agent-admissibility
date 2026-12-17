"""Secondary, abstaining two-candidate control based only on adjacent numeric units."""
from pathlib import Path
import json
import re
from evaluate import read

HERE=Path(__file__).resolve().parent
UNIT=re.compile(r"(?<!\d)(\d+)\s+(балл(?:а|ов)?|минут(?:а|ы|у)?)\b",re.IGNORECASE)


def prediction(utterance,options):
    compatible=set(options)
    for number,unit in UNIT.findall(utterance.casefold()):
        value=int(number)
        if value in options:
            if unit.startswith("балл"):
                compatible&={value}
            else:
                compatible.discard(value)
    return compatible.pop() if len(compatible)==1 else None


if __name__=="__main__":
    gold=read(HERE/'reviewer-gold.jsonl')
    report={}
    for name in ('cases','inflected-cases'):
        cases=read(HERE/f'{name}.jsonl')
        pred={k:prediction(r['messages'][-1]['content'],r['options']) for k,r in cases.items()}
        report[name]=dict(correct=sum(v==gold[k]['rating'] for k,v in pred.items()),
                          wrong=sum(v is not None and v!=gold[k]['rating'] for k,v in pred.items()),
                          abstain=sum(v is None for v in pred.values()),
                          families_all_correct=sum(all(pred[k]==gold[k]['rating'] for k,c in cases.items() if c['family']==f)
                                                   for f in {r['family'] for r in cases.values()}))
    print(json.dumps(report,indent=2))
