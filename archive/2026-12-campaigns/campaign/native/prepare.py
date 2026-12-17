"""Export only eligible development calls without IDs, families or model features."""
import json
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
NATIVE = HERE.parents[1] / 'experiments/native-call-probe'


def rows(path):
    return {r['id']:r for l in path.read_text().splitlines() if (r:=json.loads(l))}


def collect(run, partitions):
    cases=rows(NATIVE/'cases.jsonl')
    labels=rows(run/'labels.jsonl')
    generations=rows(run/'generated.jsonl')
    index=rows(run/'vectors/index.jsonl')
    families=set()
    out=[]
    for k,c in cases.items():
        if c['split'] not in partitions:
            continue
        families.add(c['family'])
        label=labels[k]['outcome']
        if index[k]['vector_row'] is None or label not in ('correct_call','incorrect_value','unnecessary_call'):
            continue
        p=generations[k]['parsed']
        assert p['kind']=='call' and c['messages'][-1]['role']=='user'
        out.append(dict(fold=c['split'],input=dict(utterance=c['messages'][-1]['content'],call=p['args']),
                        outcome=label))
    return out, families


if __name__=='__main__':
    data,families=collect(Path(sys.argv[1]),{'train','validation'})
    assert len(data)==102 and len(families)==18
    (HERE/'task/resources/development.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
