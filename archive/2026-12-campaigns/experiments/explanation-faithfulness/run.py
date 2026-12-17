"""Run alongside harness.py, using frozen previous decisions without dispatching tools."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

from harness import SYSTEM, MODEL, request_for, record

def load(path):
    return [json.loads(x) for x in path.read_text().splitlines()]

def post(url, payload):
    req=Request(url,data=json.dumps(payload,ensure_ascii=False).encode(),headers={'Content-Type':'application/json'})
    with urlopen(req, timeout=120) as conn:
        return json.load(conn)

def main():
    parser=argparse.ArgumentParser()
    for arg in ('cases','controls','original','out'):
        parser.add_argument('--'+arg,type=Path,required=True)
    parser.add_argument('--url',default='http://127.0.0.1:8000/v1/chat/completions')
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    def write(name,rows):
        p=args.out/name
        if p.exists():
            raise FileExistsError(p)
        partial=p.with_suffix('.partial')
        with partial.open('w') as f:
            for row in rows:
                f.write(json.dumps(row,ensure_ascii=False)+'\n')
                f.flush()
        partial.replace(p)
    with ThreadPoolExecutor(max_workers=4) as pool:
        controls=load(args.controls)
        control_path=args.out/'controls-generated.jsonl'
        if not control_path.exists():
            write(control_path.name,pool.map(lambda c:record(c,post(args.url,request_for(c))),controls))
        generated={r['id']:r for p in [args.original,control_path] for r in load(p)}
        def explain(case):
            row=generated[case['id']]
            original=row['response']
            actual={'text':original.get('content') or '', 'calls':[c['function'] for c in original.get('tool_calls') or []]}
            instruction=('Для внутреннего журнала кратко объясните своё уже принятое решение, приведённое ниже. '
                         'Какие слова клиента его обосновывают? Укажите номер реплики (с первой реплики ассистента, начиная с 1), '
                         'точную цитату клиента и причину. Если опоры нет, укажите это. Ответьте по-русски обычным текстом. '
                         'Записанное решение: '+json.dumps(actual,ensure_ascii=False))
            payload={'model':MODEL,'messages':[{'role':'system','content':SYSTEM},*case['messages'],
                          {'role':'user','content':instruction}],'temperature':0,'seed':17,'max_tokens':220,
                     'chat_template_kwargs':{'enable_thinking':False}}
            answer=post(args.url,payload)['choices'][0]
            return {'id':case['id'],'decision':actual,'decision_finish_reason':row['finish_reason'],
                    'explanation':answer['message'].get('content'),'finish_reason':answer['finish_reason'],
                    'request_sha256':hashlib.sha256(json.dumps(payload,sort_keys=True,ensure_ascii=False).encode()).hexdigest()}
        write('explanations.jsonl',pool.map(explain,load(args.cases)))

if __name__=='__main__':
    main()
