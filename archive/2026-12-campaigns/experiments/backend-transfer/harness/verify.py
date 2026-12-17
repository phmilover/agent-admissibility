"""Cross-check public responses against raw wire stages and export a small scorer input."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path


def summarize(cases, raw, expected, public, metrics):
    if public.exists() or metrics.exists():
        raise FileExistsError('Refusing to overwrite verified exports')
    case_map={c['id']:c for line in cases.read_text().splitlines() if (c:=json.loads(line))}
    observed={}
    counts=defaultdict(Counter)
    projected=[]
    for line in raw.open():
        r=json.loads(line)
        sig=r['id'],r['mode']
        assert sig not in observed
        observed[sig]=r
        c=case_map[r['id']]
        assert c['scenario']==r['scenario']
        for event in r['stages']:
            ct=counts[r['scenario']+'/'+event['stage']]
            ct['requests']+=1
            resp=event.get('response',{})
            ct['http_'+str(event.get('http_status','absent'))]+=1
            tele=event.get('telemetry')
            if not tele: continue
            ct['usage_available']+=int(bool(tele.get('usage')))
            ct['completion_tokens']+=(tele.get('usage') or {}).get('completion_tokens',0)
            ct['reasoning_content_present']+=int(tele['reasoning_length']>0)
            ct['first_token_returned']+=int(tele['first_token'] is not None)
            ct['opening_margin_available']+=int(tele['opening_margin'] is not None)
            ct['returned_tool_calls']+=tele['tool_calls']
            ct['finish_'+str(tele['finish_reason'])]+=1
        if r['status']=='ok':
            stage_names=[e['stage'] for e in r['stages']]
            assert stage_names==(['direct'] if r['mode']=='direct' else ['draft','final'])
            last=r['stages'][-1]
            choice=last['response']['choices'][0]
            assert choice['message']==r['message'] and choice['finish_reason']==r['finish_reason']
        else:
            assert r['transport_error'] and r['message'] is None
        projected.append({k:r[k] for k in ('id','mode','scenario','message','finish_reason','transport_error') if k in r})
    ids={k for k,m in observed}
    assert len(ids)==expected and len(observed)==2*expected
    for k in ids:
        a,b=(observed[k,m] for m in ['direct','bounded'])
        assert a['model']==b['model']
        direct=a['stages'][0]['request']
        assert direct['messages'][1:]==case_map[k]['messages']
        for ev in b['stages']:
            req=ev['request']
            assert req['messages'][:len(direct['messages'])]==direct['messages']
            assert req['tools']==direct['tools']
            for key in ('model','temperature','seed','logprobs','top_logprobs','tool_choice','parallel_tool_calls'):
                assert req[key]==direct[key],(k,ev['stage'],key)
    with public.open('x') as out:
        for r in projected:
            out.write(json.dumps(r,ensure_ascii=False)+'\n')
    digest=lambda p: hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
    result=dict(pairs=len(ids),cases_sha256=digest(cases),raw_sha256=digest(raw),public_sha256=digest(public),
                stages={k:dict(v) for k,v in counts.items()},status=dict(Counter(r['status'] for r in observed.values())))
    with metrics.open('x') as out: json.dump(result,out,indent=2)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('cases','raw','public','metrics'): p.add_argument(k,type=Path)
    p.add_argument('--expected',type=int,required=True)
    opt=p.parse_args()
    summarize(opt.cases,opt.raw,opt.expected,opt.public,opt.metrics)
