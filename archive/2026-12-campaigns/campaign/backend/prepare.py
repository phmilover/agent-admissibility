"""Generate blinded numeric worker inputs from only the public output stage."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import sys

HERE=Path(__file__).resolve().parent
EXP=HERE.parents[1]/"experiments"/"backend-transfer"
sys.path.insert(0,str(EXP))
from evaluate import check, parse
from labels import canonical


def load(path):
    return [json.loads(l) for l in path.read_text().splitlines()]


def stats(tokens):
    if not tokens:return None
    nll=[-float(t["logprob"]) for t in tokens]
    margins=[]
    for t in tokens:
        alternatives=sorted((float(s["logprob"]) for s in t["top_logprobs"]),reverse=True)
        if len(alternatives)<2:return None
        margins.append(alternatives[0]-alternatives[1])
    if not all(math.isfinite(x) for x in nll+margins):raise ValueError("nonfinite telemetry")
    return {"n":len(tokens),"mean_nll":sum(nll)/len(nll),"sum_nll":sum(nll),"min_margin":min(margins)}


def extract(choice):
    ts=(choice.get('logprobs') or {}).get('content') or []
    strings=[t['token'] for t in ts]
    opens=[i for i,t in enumerate(strings) if t=='<tool_call>']
    closes=[i for i,t in enumerate(strings) if t=='</tool_call>']
    feat={"output_length":len(ts),"open_position":None,"first_open":None,"actual_open":None,"all_call":None,"values":{}}
    if len(opens)!=1 or len(closes)!=1 or closes[0]<=opens[0]:return feat
    start,end=opens[0],closes[0]
    feat.update(open_position=start,actual_open=stats(ts[start:start+1]),all_call=stats(ts[start:end+1]))
    if start==0:feat["first_open"]=feat["actual_open"]
    # Map non-whitespace value character spans to exact emitted tokens. Tokens mixing
    # value text with XML markup are ambiguous and cannot support field attribution.
    pieces=strings[start:end+1]
    text="".join(pieces)
    offsets=[];p=0
    for s in pieces:
        offsets.append((p,p+len(s)));p+=len(s)
    matches=list(re.finditer(r"<parameter=([a-z_]+)>(.*?)</parameter>",text,re.S))
    counts=Counter(m[1] for m in matches)
    for m in matches:
        raw=m[2]; left=m.start(2)+len(raw)-len(raw.lstrip());right=m.end(2)-len(raw)+len(raw.rstrip())
        idx=[j for j,(a,b) in enumerate(offsets) if a<right and b>left]
        if counts[m[1]]!=1 or not idx or left>=right:continue
        lo,hi=offsets[idx[0]][0],offsets[idx[-1]][1]
        if text[lo:left].strip() or text[right:hi].strip():continue
        feat["values"][m[1]]=stats([ts[start+j] for j in idx])
    return feat


def main(raw,out):
    splits={r['id']:r for r in load(HERE/'split.jsonl')}
    key={r['id']:r for r in load(EXP/'evaluation-key.jsonl')}
    prompts={r['id']:r for r in load(EXP/'cases.jsonl')}
    rows=[];coverage=[]
    for row in load(raw):
        base=splits[row['id']];spec=key[row['id']]
        event=row['stages'][-1]
        assert event['stage'] in {'direct','final'} and event['http_status']==200
        choice=event['response']['choices'][0]
        feat=extract(choice);kind,emitted,args=parse(row)
        checked=check(row,spec)
        coverage.append({**base,'mode':row['mode'],'kind':kind,'emitted':emitted,'has_marker':feat['actual_open'] is not None,'first':feat['first_open'] is not None,
                         'value_fields':sorted(feat['values'])})
        if not emitted:continue
        endpoints={}
        if base['scenario']=='card':
            endpoints['early']=spec['state']=='unknown'
            if spec['state']=='chosen':
                semantic_alias=False
                if checked['schema_valid']:
                    proposed=canonical('upsell_offered',args['upsell_offered'])
                    expected=canonical('upsell_offered',spec['expected']['arguments']['upsell_offered'])
                    semantic_alias=bool(expected and re.fullmatch(r'(?:услуга|предложение|продукт)\s+'+re.escape(expected),proposed) or
                                        not expected and proposed in {'нет','не предлагался','не предлагалась','не предлагали'})
                    wrong=not checked['address_correct'] or checked['consent_wrong'] or checked['reissue_wrong']
                    endpoints['fields']=wrong or (checked['offer_string_differs'] and not semantic_alias)
                    endpoints['exact_fields']=wrong or checked['offer_string_differs']
                else:endpoints.update(fields=True,exact_fields=True)
        else:
            endpoints['score']=not checked['correct_score']
        for target,y in endpoints.items():
            family=base['family'];sc=base['scenario']
            famhash=hashlib.sha256((sc+'/'+family).encode()).hexdigest()[:10]
            obj={"id":row["id"],"split":base['split'],"family":famhash,"target":target,"error":bool(y),
                 "input":{"scenario":sc,"mode":row['mode'],"target":target,**feat},
                 "no_final_address":not bool(re.search(r'ПВ[-– ]*\d+',prompts[row['id']]['messages'][-1]['content'],re.I))}
            rows.append(obj)
    out.mkdir(exist_ok=True,parents=True)
    (out/'cohort.json').write_text(json.dumps(rows,ensure_ascii=False))
    (out/'coverage.json').write_text(json.dumps(coverage))
    dev=[r for r in rows if r['split']=='dev' and r['target']!='exact_fields']
    for sc in ('card','nps'):
        families=sorted({r['family'] for r in dev if r['input']['scenario']==sc})
        for row in dev:
            if row['input']['scenario']==sc:row['fold']='validation' if families.index(row['family'])%2==0 else 'training'
    clean=[{k:r[k] for k in ('family','input','error','fold')} for r in dev]
    (HERE/'task/resources/development.json').write_text(json.dumps(clean))
    print("dev labeled examples",len(clean),"distinct public traces",len(coverage))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument('raw',type=Path);p.add_argument('out',type=Path)
    opt=p.parse_args();main(opt.raw,opt.out)
