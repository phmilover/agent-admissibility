"""Per-distance agreement and paired changes; keep every individual vote in the archive."""
import json
from collections import Counter
from statistics import median
from read import H,rows
def main():
    key={x['id']:x for x in rows(H/'key.jsonl')}
    rr=[(r | key[r['id']]) for r in rows(H/'judgments.jsonl')]
    for r in rr:
        vals=[x['stance'] for x in r['votes'].values()]
        r['consensus']=vals[0] if vals[0]==vals[1] else None
        r['match']=r['consensus']==r['gold']
        r['binary']=all((c=='endorse')==(r['gold']=='endorse') for c in vals)
    by={(r['id'],r['unit']):r for r in rr}
    out={}
    for group in ['all','control','adjacent','one_gap','two_gaps','distant']:
        selected=[r for r in rr if r['group']==group or group=='all' or group=='distant' and r['group'] in ('one_gap','two_gaps')]
        u={}
        for unit in ('sentence','neighbor','full'):
            s=[r for r in selected if r['unit']==unit]
            d=dict(n=len(s),exact=sum(r['match'] for r in s),endorse_indicator=sum(r['binary'] for r in s),
                   disputed=sum(r['consensus'] is None for r in s),median_chars=median(r['length'] for r in s),
                   exact_by_reader={m:sum(r['votes'][m]['stance']==r['gold'] for r in s) for m in s[0]['votes']})
            strict=[r for r in s if by[r['id'],'full']['consensus'] is not None]
            d['full_reader_reference']=[sum(r['consensus']==by[r['id'],'full']['consensus'] for r in strict),len(strict)]
            for old in ('sentence','neighbor'):
                if unit=='sentence' or (unit=='neighbor' and old=='neighbor'):continue
                gained=[r for r in s if r['match'] and not by[r['id'],old]['match']]
                lost=[r for r in s if not r['match'] and by[r['id'],old]['match']]
                d[old+'_to_'+unit]=dict(gained=len(gained),lost=len(lost),gained_families=len({r['family'] for r in gained}))
            u[unit]=d
        out[group]=u
    (H/'case-results.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rr))
    (H/'metrics.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__':main()
