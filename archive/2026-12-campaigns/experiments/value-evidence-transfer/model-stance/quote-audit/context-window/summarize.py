"""Report paired changes relative to the newly read narrow and preceding windows."""
import json
from collections import Counter
from statistics import median,quantiles
from windows import H,rows
from read_windows import MODELS
def both(r,f):return bool(r['display']['quote']) and all(v['stance']==r[f] for v in r['votes'].values())
def main():
    allrows=rows(H/'judgments.jsonl')
    report={}
    for mode in ('final','history'):
        clean=[r for r in allrows if r['mode']==mode and not r['extra']]
        keyed={(r['id'],r['unit']):r for r in clean}
        stats={}
        for u in ['quote','sentence','neighbor']:
            rr=[r for r in clean if r['unit']==u];lens=[len(r['display']['quote']) for r in rr]
            d=dict(n=len(rr),covered=sum(n>0 for n in lens),median_chars=median(lens),p75_chars=quantiles(lens,n=4,method='inclusive')[2],
                   longer_than_quote=sum(len(r['display']['quote'])>len(keyed[r['id'],'quote']['display']['quote']) for r in rr),
                   longer_than_sentence=sum(len(r['display']['quote'])>len(keyed[r['id'],'sentence']['display']['quote']) for r in rr),
                   disagree=sum(len({v['stance'] for v in r['votes'].values()})>1 for r in rr),
                   both_insufficient=sum(all(v['stance']=='insufficient' for v in r['votes'].values()) for r in rr))
            for f in ('gold','pred'):
                d[f]=sum(both(r,f) for r in rr)
                d[f+'_by_reader']={m:sum(r['votes'][m]['stance']==r[f] for r in rr) for m in MODELS}
                for old in ['quote','sentence']:
                    if old=='sentence' and u!='neighbor':continue
                    a=[(both(keyed[r['id'],old],f),both(r,f)) for r in rr]
                    d[f+'_relative_to_'+old]=dict(recovered=sum(not prev and new for prev,new in a),lost=sum(prev and not new for prev,new in a))
            stats[u]=d
        report[mode]=stats
    (H/'metrics.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
if __name__=='__main__':main()
