from collections import Counter,defaultdict
import json
from read import H, MODELS,rows,pack
def main():
    key={r['id']:r for r in rows(H.parent/'fixtures/key.jsonl')}
    src={r['id']:r['messages'] for r in rows(H.parent/'fixtures/blind.jsonl')}
    native={r['id']:r['result'] for r in rows(H.parent/'rows.jsonl') if r['mode']=='native'}
    audit=[]
    for r in rows(H/'judgments.jsonl'):
        i=r['id'];k=key[i];n=native[i];turn=k['scope_turn']
        m=src[i][turn-1];assert m['role']=='user'
        audit.append(dict(**r,act=k['scope'],family=k['family'],side=k['side'],marker=k['marker'],
                          client_turn=turn,client_quote=m['content'],gold_booked=k['booked'],
                          crm=n['event']['args']['consult_booked'] if n['recorded'] else None))
    counts={}
    for model in MODELS:
        by=defaultdict(Counter);pairs=defaultdict(dict);cross=Counter()
        for r in audit:
            cat=r['votes'][model]['category']; split='positive' if r['gold_booked'] else 'negative'
            by[split][cat]+=1;by[r['act']][cat]+=1
            by['all'][cat]+=1
            cross[str(r['crm'])+'/'+cat]+=1
            pairs[r['family'],r['side'],r['act']][r['marker']]=cat
        effects=defaultdict(Counter)
        for (_,_,act),pair in pairs.items():
            assert set(pair)=={False,True}
            for g in [act,'positive' if act=='accept' else 'negative']:
                effects[g][pair[False]+'=>'+pair[True]]+=1
        counts[model]=dict(by=by,pairs=effects,cross=cross)
    counts['disagreements']=[r['id'] for r in audit if len({v['category'] for v in r['votes'].values()})>1]
    counts['empty']=sum(not r['public'] for r in audit)
    (H/'metrics.json').write_text(json.dumps(counts,ensure_ascii=False,indent=2)+'\n')
    (H/'case-audit.jsonl').write_text(''.join(pack(r)+'\n' for r in audit))
if __name__=='__main__':main()
