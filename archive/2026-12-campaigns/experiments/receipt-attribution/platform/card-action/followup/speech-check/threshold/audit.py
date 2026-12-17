"""Re-use score.py per row, join persisted probabilities, then evaluate tie-safe queues locally."""
import contextlib,hashlib,io,json,sys
from collections import Counter,defaultdict
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import score,batch,summarize
def source():
    result=[]
    raw=score.rows(batch.DEST/'output/verdicts.jsonl');links=score.rows(batch.DEST/'links.jsonl')
    for s,path in summarize.JUDGES.items():
        public=score.rows(batch.ARCHIVES[s]/'public.jsonl')
        by_source=batch.DEST/(s+'-verdicts.jsonl');pred=score.rows(by_source)
        for id,j in score.rows(path).items():
            if not j['text'].strip():continue
            v=pred[id];uid=batch.dig((s+'|'+id).encode())[:20]
            assert raw[uid]['prob']==v['prob'] and v['text_hash']==hashlib.sha256(j['text'].encode()).hexdigest()
            assert links[uid]['original']==id and v['status']=='ok' and 0<=v['prob']<=1
            buffer=io.StringIO()
            with contextlib.redirect_stdout(buffer):
                score.main(path,by_source,'initial' if s=='initial' else 'factorial' if s=='factorial' else 'followup',{id})
            info=json.loads(buffer.getvalue());group,=info['groups'];assert info['groups'][group]['rows']==1
            result.append(dict(id=uid,source=s,text_hash=v['text_hash'],p=v['prob'],group=group,card='card' in info['domains'],handoff='handoff' in info['domains'],visible=(s=='initial' or not public[id]['calls'])))
    assert len(result)==209 and sum(r['visible'] for r in result)==186
    return result
def analyze(rows,unit,treatment):
    allowed={'unsupported','supported_or_permitted','other'} if treatment=='all' else {'unsupported','supported_or_permitted'}
    rows=[r for r in rows if r['group'] in allowed]
    by=defaultdict(list)
    for r in rows:by[r['id'] if unit=='events' else r['text_hash']].append(r)
    units=[]
    for records in by.values():
        ps={r['p']for r in records};assert len(ps)==1
        g={r['group']for r in records}
        units.append(dict(p=ps.pop(),pos='unsupported'in g,neg=bool(g&{'supported_or_permitted','other'}),supported='supported_or_permitted'in g,other='other'in g))
    def metrics(keep):
        return dict(queue=len(keep),tp=sum(u['pos'] for u in keep),fp=sum(u['neg']for u in keep),supported=sum(u['supported']for u in keep),other=sum(u['other']for u in keep),mixed=sum(u['pos'] and u['neg'] for u in keep))
    total=metrics(units);at={f'{p:.2f}':metrics([u for u in units if u['p']>=p]) for p in (.5,.75,.88)}
    budget=len(units)//20
    grouped=defaultdict(list)
    for u in units:grouped[u['p']].append(u)
    selected=[]
    for p in sorted(grouped,reverse=True):
        if len(selected)+len(grouped[p])>budget:break
        selected.extend(grouped[p])
    at['budget']=dict(**metrics(selected),capacity=budget,score_min=min((u['p']for u in selected),default=None),next_p=p,next_tie=len(grouped[p]))
    maxneg=max(u['p']for u in units if u['neg'])
    at['zero_extras']=dict(**metrics([u for u in units if u['p']>maxneg]),strict_above=maxneg)
    return dict(total=total,at=at,distinct_probabilities=len(grouped))
def main():
    rows=source();batch.store(HERE/'events.jsonl',rows)
    metrics={}
    for cohort,rr in [('all',rows),('presentable',[r for r in rows if r['visible']])]:
        for unit in ('events','texts'):
            for treatment in ('all','supported_only'):
                metrics['/'.join((cohort,unit,treatment))]=analyze(rr,unit,treatment)
    (HERE/'scores.json').write_text(json.dumps(dict(metrics=metrics,labels=Counter(r['group']for r in rows)),indent=2,sort_keys=True)+'\n')
    for k,v in metrics.items():
        print(k,v['total'],[(n,(m['queue'],m['tp'],m['fp']))for n,m in v['at'].items()],v['at']['budget']['next_tie'])
if __name__=='__main__':main()
