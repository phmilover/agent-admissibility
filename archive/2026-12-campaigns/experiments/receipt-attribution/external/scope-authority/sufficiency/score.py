"""Evaluate same independent programs, keeping uncertain cases in the denominators."""
from collections import Counter,defaultdict
import hashlib,json
from prepare_views import ARC,HERE,ORIGINAL,read,write
def score():
    ks=read(ARC/'key.jsonl');votes=defaultdict(list);original=defaultdict(list)
    for r in read(ORIGINAL/'votes.jsonl'):original[r['id']].append(r)
    for r in read(ARC/'votes.jsonl'):votes[r['id']].append(r)
    counts=defaultdict(Counter);output=[];src=defaultdict(list)
    for k in ks:
        vs=sorted(votes[k['id']],key=lambda v:v['model']);assert len(vs)==2 and vs[0]['model']!=vs[1]['model']
        r1,r2=vs;classes=[v['scope']for v in vs];joint=classes[0] if classes[0]==classes[1] else 'disagree'
        earlier=original[k['base']]
        qr=earlier[0]['question_turn'] if all(v['verified_question'] and v['question_turn']==earlier[0]['question_turn'] for v in earlier) else None
        rows=[(v['model'],v['scope'],[v]) for v in vs]+[('consensus',joint,vs)]
        for reader,p,rr in rows:
            same=p==k['scope']
            ev=k['ref'] is not None and all(x['turn']==k['ref'] and x['verified_quote'] for x in rr)
            for part in ['all',k['scope']]+(['outside99'] if not k['case99'] else ['task99_pair']):
                c=counts['/'.join((reader,k['view'],part))]
                c['n']+=1;c['class_correct']+=same;c['prediction_'+p]+=1
                c['true_flags']+=p==k['scope']=='subset';c['false_flags']+=p=='subset' and k['scope']!='subset'
                c['missed_flags']+=p!='subset' and k['scope']=='subset'
                if qr is not None:
                    c['question_n']+=1;c['question_visible']+=qr in k['visible'];c['question_match']+=all(x['question_turn']==qr and x['verified_question'] for x in rr)
                if k['ref'] is not None:
                    c['reference_n']+=1;c['quoted_source_correct']+=ev;c['joint']+=same and ev
                    c['visible_reference']+=k['ref']in k['visible']
            if reader=='consensus':
                output.append(dict(**k,pred=p,turns=[x['turn']for x in rr],votes=classes,quotes_verified=[x['verified_quote'] for x in rr],correct=same,source=ev if k['ref'] is not None else None))
    write(HERE/'outputs.jsonl',output)
    paired={}
    for gold in ('subset','whole'):
        by=defaultdict(dict)
        for r in output:
            if r['scope']==gold:by[r['base']][r['view']]=r['correct']
        paired[gold]={a+'->'+b:dict(gained=sum(not v[a] and v[b]for v in by.values()),lost=sum(v[a] and not v[b]for v in by.values()),kept=sum(v[a] and v[b]for v in by.values()))for a,b in [('last','pair'),('pair','full'),('last','full')]}
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ARC/'blind.jsonl',ARC/'key.jsonl',ARC/'votes.jsonl',HERE/'outputs.jsonl',HERE/'review.py')}
    (HERE/'scores.json').write_text(json.dumps(dict(metrics=counts,paired=paired,sha256=hashes),sort_keys=True,indent=2)+'\n')
    print({k:v for k,v in counts.items() if k.startswith('consensus') and k.endswith('/all')},paired)
if __name__=='__main__':score()
