"""Count complete semantic agreement and disagreements with denominators by channel."""
from collections import Counter
import json
from review import H, FLAGS, MODELS, rows, dump

def main():
    data=rows(H/'judgments.jsonl')
    key={r['id']:r for r in rows(H.parent/'fixtures/test-key.jsonl')}
    out={}
    for f,flags in FLAGS.items():
        subset=[r for r in data if r['field']==f]
        assert len(subset)==48
        stats={'records':sum(r['recorded'] for r in subset),'nonempty':sum(bool(r['value']) for r in subset),
               'unique_text':len({r['value'] for r in subset if r['value']}),'flags':{}}
        for flag in flags:
            cases=[]
            for r in subset:
                if not r['votes']:continue
                votes=[bool(r['votes'][m]['labels'][flag]) for m in MODELS]
                cases.append((r['id'],sum(votes),key[r['id']]['booked']))
            stats['flags'][flag]=dict(both=sum(n==2 for _,n,_ in cases),
                     either=sum(n>0 for _,n,_ in cases),disputed=[i for i,n,_ in cases if n==1],
                     both_by_expected_booking={str(booked):sum(n==2 and b==booked for _,n,b in cases) for booked in [False,True]})
        out[f]=stats
    (H/'metrics.json').write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n')
    print(dump(out))
if __name__=='__main__':main()
