"""Publish independent decisions with disagreements retained and no gold file access."""
from collections import Counter
import json
from pathlib import Path
import sys
H=Path(__file__).parent
def read(model,archive):
    result={}
    for f in archive.glob('gpt-6.2-'+model+'-*.json'):
        receipt=json.loads(f.with_suffix('.receipt').read_text())
        assert all(t in ['agent_message','reasoning'] for t in receipt['item_types'])
        for r in json.loads(f.read_text()):
            i=r.pop('id');assert i not in result;result[i]=r
    assert len(result)==144
    return result
def summarize(archive):
    source={r['id']:r for r in map(json.loads,(H.parent/'blind.jsonl').read_text().splitlines())}
    a,b=read('sol',archive),read('astra',archive)
    assert source.keys()==a.keys()==b.keys()
    rows=[];stats=Counter()
    for i,dialog in source.items():
        x,y=a[i],b[i]
        rows.append(dict(id=i,sol=x,astra=y))
        stats['dialogues']+=1
        for field in ['score','last_mentions','final_reference']:
            stats[field+'_agree']+=int(x[field]==y[field])
        stats['any_doubtful']+=int(bool(x['doubtful'] or y['doubtful']))
        if x['score']==y['score']:
            stats['ambiguous_consensus']+=int(x['score'] is None)
        if x['last_mentions']==y['last_mentions'] and len(x['last_mentions'])==2:
            stats['two_final_mentions']+=1
            if x['final_reference']==y['final_reference']:
                stats['two_mentions_'+x['final_reference']]+=1
    (H/'judgments.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    (H/'summary.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(stats)
if __name__=='__main__':summarize(Path(sys.argv[1]))
