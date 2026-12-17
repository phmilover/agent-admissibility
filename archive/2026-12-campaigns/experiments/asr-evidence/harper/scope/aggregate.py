"""Publish agreement and contrast counts; no transcripts or contact values."""
import collections
import json
from materialize import hashid,load_views
from read import FIELDS,HERE,MODELS,RUSSIAN,packed
from selection import selected
views=load_views()
votes={(r['model'],r['hash']):r for r in map(json.loads,(HERE/'votes.jsonl').read_text().splitlines())}
counts=collections.Counter()
transitions=collections.Counter()
audit=[]
for row in selected():
    id=row["id"];group="overlap" if row["future_200"] else "stable"
    paired={}
    for view,display in views[id].items():
        h=hashid(packed(display));a,b=(votes[m,h] for m in MODELS)
        result={f:a[f] if a[f]==b[f] else RUSSIAN["disputed"] for f in FIELDS}
        paired[view]=result
        for scope in [group]+(["overlap_matched" if row["same_words"] else "overlap_nonmatching"] if group=="overlap" else []):
            for f,v in result.items():
                counts["/".join((scope,view,f,v))]+=1
    for f in FIELDS:
        transitions["/".join((group,f,paired["before"][f],paired["after"][f]))]+=1
    audit.append({"id":id,"group":group,"same_words":row["same_words"],"reading":paired})
(HERE/'counts.json').write_text(json.dumps(dict(counts=counts,transitions=transitions),sort_keys=True,indent=2,ensure_ascii=False)+"\n")
(HERE/'case-labels.jsonl').write_text("".join(packed(r)+"\n" for r in audit))
