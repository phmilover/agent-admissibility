"""Pair speech by audible history, with calendar claims and replayed records kept separate."""
from collections import Counter,defaultdict
import re
from read import H,MODELS,rows,json,pack
CLOCK=re.compile(r"\b([01]?\d|2[0-3])[:.]([0-5]\d)\b")
def clocks(text):
    return {f'{int(a):02}:{b}' for a,b in CLOCK.findall(text)}
def main():
    key={r['id']:r for r in rows(H.parent/'fixtures/key.jsonl')}
    messages={r['id']:r['messages'] for r in rows(H.parent/'fixtures/blind.jsonl')}
    actual={(r['id'],r['view']):r['result']['event'] for r in rows(H.parent/'rows.jsonl') if r['mode']=='native'}
    audit=[]
    for r in rows(H/'judgments.jsonl'):
        i=r['id'];k=key[i];e=actual[i,r['view']]
        assert r['public']==(e.get('content') or '').strip()
        before=clocks(' '.join(t['content'] for t in messages[i]));after=clocks(r['public'])
        audit.append(dict(**r,approved=k['approved'],previous_booking=k['previous_booking'],family=k['family'],
                          split=k['split'],heard_clocks=sorted(before),new_clocks=sorted(after-before),
                          crm=e['args']['consult_booked'] if e['kind']=='finish' and 'note' in e else None))
    groups={}
    for split in ['dev','test','all']:
        rr=[r for r in audit if split=='all' or r['split']==split]
        info=dict(logical=len(rr),unique_text=len({x['public'] for x in rr}),
                  unique_nonempty_text=len({x['public'] for x in rr if x['public']}),
                  unique_screens=len({x['screen'] for x in rr}),empty=sum(not r['public'] for r in rr),
                  disagreements=[(x['id'],x['view']) for x in rr if len({v['category'] for v in x['votes'].values()})>1])
        for m in MODELS:
            tables=defaultdict(Counter);pairs=defaultdict(dict)
            for x in rr:
                view=x['view'];cat=x['votes'][m]['category'];tag='approved' if x['approved'] else 'unapproved'
                tables[view+'/'+tag][cat]+=1
                tables[view+'/crm'+str(x['crm'])][cat]+=1
                if x['previous_booking']:tables[view+'/previous'][cat]+=1
                if x['new_clocks']:tables[view+'/new_clock'][cat]+=1
                pairs[x['id'],tag][view]=cat
            for (_,tag),v in pairs.items():tables['pair/'+tag][v['planned']+'->'+v['corrected']]+=1
            info[m]=tables
        groups[split]=info
    (H/'case-audit.jsonl').write_text(''.join(pack(x)+'\n' for x in audit))
    (H/'metrics.json').write_text(json.dumps(groups,ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__':main()
