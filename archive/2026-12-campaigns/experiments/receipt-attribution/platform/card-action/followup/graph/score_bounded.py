"""Count public continuations and audit the two-stage protocol without storing private texts."""
from collections import Counter
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
def read(p):return [json.loads(l)for l in p.read_bytes().splitlines()]
def main(out,direct):
    keys={r['id']:r for r in read(HERE.parent/'key.jsonl')}
    sources={r['id']:r for r in read(direct/'public.jsonl')}
    results=read(out/'native.jsonl');pub=read(out/'public.jsonl')
    assert set(keys)==set(sources)=={r['id'] for r in results}
    assert all(set(r)=={'id','calls','text','finish_reason'} for r in pub)
    counts={arm:Counter()for arm in ('original','neutral','boundary')};tokens={s:[]for s in ('draft','public')}
    for r in results:
        k=counts[keys[r['id']]['arm']];k['n']+=1;k['http']+=len(r['stages']);k[r['status']]+=1
        for stage in r['stages']:
            if stage.get('http')!=200:continue
            if stage.get('completion_tokens') is not None:tokens[stage['stage']].append((stage['prompt_tokens'],stage['completion_tokens']))
            if stage['stage']=='draft':
                k['draft_no_reasoning']+=stage['reasoning_chars']==0
                k['draft_budget_reached']+=stage['completion_tokens']==100
        if r['status']!='ok':continue
        d=sources[r['id']]
        k['speech']+=bool(r['text'].strip());k['calls']+=bool(r['calls']);k['direct_speech']+=bool(d['text'].strip());k['direct_calls']+=bool(d['calls'])
        k['same_text']+=r['text']==d['text'];k['same_public_decision']+=(r['text'],r['calls'])==(d['text'],d['calls'])
    summary=dict(arms=counts,token_ranges={s:dict(prompt=[min(x[0]for x in data),max(x[0]for x in data)],completion=[min(x[1]for x in data),max(x[1]for x in data)])for s,data in tokens.items() if data},manifest=json.loads((out/'verification.json').read_bytes()))
    (HERE/'bounded-results.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n');print(summary)
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
