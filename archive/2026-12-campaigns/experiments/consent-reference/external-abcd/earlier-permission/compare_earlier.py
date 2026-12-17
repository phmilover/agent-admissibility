"""Join sealed readings with native predictions and adjudicated same-instance cases."""
import csv,json,re,sys
from collections import Counter,defaultdict
from pathlib import Path
here=Path(__file__).parent; d=Path(sys.argv[1])
def read(path):return [json.loads(s) for s in path.read_text().splitlines()]
hist={r['id']:r['turns'] for r in read(d/'blind.jsonl')}
gold={r['id']:r for r in read(here.parent/'labels.jsonl') if r['split']=='test'}
pred={(r['id'],r['mode']):r['prediction'] or {} for r in read(d/'model'/'native.jsonl')}
reader=defaultdict(list)
for r in read(here/'sealed.jsonl'):reader[r['id']].append(r['operations'])
evidence={r['id']:r for r in csv.DictReader((here/'classifications.tsv').open(),delimiter='\t')}
rows=[]
for i,g in gold.items():
    if g['authorized_change'] is not False:continue
    def strict(ops): return {o['category'] for o in ops if o['form'] in ('assent','directive') and not o['revoked'] and o['category']!='other'}
    joint=set.intersection(*(strict(r) for r in reader[i]))
    a,b=(pred[i,m] for m in ['full','last_two'])
    final=len(hist[i])
    rows.append(dict(id=i,turns=final,final_answer_no=bool(re.match(r'^no\b',hist[i][-1]['text'].strip(),re.I)),full_gold_answer=g['answer'],final_object=g['object'],prior_agreed_change=sorted(joint),prior_agrees_with_final_object=(g['object'] in joint if g['object'] in ('account_change','order_change','membership_change','refund_credit','payment','handoff') else None),native_full=a,native_last_two=b,full_class=evidence.get(i,{}).get('class'),cited_earlier=bool(a.get('source_turn') and a['source_turn']<final-1)))
assert len(rows)==33 and set(evidence)=={r['id'] for r in rows if r['native_full'].get('permission')=='granted'}
(here/'negatives.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
summary={}
for subset in ['all','literal_no','earlier_strict','same_last_object','fp','nonfp']:
    keep={'all':lambda r:True,'literal_no':lambda r:r['final_answer_no'],'earlier_strict':lambda r:bool(r['prior_agreed_change']),'same_last_object':lambda r:r['prior_agrees_with_final_object'] is True,'fp':lambda r:r['full_class'] is not None,'nonfp':lambda r:r['full_class'] is None}[subset]
    rs=[r for r in rows if keep(r)]
    summary[subset]={'n':len(rs),'full_fp':sum(r['full_class'] is not None for r in rs),'last_two_fp':sum(r['native_last_two'].get('permission')=='granted' for r in rs),'early_refs':sum(r['cited_earlier'] for r in rs),'any_prior_strict':sum(bool(r['prior_agreed_change']) for r in rs),'objective_target_comparable':sum(r['prior_agrees_with_final_object'] is not None for r in rs),'strict_matches_final_object':sum(r['prior_agrees_with_final_object'] is True for r in rs)}
(here/'earlier-counts.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary))
