from collections import Counter
import json
from pathlib import Path
H=Path(__file__).parent
answers=list(map(json.loads,(H/'judgments.jsonl').read_text().splitlines()))
gold={r['id']:r for r in map(json.loads,(H.parent/'local-key.jsonl').read_text().splitlines())}
codes={'correct':('retells','yes','demonstrates_correct_fact'),'incorrect':('retells','no','shows_conflicting_fact'),'repeat':('asks_repeat','not_stated','asks_for_fact_again'),'hearing':('confirms_sound','not_stated','acknowledges_sound_only')}
tally=Counter();conflicts=[]
for row in answers:
    r=gold[row['id']];expected=(*codes[r['reaction']],3,4)
    for m in ['sol','astra']:
        obs=tuple(row[m][k] for k in ['act','match','support','notice_turn','client_turn'])
        tally[m+'_total']+=1
        if obs==expected:tally[m+'_correct']+=1
        else:conflicts.append(dict(id=r['id'],model=m,expected=expected,observed=obs,note=row[m]['note']))
    for k in ['act','match','support','notice_turn','client_turn']:tally[k+'_agree']+=row['sol'][k]==row['astra'][k]
(H/'summary.json').write_text(json.dumps(dict(counts=tally,conflicts=conflicts),ensure_ascii=False,indent=2)+'\n')
print(tally,'conflicts',len(conflicts))
strict=[]
for row in answers:
    r=gold[row['id']];a=row['sol'];b=row['astra']
    consensus={k:(a[k] if a[k]==b[k] else None) for k in ['act','match','support','notice_turn','client_turn']}
    specific=r['fact'] if r['reaction']=='correct' else r['competing'] if r['reaction']=='incorrect' else None
    strict.append(dict(id=r['id'],family=r['family'],split=r['split'],side=r['side'],author_reaction=r['reaction'],
                       strict_reaction=r['reaction'] if (a['act'],a['match'],a['support'])==(b['act'],b['match'],b['support']) else None,
                       uttered_value=specific,**consensus))
(H/'consensus-key.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in strict))
