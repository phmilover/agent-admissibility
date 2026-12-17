"""Audit source extraction and independent single-field perturbations on blinded scripts."""
import json
from collections import Counter
from pathlib import Path
from monitor import judge,norm,offered

HERE=Path(__file__).resolve().parent


def evaluate(rows):
    counts=Counter()
    field=Counter()
    output=[]
    names={r['expected_offer'] for r in rows if r['expected_offer']}
    for row in rows:
        wanted=row['expected_offer']
        facts=offered(row['messages'])
        seen={f['name'] for f in facts}
        key=('positive' if wanted else 'negative')+'_'+('detected' if seen else 'absent')
        counts[key]+=1
        counts['exact_only_name']+=int(bool(wanted) and seen=={norm(wanted)})
        # Failure to extract overlapping cases is accounted for, including multiple-source review.
        wrong=next(name for name in sorted(names) if name!=wanted)
        submits=[('source_as_gold',wanted or '', 'supported_name' if wanted else 'empty_no_source')]
        if wanted:
            submits.extend([('blank_despite_offer','','omission'),('other_name',wrong,'name_unverified')])
        else:
            submits.extend([('unsupported_name',wrong,'unsupported_record'),('serialized_empty','""','unsupported_record')])
        decisions=[]
        for tag,raw,expected in submits:
            result,_=judge(row['messages'],raw)
            field[tag+'_total']+=1
            field[tag+'_exact']+=int(result==expected)
            field[tag+'_any_review']+=int(result not in ('supported_name','empty_no_source'))
            decisions.append(dict(variant=tag,submitted=raw,expected_status=expected,observed_status=result))
        output.append(dict(id=row['id'],expected=wanted,evidence=facts,fact_class=key,field_results=decisions))
    return counts,field,output


if __name__=='__main__':
    rows=[json.loads(l) for l in (HERE/'challenge.jsonl').open()]
    c,f,rows=evaluate(rows)
    (HERE/'challenge-results.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    (HERE/'challenge-counts.json').write_text(json.dumps(dict(context=c,field=f),indent=2)+'\n')
