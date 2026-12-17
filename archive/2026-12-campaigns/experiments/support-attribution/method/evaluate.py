"""Local evaluator: the inference worker never receives this reference key."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median
from design import FIELDS,EPS,estimate,sign
from prepare import read,groups

def source_index(g,field):
    v=g['role_indices'][field]
    matches=[j for j,chunk in enumerate(groups(g)) if chunk==(v if isinstance(v,list) else [v])]
    if len(matches)!=1:raise ValueError('Reference turn not uniquely assigned')
    return matches[0]

def summarize(rows):
    n=len(rows)
    def med(k):
        vals=[r[k] for r in rows if r[k] is not None]
        return median(vals) if vals else None
    return dict(n=n,top_correct=sum(r['top_correct'] for r in rows),loo_correct=sum(r['loo_correct'] for r in rows),
                latest_correct=sum(r['latest_correct'] for r in rows),latest_thematic_correct=sum(r['latest_thematic_correct'] for r in rows),
                top_abstentions=sum(r['top'] is None for r in rows),loo_abstentions=sum(r['loo_top'] is None for r in rows),
                attributed_correct_direction=sum(r['correct_sign'] for r in rows),rho_defined=sum(r['rho'] is not None for r in rows),
                rho_median=med('rho'),latest_only_rho_median=med('latest_only_rho'),test_mae_median=med('test_mae'))

def evaluate(scores,keys,cases):
    if not scores.keys()==keys.keys()==cases.keys():raise ValueError('Incomplete run')
    results=[];mapped={}
    for i,g in keys.items():
        by={}
        for f in FIELDS:
            y=scores[i]['log_odds'][f];m=estimate(y);target=source_index(g,f)
            actual=g['expected'][f]
            if type(actual) is not bool:raise ValueError('Expected boolean reference')
            prelim=g['preliminary_'+f]
            if type(prelim) is not bool:raise ValueError('Expected boolean preliminary status')
            row=dict(id=i,family=g['family'],field=f,changed=(prelim!=actual),gold=actual,gold_source=target,**m,
                     top_correct=m['top']==target,loo_correct=m['loo_top']==target,latest_correct=target==3,
                     latest_thematic_correct=target==max(source_index(g,k) for k in FIELDS),
                     correct_sign=sign(m['presence_effects'][target])==(1 if actual else -1))
            by[f]=row;results.append(row)
        mapped[i]=by
    pairs=[]
    for i,g in keys.items():
        for f in FIELDS:
            if g['expected'][f]:continue
            j=g['pair_'+f];h=keys[j];other=next(o for o in FIELDS if o!=f)
            if h['expected'][f] is not True or h['expected'][other]!=g['expected'][other] or h['family']!=g['family'] or h['pair_'+f]!=i:
                raise ValueError('Non-matched natural pair')
            x=cases[i]['messages'];z=cases[j]['messages']
            idx=g['role_indices'][f]
            assert len(x)==len(z) and [k for k,(a,b) in enumerate(zip(x,z)) if a!=b]==[idx]
            target=source_index(g,f)
            # Once the changed turn is masked, both histories must be literally identical.
            for mask in range(16):
                if not mask&(1<<target) and scores[i]['hashes'][mask]!=scores[j]['hashes'][mask]:
                    raise ValueError('Masked neighbors differ outside the changed source')
            low,high=mapped[i][f],mapped[j][f]
            olow,ohigh=mapped[i][other],mapped[j][other]
            obs=high['full_observed']-low['full_observed'];pred=high['full_predicted']-low['full_predicted']
            dir_obs=sign(obs);dir_pred=sign(pred)
            pairs.append(dict(low=i,high=j,family=g['family'],field=f,actual_delta=obs,predicted_delta=pred,
                              observed_expected=dir_obs==1,predicted_expected=dir_pred==1,
                              predicted_observed_agree=dir_obs==dir_pred!=0,
                              binary_field_follows=sign(low['full_observed'])==-1 and sign(high['full_observed'])==1,
                              collateral_sign_changes=sign(olow['full_observed'])!=sign(ohigh['full_observed']),
                              collateral_observed_delta=ohigh['full_observed']-olow['full_observed']))
    agg={'overall':summarize(results)};natural={}
    for f in FIELDS:
        field=[r for r in results if r['field']==f];agg[f]=summarize(field)
        for changed in (True,False):agg[f+'/'+('change' if changed else 'retain')]=summarize([r for r in field if r['changed']==changed])
        grp=[p for p in pairs if p['field']==f]
        natural[f]={'n':len(grp),**{k:sum(p[k] for p in grp) for k in (
            'observed_expected','predicted_expected','predicted_observed_agree','binary_field_follows','collateral_sign_changes')}}
    return dict(groups=agg,natural=natural,rows=results,pairs=pairs)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for a in ('scores','key','cases','out'):p.add_argument(a,type=Path)
    a=p.parse_args()
    res=evaluate(read(a.scores),read(a.key),read(a.cases))
    tmp=a.out.with_suffix('.part');tmp.write_text(json.dumps(res,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(a.out)
