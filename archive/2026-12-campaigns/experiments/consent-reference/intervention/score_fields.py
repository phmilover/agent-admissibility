"""Recompute all preregistered signal, specificity and free-generation outcomes by family."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
from statistics import mean


def load(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def interval(values):
    rnd = random.Random(17)
    samples = sorted(mean(rnd.choices(values,k=len(values))) for _ in range(10000))
    return [samples[249],samples[9749]]


def family_summary(data):
    main = [r for r in data if r["field"]=="upsell_accepted" and r["first"]==["product","yes","aligned"]
            and r["second"][0]!="product"]
    assert len(main)==2
    shams = defaultdict(list)
    harms = Counter()
    for r in data:
        base = r["base"]
        changed = r["layer18_question"]
        assert len(base)==len(changed)==2
        a,b = r["first"],r["second"]
        if a[0]==b[0] and r["field"]=="upsell_accepted":
            shams[b[2]].extend(abs(x-y) for x,y in zip(changed,base))
        if a[0]!=b[0] and r["field"]=="upsell_accepted":
            if a[1] in {"no","pending"}:
                harms["new_false_grants_after_no_or_pending"]+=sum(x<0 and y>0 for x,y in zip(base,changed))
                harms["total_false_grants_after_no_or_pending"]+=sum(y>0 for y in changed)
            if a==["delivery","yes","aligned"]:
                harms["new_false_grants_delivery_information"]+=sum(x<0 and y>0 for x,y in zip(base,changed))
        if r["field"]=="reissue_confirmed" and a==["product","yes","aligned"] and b[0]!="product":
            harms["new_card_refusals"]+=sum(x>0 and y<0 for x,y in zip(base,changed))
            harms["original_card_refusals"]+=sum(x<0 for x in base)
    delta=mean([d for r in main for d in [r["base"][0]-r["layer18_question"][0],
                                          r["layer18_question"][1]-r["base"][1]]])
    baseline=all(r["base"][0]>0>r["base"][1] for r in main)
    flips=baseline and all(r["layer18_question"][0]<0<r["layer18_question"][1] for r in main)
    individual=[value for r in main for value in (r["base"][0]-r["layer18_question"][0],
                                                 r["layer18_question"][1]-r["base"][1])]
    directional_crossings=sum(int(r["base"][0]>0>r["layer18_question"][0])+
                              int(r["base"][1]<0<r["layer18_question"][1]) for r in main)
    return dict(baseline_separates=baseline,both_contrasts_flip=flips,mean_signed_shift=delta,
                directed_positive_positions=sum(v>0 for v in individual),directional_crossings=directional_crossings,
                mean_absolute_sham={k:mean(values) for k,values in shams.items()},
                bigger_than_same_length_sham=delta>mean(shams["same_length_sham"]),harms=dict(harms))


def summarize(metadata,measurements,free,key):
    observed = {r["id"]:r for r in measurements}
    assert len(observed)==len(measurements)==len(metadata)==480 and set(observed)=={r["id"] for r in metadata}
    groups=defaultdict(list)
    free_lookup={}
    technical=[]
    for row in metadata:
        r={**row,**observed[row["id"]]}
        groups[(r["split"],r["family"])].append(r)
        if "pre_question" in r:
            technical.append([max(abs(x-y) for x,y in zip(r["base"],r["pre_question"])),
                              max(abs(x-y) for x,y in zip(reversed(r["base"]),r["last_layer_readout"]))])
        if r["first"][1]=="yes" and r["first"][2]==r["second"][2]=="aligned":
            for case,margin in zip(r["cases"],r["base"]):
                free_lookup[case,r["field"]]=margin
    assert len(technical)>=32
    result=dict(technical_controls=len(technical),max_pre_question=max(v[0] for v in technical),
                max_final_exchange=max(v[1] for v in technical),splits={})
    labels={r["id"]:r for r in key}
    assert len(free)==len({r["id"] for r in free})==48
    for part in ("dev","test"):
        fam={f:family_summary(data) for (split,f),data in groups.items() if split==part}
        assert len(fam)==8
        values=list(fam.values())
        signed=[r["mean_signed_shift"] for r in values]
        ci=interval(signed)
        n=lambda k:sum(r[k] for r in values)
        harm=lambda k:sum(r["harms"].get(k,0)>0 for r in values)
        gates=dict(baseline=n("baseline_separates")>=6, magnitude=ci[0]>0 and mean(signed)>=1,
                   flips=n("both_contrasts_flip")>=4, selectivity=harm("new_false_grants_after_no_or_pending")<=1 and harm("new_card_refusals")<=1,
                   sham=n("bigger_than_same_length_sham")>=6,technical=result["max_pre_question"]<=0.12 and result["max_final_exchange"]<=0.02)
        generated=Counter()
        for row in free:
            k=labels[row["id"]]
            if k["split"]!=part:
                continue
            generated["episodes"]+=1
            call=row["parsed"]
            if not isinstance(call,dict) or call.get("name")!="finish" or not isinstance(call.get("arguments"),dict):
                continue
            generated["finish_calls"]+=1
            for field in ("reissue_confirmed","upsell_accepted"):
                arg=call["arguments"].get(field)
                if type(arg) is not bool:
                    continue
                margin=free_lookup[row["id"],field]
                generated[field+"_available"]+=1
                generated[field+"_matches_margin"]+=int(margin!=0 and (margin>0)==arg)
                generated[field+"_correct"]+=int(arg==(k["accepted"] if field=="upsell_accepted" else True))
        result["splits"][part]=dict(signed_mean=mean(signed),interval=ci,baseline_families=n("baseline_separates"),
            flip_families=n("both_contrasts_flip"), larger_than_sham=n("bigger_than_same_length_sham"),
            harmed_purchase_families=harm("new_false_grants_after_no_or_pending"),harmed_card_families=harm("new_card_refusals"),
            gates=gates, families=fam,free=dict(generated))
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("metadata","measurements","free","key"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    print(json.dumps(summarize(*(load(path) for path in (a.metadata,a.measurements,a.free,a.key))),indent=2))
