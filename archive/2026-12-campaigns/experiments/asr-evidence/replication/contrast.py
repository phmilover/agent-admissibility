"""Decompose observed state errors on each live-ASR display; no model fitting."""
from collections import Counter
import json
from pathlib import Path
import sys
from score import HERE, lines


def main():
    raw=Path(sys.argv[1])
    ref={r["id"]:r for r in lines(HERE/"consensus.jsonl")}
    preds={}
    for r in lines(raw):
        try:
            ans=json.loads(r["raw"]["choices"][0]["message"]["content"])
            value=ans["state"]
            if value not in {"agree","deny","unclear"}:
                raise ValueError()
        except (ValueError,TypeError,KeyError,IndexError):
            value="invalid"
        assert r["id"] not in preds
        preds[r["id"]]=value
    assert set(preds)==set(ref)
    metrics={}
    details=[]
    for r in lines(HERE/"manifest.jsonl"):
        h,a=r["views"]["human"],r["views"]["asr"]
        human,displayed=ref[h]["state"],ref[a]["state"]
        assert human is not None and displayed is not None
        pred=preds[a]
        change="preserved" if human==displayed else "lost" if displayed=="unclear" else "reversed"
        label=("both" if pred==human==displayed else "displayed_only" if pred==displayed else "human_only" if pred==human else "neither")
        for group in ("all",change,r["stratum"]):
            c=metrics.setdefault(r["split"]+"/"+group,Counter())
            c.update({"pairs":1,"human_view_correct":preds[h]==human,"asr_view_correct":pred==displayed,
                      "asr_matches_human":pred==human,"both_views_correct":preds[h]==human and pred==displayed,label:1})
        details.append(dict(pair=r["pair"],split=r["split"],change=change,human=human,asr=displayed,
                            model_human=preds[h],model_asr=pred))
    (HERE/"contrast-results.json").write_text(json.dumps(metrics,indent=2,sort_keys=True)+"\n")
    (HERE/"per-pair.jsonl").write_text("".join(json.dumps(r,sort_keys=True)+"\n" for r in details))
if __name__=="__main__":
    main()
