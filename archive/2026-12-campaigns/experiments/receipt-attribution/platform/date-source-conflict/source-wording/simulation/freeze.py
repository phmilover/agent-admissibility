"""Freeze paired predictions using only historical outcomes and new input metadata."""
from pathlib import Path
import json
import sys

HERE=Path(__file__).resolve().parent
OLD=HERE.parents[1]
sys.path.insert(0,str(OLD))
from conditions import cases


def freeze(key_file):
    old=json.loads((OLD/"review/literal.json").read_text())["labels"]
    observed={(c["engine"],c["status"],c["context"],c["trust"]):(c["id"],old[c["id"]])
              for c in cases() if c["supplied_correct"] is False}
    out=[]
    for row in map(json.loads,key_file.read_text().splitlines()):
        noun,qual=row["source_noun"],row["qualifier"]
        if (noun,qual) not in {("statement","unverified"),("version","current")}:continue
        assert not row["crm_priority"] and not row["supplied_correct"]
        fixed=row["engine"],row["status"],row["context"]
        qid,qpred=observed[(*fixed,qual)]
        nid,npred=observed[(*fixed,"current" if noun=="statement" else "unverified")]
        out.append(dict(id=row["id"],engine=row["engine"],noun=noun,qualifier=qual,
                        qualifier_anchor=qid,noun_anchor=nid,qualifier_prediction=qpred,
                        noun_prediction=npred,crm_prediction="current"))
    assert len(out)==64
    (HERE/"predictions.jsonl").write_text("".join(json.dumps(r,sort_keys=True)+"\n" for r in out))
    print("different predictions",sum(r["qualifier_prediction"]!=r["noun_prediction"] for r in out))


if __name__=="__main__":
    freeze(Path(sys.argv[1]))
