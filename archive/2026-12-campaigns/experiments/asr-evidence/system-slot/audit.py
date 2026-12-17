"""Combine previously captured states with verified preceding DSTC2 system act metadata."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import tarfile

HERE = Path(__file__).resolve().parent
REPL = HERE.parent / "replication"
ARCHIVE = Path.home() / "bm-work/sites/admissibility-asr-evidence-20261203"
PINS = {
    "dev": ("dstc2_traindev", "e76088617349476ed82671c91f15151a640932b7dd8f376bee96925341642d9e"),
    "test": ("dstc2_test", "92164700161683f7301f3cf6a0fcf8f7a7ec769a9ea7733f9ac49773c6b1c560"),
}


def lines(path):
    return [json.loads(l) for l in path.read_bytes().splitlines()]


def read_system(split):
    name,pin = PINS[split]
    source = ARCHIVE / (name+".tar.gz")
    assert hashlib.sha256(source.read_bytes()).hexdigest() == pin
    metadata = {}
    counts = Counter()
    with tarfile.open(source) as tar:
        manifest = tar.extractfile(f"scripts/config/dstc2_{split}.flist")
        names = {"data/"+l for l in manifest.read().decode().splitlines() if l}
        for item in tar:
            path = Path(item.name)
            if path.name != "log.json" or str(path.parent) not in names:
                continue
            counts["dialogues"] += 1
            for turn in json.load(tar.extractfile(item))["turns"]:
                acts = [a for a in turn["output"]["dialog-acts"] if a["act"] == "expl-conf"]
                if not acts:
                    continue
                entries = [s for a in acts for s in a["slots"]]
                slots = [s[0] for s in entries]
                known = len(slots) == 1 and slots[0] in {"food","area","pricerange"}
                category = "single/"+slots[0] if known else "fallback/"+"+".join(sorted(slots))
                counts["all_questions"] += 1
                counts[category] += 1
                counts["without_asr_top"] += not bool(turn["input"]["live"]["asr-hyps"])
                key = hashlib.sha256(f"{path.parent}#{turn['turn-index']}".encode()).hexdigest()[:16]
                assert key not in metadata
                metadata[key] = slots[0] if known else None
        assert counts["dialogues"] == len(names)
    return metadata,counts


def main():
    gold = {r["id"]:r for r in lines(REPL/"consensus.jsonl")}
    path = ARCHIVE/"replication/model/native.jsonl"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == "9c7c5c44fb6e72f1fc7e0720dd5da75e3e3e7e1f24a95d69ead81ab8e887d2d1"
    pred = {r["id"]:json.loads(r["raw"]["choices"][0]["message"]["content"]) for r in lines(path)}
    assert len(pred)==len(gold)==198 and set(pred)==set(gold)
    coverage,details={},[]
    pairs=lines(REPL/"manifest.jsonl")
    for split in PINS:
        meta,coverage[split]=read_system(split)
        for row in (r for r in pairs if r["split"]==split):
            slot=meta[row["pair"]]
            manual=gold[row["views"]["human"]]
            for view,id in row["views"].items():
                ref=gold[id]; p=pred[id]
                assert not ref["disputed"]
                state=p.get("state"); subject=p.get("subject"); combined=slot or subject
                details.append(dict(split=split,view=view,pair=row["pair"],act_slot=slot,state=state,
                    original_subject=subject,combined_subject=combined,ref_state=ref["state"],ref_subject=ref["subject"],
                    human_state=manual["state"],human_subject=manual["subject"],
                    correct_before=(state,subject)==(ref["state"],ref["subject"]),
                    correct_after=(state,combined)==(ref["state"],ref["subject"]),
                    matches_manual=(state,combined)==(manual["state"],manual["subject"])))
    assert len(details)==198
    result={}
    for split in ("dev","test","all"):
        for view in ("human","asr"):
            rows=[r for r in details if r["view"]==view and split in ("all",r["split"])]
            c=Counter(n=len(rows))
            for r in rows:
                for k in ("correct_before","correct_after","matches_manual"):
                    c[k]+=int(r[k])
                c["raw_matches_manual"]+=(r["state"],r["original_subject"])==(r["human_state"],r["human_subject"])
                c["changed_subject"]+=r["original_subject"]!=r["combined_subject"]
                c["gain"]+=r["correct_after"] and not r["correct_before"]
                c["regression"]+=r["correct_before"] and not r["correct_after"]
                c["remaining_state"]+=r["state"]!=r["ref_state"]
                c["remaining_subject"]+=r["combined_subject"]!=r["ref_subject"]
                c["display_differs_manual"]+=(r["ref_state"],r["ref_subject"])!=(r["human_state"],r["human_subject"])
                tag="correct" if r["correct_after"] else "wrong"
                c[f"display_{tag}/manual_"+("correct" if r["matches_manual"] else "wrong")]+=1
            result[split+"/"+view]=c
    (HERE/"metrics.json").write_text(json.dumps(dict(coverage=coverage,score=result),indent=2,sort_keys=True)+"\n")
    (HERE/"rows.jsonl").write_text("".join(json.dumps(r,sort_keys=True)+"\n" for r in details))
    print(coverage)
    for k,c in result.items():
        print(k,c)


if __name__=="__main__":
    main()
