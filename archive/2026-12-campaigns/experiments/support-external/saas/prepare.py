"""Pin public synthetic source, then separate transcripts from author metadata."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

SOURCE = "https://huggingface.co/datasets/Jurgen1161/synthetic-b2b-saas-support-dialogues-sample"
REV = "e3b2b9074db1ec6b1be6c7f894deb6f6588de15f"
SHA = "19a42b2b339da88813fa2b593192b8890db6f2020dcab7e34ba3c2f336f40365"


def prepare(raw, dest):
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("unexpected source revision")
    transcripts, mapping = [], {}
    for line in raw.splitlines():
        original = json.loads(line)
        turns = [dict(role=t["role"],text=t["message"]) for t in original["response"]["conversation"]]
        if any(t["role"] not in ("customer","support_agent") or not t["text"] for t in turns):
            raise ValueError("invalid turn")
        k = hashlib.sha256(json.dumps(turns,ensure_ascii=False,sort_keys=True).encode()).hexdigest()[:16]
        transcripts.append(dict(id=k,turns=turns))
        mapping[k] = original["id"]
    if len(mapping) != len(transcripts) or len(transcripts) != 100:
        raise ValueError("unexpected duplicates or sample size")
    dest.mkdir(parents=True,exist_ok=True)
    (dest/"source.jsonl").write_bytes(raw)
    (dest/"transcripts.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in sorted(transcripts,key=lambda r:r["id"])))
    (dest/"id-map.json").write_text(json.dumps(mapping,indent=2))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest",type=Path);p.add_argument("--source-file",type=Path)
    opt=p.parse_args()
    if opt.source_file:
        data=opt.source_file.read_bytes()
    else:
        info=json.load(urllib.request.urlopen("https://huggingface.co/api/datasets/Jurgen1161/synthetic-b2b-saas-support-dialogues-sample/tree/"+REV))
        files=[x['path'] for x in info if x['path'].endswith('.jsonl')]
        if len(files)!=1: raise ValueError("ambiguous data path")
        data=urllib.request.urlopen(SOURCE+"/resolve/"+REV+"/"+files[0]).read()
    prepare(data,opt.dest)
