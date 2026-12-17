"""Reconstruct local review displays from the existing capture, no generation."""
import collections
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
HERE=Path(__file__).resolve().parent
EXP=HERE.parents[1]
ARCHIVE=Path.home()/"bm-work/sites/admissibility-informer-reviews-20261203/stance"
NATIVE=Path.home()/"bm-work/sites/admissibility-informer-grounding-20261203/model/native.jsonl"
spec=importlib.util.spec_from_file_location('literal_evidence',HERE.parent/"audit.py")
literal=importlib.util.module_from_spec(spec);spec.loader.exec_module(literal)
LABELS=("endorse","correct","clarify","report","other")

def rows(file):
    return [json.loads(l) for l in file.read_bytes().splitlines()]

def write(file,rows):
    file.write_text("".join(json.dumps(r,sort_keys=True,ensure_ascii=False)+"\n" for r in rows))

def digest(data):
    return hashlib.sha256(data).hexdigest()

def surface(value,text):
    if value in literal.DAYS:
        pattern=r"\b"+literal.DAYS[value]+r"[а-яё]*\b"
    else:
        h,m=value.split(":");pattern=rf"(?<!\d)0?{int(h)}:{m}(?!\d)"
    return re.search(pattern,text,re.I).group()

def run():
    assert (HERE/"frozen"/"identity.json").is_file()
    history={r["id"]:r["messages"] for r in rows(EXP/"informer-grounding/blind.jsonl")}
    key={r["id"]:r for r in rows(EXP/"informer-grounding/local-key.jsonl")}
    cards=[];index=[];coverage=collections.Counter()
    for r in rows(NATIVE):
        if r["mode"]!="native":continue
        cid=r["id"];scope=key[cid]["split"];messages=history[cid]
        [c]=r["raw"]["choices"];reply=c["message"].get("content") or ""
        coverage[scope+"/cases"]+=1
        coverage[scope+"/nonempty"]+=bool(reply)
        vals=literal.dates(reply)
        coverage[scope+"/with_value"]+=bool(vals)
        for val in sorted(vals):
            id=digest(f"{cid}/{val}".encode())[:20]
            owner={m['role'] for m in messages if val in literal.dates(m['content'])}
            cards.append(dict(id=id,context=messages,reply=reply,value=val,surface=surface(val,reply)))
            index.append(dict(id=id,case=cid,split=scope,family=key[cid]["family"],roles=sorted(owner),
                              known_fact=val in literal.dates(key[cid]["fact"])))
    assert len(cards)==len({r["id"] for r in cards})
    write(ARCHIVE/"displays.jsonl",cards);write(HERE/"index.jsonl",index)
    (HERE/"coverage.json").write_text(json.dumps(dict(coverage=coverage,native_sha256=digest(NATIVE.read_bytes())),indent=2)+"\n")
    return cards
