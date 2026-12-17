"""Audit unchanged intervention lengths on captured initial public responses offline."""
import argparse
from collections import Counter
import json
from pathlib import Path
from transformers import AutoTokenizer
from feedback import HERE,TOKENIZER_HASHES,sha
from run import CONTRACT,draft_text,inputs,payload,read,revision_system

FEEDBACK_PIN="c830b6df04febd62d292e26b8d1c0b689621ef5cabedbfbaadcbefd249d0afb9"

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("initial",type=Path)
    parser.add_argument("receipt",type=Path)
    parser.add_argument("--tokenizer",type=Path,default=Path("/private/tmp/bm-attr27-tokenizer"))
    args=parser.parse_args()
    for name,pin in TOKENIZER_HASHES.items():
        assert sha(args.tokenizer/name)==pin,name
    tok=AutoTokenizer.from_pretrained(args.tokenizer,local_files_only=True)
    file=HERE/"frozen-feedback.jsonl"
    assert sha(file)==FEEDBACK_PIN
    feedback={r["id"]:r for r in read(file)}
    rows,splits=inputs()
    records=read(args.initial)
    originals={r["id"]:r for r in records}
    assert len(records)==len(originals)==len(rows)==96 and set(originals)==set(splits)
    contract=json.loads(CONTRACT.read_text())
    lengths=[]
    for row in rows:
        i=row["id"]
        if not feedback[i]["trigger"]:
            continue
        draft=draft_text(originals[i]["raw"])
        entry={"id":i,"split":splits[i]}
        for arm in ("grounded","generic"):
            system=revision_system(contract["system"],draft,feedback[i][arm])
            body=payload(row,system,contract["tool"])
            ids=tok.apply_chat_template(body["messages"],tools=body["tools"],tokenize=True,
                   return_dict=False,add_generation_prompt=True,**body["chat_template_kwargs"])
            entry[arm]=len(ids)
        entry["delta"]=entry["grounded"]-entry["generic"]
        lengths.append(entry)
    assert len(lengths)==48
    report=dict(initial_sha256=sha(args.initial),feedback_sha256=FEEDBACK_PIN,runner_sha256=sha(HERE/"run.py"),
                tokenizer=TOKENIZER_HASHES,native=len(originals),tested=len(lengths),
                delta_counts=dict(Counter(r["delta"] for r in lengths)),rows=lengths)
    args.receipt.parent.mkdir(parents=True,exist_ok=True)
    blob=json.dumps(report,indent=2)+"\n"
    if args.receipt.exists() and args.receipt.read_text()!=blob:
        raise ValueError("Existing receipt differs")
    args.receipt.write_text(blob)
    print(report["delta_counts"],sha(args.receipt))

if __name__=="__main__":
    main()
