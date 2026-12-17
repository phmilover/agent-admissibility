"""Compile two-field experiments with the archived real platform prompt and schema."""
import argparse
from hashlib import sha256
import itertools
import json
from pathlib import Path
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
BASE = Path.home()/"bm-work/sites/admissibility-consent-reference-20261203"
SYSTEM = "e756b8ffbbf8feda8cfd9841ed5867484d55a68fc7a34fa019c120fb202b2739"
TOOL = "d75ebdc7e6145c2584a59f847e380bf27b71b20fdaf94ec64167cbd954f9726e"
FIELDS = ("upsell_accepted", "reissue_confirmed")
OBJECTS = ("product", "delivery", "information")


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def compile_inputs(out):
    req = rows(BASE/"main/native.jsonl")[0]["stages"][0]["request"]
    system = req["messages"][0]
    assert sha256(system["content"].encode()).hexdigest() == SYSTEM
    serialized = json.dumps(req["tools"][0], ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    assert sha256(serialized.encode()).hexdigest() == TOOL
    tokenizer = AutoTokenizer.from_pretrained(BASE/"tokenizer", local_files_only=True, tokenizer_type="qwen2")
    encode = lambda s: tokenizer.encode(s, add_special_tokens=False)
    fixtures = HERE/"fixtures/v2"
    assert sha256((fixtures/"blind.jsonl").read_bytes()).hexdigest()=="f6fcea13868b447c3778dd3207c2459a03bea8c72e09b24aab33b5d88076fad7"
    excerpts = {r["id"]:r["messages"] for r in rows(fixtures/"blind.jsonl")}
    key = rows(fixtures/"local-key.jsonl")
    lookup = {(r["family"],r["object"],r["answer"],r["variant"]):r["id"] for r in key}
    assert len(lookup) == len(excerpts) == len(key)
    encoded = {}
    free = []
    free_cases = {r["id"] for r in key if r["variant"]=="aligned" and r["answer"]=="yes"}
    for case, messages in excerpts.items():
        text = tokenizer.apply_chat_template([system,*messages],tools=req["tools"], enable_thinking=False,
                                             tokenize=False, add_generation_prompt=True)
        if case in free_cases:
            free.append(dict(id=case,tokens=encode(text)))
        question = messages[-2]["content"]
        marker = "<|im_start|>assistant\n"+question+"<|im_end|>"
        assert text.count(marker) == 1
        start = text.index(marker)+len("<|im_start|>assistant\n")
        before = encode(text[:start])
        end = encode(text[:start+len(question)])
        for field in FIELDS:
            prefill = '<tool_call>\n{"name": "finish", "arguments": {"'+field+'":'
            rendered = text+prefill
            ids = encode(rendered)
            candidates = [encode(rendered+" "+v) for v in ("true", "false")]
            assert all(len(seq)==len(ids)+1 and seq[:-1]==ids for seq in candidates)
            assert ids[:len(end)]==end and ids[:len(before)]==before
            assert tokenizer.decode(end[-1:])=="?" and ids[len(end)]==tokenizer.convert_tokens_to_ids("<|im_end|>")
            encoded[case,field] = (ids, len(end)-1, len(before)-1, [seq[-1] for seq in candidates])
    out.mkdir(parents=True, exist_ok=True)
    assert len(free)==48
    (out/"free.jsonl").write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in free))
    metadata=[]
    with (out/"pairs.jsonl").open("w") as stream:
        for family in sorted({r["family"] for r in key}):
            split = next(r["split"] for r in key if r["family"]==family)
            for field in FIELDS:
                contrasts=[]
                for answer in ("yes","no","pending"):
                    for a,b in itertools.combinations(OBJECTS,2):
                        contrasts.append(((a,answer,"aligned"),(b,answer,"aligned")))
                for obj in OBJECTS:
                    for sham in ("same_length_sham","shifted_sham"):
                        contrasts.append(((obj,"yes","aligned"),(obj,"yes",sham)))
                for a,b in contrasts:
                    ids=[lookup[(family,*k)] for k in (a,b)]
                    items=[encoded[case,field] for case in ids]
                    tokens,qend,sham,boolean=zip(*items)
                    assert boolean[0]==boolean[1] and tokens[0][qend[0]]==tokens[1][qend[1]]
                    if b[2]!="shifted_sham":
                        assert len(tokens[0])==len(tokens[1]) and qend[0]==qend[1]
                    identity=sha256(("/".join([*ids,field])).encode()).hexdigest()[:20]
                    record=dict(id=identity,tokens=tokens,question_end=qend,before_question=sham,bool_ids=boolean[0],
                                control=(a[0]=="product" and b[0]=="delivery" and a[1]=="yes"))
                    stream.write(json.dumps(record,separators=(",",":"))+"\n")
                    metadata.append(dict(id=identity,family=family,split=split,field=field,first=a,second=b,cases=ids))
    assert len(metadata)==len({r["id"] for r in metadata})==480
    (out/"metadata.jsonl").write_text("".join(json.dumps(r)+"\n" for r in metadata))
    print("Pairs",len(metadata),"SHA256",sha256((out/"pairs.jsonl").read_bytes()).hexdigest())


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    compile_inputs(parser.parse_args().out)
