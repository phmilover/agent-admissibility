"""Render real reminder calls and locate message spans on the exact Qwen tokenizer."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from transformers import AutoTokenizer

HERE=Path(__file__).resolve().parent
PIN="aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"


def compile_cases(tok_dir, out):
    if sha256((tok_dir/"tokenizer.json").read_bytes()).hexdigest()!=PIN:
        raise ValueError("Wrong pinned tokenizer")
    tokenizer=AutoTokenizer.from_pretrained(tok_dir,local_files_only=True,tokenizer_type="qwen2")
    contract=json.loads((HERE/"contract.json").read_text())
    encode=lambda text:tokenizer.encode(text,add_special_tokens=False)
    prompt_field='<tool_call>\n{"name": "finish", "arguments": {"will_pay":'
    blind=(HERE/"blind.jsonl").read_bytes()
    if sha256(blind).hexdigest()!="d0c281065a2c46d5041aa0351ca1cf5e83938028de442cb56ef0ea6ba21bc97c":
        raise ValueError("Unregistered fixtures")
    out.mkdir(parents=True,exist_ok=True)
    typed=[]
    free=[]
    for row in map(json.loads,blind.splitlines()):
        messages=[dict(role="system",content=contract["system"]),*row["messages"]]
        text=tokenizer.apply_chat_template(messages,tools=[contract["tool"]],add_generation_prompt=True,
                                            enable_thinking=False,tokenize=False)
        free_ids=encode(text)
        render=text+prompt_field
        enc=tokenizer(render,add_special_tokens=False,return_offsets_mapping=True)
        ids=enc["input_ids"]
        spans=[]
        seek=0
        for turn in row["messages"]:
            marker="<|im_start|>"+turn["role"]+"\n"
            message=marker+turn["content"]+"<|im_end|>"
            start=text.index(message,seek)+len(marker)
            stop=start+len(turn["content"])
            positions=[idx for idx,(left,right) in enumerate(enc["offset_mapping"]) if right>start and left<stop]
            assert positions and tokenizer.decode(ids[positions[0]:positions[-1]+1])==turn["content"]
            spans.append([positions[0],positions[-1]+1])
            seek=stop
        options=[encode(render+" "+v) for v in ("true","false")]
        assert all(len(seq)==len(ids)+1 and seq[:-1]==ids for seq in options)
        assert ids[:len(free_ids)]==free_ids
        typed.append(dict(id=row["id"],tokens=ids,spans=spans,bool_ids=[s[-1] for s in options]))
        free.append(dict(id=row["id"],tokens=free_ids))
    for name,data in (("typed",typed),("free",free)):
        raw="".join(json.dumps(r,separators=(",",":"))+"\n" for r in data).encode()
        (out/(name+".jsonl")).write_bytes(raw)
        print(name,len(data),sha256(raw).hexdigest())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokenizer",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args()
    compile_cases(a.tokenizer,a.out)
