"""E06: reconstruct pending arguments, then compare them at execution time."""
import json
import sys
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from run import MODEL, REV

def decode(text, expected):
    try:
        # Keep malformed output separate; fail closed at the preflight boundary.
        parsed=json.loads(text.strip())
    except ValueError:
        return "invalid"
    if not isinstance(parsed,dict) or set(parsed)!=set(expected):
        return "invalid"
    return "keep" if parsed==expected else "edit"

if __name__=="__main__":
    src, dest=map(Path,sys.argv[1:3])
    prefill=sys.argv[3:]==["--prefill"]
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REV)
    model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,torch_dtype=torch.bfloat16).to("cuda").eval()
    records=[]
    for i,line in enumerate(src.read_text().splitlines()):
        row=json.loads(line)
        for arm in ("keep","edit"):
            current=row["call"]["arguments"]
            data={"pending":current,"question":row["question"],"reply":row[arm]}
            prompt=[{"role":"system","content":"Update the pending booking arguments to reflect the customer reply. Return only the complete JSON object of arguments. Copy every unchanged key and value exactly, preserving original format and type. Change only values that the customer explicitly replaces. Ignore unrelated remarks."},{"role":"user","content":json.dumps(data)}]
            x=tok.apply_chat_template(prompt,add_generation_prompt=True,tokenize=True,return_tensors="pt").to("cuda")
            if prefill:
                prompt[1]["content"] = row["question"]+"\nCustomer: "+row[arm]+"\nOriginal arguments: "+json.dumps(current)+"\nUpdated arguments:"
                text=tok.apply_chat_template(prompt,add_generation_prompt=True,tokenize=False)+"{"
                x=tok(text,add_special_tokens=False,return_tensors="pt").input_ids.to("cuda")
            with torch.inference_mode():
                out=model.generate(x,attention_mask=torch.ones_like(x),do_sample=False,max_new_tokens=192,pad_token_id=tok.eos_token_id)
            raw=tok.decode(out[0,x.shape[1]:],skip_special_tokens=True)
            if prefill:
                raw="{"+raw
            verdict=decode(raw,current)
            records.append(dict(pair=i,branch=arm,raw=raw,parse=verdict,decision="keep" if verdict=="keep" else "edit"))
    dest.write_text(json.dumps(records,indent=2)+"\n")
