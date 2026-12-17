"""Generate unconstrained visible continuations on the same aligned affirmative histories."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from patch_fields import MODEL, REVISION


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    source = args.cases.read_bytes()
    if sha256(source).hexdigest()!=args.sha256:
        raise ValueError("Unexpected free-generation input")
    cases = [json.loads(line) for line in source.splitlines()]
    assert len(cases)==len({r["id"] for r in cases})==48
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, torch_dtype=torch.bfloat16,
                                                 attn_implementation="eager").to("cuda").eval()
    partial = args.out.with_suffix(".free.part")
    if args.out.exists():
        raise FileExistsError(args.out)
    with partial.open("x") as stream:
        for case in cases:
            ids = torch.tensor([case["tokens"]], device=model.device)
            output = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),do_sample=False,
                                    max_new_tokens=192,pad_token_id=tokenizer.eos_token_id)
            continuation = output[0,ids.shape[1]:].tolist()
            text = tokenizer.decode(continuation, skip_special_tokens=False)
            calls = re.findall(r"<tool_call>(.*?)</tool_call>", text, re.S)
            parsed = None
            if len(calls)==1:
                try:
                    parsed=json.loads(calls[0])
                except ValueError:
                    pass
            stream.write(json.dumps(dict(id=case["id"], text=text, generated_ids=continuation,
                                         parsed=parsed),ensure_ascii=False)+"\n")
            stream.flush()
    partial.replace(args.out)


if __name__=="__main__":
    main()
