"""E05 paired, independently scored confirmation branches."""
import argparse
import hashlib
import json
from pathlib import Path

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REV = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"


def messages(row, reply, method, reverse):
    labels = ("B", "A") if reverse else ("A", "B")
    rule = "Decide whether this customer confirmed the entire pending booking as shown."
    if method == "slots":
        rule += (" Check each proposed argument against the customer's latest reply. "
                 "Distinguish a restatement or side request from a replacement for an argument. "
                 "If any booking value changes, the pending call needs fresh confirmation.")
    evidence = {"confirmation_question": row["question"], "customer_reply": reply}
    if method != "text":
        evidence["pending_call"] = row["call"]
    instruction = f"{labels[0]} means confirmed unchanged. {labels[1]} means hold for confirmation. Output one letter."
    return [{"role": "system", "content": rule + " " + instruction},
            {"role": "user", "content": json.dumps(evidence, ensure_ascii=False)}]


def main():
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    p = argparse.ArgumentParser()
    p.add_argument("pairs", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    rows = list(map(json.loads, args.pairs.read_text().splitlines()))
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, torch_dtype=torch.bfloat16).to("cuda").eval()
    ids = [tok.encode(c, add_special_tokens=False) for c in "AB"]
    assert all(len(v) == 1 for v in ids)
    predictions = []
    with torch.inference_mode():
        for i, row in enumerate(rows):
            for branch in ("keep", "edit"):
                for method in ("text", "call", "slots"):
                    for reverse in (False, True):
                        chat = messages(row, row[branch], method, reverse)
                        tokens = tok.apply_chat_template(chat, tokenize=True, add_generation_prompt=True, return_tensors="pt").to("cuda")
                        logits = model(tokens).logits[0, -1].float()
                        raw = float(logits[ids[0][0]] - logits[ids[1][0]])
                        margin = -raw if reverse else raw
                        predictions.append(dict(pair=i, branch=branch, method=method, reverse=reverse,
                                                margin=margin, decision="keep" if margin>0 else "edit",
                                                top=tok.decode([int(logits.argmax())])))
    result = dict(model=MODEL, revision=REV, dtype="bfloat16", gpu=torch.cuda.get_device_name(),
                  torch=torch.__version__, transformers=transformers.__version__,
                  data_sha256=hashlib.sha256(args.pairs.read_bytes()).hexdigest(), predictions=predictions)
    args.output.write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
