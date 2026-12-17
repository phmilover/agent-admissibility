"""Swap one residual vector across paired prompts and measure first-token tool preference."""
import argparse
import json
from pathlib import Path
import torch

MODEL = "Qwen/Qwen3-8B"
REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
OPEN = 151657


def swap(position, reverse=True):
    def hook(module, inputs, output):
        h = output[0] if isinstance(output, tuple) else output
        if h.shape[0] != 2:
            raise ValueError("paired interventions require two inputs")
        replaced = h.clone()
        source = h.flip(0) if reverse else h
        replaced[:, position] = source[:, position]
        return (replaced, *output[1:]) if isinstance(output, tuple) else replaced
    return hook


def margin(model, tokens, handle=None):
    try:
        last = model.model(input_ids=tokens, use_cache=False).last_hidden_state[:, -1]
        logits = model.lm_head(last).float()
        tool = logits[:, OPEN].clone()
        logits[:, OPEN] = -torch.inf
        scores = tool-logits.max(dim=-1).values
        if not scores.isfinite().all():
            raise ValueError("nonfinite margin")
        return scores.tolist()
    finally:
        if handle:
            handle.remove()


@torch.inference_mode()
def measure(model, records, check_controls):
    prompts = [r["prompt_ids"] for r in records]
    if len(prompts[0]) != len(prompts[1]) or prompts[0][-2:] != prompts[1][-2:]:
        raise ValueError("unaligned pair")
    tokens = torch.tensor(prompts, device=model.device)
    layers = model.model.layers
    if len(layers) != 36:
        raise ValueError("unexpected transformer depth")
    def patched(layer, position, reverse=True):
        return margin(model, tokens, layers[layer-1].register_forward_hook(swap(position, reverse)))
    base = margin(model, tokens)
    result = {"original":base, "layer18_final":patched(18,-1), "layer18_previous":patched(18,-2),
              "generated_tool":[r["generated_ids"][0]==OPEN for r in records],
              "parsed_call":[r["parsed"]["kind"]=="call" for r in records]}
    if check_controls:
        identity = patched(18,-1,False)
        last_swap = patched(36,-1)
        if max(abs(x-y) for x,y in zip(identity,base))>1e-4 or max(abs(x-y) for x,y in zip(last_swap,base[::-1]))>1e-4:
            raise ValueError("identity or final layer control failed")
        result["identity"] = identity
        result["layer36_final"] = last_swap
    return result


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pairs","generated","output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    pairs = [json.loads(l) for l in args.pairs.read_text().splitlines()]
    records = {r["id"]:r for l in args.generated.read_text().splitlines() if (r:=json.loads(l))}
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    if tok.convert_tokens_to_ids("<tool_call>") != OPEN:
        raise ValueError("unexpected tool marker")
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, torch_dtype=torch.bfloat16, attn_implementation="eager").to("cuda").eval()
    partial = args.output.with_suffix(".part")
    if args.output.exists():
        raise FileExistsError(args.output)
    with partial.open("w") as out:
        for i,pair in enumerate(pairs):
            ids = [pair["accept"], pair["reject"]]
            metrics = measure(model, [records[k] for k in ids], check_controls=(i<4))
            out.write(json.dumps({**pair,**metrics}, allow_nan=False)+"\n")
            out.flush()
    partial.replace(args.output)


if __name__ == "__main__":
    main()
