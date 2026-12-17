"""Measure bidirectional argument-margin changes on pretokenized real-token boundaries."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

MODEL = "Qwen/Qwen3-8B"
REVISION = "b968826d9c46dd6066d109eabc6255188de91218"


def swap_rows(positions):
    def hook(module, inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        if hidden.shape[0] != 2:
            raise ValueError("Exactly two examples required")
        changed = hidden.clone()
        a, b = positions
        changed[0, a] = hidden[1, b]
        changed[1, b] = hidden[0, a]
        return (changed, *output[1:]) if isinstance(output, tuple) else changed
    return hook


@torch.inference_mode()
def measure(model, pair, validate):
    ids = pair["tokens"]
    if len(ids) != 2 or any(not row for row in ids):
        raise ValueError("Empty paired prompt")
    last = [len(row)-1 for row in ids]
    width = max(last)+1
    lengths = torch.tensor([pos+1 for pos in last], device=model.device)
    batch = torch.tensor([row+[0]*(width-len(row)) for row in ids], device=model.device)
    mask = torch.arange(width, device=model.device)[None, :] < lengths[:, None]
    layers = model.model.layers
    if len(layers) != 36:
        raise ValueError("Unexpected Qwen3 depth")
    def score(layer=None, positions=None):
        handle = None
        if layer is not None:
            handle = layers[layer-1].register_forward_hook(swap_rows(positions))
        try:
            hidden = model.model(input_ids=batch, attention_mask=mask, use_cache=False).last_hidden_state
            logits = model.lm_head(hidden[[0, 1], last]).float()
            positive, negative = pair["bool_ids"]
            if positive == negative:
                raise ValueError("Indistinguishable candidates")
            margin = logits[:, positive] - logits[:, negative]
            if not torch.isfinite(margin).all():
                raise ValueError("Nonfinite margin")
            return margin.tolist()
        finally:
            if handle is not None:
                handle.remove()
    question = pair["question_end"]
    sham = pair["before_question"]
    if not all(0 <= p < q < end for p, q, end in zip(sham, question, last)):
        raise ValueError("Misaligned question positions")
    if ids[0][:sham[0]+1] != ids[1][:sham[1]+1]:
        raise ValueError("Pre-question control prefixes differ")
    base = score()
    changed = score(18, question)
    result = dict(id=pair["id"], base=base, layer18_question=changed)
    if validate:
        result["pre_question"] = score(18, sham)
        result["last_layer_readout"] = score(36, last)
        if max(abs(x-y) for x,y in zip(result["last_layer_readout"], reversed(base))) > 0.02:
            raise ValueError("Final layer exchange did not transfer margins")
        if max(abs(x-y) for x,y in zip(result["pre_question"], base)) > 0.12:
            raise ValueError("Shared prefix intervention changed readout")
    return result


def main():
    from transformers import AutoModelForCausalLM
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pairs", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--sha256", required=True)
    args = p.parse_args()
    source = args.pairs.read_bytes()
    if hashlib.sha256(source).hexdigest() != args.sha256:
        raise ValueError("Pair file checksum mismatch")
    pairs = [json.loads(line) for line in source.splitlines()]
    if not pairs or len({r["id"] for r in pairs}) != len(pairs):
        raise ValueError("No pairs or duplicate pair identifier")
    partial = args.output.with_suffix(".part")
    if args.output.exists() or partial.exists():
        raise FileExistsError("Use a new output path")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, torch_dtype=torch.bfloat16, attn_implementation="eager",
    ).to("cuda").eval()
    with partial.open("x") as stream:
        for index, pair in enumerate(pairs):
            row = measure(model, pair, validate=(index < 4 or pair["control"]))
            stream.write(json.dumps(row, allow_nan=False)+"\n")
            stream.flush()
    partial.replace(args.output)


if __name__ == "__main__":
    main()
