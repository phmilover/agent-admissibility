"""Score a fixed set of anonymous source/claim pairs on one CUDA device."""
import argparse
import hashlib
import json
from pathlib import Path
import time

MODEL = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
REVISION = "8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c"
INPUT_SHA = "9609e935ba37dc05903b097101e605f2db7e2c6a7c317490e7febc7bb43002da"


def score(source, dest):
    import torch
    import transformers
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    blob = source.read_bytes()
    if hashlib.sha256(blob).hexdigest() != INPUT_SHA:
        raise ValueError("unexpected input")
    rows = [json.loads(v) for v in blob.splitlines()]
    if not torch.cuda.is_available():
        raise RuntimeError("no allocated CUDA device")
    config = dict(revision=REVISION, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, **config)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, use_safetensors=True, **config).eval().to("cuda")
    labels = [model.config.id2label[i].lower() for i in range(model.config.num_labels)]
    if set(labels) != {"entailment", "contradiction", "neutral"}:
        raise ValueError("unexpected classifier labels")
    dest.mkdir(exist_ok=True, parents=True)
    records = []
    start = time.monotonic()
    with torch.inference_mode():
        for offset in range(0, len(rows), 16):
            chunk = rows[offset:offset + 16]
            texts = [r["premise"] for r in chunk]
            claims = [r["claim"] for r in chunk]
            lengths = tokenizer(texts, claims, return_length=True)["length"]
            inputs = tokenizer(texts, claims, return_tensors="pt", padding=True,
                               max_length=512, truncation="only_first").to("cuda")
            probabilities = model(**inputs).logits.softmax(dim=-1).cpu().tolist()
            for row, probs, n in zip(chunk, probabilities, lengths, strict=True):
                records.append(dict(id=row["id"], tokens=int(n), truncated=n > 512,
                                    probabilities=dict(zip(labels, probs, strict=True))))
    metadata = dict(model=MODEL, revision=REVISION, torch=torch.__version__, transformers=transformers.__version__,
                    gpu=torch.cuda.get_device_name(), dtype=str(next(model.parameters()).dtype), n=len(records),
                    seconds=time.monotonic()-start, input_sha256=INPUT_SHA, oversized=sum(r["truncated"] for r in records))
    payload = "".join(json.dumps(r) + "\n" for r in records).encode()
    metadata["output_sha256"] = hashlib.sha256(payload).hexdigest()
    for name, data in [("scores.jsonl", payload), ("receipt.json", json.dumps(metadata, indent=2).encode())]:
        temp = dest / (name + ".part")
        temp.write_bytes(data)
        temp.replace(dest / name)
    print(json.dumps(metadata))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("blind", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    score(args.blind, args.out)
