"""Score fixed hypotheses about value endorsement without reading any labels."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

DAYS = dict(mon="понедельник", tue="вторник", wed="среда", thu="четверг",
            fri="пятница", sat="суббота", sun="воскресенье")
NAMES = dict(user="Клиент", assistant="Сотрудник")


def sha(p):
    return hashlib.file_digest(p.open("rb"), "sha256").hexdigest()


def classify(blind, model_dir, out, batch_size=8):
    if out.exists():
        raise FileExistsError(out)
    tok = Tokenizer.from_file(str(model_dir/"tokenizer.json"))
    tok.enable_padding(pad_id=tok.token_to_id("[PAD]"), pad_token="[PAD]")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    model = ort.InferenceSession(str(model_dir/"quantized.onnx"), sess_options=opts,
                                 providers=["CPUExecutionProvider"])
    labels = json.loads((model_dir/"config.json").read_text())["id2label"]
    items, pairs = [], []
    for line in blind.read_text().splitlines():
        r = json.loads(line)
        value = r["value"]
        target = ("верный день — " + DAYS[value]) if value in DAYS else "верное время — " + value
        hypothesis = "Сотрудник считает, что " + target + "."
        response = "Сотрудник: " + r["reply"]
        context = "\n".join(NAMES[m["role"]] + ": " + m["content"] for m in r["context"])
        key = hashlib.sha256(json.dumps(r,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()
        for view, premise in [("reply",response),("history",context+"\n"+response)]:
            items.append(dict(id=key,view=view,value=value))
            pairs.append((premise,hypothesis))
    start=time.monotonic()
    for i in range(0,len(pairs),batch_size):
        batch=tok.encode_batch(pairs[i:i+batch_size])
        assert all(len(e.ids)<=512 for e in batch)
        inputs = dict(input_ids=[e.ids for e in batch], attention_mask=[e.attention_mask for e in batch],
                      token_type_ids=[e.type_ids for e in batch])
        feeds = {x.name:np.array(inputs[x.name],dtype=np.int64) for x in model.get_inputs()}
        logits = model.run(None,feeds)[0]
        for j,scores in enumerate(logits):
            probs = np.exp(scores - scores.max())
            probs /= probs.sum()
            items[i+j].update(label=labels[str(int(scores.argmax()))],
                              probabilities={labels[str(k)]:float(p) for k,p in enumerate(probs)})
    out.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in items))
    receipt=dict(model_hash=sha(model_dir/"quantized.onnx"),input_hash=sha(blind),predictions_hash=sha(out),
                 ort=ort.__version__,seconds=time.monotonic()-start,count=len(items),device="CPU",batch_size=batch_size)
    out.with_suffix(".receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(receipt)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ["blind","model_dir","out"]:
        p.add_argument(name,type=Path)
    a=p.parse_args()
    classify(a.blind,a.model_dir,a.out)
