"""Count exact Qwen token-length matches before choosing an intervention alignment."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from tokenizers import Tokenizer

HERE=Path(__file__).resolve().parents[1]


def audit(path):
    tokenizer=Tokenizer.from_file(str(path))
    gold={r["id"]:r for r in map(json.loads,(HERE/"author-key.jsonl").open())}
    groups=defaultdict(dict)
    for r in map(json.loads,(HERE/"blind.jsonl").open()):
        g=gold[r["id"]]
        text=r["messages"][-2]["content"]
        groups[g["family"]][g["arm"]]=len(tokenizer.encode(text,add_special_tokens=False).ids)
    matches={arm:{f:d["offer"]-d[arm] for f,d in groups.items()} for arm in ("address","info")}
    return dict(tokenizer_repo="Qwen/Qwen3-8B",revision="b968826d9c46dd6066d109eabc6255188de91218",
                tokenizer_sha256=sha256(path.read_bytes()).hexdigest(),
                question_length_difference=matches,exact_matches={k:sum(v==0 for v in m.values()) for k,m in matches.items()},
                boolean_tokens={v:tokenizer.encode(v,add_special_tokens=False).ids for v in ("true","false"," true"," false")})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokenizer",type=Path)
    print(json.dumps(audit(p.parse_args().tokenizer),indent=2))
