"""Build secondary inputs exclusively from the previous greedy completions."""
import json
from pathlib import Path
src=Path(__file__).resolve().parents[1]/"context-grounding"
read=lambda file:[json.loads(line) for line in (src/file).read_text().splitlines()]
rows=[]
for c,o in zip(read("cases.jsonl"),read("observations.jsonl"),strict=True):
    assert (c["id"],c["split"])==(o["id"],o["split"])
    if c["split"]=="test" and o["generated"] is not None:
        assert isinstance(o["generated"],str) and len(o["generated"])>0
        data={k:c[k] for k in ("id","dialogue","shard","slot","call","history","service")}
        rows.append(dict(data,split="observed-greedy",stale=o["generated"],current=o["generated"]))
assert len(rows)==94
Path(__file__).with_name("generated-cases.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows))
