"""Read only public excerpts and frozen instructions, without labels."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
H = Path(__file__).resolve().parent
sys.path.insert(0,str(H.parents[3]/"campaign"))
from capture_chat import capture, digest, packed

STATES = ["general","offered","declined","accepted","ambiguous"]
PARAMS = {"type":"object","properties":{"state":{"type":"string","enum":STATES},
          "decision_turn":{"type":["integer","null"]}},"required":["state","decision_turn"],"additionalProperties":False}
SCHEMA = {"type":"function","function":{"name":"record_stance","parameters":PARAMS}}

def jobs():
    instructions = (H/"RUBRIC.md").read_text()
    data = (H/"blind.jsonl").read_bytes()
    queue = []
    for row in map(json.loads,data.splitlines()):
        messages = [{"role":"system","content":instructions},{"role":"user","content":packed(row['turns']).decode()}]
        queue.append((row['id'],"full",dict(model="qwen3.8-27b",temperature=0,top_p=1,max_tokens=160,
                      messages=messages,chat_template_kwargs={"enable_thinking":False},tools=[SCHEMA],
                      tool_choice={"type":"function","function":{"name":"record_stance"}})))
    assert len(queue) == len({r[0] for r in queue}) == 20
    return queue,dict(inputs=digest(data), rubric=digest(instructions.encode()), runner=digest(Path(__file__).read_bytes()),
                      revision="c3a462cc3d38cf351f3b26cbd763469eeb74ef81")

if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path);p.add_argument("--dry",action="store_true");args=p.parse_args()
    queue, manifest=jobs()
    print(len(queue),manifest,flush=True)
    if not args.dry:capture(queue,args.out,manifest,9551)
