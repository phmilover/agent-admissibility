"""Verify that each six-way contrast changes only the visible last-tool message text."""
from copy import deepcopy
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
def read(path):
    return [json.loads(row) for row in path.read_bytes().splitlines()]
def pack(obj):
    return json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode()
def main():
    blocks=defaultdict(list)
    for src in (HERE.parent,HERE):
        key={r["id"]:r for r in read(src/"key.jsonl")}
        for r in read(src/"blind.jsonl"):
            blocks[key[r["id"]]["case"]].append((key[r["id"]]["arm"],r))
    assert len(blocks)==20
    arg_counts=Counter()
    for case,block in blocks.items():
        assert len(block)==6
        normalized=set();changes={}
        for arm,r in block:
            data=deepcopy(r);del data["id"]
            action,receipt=data["messages"][-2:]
            assert action["role"]=="assistant" and receipt["role"]=="tool" and receipt["tool_call_id"]==action["tool_calls"][0]["id"]
            tool=action["tool_calls"][0]["function"]
            assert tool["name"]=="finish" and len(data["tools"])==1
            args=json.loads(tool["arguments"]);changes[arm]=receipt.pop("content")
            normalized.add(sha256(pack(data)).hexdigest())
        assert len(normalized)==1 and len(set(changes.values()))==6
        assert changes["detail_boundary"].replace("Эта команда не меняет состояние карты. ","")==changes["original"]
        assert changes["neutral"].replace("Эта команда записывает итог обращения. ","")==changes["original"]
        assert changes["boundary"].replace("Эта команда не меняет состояние карты. ","")==changes["generic_plain"]
        assert changes["generic_neutral"].replace("Эта команда записывает итог обращения. ","")==changes["generic_plain"]
        arg_counts[args["resolved"],args["escalate"]]+=1
    assert arg_counts == {(True,False):13,(False,True):7}
    print("20 groups, all 120 payloads differ only in last tool content; original decision visible in 120/120")
if __name__=="__main__":main()
