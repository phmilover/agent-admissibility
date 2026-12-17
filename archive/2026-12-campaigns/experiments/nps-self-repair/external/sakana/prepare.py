"""Generate English development data with no external corpus reads."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import shutil

HERE = Path(__file__).resolve().parent
SLOTS = {
    "showtime": ("noon", "midnight"),
    "reservation_time": ("6 pm", "8 pm"),
    "ride_tier": ("standard", "luxury"),
    "drink_temperature": ("iced", "hot"),
    "passengers": ("two", "three"),
    "dropoff_time": ("9 am", "11 am"),
    "drink_size": ("medium", "large"),
    "drink_count": ("one", "four"),
    "party_size": ("five", "six"),
    "pizza_count": ("one", "two"),
}

def emit(slot, a, b):
    ask = ("assistant", f"For {slot.replace('_', ' ')}, what would you like?")
    start = [ask, ("user", f"Please use {a}.")]
    yield start, a, 2
    offer = start + [("assistant", f"Would {b} work instead?")]
    yield offer, a, 2
    yield offer + [("user", "Sure, let's go with that instead.")], b, 4
    yield offer + [("user", "No thanks, stay with my original choice.")], a, 4
    yield start + [("assistant", "Any changes?"), ("user", f"Actually make that {b}.")], b, 4
    yield start + [("assistant", "Any changes?"), ("user", f"I considered {b}, but keep the one I gave you.")], a, 4
    yield [ask, ("user", f"{a} or {b}? I haven't decided.")], None, None
    yield [("assistant", f"I could offer {a} or {b}.")], None, None
    yield [("user", "What do you have?"), ("assistant", f"There is {b}."), ("user", "I'll take that.")], b, 3

def prepare(dst):
    data = []
    rng = random.Random(20261203)
    for slot, values in SLOTS.items():
        for a,b in (values, values[::-1]):
            for seq, value, source in emit(slot,a,b):
                turns = [dict(turn=i, role=r, text=t) for i,(r,t) in enumerate(seq, 1)]
                candidates = list(values)
                rng.shuffle(candidates)
                row = dict(turns=turns,slot=slot,candidates=candidates)
                data.append(dict(input=row, target=dict(value=value,turn=source)))
    # An agent-only offer repeats across reversal only if its order is identical.
    assert len({json.dumps(x["input"]["turns"],sort_keys=True)+x["input"]["slot"] for x in data}) == len(data)
    rng.shuffle(data)
    shutil.copytree(HERE / "task", dst)
    (dst/"resources").mkdir()
    file = dst/"resources/development.json"
    file.write_text(json.dumps(data,ensure_ascii=False)+"\n")
    print(len(data),hashlib.sha256(file.read_bytes()).hexdigest())

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task",type=Path)
    prepare(p.parse_args().task)
