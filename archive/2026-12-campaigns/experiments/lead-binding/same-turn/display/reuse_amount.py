"""Reuse only identical visible amount cards and dispatch all new income cards independently."""
from pathlib import Path
import shutil
from build import ARC,read,sha
from read_cards import MODELS
old=ARC.parent/"display"
assert sha(old/"cards.jsonl")=="47d93704b98398bf2f0372d2d90d046998e6098d138d8c480a569cf0e82811b0"
before={r["card"]:r for r in read(old/"cards.jsonl")}
after={r["card"]:r for r in read(ARC/"cards.jsonl")}
common=set(before)&set(after)
assert len(common)==56 and all(before[k]==after[k] and after[k]["question"].startswith("Какую сумму") for k in common)
for model in MODELS:
    dest=ARC/"readers"/model
    dest.mkdir(parents=True,exist_ok=True)
    for k in common:
        shutil.copyfile(old/"readers"/model/(k+".json"),dest/(k+".json"))
