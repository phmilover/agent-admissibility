"""Join family IDs for group-level scoring of the separate implicit-address control."""
import json
from pathlib import Path
from frozen import read_rows

source = Path(__file__).resolve().parents[1] / "implicit-address"
cases = read_rows(source / "cases.jsonl")
key = read_rows(source / "local-key.jsonl")
if cases.keys() != key.keys() or len(cases) != 32:
    raise ValueError("unexpected control cohort")
for k,case in cases.items():
    print(json.dumps({**case,"split":"control","family":key[k]["family"]}, ensure_ascii=False))
