"""Audit a fixed rank sample of previously unused spoken auto appointment dialogues."""
import csv
import hashlib
import json
from pathlib import Path
from collections import Counter

HERE = Path(__file__).resolve().parent
OLD = HERE.parents[1] / "nps-self-repair" / "external"
SOURCE = Path.home() / "bm-work/sites/admissibility-taskmaster-repairs-20261203/woz-dialogs.json"
def digest(data):
    return hashlib.sha256(data).hexdigest()

def select():
    raw = SOURCE.read_bytes()
    assert digest(raw) == "cd3bc4e968487315d412c044d30af2bf0a4b33c3ef8b74c589f1e1fa832bf72f"
    dialogues = json.loads(raw)
    old = {r['id_prefix'] for r in csv.DictReader((OLD / 'review.tsv').open(), delimiter='\t')}
    old |= {json.loads(line)['id'] for line in (OLD / 'validation/queue.jsonl').open()}
    def signature(r):
        return digest(json.dumps([(u['speaker'],u['text']) for u in r['utterances']]).encode())
    seen = {signature(r) for r in dialogues if r['conversation_id'][4:12] in old}
    eligible = []
    counts = Counter()
    for r in dialogues:
        if 'auto' not in r['instruction_id']: continue
        counts['auto'] += 1
        if signature(r) in seen:
            counts['old_or_duplicate'] += 1
            continue
        seen.add(signature(r))
        eligible.append(r)
    eligible.sort(key=lambda r:digest(('consult-booking-external-v1/'+r['conversation_id']).encode()))
    return counts, eligible

def find_negative_candidates(rows):
    import re
    time = re.compile(r"(?:\d:\d\d|\d ?[ap]\.?m|o.clock)", re.I)
    negative = re.compile(r"won.t work|doesn.t work|cannot|can.t (?:do|make|bring)|too (?:early|late)|any(?:thing)? (?:earlier|later)|no, (?:i|that)|another time|different time|unfortunately|not (?:good|going to work|possible)|a little later", re.I)
    for rank, row in enumerate(rows, 1):
        for j, (staff, user) in enumerate(zip(row["utterances"], row["utterances"][1:]), 1):
            if (staff["speaker"] == "ASSISTANT" and user["speaker"] == "USER"
                    and time.search(staff["text"]) and negative.search(user["text"])):
                yield rank, j, j + 1

if __name__ == "__main__":
    counts, eligible = select()
    negatives = list(find_negative_candidates(eligible))
    print(dict(counts), "fresh", len(eligible), "candidate negative turns", len(negatives))
    checks = json.loads((HERE / "examples.json").read_bytes())
    for item in checks:
        row = eligible[item["rank"] - 1]
        assert row["conversation_id"][4:12] == item["source"]
        for turn, role, content in item["excerpts"]:
            original = row["utterances"][turn - 1]
            assert original["index"] + 1 == turn and original["speaker"] == role
            assert content in original["text"]
    print(len(checks), "verified histories")
