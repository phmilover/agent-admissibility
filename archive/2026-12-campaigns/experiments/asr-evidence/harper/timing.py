"""Audit dialogue timing. Write aggregate metrics and anonymous case diagnostics only."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess
from statistics import median

HERE = Path(__file__).resolve().parent
REV = "0bd721e877c4a85d8c13ff837e68661ea6200a98"
MARKERS = {"yes","yeah","yep","yup","no","nope"}


def words(text):
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower())


def audit(source, clock):
    if subprocess.check_output(["git","-C",source,"rev-parse","HEAD"],text=True).strip() != REV:
        raise ValueError("Unexpected corpus revision")
    cases = []
    spreads = []
    totals = Counter()
    for path in sorted((source/"data/transcript").glob("*.json")):
        totals["calls"] += 1
        doc = sorted(json.loads(path.read_text()), key=lambda r:r[clock])
        origins = [r["start_timestamp_ms"] - r[clock] for r in doc]
        spreads.append(max(origins)-min(origins))
        for idx,r in enumerate(doc):
            if r["speaker_role"] != "caller":
                continue
            totals["caller_segments"] += 1
            marker = words(r["human_transcript"])
            if len(marker) != 1 or marker[0] not in MARKERS:
                continue
            totals["one_word_polarity"] += 1
            s = r[clock]
            if any(other[clock] == s for j,other in enumerate(doc) if j != idx):
                totals["simultaneous_onsets"] += 1
                continue
            if idx == 0 or doc[idx-1]["speaker_role"] != "agent":
                totals["no_adjacent_agent"] += 1
                continue
            prev = doc[idx-1]
            if idx > 1 and prev[clock] == doc[idx-2][clock]:
                totals["previous_tie"] += 1
                continue
            totals["adjacent"] += 1
            offsets, durations = prev["word_offsets_ms"], prev["word_durations_ms"]
            if not offsets or len(offsets) != len(durations) or len(offsets) != len(prev["transcript"].split()) or min(durations) <= 0 or offsets != sorted(offsets) or min(offsets) < 0:
                totals["invalid_alignment"] += 1
                continue
            start = [prev[clock] + o for o in offsets]
            end = [t + d for t,d in zip(start,durations)]
            row = dict(id=hashlib.sha256(f"{path.stem}/{r['index']}".encode()).hexdigest()[:20],
                       previous=hashlib.sha256(f"{path.stem}/{prev['index']}".encode()).hexdigest()[:20],
                       call=hashlib.sha256(path.stem.encode()).hexdigest()[:16],
                       complete=sum(e<=s for e in end), underway=sum(b<s<e for b,e in zip(start,end)),
                       future=sum(b>=s for b in start), future_200=sum(b>=s+200 for b in start),
                       same_words=words(prev["transcript"]) == words(prev["human_transcript"]),
                       question_tag=any(tag in {"gridspace_data_question","gridspace_confirm_data","gridspace_open_question"} for tag in prev["dialog_acts"]))
            assert row["complete"] + row["underway"] + row["future"] == len(start)
            cases.append(row)
    summary = {}
    for label, rows in [("all",cases),("matched_text",[r for r in cases if r["same_words"]]),("question_tag",[r for r in cases if r["question_tag"]])]:
        summary[label] = dict(pairs=len(rows), calls=len({r["call"] for r in rows}),
                              with_unfinished=sum(r["underway"]+r["future"]>0 for r in rows),
                              with_future=sum(r["future"]>0 for r in rows),
                              with_future_200=sum(r["future_200"]>0 for r in rows),
                              calls_with_future_200=len({r["call"] for r in rows if r["future_200"]>0}))
    (HERE/("metrics.json" if clock=="start_ms" else f"metrics-{clock}.json")).write_text(json.dumps(dict(counts=totals,groups=summary,clock_check=dict(calls_within_one_ms=sum(x<=1 for x in spreads), median_spread_ms=median(spreads),max_spread_ms=max(spreads))),indent=2)+"\n")
    (HERE/("cases.jsonl" if clock=="start_ms" else f"cases-{clock}.jsonl")).write_text("".join(json.dumps(r)+"\n" for r in cases))
    print(totals,summary)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    source=p.parse_args().source
    for clock in ["start_ms","start_timestamp_ms","offset_ms"]:
        audit(source,clock)
