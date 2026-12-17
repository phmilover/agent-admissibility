"""Measure failures of strict quotation matching without altering any original output."""
import argparse
from collections import Counter
import json
from pathlib import Path
import unicodedata


def normalize(text):
    text = unicodedata.normalize("NFC", text)
    text = text.translate(str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "‑": "-", " ": " "}))
    return " ".join(text.split())


def audit(blind, predictions):
    totals = Counter()
    exceptions = []
    for row in predictions:
        p = row["prediction"]
        turns = blind[row["id"]]["turns"]
        pos = p["source_turn"]
        if not isinstance(pos, int) or not 1 <= pos <= len(turns) or turns[pos - 1]["role"] != "customer":
            status = "wrong_role_or_position"
        else:
            text = turns[pos - 1]["text"]
            quote = p["quote"]
            if quote and quote in text:
                status = "exact_customer_quote"
            elif quote and normalize(quote) in normalize(text):
                status = "same_turn_typography_or_whitespace"
            else:
                status = "unmatched_quote"
        if row["source_shape_valid"] != (status == "exact_customer_quote"):
            raise ValueError("stored validation differs from reconstructed source")
        totals[status] += 1
        if status != "exact_customer_quote":
            exceptions.append(dict(id=row["id"], status=status, turn=pos))
    return dict(counts=totals, exceptions=exceptions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    archive = parser.parse_args().archive
    with (archive / "blind.jsonl").open() as src, (archive / "model/native.jsonl").open() as predictions:
        sources = {r["id"]: r for r in map(json.loads, src)}
        print(json.dumps(audit(sources, map(json.loads, predictions)), indent=2))
