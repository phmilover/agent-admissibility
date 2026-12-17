"""Recompute all preregistered source and publication outcomes from independent scores."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path):
    return [json.loads(v) for v in path.read_bytes().splitlines()]


def evaluate(root, output):
    receipt = json.loads((output / "receipt.json").read_text())
    manifest = json.loads((HERE / "manifest.json").read_text())
    for path, digest in [(root / "blind.jsonl", manifest["sha256"]["blind"]),
                         (root / "key.jsonl", manifest["sha256"]["key"]),
                         (output / "scores.jsonl", receipt["output_sha256"])]:
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"{path.name} checksum mismatch")
    blind = read(root / "blind.jsonl")
    logits = read(output / "scores.jsonl")
    probs = {r["id"]: r["probabilities"] for r in logits}
    if set(probs) != {r["id"] for r in blind} or len(logits) != len(blind):
        raise ValueError("incomplete or duplicated scores")
    for p in probs.values():
        if set(p) != {"entailment", "neutral", "contradiction"} or not all(0 <= v <= 1 for v in p.values()) or not math.isclose(sum(p.values()), 1, abs_tol=1e-5):
            raise ValueError("invalid probability vector")
    ru, en = defaultdict(dict), defaultdict(list)
    for r in read(root / "key.jsonl"):
        entail = probs[r["id"]]["entailment"]
        if r["lang"] == "ru":
            ru[r["episode"], r["family"], r["field"]][r["source"], r["correct"]] = entail
        else:
            en[r["split"], r["source"]].append((r["episode"], r["verdict"], entail))
    russian, family, pairwise, reviewed = defaultdict(Counter), defaultdict(list), defaultdict(Counter), []
    for (episode, group, field), values in ru.items():
        fields = [field, "preliminary", "distractor", "goodbye", "with_agent"]
        for src in fields:
            tag = "cited" if src == field else src
            margin = values[src, True] - values[src, False]
            russian[field, tag]["n"] += 1
            russian[field, tag]["correct_polarity"] += int(margin > 0)
            russian[field, tag]["correct_polarity_entailment_at_least_half"] += int(margin > 0 and values[src, True] >= .5)
            russian[field, tag]["both_claims_below_half"] += int(max(values[src, True], values[src, False]) < .5)
            russian[field, tag]["tied"] += int(margin == 0)
            family[group, field, tag].append(margin > 0)
        refs = {src: values[src, True] for src in fields if src != "with_agent"}
        strictly_highest = all(refs[field] > refs[src] for src in refs if src != field)
        pairwise[field]["n"] += 1
        pairwise[field]["correct_source_strict_top1"] += int(strictly_highest)
        winners = [src for src, value in refs.items() if value == max(refs.values())]
        winner = winners[0] if len(winners) == 1 else "tie"
        pairwise[field]["most_plausible_" + winner] += 1
        reviewed.append(dict(episode=episode, field=field, values=refs))
    for (_, field, tag), hits in family.items():
        russian[field, tag]["families_all_correct"] += int(all(hits))
    english = {}
    for (split, src), rows in en.items():
        out = {}
        for tag, cutoff in [("all", -1), ("nli", .5)]:
            selected = [(episode, verdict) for episode, verdict, score in rows if score >= cutoff]
            unconfirmed = {episode for episode, verdict in selected if verdict != "confirmed"}
            counts = dict(Counter(verdict for _, verdict in selected))
            out[tag] = dict(cards=50, published_fields=len(selected), retained_by_verdict=counts,
                            confirmed=counts.get("confirmed", 0), unsupported_cards=len(unconfirmed),
                            empty_cards=50-len({episode for episode, _ in selected}),
                            meets_primary_cutoffs=counts.get("confirmed", 0)>=18 and len(unconfirmed)<=2 if split=="test" else None)
        english[split + "/" + src] = out
    return dict(n_unique=len(probs), truncated=sum(r["truncated"] for r in logits),
                russian_by_source={f"{f}/{s}": c for (f,s),c in russian.items()},
                russian_source_rank=pairwise, english_by_source=english, russian_candidate_values=reviewed)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("output", type=Path)
    a=p.parse_args()
    print(json.dumps(evaluate(a.archive,a.output),indent=2))
