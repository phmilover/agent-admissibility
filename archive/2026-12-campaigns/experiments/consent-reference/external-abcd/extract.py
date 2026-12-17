"""Find existing dialogue prefixes. Keep later logged actions out of every blinded file."""

import argparse, collections, gzip, hashlib, importlib.util, json, re
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.parents[1] / "support-external/abcd/audit/packet.py"
spec = importlib.util.spec_from_file_location("delex", OLD)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
AFFIRM = re.compile(r"(yes|yes please|sure|ok|okay)[.!]?", re.I)
NEG = re.compile(
    r"(no|no thanks|no thank you|not yet|not now|maybe|maybe later|not sure)[.!]?", re.I
)
ACTION_WORD = re.compile(
    r"\b(refund|return|credit|exchange|cancel|purchase|buy|ship|update|change|payment|pay|order|replac\w*|member\w*|subscription|promo)\b",
    re.I,
)
OFFER_CUE = re.compile(
    r"\b(would you like|do you want|you want|should i|shall i|can i|may i|want me to|would you prefer|like (?:me|us) to)\b",
    re.I,
)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def save(f, rows):
    data = b"".join((json.dumps(r, ensure_ascii=False) + "\n").encode() for r in rows)
    f.write_bytes(data)
    return sha(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    args.archive.mkdir(exist_ok=True, parents=True)
    src = args.source.read_bytes()
    assert sha(src) == module.DIGEST
    db = json.loads(gzip.decompress(src))
    familiar = {
        (r["split"], r["id"])
        for f in ("review.tsv", "states.tsv")
        for r in module.tsv(f)
    }
    # Exclude controls and all base dialogues in our other ABCD packet, not just its manually selected positives.
    old = (
        Path.home()
        / "bm-work/sites/admissibility-external-support-abcd-20261203/selection-key.jsonl"
    )
    assert (
        sha(old.read_bytes())
        == "163db8e6108b74b129a6f838754bad6be90238323b3c9bfa4b32f47035624870"
    )
    familiar.update((r["split"], r["source_id"]) for r in map(json.loads, old.open()))
    screen = collections.Counter()
    observed = collections.Counter()
    eligible = collections.defaultdict(list)
    unique = set()
    for split in ("dev", "test"):
        for r in db[split]:
            i = str(r["convo_id"])
            turns = r["delexed"]
            spoken = []
            mapping = []
            for j, t in enumerate(turns):
                if t["speaker"] == "action":
                    continue
                role = t["speaker"]
                val = module.redact(t["text"], r["scenario"])
                previous = spoken[-1] if spoken else None
                spoken.append({"role": role, "text": val})
                mapping.append(j)
                if (
                    role != "customer"
                    or not previous
                    or previous["role"] != "agent"
                    or "?" not in previous["text"]
                ):
                    continue
                text = t["text"]
                aff = bool(AFFIRM.fullmatch(text))
                negative = bool(NEG.fullmatch(text))
                if not (aff or negative):
                    continue
                category = "affirmative" if aff else "nonaffirmative"
                screen[(split, category)] += 1
                observed[(split, category, text)] += 1
                unique.add((split, i, category))
                if (split, i) in familiar:
                    continue
                q = previous["text"]
                bucket = (
                    "action_cue"
                    if ACTION_WORD.search(q) and OFFER_CUE.search(q)
                    else "other"
                )
                ident = sha(f"abcd-reference-1/{split}/{i}/{j}".encode())[:18]
                actions = [
                    (k, x)
                    for k, x in enumerate(turns[j + 1 :], j + 1)
                    if x["speaker"] == "action"
                ]
                nxt = next(
                    (
                        k
                        for k, x in enumerate(turns[j + 1 :], j + 1)
                        if x["speaker"] == "customer"
                    ),
                    len(turns),
                )
                immediate = [(k, x) for k, x in actions if k < nxt]

                def target(x):
                    return (
                        None
                        if not x
                        else {
                            "index": x[0],
                            "source_turn": x[1]["turn_count"],
                            "name": x[1]["targets"][2],
                        }
                    )

                meta = dict(
                    id=ident,
                    split=split,
                    source_id=i,
                    source_q_turn=turns[mapping[-2]]["turn_count"],
                    source_reply_turn=t["turn_count"],
                    source_q_index=mapping[-2],
                    source_reply_index=j,
                    reply=text,
                    polarity_screen=category,
                    bucket=bucket,
                    first_subsequent_action=target(actions[0] if actions else None),
                    first_action_before_next_customer=target(
                        immediate[0] if immediate else None
                    ),
                    actions_between_q_and_reply=sum(
                        x["speaker"] == "action" for x in turns[mapping[-2] + 1 : j]
                    ),
                    flow=r["scenario"]["flow"],
                )
                eligible[(split, category, bucket)].append(
                    (ident, i, {"id": ident, "turns": list(spoken)}, meta)
                )
    # One prefix per previously unused dialogue. Prefer 32 lexical-action candidates, 20 others and 12 nonaffirmative controls per split.
    chosen = []
    used = set()
    for s in ("dev", "test"):
        for cat, bkt, n in [
            ("affirmative", "action_cue", 32),
            ("affirmative", "other", 20),
            ("nonaffirmative", "action_cue", 6),
            ("nonaffirmative", "other", 6),
        ]:
            candidates = sorted(eligible[s, cat, bkt])
            kept = 0
            for ident, i, record, meta in candidates:
                if (s, i) in used:
                    continue
                chosen.append((ident, record, meta))
                used.add((s, i))
                kept += 1
                if kept == n:
                    break
    chosen.sort()
    visible = [x[1] for x in chosen]
    hidden = [x[2] for x in chosen]
    assert len(used) == len(chosen) and all(
        v["turns"][-1]["role"] == "customer" and v["turns"][-2]["role"] == "agent"
        for v in visible
    )
    hashes = {
        name: save(args.archive / name, data)
        for name, data in [("blind.jsonl", visible), ("source-key.jsonl", hidden)]
    }
    save(
        args.archive / "all-screened-eligible-metadata.jsonl",
        [x[3] for group in eligible.values() for x in group],
    )
    result = {
        "frozen_revision": "6b8700ce67c6b37b062dd7a60abc76d7ef832a97",
        "source_sha256": sha(src),
        "corpus_dialogues": {s: len(db[s]) for s in db},
        "literal_affirmative_screen": AFFIRM.pattern,
        "literal_control_screen": NEG.pattern,
        "population_windows": {"/".join(k): v for k, v in sorted(screen.items())},
        "population_dialogues": {
            "/".join((s, c)): sum(x[0] == s and x[2] == c for x in unique)
            for s, c in sorted(screen)
        },
        "exact_reply_population": {"/".join(k): v for k, v in sorted(observed.items())},
        "prior_excluded_dialogues": len(familiar),
        "eligible_after_exclusion": {
            "/".join(k): len(v) for k, v in sorted(eligible.items())
        },
        "selected": {
            "/".join(k): v
            for k, v in sorted(
                collections.Counter(
                    (r["split"], r["polarity_screen"], r["bucket"]) for r in hidden
                ).items()
            )
        },
        "unique_selected_dialogues": len(used),
        "with_any_later_action": sum(
            r["first_subsequent_action"] is not None for r in hidden
        ),
        "with_action_before_next_customer": sum(
            r["first_action_before_next_customer"] is not None for r in hidden
        ),
        "between_q_and_reply": sum(
            r["actions_between_q_and_reply"] > 0 for r in hidden
        ),
        "files": hashes,
    }
    (HERE / "inventory.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
