"""Generate a local role/text-only blind audit packet from official ABCD v1.1."""

import argparse, csv, gzip, hashlib, json, re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
DIGEST = "2bdf53ac359543dcdc38d55bc6513e78df120363f8f44870716e909f4606de15"


def stable(v):
    return hashlib.sha256(("abcd-support-audit-v1:" + v).encode()).hexdigest()


def tsv(name):
    return list(csv.DictReader((HERE.parent / name).open(), delimiter="\t"))


def save(path, rows):
    data = "".join(
        json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in rows
    ).encode()
    path.write_bytes(data)
    path.chmod(0o600)
    return hashlib.sha256(data).hexdigest()


def redact(text, scenario):
    personal = scenario["personal"]
    addr = scenario["order"]

    def collect(v):
        if isinstance(v, str):
            return [v]
        if isinstance(v, dict):
            return [s for child in v.values() for s in collect(child)]
        if isinstance(v, list):
            return [s for child in v for s in collect(child)]
        return []

    exact = collect(
        {
            k: v
            for k, v in personal.items()
            if k not in ("member_level", "membership_level")
        }
    ) + collect(
        {
            k: v
            for k, v in addr.items()
            if k
            in (
                "street_address",
                "full_address",
                "city",
                "zip_code",
                "order_id",
                "tracking_number",
            )
        }
    )
    names = re.findall(r"[A-Za-z'-]{2,}", str(personal.get("customer_name", "")))
    for value in sorted(set(exact + names), key=len, reverse=True):
        if len(value) >= 2:
            text = re.sub(
                r"(?<!\w)" + re.escape(value) + r"(?!\w)", "<private>", text, flags=re.I
            )
    text = re.sub(
        r"(?:https?://|www\.)\S+|[\w.%+-]+\s*@\s*[\w.-]+\.[a-z]{2,}",
        "<private>",
        text,
        flags=re.I,
    )
    text = re.sub(
        r"(?i)(\b(?:my name is|my username is|my password is|my user name is)\s+)[a-z][a-z._-]*(?:\s+[a-z][a-z.-]*)?",
        r"\1<private>",
        text,
    )
    text = re.sub(r"\b[\w.-]*\d[\w.-]*\b", "<number>", text)
    return text.strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    raw = args.archive.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == DIGEST
    corpus = json.loads(gzip.decompress(raw))
    store = {(s, str(r["convo_id"])): r for s in ("dev", "test") for r in corpus[s]}
    keys = {}
    groups = {}
    indexed = {
        (r["split"], str(r["id"])): r
        for r in map(json.loads, (HERE.parent / "index.jsonl").open())
    }
    for group, path in [
        ("prior_request_screen", "review.tsv"),
        ("prior_state_pair", "states.tsv"),
    ]:
        for old in tsv(path):
            k = (old["split"], old["id"])
            assert k not in keys
            keys[k] = old
            groups[k] = group

    # Match each state transition to a near outcome-word candidate and an ordinary conversation.
    # No extra labels are consulted to choose these controls; nearest subflow, flow and spoken length.
    def size(r):
        return sum(t["speaker"] != "action" for t in r["delexed"])

    pairs = list(k for k in keys if groups[k] == "prior_state_pair")
    matched = {}
    for k in pairs:
        source = store[k]
        for group, need_hit in [
            ("result_word_control", True),
            ("ordinary_control", False),
        ]:
            candidates = [
                c
                for c, r in indexed.items()
                if c[0] == k[0]
                and c not in keys
                and bool(r["customer_result_hits"]) == need_hit
            ]

            def rank(c):
                target = store[c]
                return (
                    target["scenario"]["subflow"] != source["scenario"]["subflow"],
                    target["scenario"]["flow"] != source["scenario"]["flow"],
                    abs(size(target) - size(source)),
                    stable("|".join(c)),
                )

            pick = min(candidates, key=rank)
            keys[pick] = {}
            groups[pick] = group
            matched[pick] = k
    blind = []
    private = []
    lengths = []
    for k, prior in keys.items():
        raw = store[k]
        ident = stable("|".join(k))[:18]
        turns = []
        mapping = []
        for t in raw["delexed"]:
            if t["speaker"] not in ("agent", "customer"):
                continue
            val = redact(t["text"], raw["scenario"])
            assert val
            turns.append({"role": t["speaker"], "text": val})
            mapping.append(t["turn_count"])
        blind.append({"id": ident, "turns": turns})
        other = matched.get(k)
        private.append(
            dict(
                id=ident,
                split=k[0],
                source_id=k[1],
                selection=groups[k],
                flow=raw["scenario"]["flow"],
                subflow=raw["scenario"]["subflow"],
                matched_to=stable("|".join(other))[:18] if other else None,
                prior=prior,
                spoken_to_source_turn=mapping,
            )
        )
    args.out.mkdir(exist_ok=True, parents=True)
    order = lambda row: row["id"]
    stats = {
        "source_sha256": DIGEST,
        "source_revision": "6b8700ce67c6b37b062dd7a60abc76d7ef832a97",
        "population": len(store),
        "groups": dict(Counter(groups.values())),
        "rows": len(blind),
        "turns": sum(len(r["turns"]) for r in blind),
        "blind_sha256": save(args.out / "blind.jsonl", sorted(blind, key=order)),
        "selection_key_sha256": save(
            args.out / "selection-key.jsonl", sorted(private, key=order)
        ),
    }
    (args.out / "manifest.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
