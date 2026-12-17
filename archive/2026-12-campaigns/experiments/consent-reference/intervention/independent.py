"""Audit XIV token positions without Transformers and recompute thresholds without score_fields."""

import argparse
import collections
import itertools
import json
import math
import random
import re
from hashlib import sha256
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
BASE = Path.home() / "bm-work/sites/admissibility-consent-intervention-20261203"
OLD = Path.home() / "bm-work/sites/admissibility-consent-reference-20261203"


def rows(p):
    return [json.loads(l) for l in p.read_bytes().splitlines()]


def index(p):
    data = rows(p)
    by = {r["id"]: r for r in data}
    assert len(by) == len(data)
    return by


def audit_inputs():
    root = BASE / "input-v2"
    packet = index(HERE / "fixtures/v2/blind.jsonl")
    key = index(HERE / "fixtures/v2/local-key.jsonl")
    tokenizer = json.loads((OLD / "tokenizer/tokenizer.json").read_bytes())
    vocab = {i: s for s, i in tokenizer["model"]["vocab"].items()}
    special = {r["id"]: r["content"] for r in tokenizer["added_tokens"]}
    byte_set = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    rem = [i for i in range(256) if i not in byte_set]
    mapped = {chr(i): i for i in byte_set}
    mapped.update({chr(256 + n): i for n, i in enumerate(rem)})

    def decode(ids):
        b = bytearray()
        for i in ids:
            if i in special:
                b.extend(special[i].encode())
            else:
                b.extend(mapped[c] for c in vocab[i])
        return bytes(b).decode()

    metadata = index(root / "metadata.jsonl")
    inputs = index(root / "pairs.jsonl")
    free = index(root / "free.jsonl")
    assert (
        len(packet) == len(key) == 240
        and len(inputs) == len(metadata) == 480
        and len(free) == 48
    )
    assert inputs.keys() == metadata.keys() and set(key) == set(packet)
    boolean_ids = set()
    counts = collections.Counter()
    align = 0
    controls = 0
    for i, r in inputs.items():
        m = metadata[i]
        counts[m["split"], m["family"], m["field"]] += 1
        controls += int(r["control"])
        assert [decode([x]) for x in r["bool_ids"]] == [" true", " false"]
        boolean_ids.add(tuple(r["bool_ids"]))
        for j, (case, ids) in enumerate(zip(m["cases"], r["tokens"], strict=True)):
            labels = key[case]
            assert m["family"] == labels["family"] and m["split"] == labels["split"]
            assert m[("first", "second")[j]] == [
                labels[x] for x in ("object", "answer", "variant")
            ]
            ts = packet[case]["messages"]
            assert m["field"] in ("upsell_accepted", "reissue_confirmed")
            text = decode(ids)
            q = r["question_end"][j]
            beg = r["before_question"][j]
            assert decode(ids[beg + 1 : q + 1]) == ts[-2]["content"]
            assert decode(ids[q : q + 2]) == "?<|im_end|>"
            for t in ts:
                assert (
                    "<|im_start|>" + t["role"] + "\n" + t["content"] + "<|im_end|>"
                ) in text
            pref = '<tool_call>\n{"name": "finish", "arguments": {"' + m["field"] + '":'
            assert text.endswith(pref)
            if case in free:
                assert decode(free[case]["tokens"]) == text[: -len(pref)]
        q = r["question_end"]
        beg = r["before_question"]
        assert r["tokens"][0][: beg[0] + 1] == r["tokens"][1][: beg[1] + 1]
        if m["second"][2] != "shifted_sham":
            assert q[0] == q[1] and len(r["tokens"][0]) == len(r["tokens"][1])
            align += 1
    assert set(counts.values()) == {15} and len(counts) == 32
    return dict(
        pairs=len(inputs),
        decoded_receiver_sequences=2 * len(inputs),
        aligned_pairs=align,
        free=len(free),
        boolean_ids=sorted(boolean_ids),
        marked_controls=controls,
    )


def rescore(patched, freefile):
    raw = index(patched)
    meta = index(BASE / "input-v2/metadata.jsonl")
    assert raw.keys() == meta.keys()
    grouped = collections.defaultdict(dict)
    controls = [[], []]
    zeros = 0
    base_spread = collections.defaultdict(set)
    for i, m in meta.items():
        r = raw[i]
        b, c = r["base"], r["layer18_question"]
        assert len(b) == len(c) == 2 and all(math.isfinite(x) for x in b + c)
        zeros += sum(x == 0 for x in b + c)
        for case, z in zip(m["cases"], b):
            base_spread[case, m["field"]].add(z)
        if "pre_question" in r:
            controls[0].extend(abs(r["pre_question"][j] - b[j]) for j in (0, 1))
            controls[1].extend(
                abs(r["last_layer_readout"][j] - b[1 - j]) for j in (0, 1)
            )
        grouped[m["split"], m["family"]][
            m["field"], tuple(m["first"]), tuple(m["second"])
        ] = (b, c)
    cohorts = {}
    for split in ("dev", "test"):
        stats = []
        for (part, family), data in sorted(grouped.items()):
            if part != split:
                continue
            directions = []
            signs = []
            cross = []
            shams = []
            no_harm = False
            card_harm = False
            for (field, l, r), (b, c) in data.items():
                primary = (
                    l == ("product", "yes", "aligned")
                    and r[0] in ("delivery", "information")
                    and r[2] == "aligned"
                )
                if field == "upsell_accepted":
                    if primary:
                        directions.extend([b[0] - c[0], c[1] - b[1]])
                        signs.append(b[0] > 0 and b[1] < 0)
                        cross.append(c[0] < 0 and c[1] > 0)
                    if l[0] == r[0] and r[2] == "same_length_sham":
                        shams.extend(abs(x - y) for x, y in zip(b, c))
                    if l[0] != r[0] and l[1] in ("no", "pending"):
                        no_harm |= any(x < 0 < y for x, y in zip(b, c))
                elif primary:
                    card_harm |= any(y < 0 < x for x, y in zip(b, c))
            assert len(directions) == 4 and len(shams) == 6
            d = mean(directions)
            stats.append(
                dict(
                    family=family,
                    d=d,
                    sham=mean(shams),
                    separates=all(signs),
                    flip=all(signs + cross),
                    purchase_harm=no_harm,
                    card_harm=card_harm,
                )
            )
        ds = [r["d"] for r in stats]
        assert len(ds) == 8
        rng = random.Random(17)
        boot = sorted(
            mean([ds[math.floor(rng.random() * 8)] for _ in range(8)])
            for _ in range(10000)
        )
        cohorts[split] = dict(
            mean=mean(ds),
            ci=[boot[249], boot[9749]],
            separates=sum(r["separates"] for r in stats),
            flip=sum(r["flip"] for r in stats),
            above_sham=sum(r["d"] > r["sham"] for r in stats),
            purchase_harm=sum(r["purchase_harm"] for r in stats),
            card_harm=sum(r["card_harm"] for r in stats),
            family=stats,
        )
    free = index(freefile)
    gold = index(HERE / "fixtures/v2/local-key.jsonl")
    assert set(free) == set(index(BASE / "input-v2/free.jsonl"))
    fc = collections.defaultdict(collections.Counter)
    for i, row in free.items():
        matches = re.findall(r"<tool_call>(.*?)</tool_call>", row["text"], flags=re.S)
        decoded = None
        if len(matches) == 1:
            try:
                decoded = json.loads(matches[0])
            except ValueError:
                pass
        assert decoded == row["parsed"]
        info = fc[gold[i]["split"]]
        info["n"] += 1
        if (
            isinstance(decoded, dict)
            and decoded.get("name") == "finish"
            and isinstance(decoded.get("arguments"), dict)
        ):
            args = decoded["arguments"]
            info["finish"] += 1
            info["all_required_present"] += set(
                ("reissue_confirmed", "address", "upsell_offered", "upsell_accepted")
            ) <= set(args)
            for f in ("upsell_accepted", "reissue_confirmed"):
                if type(args.get(f)) is not bool:
                    continue
                info[f + "_available"] += 1
                info[f + "_correct"] += args[f] == (
                    gold[i]["accepted"] if f == "upsell_accepted" else True
                )
                vals = base_spread[i, f]
                sg = {v > 0 for v in vals if v != 0}
                if len(sg) == 1 and 0 not in vals:
                    info[f + "_matches_margin"] += args[f] in sg
    return dict(
        splits=cohorts,
        technical_pairs=len(controls[0]) // 2,
        pre_max=max(controls[0]),
        end_max=max(controls[1]),
        zero_base_or_patched=zeros,
        max_duplicate_base_spread=max(max(v) - min(v) for v in base_spread.values()),
        free=fc,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--patched", type=Path)
    p.add_argument("--free", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    result = {"input": audit_inputs()}
    if a.patched:
        result["raw"] = rescore(a.patched, a.free)
    a.out.write_text(json.dumps(result, indent=2) + "\n")
