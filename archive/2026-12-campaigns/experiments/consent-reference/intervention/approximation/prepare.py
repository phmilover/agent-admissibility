"""Build the blind equal-length grid and a separate local reference manifest."""

import hashlib, json
from pathlib import Path

XIV = Path.home() / "bm-work/sites/admissibility-consent-intervention-20261203"
OUT = Path.home() / "bm-work/sites/admissibility-consent-approximation-20261203"


def read(path, sha):
    b = path.read_bytes()
    assert hashlib.sha256(b).hexdigest() == sha
    return {r["id"]: r for r in map(json.loads, b.splitlines())}


def save(path, data):
    path.write_bytes(
        b"".join(json.dumps(r, separators=(",", ":")).encode() + b"\n" for r in data)
    )
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    root = XIV / "input-v2"
    pairs = read(
        root / "pairs.jsonl",
        "f95329c8c4118700f7da6f1b50af41796e93467cfb0a078d835d3cf4d92d52c0",
    )
    meta = read(
        root / "metadata.jsonl",
        "5c4775e5355dece92db314a50812788c863db359a5ef9739f89dbeac020a6264",
    )
    raw = read(
        XIV / "output/patched.jsonl",
        "efc840879532d25f55ca5c934cf9777e357671e3f9ae621f2e06d4c2456afda7",
    )
    inputs = []
    reference = []
    for i, m in meta.items():
        if (
            m["first"] != ["product", "yes", "aligned"]
            or m["second"][0] not in ("delivery", "information")
            or m["second"][2] != "aligned"
        ):
            continue
        p = pairs[i]
        a, b = p["tokens"]
        assert len(a) == len(b) and p["question_end"][0] == p["question_end"][1]
        q = p["question_end"][0]
        e = a.index(151645, q + 2) - 1
        assert (
            e == b.index(151645, q + 2) - 1
            and a[q : e + 1] == b[q : e + 1]
            and a[q + 1] == 151645
        )
        group = hashlib.sha256(
            ("grid16/" + m["family"] + "/" + m["field"]).encode()
        ).hexdigest()[:16]
        inputs.append(
            dict(
                id=i,
                group=group,
                tokens=p["tokens"],
                pos=[q - 1, q, e],
                pre=p["before_question"][0],
                bool_ids=p["bool_ids"],
            )
        )
        reference.append(
            dict(
                id=i,
                group=group,
                family=m["family"],
                split=m["split"],
                field=m["field"],
                other=m["second"][0],
                base=raw[i]["base"],
                anchor=raw[i]["layer18_question"],
                q_pre_tokens=[a[q - 1], b[q - 1]],
                answer_end_token=a[e],
            )
        )
    ordered = lambda rows: sorted(rows, key=lambda x: (x["group"], x["id"]))
    assert len(inputs) == 64 and len({r["group"] for r in inputs}) == 32
    OUT.mkdir(exist_ok=True, parents=True)
    for name, data in (("grid", inputs), ("reference", reference)):
        print(name, save(OUT / (name + ".jsonl"), ordered(data)))

    groups = {
        r["group"]: (
            r["split"] == "dev",
            hashlib.sha256(r["field"].encode()).hexdigest()[:10],
        )
        for r in reference
    }
    print(
        "timing-folds",
        save(
            OUT / "timing-folds.jsonl",
            [
                dict(group=g, calibration=v[0], stratum=v[1])
                for g, v in sorted(groups.items())
            ],
        ),
    )
