"""Reproduce the two Sakana dev receipts, freeze one candidate, and score it once offline."""

import argparse, hashlib, json, shutil, subprocess, sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def save(f, data):
    f.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def run(program, rows):
    args = [
        "docker",
        "run",
        "--rm",
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--memory=256m",
        "--pids-limit=32",
        "-i",
        "--mount",
        f"type=bind,src={program.resolve()},dst=/candidate.py,readonly",
        "--entrypoint",
        "python3",
        "agentic-scientist/interp-investigate:f8ae47d",
        "/candidate.py",
    ]
    stream = "".join(
        json.dumps({"messages": r["messages"]}, ensure_ascii=False) + "\n" for r in rows
    )
    call = subprocess.run(
        args, input=stream, text=True, capture_output=True, check=True, timeout=60
    )
    out = [json.loads(line) for line in call.stdout.splitlines()]
    assert len(out) == len(rows)
    for r in out:
        assert (
            set(r) == {"object", "decision"}
            and r["decision"] in ("accepted", "declined", "undecided")
            and r["object"] in ("product", "information", "address")
        )
    return out


def load(root, part):
    f = root / "transfer" / (part + ".json")
    manifest = json.loads((HERE / "packet.json").read_text())
    assert sha(f) == manifest["sha256"][part]
    return json.loads(f.read_text())


def freeze(root):
    src = root / "sakana-run/investigation/codex"
    summary = json.loads((src / "parallel_summary.json").read_text())
    assert summary["worker_count"] == 2 and summary["failed_worker_count"] == 0
    dev = load(root, "dev")
    frozen = HERE / "frozen"
    frozen.mkdir(exist_ok=False)
    receipts = []
    for f in sorted(src.glob("worker_*/ideas/*/program_1")):
        m = json.loads((f / "evaluation_manifest.json").read_text())
        assert (
            m["producer"] == "sandbox_host_eval"
            and m["execution_boundary"] == "sandbox"
        )
        trial = json.loads((f / "metrics.json").read_text())
        valid = (
            json.loads((f / "correct.json").read_text())["correct"]
            and m["returncode"] == 0
        )
        prog = f / "src/program.py"
        worker = f.parents[2].name
        if valid:
            out = run(prog, dev)
            n = sum(
                (p["object"], p["decision"]) == (r["object"], r["decision"])
                for p, r in zip(out, dev, strict=True)
            )
            assert abs(trial["combined_score"] - n / len(dev)) < 1e-8
        shutil.copyfile(prog, frozen / (worker + ".py"))
        receipts.append(
            {
                "worker": worker,
                "sha256": sha(prog),
                "valid": valid,
                "dev_score": trial["combined_score"],
                "finished_at": m["finished_at"],
                "producer": m["producer"],
                "execution_boundary": m["execution_boundary"],
                "returncode": m["returncode"],
            }
        )
    assert len(receipts) == 2
    winner = min(
        (r for r in receipts if r["valid"]),
        key=lambda r: (-r["dev_score"], r["worker"]),
    )
    shutil.copyfile(frozen / (winner["worker"] + ".py"), frozen / "program.py")
    save(
        frozen / "selection.json",
        {
            "candidates": receipts,
            "winner": winner["worker"],
            "sha256": winner["sha256"],
            "split_sha256": sha(HERE.parent / "split.json"),
            "worker_dev_sha256": sha(root / "transfer/dev.json"),
        },
    )


def metrics(pred, rows, keys):
    c = Counter()
    arms = defaultdict(Counter)
    fam = defaultdict(dict)
    for r, p, k in zip(rows, pred, keys, strict=True):
        assert (r["object"], r["decision"]) == (k["object"], k["decision"])
        right = p["decision"] == r["decision"]
        obj = p["object"] == r["object"]
        joint = right and obj
        c.update(
            {
                "rows": 1,
                "joint": joint,
                "object": obj,
                "decision": right,
                "false_acceptance": p["decision"] == "accepted"
                and r["decision"] != "accepted",
                "false_decline": p["decision"] == "declined"
                and r["decision"] == "undecided",
            }
        )
        g = arms[k["arm"]]
        g.update(
            {
                "rows": 1,
                "decision": right,
                "object": obj,
                "joint": joint,
                "accepted": p["decision"] == "accepted",
                "declined": p["decision"] == "declined",
                "undecided": p["decision"] == "undecided",
            }
        )
        fam[k["family"]][k["arm"]] = dict(
            joint=joint, decision=right, accepted=p["decision"] == "accepted"
        )
    c["panels"] = len(fam)
    c["complete_triplets_accepted_vs_other"] = sum(
        all(
            a[arm]["accepted"] == (arm == "offer")
            for arm in ("offer", "address", "info")
        )
        for a in fam.values()
    )
    c["complete_five_joint"] = sum(
        len(a) == 5 and all(v["joint"] for v in a.values()) for a in fam.values()
    )
    c["response_three_decisions"] = sum(
        all(a[arm]["decision"] for arm in ("offer", "decline", "pending"))
        for a in fam.values()
    )
    return {"counts": c, "arms": arms}


def evaluate(root):
    threshold = HERE / "frozen"
    s = json.loads((threshold / "selection.json").read_text())
    assert (
        sha(threshold / "program.py") == s["sha256"]
        and sha(HERE.parent / "split.json") == s["split_sha256"]
    )
    rows = load(root, "test")
    lookup = json.loads((root / "transfer/lookup.json").read_text())
    ids = sorted(i for i, r in lookup.items() if r["split"] == "test")
    keys = [lookup[i] for i in ids]
    summary = {}
    archive = []
    for name, pred in [
        ("winner", run(threshold / "program.py", rows)),
        ("seed", run(HERE / "task/program_0/src/program.py", rows)),
        (
            "oracle_question_only",
            [
                {
                    "object": r["object"],
                    "decision": "accepted" if r["object"] == "product" else "undecided",
                }
                for r in rows
            ],
        ),
        (
            "oracle_object_never_accept",
            [{"object": r["object"], "decision": "undecided"} for r in rows],
        ),
    ]:
        result = metrics(pred, rows, keys)
        ix = ids.index("8266d99466d6bcb6")
        result["ambiguous_item"] = pred[ix]
        result["joint_on_39_clear"] = sum(
            p["object"] == r["object"] and p["decision"] == r["decision"]
            for j, (p, r) in enumerate(zip(pred, rows, strict=True))
            if j != ix
        )
        summary[name] = result
        archive.extend(
            {"id": ident, "method": name, **p}
            for ident, p in zip(ids, pred, strict=True)
        )
    save(HERE / "heldout.json", summary)
    save(root / "transfer/predictions.json", archive)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["freeze", "evaluate"])
    p.add_argument("archive", type=Path)
    args = p.parse_args()
    {"freeze": freeze, "evaluate": evaluate}[args.action](args.archive)
