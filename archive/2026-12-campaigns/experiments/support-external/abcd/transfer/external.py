"""Freeze one reviewed Sakana worker on dev; separately apply it on official held-out data."""

import argparse, hashlib, json, shutil, subprocess
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(p, obj):
    p.write_text(json.dumps(obj, indent=2) + "\n")


def freeze(root, suffix):
    target = HERE / ("frozen" + suffix)
    target.mkdir(exist_ok=False)
    base = root / ("sakana-run" + suffix) / "investigation/codex"
    records = []
    summary = json.loads((base / "parallel_summary.json").read_text())
    assert summary["worker_count"] == 2 and summary["failed_worker_count"] == 0
    for p in sorted(base.glob("worker_*/ideas/*/program_1")):
        name = p.parents[2].name
        receipt = json.loads((p / "evaluation_manifest.json").read_text())
        assert (
            receipt["producer"] == "sandbox_host_eval"
            and receipt["execution_boundary"] == "sandbox"
        )
        score = json.loads((p / "metrics.json").read_text())
        valid = (
            receipt["returncode"] == 0
            and json.loads((p / "correct.json").read_text())["correct"]
        )
        prog = p / "src/program.py"
        records.append(
            dict(
                name=name,
                sha256=sha(prog),
                dev=score,
                valid=valid,
                finished_at=receipt["finished_at"],
            )
        )
        shutil.copyfile(prog, target / (name + ".py"))
    assert len(records) == 2
    winner = min(
        (r for r in records if r["valid"]),
        key=lambda r: (-r["dev"]["combined_score"], r["name"]),
    )
    shutil.copyfile(target / (winner["name"] + ".py"), target / "program.py")
    save(
        target / "selection.json",
        dict(
            records=records,
            winner=winner["name"],
            sha256=winner["sha256"],
            manifest_sha256=sha(HERE / "manifest.json"),
        ),
    )


def predict(program, cases):
    cli = [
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
    data = "".join(
        json.dumps({k: r[k] for k in ("turns", "field")}) + "\n" for r in cases
    )
    call = subprocess.run(
        cli, input=data, text=True, capture_output=True, check=True, timeout=60
    )
    outputs = [json.loads(line) for line in call.stdout.splitlines()]
    assert len(outputs) == len(cases)
    return outputs


def evaluate(root, suffix):
    test = root / "transfer/test"
    manifest = json.loads((HERE / "manifest.json").read_text())
    frozen = HERE / ("frozen" + suffix) / "program.py"
    sel = json.loads((frozen.parent / "selection.json").read_text())
    assert (
        sha(frozen) == sel["sha256"]
        and sha(HERE / "manifest.json") == sel["manifest_sha256"]
    )

    def fetch(name):
        p = test / (name + ".json")
        assert sha(p) == manifest["test/" + p.name]
        return json.loads(p.read_bytes())

    main, extra = fetch("blind"), fetch("extra-blind")
    targets = fetch("key") + fetch("extra-key")
    combined = main + extra
    assert [r["id"] for r in targets] == [r["id"] for r in combined]
    stats = {}
    all_predictions = []
    for tag, program in [
        ("sakana", frozen),
        ("lexical", HERE / "task/program_0/src/program.py"),
    ]:
        predictions = predict(program, combined)
        track = {}
        pairs = {}
        for inp, gold, p in zip(combined, targets, predictions, strict=True):
            tag2 = (
                "extra_failing" if gold["kind"] == "before_success" else gold["label"]
            )
            cell = track.setdefault(tag2, Counter())
            cell["n"] += 1
            right = p["label"] == gold["label"]
            okay = right and p["turn"] == gold["turn"]
            cell["label"] += right
            cell["exact"] += okay
            if gold["field"] == "state":
                pairs.setdefault(gold["family"], {})[gold["kind"]] = (right, okay)
            if p["turn"] is not None:
                assert (
                    type(p["turn"]) is int
                    and 1 <= p["turn"] <= len(inp["turns"])
                    and inp["turns"][p["turn"] - 1]["role"] == "customer"
                )
            all_predictions.append(
                dict(id=inp["id"], method=tag, label=p["label"], turn=p["turn"])
            )
        stats[tag] = dict(
            strata=track,
            paired=dict(
                n=len(pairs),
                both_status=sum(
                    v["full"][0] and v["prefix"][0] for v in pairs.values()
                ),
                both_exact=sum(v["full"][1] and v["prefix"][1] for v in pairs.values()),
                extra_and_full_exact=sum(
                    v["full"][1] and v["before_success"][1] for v in pairs.values()
                ),
            ),
            macro_exact=sum(
                track[k]["exact"] / track[k]["n"]
                for k in ("direct", "none", "working", "failing")
            )
            / 4,
        )
    save(HERE / ("metrics" + suffix + ".json"), stats)
    save(root / "transfer" / ("test-predictions" + suffix + ".json"), all_predictions)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["freeze", "evaluate"])
    p.add_argument("archive", type=Path)
    p.add_argument("--corrected-sections", action="store_true")
    args = p.parse_args()
    {"freeze": freeze, "evaluate": evaluate}[args.action](args.archive, "-02" if args.corrected_sections else "")
