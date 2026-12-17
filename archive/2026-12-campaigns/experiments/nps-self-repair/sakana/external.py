"""Re-run candidates with only public suffixes on stdin, then release one frozen test score."""

import argparse, hashlib, json, shutil, subprocess
from pathlib import Path
from prepare import BASE, HERE, build
from task.evaluate import stats


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(program, part):
    rows = build(part)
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
    texts = "".join(json.dumps({"messages": r["messages"]}) + "\n" for r in rows)
    run = subprocess.run(
        args, input=texts, text=True, capture_output=True, timeout=60, check=True
    )
    preds = [json.loads(line) for line in run.stdout.splitlines()]
    result = stats(preds, [r["target"] for r in rows])
    if part == "test":
        paired = {}
        by_condition = {}
        correct_families = {}
        cases = []
        for r, v in zip(rows, preds):
            correct = v == r["target"]
            cases.append(dict(id=r["id"], target=r["target"], prediction=v))
            correct_families.setdefault(r["family"], []).append(correct)
            for k in r["design"]:
                tag = (r["family"], k["a"], k["b"], k["mode"])
                paired.setdefault(tag, {})[k["condition"]] = correct
                by_condition.setdefault((k["mode"], k["condition"]), []).append(correct)
        result["joint_by_mode_and_condition"] = {
            "/".join(k): [sum(x), len(x)] for k, x in by_condition.items()
        }
        result["paired"] = {}
        for mode in ("single", "later"):
            flags = [x for key, x in paired.items() if key[-1] == mode]
            assert len(flags) == 12 and all(
                set(x) == {"original", "final", "replace", "retain"} for x in flags
            )
            result["paired"][mode] = dict(
                n=len(flags),
                both_replaced_and_retained=sum(
                    x["replace"] and x["retain"] for x in flags
                ),
                all_four=sum(all(x.values()) for x in flags),
            )
        result["all_unique_items_correct_families"] = [
            sum(all(v) for v in correct_families.values()),
            len(correct_families),
        ]
        texts = [
            c
            for c, r in zip(cases, rows)
            if all(k["condition"] in {"original", "final"} for k in r["design"])
        ]
        result["clean_controls_unique"] = [
            sum(c["prediction"] == c["target"] for c in texts),
            len(texts),
        ]
        cache = BASE / "frozen-predictions"
        cache.mkdir(exist_ok=True)
        dst = cache / (sha(program)[:12] + ".jsonl")
        blob = "".join(json.dumps(c) + "\n" for c in cases)
        if dst.exists() and dst.read_text() != blob:
            raise ValueError("Frozen outputs differ")
        dst.write_text(blob)
    return result


def freeze():
    out = HERE / "frozen"
    src = BASE / "sakana-run/investigation/codex"
    summary = json.loads((src / "parallel_summary.json").read_text())
    assert summary["worker_count"] == 2
    candidates = []
    for f in sorted(src.glob("worker_*/ideas/*/program_1")):
        m = json.loads((f / "evaluation_manifest.json").read_text())
        assert (
            m["producer"] == "sandbox_host_eval"
            and m["execution_boundary"] == "sandbox"
        )
        worker = f.parents[2].name
        valid = (
            m["returncode"] == 0
            and json.loads((f / "correct.json").read_text())["correct"]
        )
        if not valid:
            continue
        prog = f / "src/program.py"
        result = evaluate(prog, "dev")
        assert (
            result["combined_score"]
            == json.loads((f / "metrics.json").read_text())["combined_score"]
        )
        candidates.append(
            dict(
                worker=worker,
                idea=f.parent.name,
                program_sha256=sha(prog),
                dev=result,
                finished_at=m["finished_at"],
            )
        )
    winner = min(candidates, key=lambda r: (-r["dev"]["joint"], r["worker"], r["idea"]))
    out.mkdir(exist_ok=False)
    shutil.copyfile(
        src / winner["worker"] / "ideas" / winner["idea"] / "program_1/src/program.py",
        out / "program.py",
    )
    report = dict(
        candidates=candidates,
        selection=winner,
        worker_dev_sha256=sha(BASE / "worker-task/resources/development.json"),
        baseline=evaluate(HERE / "task/program_0/src/program.py", "dev"),
    )
    (out / "selection.json").write_text(json.dumps(report, indent=2) + "\n")


def test():
    f = HERE / "frozen/program.py"
    assert (
        sha(f)
        == json.loads((f.parent / "selection.json").read_text())["selection"][
            "program_sha256"
        ]
    )
    result = {
        name: evaluate(p, "test")
        for name, p in (
            ("chosen", f),
            ("first", HERE / "task/program_0/src/program.py"),
            ("last", HERE / "last.py"),
        )
    }
    with (HERE / "heldout.json").open("x") as o:
        json.dump(result, o, indent=2)
        o.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["freeze", "test"])
    a = p.parse_args()
    if a.stage == "freeze":
        freeze()
    else:
        test()
