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
    result = stats(preds, rows)
    if part == "test":
        for tag, group in (
            (
                "earlier",
                [i for i, r in enumerate(rows) if r["turn"] != len(r["messages"])],
            ),
            (
                "final",
                [i for i, r in enumerate(rows) if r["turn"] == len(r["messages"])],
            ),
        ):
            result[tag] = stats([preds[i] for i in group], [rows[i] for i in group])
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
            ("last", HERE / "task/program_0/src/program.py"),
            ("early", HERE / "early.py"),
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
