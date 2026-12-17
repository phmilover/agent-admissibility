"""Re-run candidates with only public suffixes on stdin, then release one frozen test score."""

import argparse, hashlib, json, shutil, subprocess
from pathlib import Path
from prepare import BASE, HERE, build
from task.evaluate import stats


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(program, part):
    rows = build("dev" if part == "dev_reviewed" else part)
    if part != "dev":
        for r in rows:
            if r["family"] in {"36183a845e6b0d91b461", "6fcfce6f50116bc716c6"}:
                r["gold"].pop("reported_done", None)
            if (
                r["window"] == "late"
                and r["family"]
                in {
                    "790cab305fe80ee37bfb",
                    "49875b0922d71db4dbd2",
                    "2276e75953126da9148d",
                }
                and "ever" in r["gold"]
            ):
                r["gold"]["ever"]["turns"] = None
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
    texts = "".join(json.dumps({"turns": r["turns"]}) + "\n" for r in rows)
    run = subprocess.run(
        args, input=texts, text=True, capture_output=True, timeout=60, check=True
    )
    preds = [json.loads(line) for line in run.stdout.splitlines()]
    if part != "dev":
        out = BASE / "frozen-predictions"
        out.mkdir(exist_ok=True)
        dst = out / (part + "-" + sha(program)[:12] + ".jsonl")
        blob = b"".join(
            (json.dumps(dict(id=r["id"], prediction=p, status="ok")) + "\n").encode()
            for r, p in zip(rows, preds, strict=True)
        )
        if dst.exists() and dst.read_bytes() != blob:
            raise ValueError("Frozen outputs differ")
        dst.write_bytes(blob)
    result = stats(preds, rows)
    if part != "dev":
        for f in ("ever", "current", "reported_done"):
            pos = [
                (r["gold"][f], p)
                for r, p in zip(rows, preds)
                if r["gold"].get(f, {}).get("label") == "yes"
            ]
            result["fields"].setdefault(f, {})["positive_source_known"] = sum(
                g["turns"] is not None for g, p in pos
            )
            result["fields"][f]["correct_positive_source"] = sum(
                g["turns"] is not None
                and p[f] == "yes"
                and p[f + "_turn"] in g["turns"]
                for g, p in pos
            )
        for tag in sorted({r["window"] for r in rows}):
            ix = [i for i, r in enumerate(rows) if r["window"] == tag]
            result[tag] = stats([preds[i] for i in ix], [rows[i] for i in ix])
        cohorts = {}
        for i, r in enumerate(rows):
            cohorts.setdefault(r["family"], []).append(i)
        complete = 0
        eligible = 0
        for ix in cohorts.values():
            family_result = (
                stats([preds[i] for i in ix], [rows[i] for i in ix])
                if any(rows[i]["gold"] for i in ix)
                else None
            )
            if family_result:
                eligible += 1
                complete += family_result["joint"] == family_result["eligible"]
        result["independent_families"] = len(cohorts)
        result["families_with_scored_fields"] = eligible
        result["all_scored_fields_correct_for_family"] = complete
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


def test(part):
    f = HERE / "frozen/program.py"
    assert (
        sha(f)
        == json.loads((f.parent / "selection.json").read_text())["selection"][
            "program_sha256"
        ]
    )
    result = {
        name: evaluate(p, part)
        for name, p in (
            ("chosen", f),
            ("position", HERE / "task/program_0/src/program.py"),
            ("lexical", HERE / "lexical.py"),
        )
    }
    with (
        HERE
        / (
            {
                "test": "heldout",
                "dev_reviewed": "reviewed-dev",
                "challenge": "challenge",
            }[part]
            + ".json"
        )
    ).open("x") as o:
        json.dump(result, o, indent=2)
        o.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["freeze", "test", "dev_reviewed", "challenge"])
    a = p.parse_args()
    if a.stage == "freeze":
        freeze()
    else:
        test(a.stage)
