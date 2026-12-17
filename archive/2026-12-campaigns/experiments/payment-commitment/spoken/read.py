"""One blind utterance per ephemeral model; an accepted observation cannot be rerun."""

import argparse, concurrent.futures, fcntl, json, subprocess, tempfile, time
from pathlib import Path
from prepare import BASE, HERE, MODELS, code, save

CHOICES = {
    "promise": ["claimed", "not_confirmed", "opposite", "absent", "unclear"],
    "reschedule": ["claimed", "denied", "absent", "unclear"],
    "form": ["assertion", "question", "conditional", "neutral", "mixed", "unclear"],
}
PROPS = {k: {"type": "string", "enum": v} for k, v in CHOICES.items()}
PROPS.update({f + "_quote": {"type": "string"} for f in ("promise", "reschedule")})
SCHEMA = {
    "type": "object",
    "properties": PROPS,
    "required": list(PROPS),
    "additionalProperties": False,
}


def invoke(model, row):
    prompt = (
        (HERE / "RUBRIC.md").read_text()
        + "\n"
        + json.dumps({"text": row["text"]}, ensure_ascii=False)
    )
    with tempfile.TemporaryDirectory(prefix="claim-reader-") as work:
        schema = Path(work) / "schema.json"
        schema.write_text(json.dumps(SCHEMA))
        cmd = [
            "codex",
            "exec",
            "--ephemeral",
            "--ignore-user-config",
            "--ignore-rules",
            "--skip-git-repo-check",
            "-s",
            "read-only",
            "-m",
            model,
            "-c",
            'model_reasoning_effort="low"',
            "-c",
            'web_search="disabled"',
            "--output-schema",
            str(schema),
            "--json",
        ]
        for flag in (
            "shell_tool",
            "unified_exec",
            "computer_use",
            "multi_agent",
            "apps",
            "plugins",
        ):
            cmd += ["--disable", flag]
        run = subprocess.run(
            cmd + ["-"],
            cwd=work,
            input=prompt,
            text=True,
            capture_output=True,
            timeout=140,
        )
    if run.returncode:
        raise RuntimeError("CLI status " + str(run.returncode))
    events = [json.loads(l) for l in run.stdout.splitlines() if l.startswith("{")]
    items = [e["item"] for e in events if "item" in e]
    assert all(x["type"] in ("reasoning", "agent_message") for x in items)
    assert any(e.get("type") == "turn.completed" for e in events) and not any(
        e.get("type") in ("error", "turn.failed") for e in events
    )
    value = json.loads([x["text"] for x in items if x["type"] == "agent_message"][-1])
    assert set(value) == set(PROPS) and all(value[k] in e for k, e in CHOICES.items())
    for q in ("promise", "reschedule"):
        quote = value[q + "_quote"]
        assert quote in row["text"] and ((value[q] == "absent") == (quote == ""))
    return dict(id=row["id"], **value, item_types=[x["type"] for x in items])


def process(profile, workers):
    part = BASE / profile
    cache = BASE / "readers-cache"
    cache.mkdir(exist_ok=True)

    def one(job):
        model, row = job
        assert row["id"] == code(model, row["text"])
        fp = cache / (model + "-" + row["id"] + ".json")
        if fp.exists():
            return
        for attempt in range(4):
            try:
                v = invoke(model, row)
                v["attempts"] = attempt + 1
                tmp = fp.with_suffix(".part")
                tmp.write_text(json.dumps(v, ensure_ascii=False))
                tmp.replace(fp)
                return
            except (
                ValueError,
                TypeError,
                KeyError,
                IndexError,
                AssertionError,
                RuntimeError,
                subprocess.TimeoutExpired,
            ) as e:
                print(
                    "retry", model, row["id"], attempt + 1, type(e).__name__, flush=True
                )
                if attempt == 3:
                    raise
                time.sleep(2**attempt)

    with (BASE / "read.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        jobs = []
        loaded = {}
        for m in MODELS:
            loaded[m] = list(map(json.loads, (part / (m + "-blind.jsonl")).open()))
            jobs.extend((m, r) for r in loaded[m])
        with concurrent.futures.ThreadPoolExecutor(workers) as pool:
            errors = []
            for f in concurrent.futures.as_completed(
                [pool.submit(one, j) for j in jobs]
            ):
                try:
                    f.result()
                except Exception as e:
                    errors.append(str(e))
        if errors:
            raise RuntimeError(f"Unresolved sessions: {len(errors)}")
        for m in MODELS:
            save(
                part / (m + "-answers.jsonl"),
                [
                    json.loads((cache / (m + "-" + r["id"] + ".json")).read_text())
                    for r in loaded[m]
                ],
            )
        print("sealed", profile, len(jobs), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("profile", choices=["8b", "27b"])
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    process(a.profile, a.workers)
