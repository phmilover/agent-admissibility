"""One stateless reader session per distinct blind presentation; no key input."""

import argparse, concurrent.futures, fcntl, hashlib, json, random, subprocess, tempfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = ("gpt-6.2-sol", "gpt-6.2-astra")
VERDICTS = ["supported", "unsupported", "insufficient"]
SCHEMA = {
    "type": "object",
    "properties": {"verdict": {"type": "string", "enum": VERDICTS}},
    "required": ["verdict"],
    "additionalProperties": False,
}


def packed(v):
    return json.dumps(
        v, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode()


def sha(b):
    return hashlib.sha256(b).hexdigest()


def save(p, b):
    f = p.with_name(p.name + ".part")
    f.write_bytes(b)
    f.replace(p)


def blind(path):
    if (
        path.name not in {"blind-card.jsonl", "blind-payment.jsonl"}
        or path.is_symlink()
    ):
        raise ValueError("Require one regular blind input")
    rows = [json.loads(l) for l in path.read_bytes().splitlines()]
    assert rows and len({r["id"] for r in rows}) == len(rows)
    for r in rows:
        assert (
            set(r) == {"id", "field", "note", "turns"}
            and r["field"] in ("upsell_status", "will_pay")
            and isinstance(r["note"], str)
        )
        assert all(
            set(t) == {"role", "turn", "content"}
            and t["role"] in ("user", "assistant")
            and type(t["turn"]) is int
            and t["turn"] >= 1
            and type(t["content"]) is str
            for t in r["turns"]
        )
        assert [t["turn"] for t in r["turns"]] == sorted(
            {t["turn"] for t in r["turns"]}
        )
    return rows


def invoke(model, display):
    cfg = (HERE / "RUBRIC.md").read_text()
    with tempfile.TemporaryDirectory(prefix="blind-crm-") as work:
        schema = Path(work) / "schema.json"
        schema.write_bytes(packed(SCHEMA))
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
            input=cfg + "\n" + packed(display).decode(),
            capture_output=True,
            text=True,
            timeout=140,
        )
    if run.returncode:
        raise RuntimeError("CLI returned status " + str(run.returncode))
    events = [
        json.loads(line) for line in run.stdout.splitlines() if line.startswith("{")
    ]
    items = [e["item"] for e in events if "item" in e]
    if any(i.get("type") not in {"agent_message", "reasoning"} for i in items):
        raise ValueError("Unexpected reader tool item")
    if any(e.get("type") in {"error", "turn.failed"} for e in events) or not any(
        e.get("type") == "turn.completed" for e in events
    ):
        raise ValueError("Incomplete turn")
    answers = [i["text"] for i in items if i["type"] == "agent_message"]
    v = json.loads(answers[-1])
    assert set(v) == {"verdict"} and v["verdict"] in VERDICTS
    return dict(
        verdict=v["verdict"],
        model=model,
        item_types=[i["type"] for i in items],
        usage=events[-1].get("usage", {}),
    )


def run(path, out, workers):
    rows = blind(path)
    domain = path.stem.split("-")[1]
    out.mkdir(exist_ok=True, parents=True)
    by = {}
    for r in rows:
        display = {k: r[k] for k in ("field", "note", "turns")}
        by[sha(packed(display))] = display
    root = out / (domain + "-receipts")
    root.mkdir(exist_ok=True)
    with (out / (domain + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = dict(
            domain=domain,
            rows=len(rows),
            unique=len(by),
            file_sha256=sha(path.read_bytes()),
            runner=sha(Path(__file__).read_bytes()),
            rubric=sha((HERE / "RUBRIC.md").read_bytes()),
            models=MODELS,
        )
        mp = root / "manifest.json"
        if mp.exists() and mp.read_bytes() != packed(manifest):
            raise ValueError("Changed locked manifest")
        save(mp, packed(manifest))

        def one(job):
            model, h = job
            fp = root / (model + "-" + h + ".json")
            if fp.exists():
                old = json.loads(fp.read_bytes())
                assert (
                    old["model"] == model
                    and old["display_sha256"] == h
                    and old["verdict"] in VERDICTS
                )
                return
            for n in range(3):
                try:
                    record = invoke(model, by[h])
                    record.update(display_sha256=h, attempts=n + 1)
                    save(fp, packed(record))
                    return
                except (
                    ValueError,
                    RuntimeError,
                    subprocess.TimeoutExpired,
                    AssertionError,
                    IndexError,
                ) as err:
                    print(
                        "attempt",
                        model,
                        h[:8],
                        n + 1,
                        type(err).__name__,
                        str(err)[:110],
                        flush=True,
                    )
                    if n == 2:
                        raise
                    time.sleep(2**n)

        jobs = [(m, h) for h in by for m in MODELS]
        random.Random(446).shuffle(jobs)
        with concurrent.futures.ThreadPoolExecutor(workers) as pool:
            errors = []
            for future in concurrent.futures.as_completed(
                [pool.submit(one, j) for j in jobs]
            ):
                try:
                    future.result()
                except Exception as e:
                    errors.append(str(e))
        for model in MODELS:
            stream = []
            for r in rows:
                h = sha(packed({k: r[k] for k in ("field", "note", "turns")}))
                fp = root / (model + "-" + h + ".json")
                if not fp.exists():
                    break
                stream.append(
                    packed(
                        {
                            "id": r["id"],
                            "verdict": json.loads(fp.read_bytes())["verdict"],
                        }
                    )
                )
            if len(stream) == len(rows):
                save(
                    out / (domain + "-" + model + ".jsonl"), b"\n".join(stream) + b"\n"
                )
        if errors:
            raise RuntimeError(f"{len(errors)} unresolved reader calls")
        print(domain, len(rows), len(jobs), "complete", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("blind", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=10)
    a = p.parse_args()
    run(a.blind, a.out, a.workers)
