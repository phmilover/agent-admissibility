"""Model double reading in separate tool-free stateless sessions, blind to logged actions."""

import argparse, concurrent.futures, hashlib, json, random, re, subprocess, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
FUNC = {
    "commit",
    "provide_info",
    "confirm_intent",
    "request_customer_step",
    "check_fact",
    "social",
    "ambiguous",
}
OBJ = {
    "order_change",
    "payment",
    "refund_credit",
    "account_change",
    "membership_change",
    "handoff",
    "information",
    "diagnostic",
    "factual",
    "social",
    "other",
    "ambiguous",
}


def run(job):
    model, i, rows, out = job
    path = out / (model + f"-{i:02d}.json")
    if path.exists():
        return
    cmd = [
        "claude",
        "-p",
        "--model",
        model,
        "--output-format",
        "json",
        "--tools",
        "",
        "--disable-slash-commands",
        "--strict-mcp-config",
        "--mcp-config",
        '{"mcpServers":{}}',
        "--setting-sources",
        "",
        "--no-session-persistence",
        "--system-prompt",
        (HERE / "RUBRIC.md").read_text(),
    ]
    prior = len(list(out.glob(f"{model}-{i:02d}-*.receipt")))
    for attempt in range(prior, prior+5):
        payload = rows if not prior else [dict(**row, target_agent_quote_source=row["turns"][-2]["text"], target_answer_quote_source=row["turns"][-1]["text"]) for row in rows]
        with tempfile.TemporaryDirectory() as work:
            r = subprocess.run(
                cmd,
                cwd=work,
                input=json.dumps(payload, ensure_ascii=False),
                text=True,
                capture_output=True,
                timeout=240,
            )
        obj = json.loads(r.stdout)
        (out / f"{model}-{i:02d}-{attempt}.receipt").write_text(
            json.dumps(
                {
                    k: obj.get(k)
                    for k in (
                        "result",
                        "is_error",
                        "num_turns",
                        "modelUsage",
                        "total_cost_usd",
                    )
                }
            )
        )
        try:
            assert not obj["is_error"] and obj["num_turns"] == 1
            resp = json.loads(
                re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", obj["result"])
            )
            assert len(resp) == len(rows) and {x["id"] for x in resp} == {
                x["id"] for x in rows
            }
            for x in resp:
                y = next(r for r in rows if r["id"] == x["id"])
                q, a = y["turns"][-2:]
                assert (
                    x["function"] in FUNC
                    and x["object"] in OBJ
                    and x["answer"] in {"yes", "no", "undecided", "unclear"}
                )
                assert (
                    x["authorized_change"] is None
                    or type(x["authorized_change"]) is bool
                )
                assert (
                    isinstance(x["q_quote"], str)
                    and x["q_quote"].strip()
                    and x["q_quote"] in q["text"]
                    and x["a_quote"] == a["text"]
                )
                if x["authorized_change"] is True:
                    assert x["function"] == "commit" and x["answer"] == "yes"
            path.write_text(json.dumps(resp, ensure_ascii=False))
            print(model, i, "ok", flush=True)
            return
        except (ValueError, TypeError, KeyError, AssertionError):
            continue
    raise RuntimeError(f"{model}-{i:02d} failed citation/schema check")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    args = p.parse_args()
    f = args.archive / "blind.jsonl"
    assert (
        hashlib.sha256(f.read_bytes()).hexdigest()
        == json.loads((HERE / "inventory.json").read_text())["files"]["blind.jsonl"]
    )
    out = args.archive / "readers"
    out.mkdir(exist_ok=True)
    data = list(map(json.loads, f.open()))
    jobs = []
    for model, seed in [("opus", 451), ("sonnet", 702)]:
        items = list(data)
        random.Random(seed).shuffle(items)
        jobs.extend(
            (model, n // 5, items[n : n + 5], out) for n in range(0, len(items), 5)
        )
    random.Random(901).shuffle(jobs)
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        list(pool.map(run, jobs))
