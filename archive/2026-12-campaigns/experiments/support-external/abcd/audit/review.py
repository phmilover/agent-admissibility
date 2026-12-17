"""Fresh isolated one-turn blind reader for the role/text-only ABCD packet."""

import argparse, concurrent.futures, hashlib, json, re, subprocess, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(job):
    batch, base, folder, model = job
    fn = folder / f"{batch:02d}.json"
    if fn.exists():
        return json.loads(fn.read_text())
    packet = [
        {
            "id": r["id"],
            "turns": [dict(turn=i, **t) for i, t in enumerate(r["turns"], 1)],
        }
        for r in base
    ]
    argv = [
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
    for attempt in range(4):
        with tempfile.TemporaryDirectory() as work:
            result = subprocess.run(
                argv,
                input=json.dumps(packet),
                text=True,
                cwd=work,
                capture_output=True,
                timeout=240,
            )
        receipt = json.loads(result.stdout)
        (folder / f"{batch:02d}-{attempt}.receipt").write_text(
            json.dumps(
                {
                    k: receipt.get(k)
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
            assert not receipt.get("is_error") and receipt["num_turns"] == 1
            reply = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", receipt["result"])
            rows = json.loads(reply)
            assert len(rows) == len(base) and {r["id"] for r in rows} == {
                r["id"] for r in base
            }
            for r in rows:
                assert r["request"] in (
                    "direct",
                    "conditional",
                    "accepted",
                    "inquiry",
                    "internal_only",
                    "none",
                )
                assert type(r["state_pair"]) is bool
                turns = next(a["turns"] for a in base if a["id"] == r["id"])
                for field, needed in [
                    ("request", r["request"] != "none"),
                    ("failed", r["state_pair"]),
                    ("working", r["state_pair"]),
                ]:
                    q = r[field + "_quote"]
                    n = r[field + "_turn"]
                    if needed:
                        assert isinstance(q, str) and q.strip()
                        possible = [
                            i
                            for i, t in enumerate(turns, 1)
                            if t["role"] == "customer" and q in t["text"]
                        ]
                        if n not in possible and len(possible) == 1:
                            r[field + "_turn"] = possible[0]
                        assert r[field + "_turn"] in possible
                    else:
                        assert q is None and n is None
                if r["state_pair"]:
                    assert r["failed_turn"] < r["working_turn"]
            fn.write_text(json.dumps(rows, ensure_ascii=False))
            print("accepted", batch, len(rows), flush=True)
            return rows
        except (ValueError, TypeError, KeyError, AssertionError):
            continue
    raise RuntimeError(f"batch {batch} failed quote/schema validation")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("blind", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--model", default="opus", choices=["opus", "sonnet"])
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    records = list(map(json.loads, args.blind.open()))
    jobs = [
        (i // 5, records[i : i + 5], args.out, args.model)
        for i in range(0, len(records), 5)
    ]
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        groups = list(pool.map(run, jobs))
    data = "".join(
        json.dumps(r, ensure_ascii=False) + "\n" for rows in groups for r in rows
    )
    (args.out / "review.jsonl").write_text(data)
    print(hashlib.sha256(data.encode()).hexdigest(), flush=True)
