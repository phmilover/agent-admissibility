"""Count actual simulations in the catalog, without generating or exporting dialogue."""

import hashlib
import json
import re
import sys
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from audit import fetch

cache = Path(sys.argv[1])
cache.mkdir(parents=True, exist_ok=True)
catalog_path = Path(__file__).with_name("catalog.json")
entries = json.loads(catalog_path.read_text())["objects"]


def count(entry):
    key = entry["key"]
    name = hashlib.sha256(key.encode()).hexdigest()[:16] + ".json"
    trace = fetch(
        cache,
        name,
        "https://sierra-tau-bench-public.s3.amazonaws.com/" + urllib.parse.quote(key),
    )
    raw = trace.read_bytes()
    assert len(raw) == entry["bytes"]
    blob = json.loads(raw)
    sims = blob["simulations"]

    def conversational(row):
        return all(
            any(
                m.get("role") == role
                and re.search(
                    r"[A-Za-z]{2}",
                    re.sub(r"###[A-Z_ -]+###", "", m.get("content") or ""),
                )
                for m in row["messages"]
            )
            for role in ["assistant", "user"]
        )

    return {
        "key": key,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "simulations": len(sims),
        "free_text_both_roles": sum(conversational(r) for r in sims),
        "unique_tasks": len({r["task_id"] for r in sims}),
        "with_reward": sum(
            isinstance((r.get("reward_info") or {}).get("reward"), (int, float))
            for r in sims
        ),
        "with_env_checks": sum(
            bool((r.get("reward_info") or {}).get("env_assertions")) for r in sims
        ),
        "revision": (blob.get("info") or {}).get("git_commit"),
    }


with ThreadPoolExecutor(4) as pool:
    rows = list(pool.map(count, entries))
Path(sys.argv[2]).write_text(json.dumps(rows, indent=2) + "\n")
