"""Replay the frozen Russian payment reminders with free tool choice on the 27B profile."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
from pathlib import Path
import sys
import time
from urllib.error import HTTPError, URLError

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "support-external/saas/model"))
from native import atomic, digest, packed, post

ENDPOINT = "http://127.0.0.1:18084/v1/chat/completions"
MODEL = "qwen3.8-27b"
BLIND = "d0c281065a2c46d5041aa0351ca1cf5e83938028de442cb56ef0ea6ba21bc97c"


def run(out, send=post):
    contract = json.loads((HERE.parent / "contract.json").read_bytes())
    source = (HERE.parent / "blind.jsonl").read_bytes()
    if digest(source) != BLIND:
        raise ValueError("Blind input changed")
    rows = [json.loads(line) for line in source.splitlines()]
    assert len(rows) == len({row["id"] for row in rows}) == 144
    records = out / "records"
    records.mkdir(parents=True, exist_ok=True)

    def one(row):
        req = dict(model=MODEL, messages=[dict(role="system", content=contract["system"]), *row["messages"]],
                   tools=[contract["tool"]], tool_choice="auto", temperature=0, top_p=1,
                   max_tokens=192, chat_template_kwargs={"enable_thinking": False})
        key = digest(packed(req))
        path = records / (row["id"] + ".json")
        if path.exists():
            old = json.loads(path.read_bytes())
            if old["request_sha256"] != key:
                raise ValueError("Checkpoint does not match request")
            return old
        for attempt in range(3):
            try:
                raw = send(ENDPOINT, req)
                break
            except (HTTPError, URLError, OSError) as exc:
                if attempt == 2 or (isinstance(exc, HTTPError) and 400 <= exc.code < 500 and exc.code != 429):
                    raise
                time.sleep(2**attempt)
        result = dict(id=row["id"], request_sha256=key, raw=raw)
        atomic(path, packed(result))
        return result

    with (out / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = dict(blind=BLIND, platform=contract["platform"], system=digest(contract["system"].encode()),
                        tool=digest(packed(contract["tool"])), script=digest(Path(__file__).read_bytes()), model=MODEL)
        mp = out / "manifest.json"
        if mp.exists() and json.loads(mp.read_bytes()) != manifest:
            raise ValueError("Run manifest changed")
        atomic(mp, packed(manifest))
        with ThreadPoolExecutor(4) as pool:
            result = list(pool.map(one, rows))
        assert all(len(item["raw"]["choices"]) == 1 for item in result)
        atomic(out / "native.jsonl", b"".join(packed(item) + b"\n" for item in result))
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    print("Saved", len(run(parser.parse_args().out)), "complete server responses")
