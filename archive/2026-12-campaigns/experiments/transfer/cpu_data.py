"""Download E03's pinned public training and development shards to a local cache."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import urllib.request

from sgd import REV

SHARDS = {"train":range(1,128,4), "dev":range(1,21)}


def fetch(args):
    cache, split, i = args
    name = f"dialogues_{i:03}.json"
    path = cache/split/name
    if not path.exists():
        url = f"https://raw.githubusercontent.com/google-research-datasets/dstc8-schema-guided-dialogue/{REV}/{split}/{name}"
        with urllib.request.urlopen(url,timeout=60) as response:
            data = response.read()
        json.loads(data)
        path.parent.mkdir(parents=True,exist_ok=True)
        path.with_suffix(".part").write_bytes(data)
        path.with_suffix(".part").replace(path)
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    cache = p.parse_args().cache
    jobs = [(cache,s,i) for s,indices in SHARDS.items() for i in indices]
    with ThreadPoolExecutor(max_workers=8) as pool:
        print("shards",len(list(pool.map(fetch,jobs))))
