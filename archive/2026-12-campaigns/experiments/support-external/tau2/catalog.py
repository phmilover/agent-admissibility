"""List direct telecom JSON trajectory objects in the official submissions bucket."""

from concurrent.futures import ThreadPoolExecutor
import json
import subprocess
import sys
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path

BASE = "https://sierra-tau-bench-public.s3.amazonaws.com/"


def listing(prefix):
    args = {"list-type": "2", "delimiter": "/", "prefix": prefix}
    objects, children = [], []
    while True:
        url = BASE + "?" + urllib.parse.urlencode(args)
        response = subprocess.check_output(
            ["curl", "-fsSL", "--retry", "3", "--max-time", "30", url]
        )
        root = ET.fromstring(response)
        for obj in root.findall("{*}Contents"):
            key = obj.findtext("{*}Key")
            if "telecom" in key.lower() and key.endswith(".json"):
                objects.append(
                    {
                        "key": key,
                        "bytes": int(obj.findtext("{*}Size")),
                        "etag": obj.findtext("{*}ETag").strip('"'),
                    }
                )
        children.extend(
            item.findtext("{*}Prefix") for item in root.findall("{*}CommonPrefixes")
        )
        token = root.findtext("{*}NextContinuationToken")
        if not token:
            return objects, children
        args["continuation-token"] = token


if __name__ == "__main__":
    _, prefixes = listing("submissions/")
    with ThreadPoolExecutor(8) as pool:
        listings = list(pool.map(listing, [p + "trajectories/" for p in prefixes]))
    objects = sorted(
        [obj for rows, _ in listings for obj in rows], key=lambda x: x["key"]
    )
    document = {
        "submission_prefixes": len(prefixes),
        "direct_telecom_json_objects": len(objects),
        "matching_submission_prefixes": len(
            {obj["key"].split("/")[1] for obj in objects}
        ),
        "scope": "Direct trajectory JSON filenames containing telecom. Nested and voice-specific layouts were not enumerated.",
        "objects": objects,
    }
    Path(sys.argv[1]).write_text(json.dumps(document, indent=2) + "\n")
