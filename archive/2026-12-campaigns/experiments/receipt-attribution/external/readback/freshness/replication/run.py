"""Replicate the frozen chronological readback audit on all other single-file submissions."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import md5, sha256
import json
from pathlib import Path
import subprocess
import sys
import urllib.parse

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import audit

CATALOG=HERE.parents[2]/"catalog.json"
DEST=audit.source.ARCHIVE/"freshness-replication"
BASE="https://sierra-tau-bench-public.s3.amazonaws.com/"
SKIP={"claude-3-7-sonnet_anthropic_2024-06-20","gpt-5_sierra_2025-08-09"}


def fetch(entry):
    label=entry["key"].split("/")[1]
    path=DEST/(label+".json")
    if not path.exists():
        part=path.with_suffix(".part")
        subprocess.run(["curl","-fsSL","--retry","3","--max-time","240","-o",str(part),BASE+urllib.parse.quote(entry["key"])],check=True)
        assert part.stat().st_size==entry["bytes"]
        part.replace(path)
    raw=path.read_bytes()
    assert len(raw)==entry["bytes"]
    if "-" not in entry["etag"]: assert md5(raw).hexdigest()==entry["etag"]
    return label,path,sha256(raw).hexdigest()


def main():
    entries=json.loads(CATALOG.read_bytes())["direct_singlefile_json"]
    entries=[r for r in entries if r["key"].split("/")[1] not in SKIP]
    assert len(entries)==14 and len({r["key"].split("/")[1] for r in entries})==14
    DEST.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        downloads=list(pool.map(fetch,entries))
    summary,pins={},{}
    all_rows=[]
    for entry,(label,path,pin) in zip(entries,downloads,strict=True):
        raw=json.loads(path.read_bytes())
        pins[label]=dict(**entry,sha256=pin)
        try:
            rr,ee,c=audit.audit(label,raw)
        except (KeyError,AttributeError,TypeError,AssertionError) as err:
            summary[label]=dict(error=type(err).__name__,reason=str(err)[:160])
            continue
        inter=[r for r in rr if r["intervening"]]
        summary[label]=dict(simulations=len(raw["simulations"]), reads=c["reads"],mutations=c["mutation_returns"],
                            repeated=len(rr),after_mutation=len(inter),
                            old_correct=sum(r["snapshot"]==r["actual"] for r in inter),
                            latest_correct=sum(r["predicted"]==r["actual"] for r in inter),
                            fixed=sum(r["snapshot"]!=r["actual"] and r["predicted"]==r["actual"] for r in inter),
                            lost=sum(r["snapshot"]==r["actual"] and r["predicted"]!=r["actual"] for r in inter),
                            public_opportunities=len(ee),stale_on_public=sum(r["snapshot"]!=r["latest"] for r in ee))
        all_rows.extend(inter)
    counts=Counter()
    for c in summary.values():
        if "error" not in c:counts.update(c)
    for name,obj in (("sources.json",pins),("metrics.json",dict(archives=summary,total=counts))):
        (HERE/name).write_text(json.dumps(obj,indent=2)+"\n")
    (HERE/"readbacks.jsonl").write_text("".join(json.dumps(r)+"\n" for r in all_rows))
    print(dict(counts),"unparsed:",[k for k,v in summary.items() if "error" in v],flush=True)


if __name__=="__main__":
    main()
