"""Enumerate all objects under submissions recursively in the official public bucket."""
import json
from collections import Counter
import gzip
import hashlib
from pathlib import Path
import urllib.parse
import xml.etree.ElementTree as ET
import subprocess
HERE=Path(__file__).resolve().parent
BASE="https://sierra-tau-bench-public.s3.amazonaws.com/"
def save_inventory(doc):
    objects=doc["retail_named"]
    root=Path.home()/"bm-work/sites/admissibility-receipt-retail-20261203"
    root.mkdir(exist_ok=True,parents=True)
    full=json.dumps(doc,sort_keys=True,separators=(",",":")).encode()
    (root/"s3-inventory.json.gz").write_bytes(gzip.compress(full,mtime=0))
    direct=[]; summaries=[]; groups={}
    for o in objects:
        parts=o["key"].split("/")
        group=groups.setdefault(parts[1],Counter())
        group["all_retail_named"]+=1
        group[Path(o["key"]).suffix or "no_extension"]+=1
        if len(parts)==4 and parts[2]=="trajectories" and parts[-1].endswith(".json"):
            direct.append(o)
        elif parts[-1]=="results.json":
            summaries.append(o)
    result=dict(all_s3_keys_examined=doc["listed_all_keys"],retail_named_keys=len(objects),submissions=len(groups),
                full_inventory_uncompressed_sha256=hashlib.sha256(full).hexdigest(),
                extensions=dict(Counter(Path(o['key']).suffix for o in objects)),by_submission=groups,
                direct_singlefile_json=direct,nested_results_json=summaries)
    (HERE/"catalog.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")

def main():
    args={"list-type":"2","prefix":"submissions/"}
    found=[];total=0
    while True:
        response=subprocess.check_output(["curl","-fsSL","--retry","3","--max-time","60",BASE+"?"+urllib.parse.urlencode(args)])
        root=ET.fromstring(response)
        for obj in root.findall("{*}Contents"):
            key=obj.findtext("{*}Key");total+=1
            if 'retail' in key.lower():
                found.append(dict(key=key,bytes=int(obj.findtext("{*}Size")),etag=obj.findtext("{*}ETag").strip('"')))
        token=root.findtext("{*}NextContinuationToken")
        if not token:break
        args["continuation-token"]=token
    save_inventory(dict(listed_all_keys=total,retail_named=found))
    for x in found:
        if 'gpt-5_sierra_2025-08-09/trajectories' in x['key']:print(x)
if __name__=="__main__":main()
