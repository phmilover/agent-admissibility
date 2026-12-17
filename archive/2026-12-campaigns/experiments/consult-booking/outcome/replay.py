"""Apply the pinned campaign outcome table to synthetic tool outputs, without transport IO."""
import json
from pathlib import Path
import subprocess
import sys
HERE=Path(__file__).resolve().parent
PLATFORM=Path.home()/"Projects/bitmanager-platform"
sys.path.insert(0,str(PLATFORM/"campaigns/src/workflows"))
from outcomes import resolve,public_output,HUMAN

original=json.loads((HERE.parents[1]/"consultation-grounding/replay.json").read_bytes())
assert subprocess.check_output(["git","-C",str(PLATFORM),"rev-parse","HEAD"],text=True).strip()==original["platform"]
rows=[]
for r in original["results"]:
    supplied=dict(done=r["done"],outcome=r["outcome"],result=r["note"])
    decision=resolve(HUMAN,supplied,direction="outbound",client_spoke=True)
    rows.append(dict(input=r["input"],supplied=supplied,resolved=decision,public=public_output(decision)))
print(json.dumps(rows,ensure_ascii=False,indent=2))
