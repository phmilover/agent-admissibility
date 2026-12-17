from pathlib import Path
from tempfile import TemporaryDirectory
import json
import run
calls=[]
def mock(_,q):
    v=json.loads(q["messages"][1]["content"]);assert set(v)=={"events","cutoff"}
    calls.append(1)
    return dict(choices=[dict(message=dict(tool_calls=[dict(function=dict(name="record_evidence",arguments='{"state":"unknown","reason":"na","evidence_seq":null}'))]))])
with TemporaryDirectory() as t:
    out=Path(t);first=run.run(out,mock);n=first["unique"]
    assert sum(calls)==n and run.run(out,mock)==first and sum(calls)==n
    next((out/"records").glob("*.json")).unlink()
    assert run.run(out,mock)==first and sum(calls)==n+1
    print(first)
