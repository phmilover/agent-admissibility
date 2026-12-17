"""Offline recovery, pairing and request-deduplication test on the frozen inputs."""
from pathlib import Path
from tempfile import TemporaryDirectory
import run

here = Path(__file__).resolve().parent
fixtures = here.parent / "fixtures"
args = (fixtures / "blind.jsonl", fixtures / "plans.jsonl", here / "inputs.json")
seen = []

def mock(url, payload):
    seen.append(run.base.digest(run.base.packed(payload)))
    return {"choices": [{"message": {"content": "mock"}}]}

with TemporaryDirectory() as temp:
    out = Path(temp)
    result = run.run(*args, out, send=mock)
    assert len(set(seen)) == len(seen) == result["unique"]
    assert run.run(*args, out, send=mock) == result and len(seen) == result["unique"]
    next((out / "records").glob("*.json")).unlink()
    assert run.run(*args, out, send=mock) == result and len(seen) == result["unique"] + 1
    print(result)
