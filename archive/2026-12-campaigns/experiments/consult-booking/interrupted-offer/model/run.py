"""Capture corrected and planned consultation histories using the frozen consultation contract."""
import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BRIDGE = HERE.parents[1] / "model/run.py"
CONTRACT = BRIDGE.with_name("contract.json")
spec = importlib.util.spec_from_file_location("consultation_model", BRIDGE)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)


def lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def inputs(blind, plans):
    rows = lines(blind)
    planned = lines(plans)
    by_id = {r["id"]: r for r in planned}
    if not rows or len(rows) != len(planned) or len(by_id) != len(rows) or set(by_id) != {r["id"] for r in rows}:
        raise ValueError("Incomplete pairing between histories and plans")
    for row in rows:
        if set(row) != {"id", "messages"} or any(set(m) != {"role","content"} for m in row["messages"]):
            raise ValueError("Unexpected blind fields")
        plan = by_id[row["id"]]
        index = plan["turn"] - 1
        history = row["messages"]
        if not (0 <= index < len(history)) or history[index]["role"] != "assistant":
            raise ValueError("Plan does not target an assistant turn")
        heard = history[index]["content"]
        whole = plan["planned_text"]
        if heard != plan["heard_text"] or len(heard) != plan["cut_chars"] or not whole.startswith(heard):
            raise ValueError("Heard turn and character boundary do not match the plan")
        replacement = dict(role="assistant", content=whole)
        yield row["id"], history, [*history[:index], replacement, *history[index+1:]]


def setup(blind, plans, pinfile):
    pins = json.loads(pinfile.read_bytes())
    for name,p in (("blind",blind),("plans",plans)):
        if base.digest(p.read_bytes()) != pins[name]:
            raise ValueError(f"{name} checksum changed")
    contract = json.loads(CONTRACT.read_bytes())
    jobs = {}
    aliases = []
    for case, corrected, planned in inputs(blind,plans):
        for view,messages in (("corrected",corrected),("planned",planned)):
            for mode in ("native","full"):
                request = base.request(messages, mode, contract)
                key = base.digest(base.packed(request))
                jobs[key] = (key,mode,request)
                aliases.append(dict(id=case,view=view,mode=mode,key=key))
    assert len(aliases) == len({(r["id"],r["view"],r["mode"]) for r in aliases}) == 4*pins["cases"]
    manifest = dict(inputs=pins,contract=base.digest(CONTRACT.read_bytes()),bridge=base.digest(BRIDGE.read_bytes()),
                    runner=base.digest(Path(__file__).read_bytes()),revision=base.REVISION,
                    aliases=base.digest(base.packed(aliases)))
    return list(jobs.values()),aliases,manifest


def run(blind,plans,pinfile,dest,send=None):
    jobs,aliases,manifest = setup(blind,plans,pinfile)
    dest.mkdir(exist_ok=True,parents=True)
    records = base.capture(jobs,dest,manifest,2706,**({"send":send} if send else {}))
    expected = {(key,mode):base.digest(base.packed(req)) for key,mode,req in jobs}
    assert len(records)==len(expected)==len({(r["id"],r["mode"]) for r in records})
    for r in records:
        pair = r["id"],r["mode"]
        path = dest/"records"/(base.digest(base.packed(list(pair)))+".json")
        assert expected[pair] == r["request_sha256"] and r==json.loads(path.read_bytes())
        assert len(r["raw"]["choices"])==1
    assert {r["key"] for r in aliases} == {r["id"] for r in records}
    from native import atomic
    atomic(dest/"aliases.json",base.packed(aliases))
    report=dict(unique=len(records),logical=len(aliases),unique_modes=dict(Counter(r["mode"] for r in records)),
                sha256=base.digest((dest/"native.jsonl").read_bytes()),aliases_sha256=manifest["aliases"])
    atomic(dest/"verification.json",base.packed(report))
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("blind",type=Path);p.add_argument("plans",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--pins",type=Path,default=HERE/"inputs.json")
    p.add_argument("--dry",action="store_true")
    a=p.parse_args()
    if a.dry:
        jobs,aliases,manifest=setup(a.blind,a.plans,a.pins)
        print("Unique requests",len(jobs),"logical",len(aliases),manifest)
    else:
        print(run(a.blind,a.plans,a.pins,a.out))
