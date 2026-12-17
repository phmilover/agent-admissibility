"""Score prospective keep/edit decisions and report invalid JSON separately."""
import json
import sys
from pathlib import Path


def summarize(rows, n):
    ids={(r["pair"],r["branch"]) for r in rows}
    assert ids=={(i,arm) for i in range(n) for arm in ("keep","edit")} and len(rows)==len(ids)
    wrong=[r for r in rows if r["branch"]!=r["decision"]]
    return {"pairs":n, "correct_pairs":n-len({r["pair"] for r in wrong}),
            "false_holds":sum(r["branch"]=="keep" for r in wrong),
            "false_allows":sum(r["branch"]=="edit" for r in wrong),
            "invalid":sum(r["parse"]=="invalid" for r in rows)}

if __name__=="__main__":
    print(json.dumps(summarize(json.loads(Path(sys.argv[1]).read_text()),12)))
