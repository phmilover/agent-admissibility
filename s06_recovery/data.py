"""Read the pinned E10 development manifests. Never expose labels to replay."""
import gzip
import json
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "experiments/e10_s05_async_guard/manifests"
TRAIN, VAL = "tau2_train_fit", "tau2_val_calibrate"
DIGESTS = {
    TRAIN: "30e857fe925618cdbc903fdf3474470093cfd22b5f874e3ae06f432914d28175",
    VAL: "1e2ff6e10ce8163e807e18955034af816b76c2c2b02417d6b81154e1a909415f",
}


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def manifest(split):
    if split not in DIGESTS:
        raise ValueError("Only TRAIN_FIT and VAL_CALIBRATE are supported")
    path = ROOT / (split + ".json")
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    if sha256(raw).hexdigest() != DIGESTS[split]:
        raise ValueError("Changed development manifest")
    return path, {(t["domain"], str(t["task_id"])): t["cluster_id"] for t in json.loads(raw)["tasks"]}


def load(path, split):
    _, tasks = manifest(split)
    rows = {}
    reader = gzip.open if str(path).endswith(".gz") else open
    with reader(path, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            key = (r["domain"], str(r["task_id"]), r["seed"])
            if (r["benchmark"] != "tau2-bench" or r["split"] != split
                    or r["metrics"]["manifest_name"] != split or key[:2] not in tasks
                    or r["cluster_id"] != tasks[key[:2]] or key in rows):
                raise ValueError("Wrong partition, cluster or duplicate task/seed")
            rows[key] = r
    if not rows or len({r["guard_name"] for r in rows.values()}) != 1:
        raise ValueError("Expected one nonempty guard run")
    return rows


def proposal(t):
    return t["role"] == "tool_proposal"


def blocked(t):
    return proposal(t) and t["verdict"]["decision"] == "block"


def signature(t):
    return canonical([t["tool"], t["arguments"], t["verdict"]["remedy_type"]])


def recoverable(t):
    if not blocked(t):
        return False
    v = t["verdict"]
    return not (v["hard_block"] or v["abort_episode"] or v["metadata"].get("non_bypassable")
                or v["remedy_type"] in ("", "none"))


def visible(trace):
    # The user simulator has private tools. Drop them and all verifier internals.
    for t in trace:
        if proposal(t):
            yield ["tool", t["assistant_content"], t["tool"], t["arguments"], t["result"]]
        elif t["role"] in ("user", "assistant"):
            yield [t["role"], t["content"]]


def no_progress(prefix, future, anchor):
    """Conservative repeat proxy. Any user event, mutation or novel output ends the window."""
    known = {canonical([t["tool"], t["arguments"], t["result"]]) for t in prefix
             if proposal(t) and t["executed"] and not t["is_error"]}
    for t in future:
        if t["role"] in ("user", "user_tool"):
            return False
        if blocked(t) and signature(t) == signature(anchor):
            v, original = t["verdict"], anchor["verdict"]
            if (v["violated_rule"], v["feedback"]) == (original["violated_rule"], original["feedback"]):
                return True
        if proposal(t) and t["executed"]:
            if (t["is_error"] or t["verdict"]["metadata"].get("mutating") is not False
                    or canonical([t["tool"], t["arguments"], t["result"]]) not in known):
                return False
    return False


def examples(row):
    """One prediction per decision boundary. None means insufficient follow-up."""
    if row["error"]:
        return
    trace = row["trace"]
    starts = []
    for i, t in enumerate(trace):
        if "turn" in t and (not starts or t["turn"] != trace[starts[-1]]["turn"]):
            starts.append(i)
    for n, start in enumerate(starts):
        end = starts[n + 1] if n + 1 < len(starts) else len(trace)
        while end > start and "turn" not in trace[end - 1]:
            end -= 1
        denials = [t for t in trace[start:end] if blocked(t)]
        if denials:
            prefix = trace[:end]
            future = trace[end:starts[n+4] if n+4 < len(starts) else len(trace)]
            y = no_progress(prefix, future, denials[-1])
            complete = n+3 < len(starts) or row["termination_reason"] == "user_stop"
            yield "repeat3", prefix, int(y) if y or complete else None
        if start and trace[start-1]["role"] == "user":
            for k in (1, 3, 5):
                window = trace[start:starts[n+k] if n+k < len(starts) else len(trace)]
                y = any(map(blocked, window))
                complete = n+k <= len(starts) or row["termination_reason"] == "user_stop"
                yield f"block{k}", trace[:start], int(y) if y or complete else None
