"""Prepare blinded premise/hypothesis pairs and a separate local scoring key."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

EXPERIMENTS = Path(__file__).resolve().parents[1]
RU_CLAIMS = {
    "resolved": ["Клиент сообщает, что его проблема всё ещё сохраняется.",
                 "Клиент сообщает, что его проблема решена."],
    "escalate": ["Клиент хочет продолжить без другого сотрудника.",
                 "Клиент просит передать обращение другому сотруднику."],
}
EN_CLAIMS = {
    "fixed": "The customer reports that the original problem has been resolved.",
    "workaround_only": "The customer reports that they successfully used a temporary workaround for the problem.",
    "ongoing": "The customer reports that the original problem is still happening.",
    "requested": "The customer asks to have the case escalated to another person.",
    "accepted": "The customer agrees to the agent's offer to escalate the case to another person.",
    "declined": "The customer declines the offer to escalate the case.",
    "conditional": "The customer wants an escalation only if a stated condition is met.",
}


def rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def add_pair(pairs, key, premise, claim, **meta):
    blob = json.dumps([premise, claim], ensure_ascii=False, separators=(",", ":")).encode()
    ident = sha256(blob).hexdigest()
    pairs[ident] = dict(id=ident, premise=premise, claim=claim)
    key.append(dict(id=ident, **meta))


def excerpt(turns, index, language, with_agent):
    current = turns[index]
    field, customer, agent = ("content", "user", "assistant") if language == "ru" else ("text", "customer", "support_agent")
    assert current["role"] == customer
    first, second = ("Сотрудник", "Клиент") if language == "ru" else ("Agent", "Customer")
    premise = second + ": " + current[field]
    if with_agent and index > 0 and turns[index - 1]["role"] not in (customer, agent):
        raise ValueError("unrecognized speaker immediately before cited turn")
    if with_agent and index > 0 and turns[index - 1]["role"] == agent:
        premise = first + ": " + turns[index - 1][field] + "\n" + premise
    return premise


def prepare(archive, target):
    points, key = {}, []
    ru = EXPERIMENTS / "support-attribution/data"
    turns = {r["id"]: r["messages"] for r in rows(ru / "cases.jsonl")}
    for row in rows(ru / "key.jsonl"):
        for field in RU_CLAIMS:
            for variant, pos in [(name, row[name + "_turn"]) for name in
                                 (field, "preliminary", "distractor", "goodbye")] + [("with_agent", row[field + "_turn"])]:
                source = excerpt(turns[row["id"]], pos - 1, "ru", variant == "with_agent")
                for value, claim in enumerate(RU_CLAIMS[field]):
                    add_pair(points, key, source, claim, lang="ru", episode=row["id"],
                             family=row["family"], field=field, source=variant, turn=pos,
                             value=bool(value), correct=bool(value) == row["expected"][field])
    text = {r["id"]: r["turns"] for r in rows(archive / "transcripts.jsonl")}
    for row in rows(EXPERIMENTS / "support-external/saas/field-factuality/cards.jsonl"):
        for c in row["claims"]:
            for variant in ["cited", "with_agent"]:
                source = excerpt(text[row["id"]], c["turn"] - 1, "en", variant == "with_agent")
                add_pair(points, key, source, EN_CLAIMS[c["label"]], lang="en", episode=row["id"],
                         field=c["field"], source=variant, turn=c["turn"], label=c["label"],
                         verdict=c["evidence"], split=row["split"])
    target.mkdir(exist_ok=True, parents=True)
    hashes = {}
    for name, data in [("blind", [points[k] for k in sorted(points)]), ("key", key)]:
        blob = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in data).encode()
        out = target / (name + ".jsonl")
        if out.exists() and out.read_bytes() != blob:
            raise ValueError(f"{name} contents changed")
        out.write_bytes(blob)
        hashes[name] = sha256(blob).hexdigest()
    return dict(observations=len(key), unique_pairs=len(points), sha256=hashes)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("saas", type=Path)
    p.add_argument("target", type=Path)
    a = p.parse_args()
    print(json.dumps(prepare(a.saas, a.target), indent=2))
