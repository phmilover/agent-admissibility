"""Measure input novelty without reading gold labels, model scores, or response types."""
import json
from pathlib import Path
import re

base = Path(__file__).resolve().parents[1] / "balanced-grounding"


def words(text):
    return re.findall(r"\w+",text.casefold())


def question_signature(row):
    # Replace numeric tokens and verbatim option spans before comparing question phrasing.
    question = " " + " ".join(words(row["history"][-2]["content"])) + " "
    for term in sorted(row["options"],key=len,reverse=True):
        candidate = " " + " ".join(words(term)) + " "
        question = question.replace(candidate, " value ")
    return re.sub(r"\b\d+\b", "number", question).strip()


def shingle(text):
    tokens = text.split()
    return {tuple(tokens[i:i+3]) for i in range(len(tokens)-2)} or {tuple(tokens)}


def read(split):
    return [json.loads(l) for l in (base / (split+"-inputs.jsonl")).read_text().splitlines()]


def novelty():
    dev = read("dev")
    projections = {"operation_slot":lambda r:(r["operation"],r["slot"]),
                   "operation_slot_values":lambda r:(r["operation"],r["slot"],tuple(sorted(r["options"]))),
                   "normalized_agent_question":question_signature,
                   "verbatim_customer_reply":lambda r:r["history"][-1]["content"]}
    reference = {k:{f(r) for r in dev} for k,f in projections.items()}
    templates = [shingle(question_signature(r)) for r in dev]
    result = {}
    for split in ("test","external"):
        rows = read(split)
        stats = {k:sum(f(r) in reference[k] for r in rows) for k,f in projections.items()}
        nearest = []
        for r in rows:
            q = shingle(question_signature(r))
            nearest.append(max(len(q&t)/len(q|t) for t in templates))
        result[split] = dict(n=len(rows), seen_in_dev=stats,
                            approx_question_match_jaccard_at_least_08=sum(n>=.8 for n in nearest))
    return result


if __name__ == "__main__":
    print(json.dumps(novelty(),indent=2))
