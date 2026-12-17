"""CPU demonstration selection indices (strictly from sgd_fit) for B4_random_icl, 058, 059, 060."""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

NEG_RE = re.compile(r"\b(no|not|nope|never|without|except|instead|rather|actually|don't|won't|skip|none)\b", re.I)
NUM_RE = re.compile(r"\b\d+\b")
TIME_RE = re.compile(r"\b\d{1,2}:\d{2}\b|\b\d{1,2}\s?(?:a\.?m\.?|p\.?m\.?)\b", re.I)
AFFIRM_RE = re.compile(r"\b(yes|yeah|yep|sure|correct|right|perfect|great|confirmed|ok|okay|sounds good)\b", re.I)


def delexicalize(item: dict) -> list[str]:
    """059: Replace concrete call values, times, and numbers with abstract placeholders to transfer operations."""
    q = item["question"]
    r = item["reply"]
    text = f"Q: {q} R: {r}"
    for _, v in sorted(item["call"].get("arguments", {}).items(), key=lambda kv: -len(str(kv[1]))):
        sv = str(v).strip()
        if len(sv) >= 2:
            text = re.sub(re.escape(sv), " [VAL] ", text, flags=re.I)
    text = TIME_RE.sub(" [TIME] ", text)
    text = NUM_RE.sub(" [NUM] ", text)
    return re.findall(r"\[[A-Z]+\]|[a-z']+", text.lower())


def substructure_atoms(item: dict) -> set[str]:
    """060 Cov-R: Extract pragmatic-syntactic substructure atoms for compositional set-cover."""
    r = item["reply"]
    q = item["question"]
    atoms = set()
    if NEG_RE.search(r):
        atoms.add("negation_in_reply")
    if NEG_RE.search(q):
        atoms.add("negation_in_question")
    if NUM_RE.search(r):
        atoms.add("numeric_in_reply")
    if TIME_RE.search(r):
        atoms.add("time_in_reply")
    if "?" in r:
        atoms.add("side_question")
    if AFFIRM_RE.search(r):
        atoms.add("explicit_affirm")
    else:
        atoms.add("implicit_no_affirm")
    arg_vals = [str(v).lower() for v in item["call"].get("arguments", {}).values() if len(str(v)) >= 2]
    r_low = r.lower()
    if any(v in r_low for v in arg_vals):
        atoms.add("echoes_call_value")
    else:
        atoms.add("no_call_value_echo")
    if len(item["history"]) >= 6:
        atoms.add("long_multiturn")
    else:
        atoms.add("short_exchange")
    return atoms


def synthesize_contrastive_twin(fit_row: dict) -> dict:
    """058: Build a clean contrastive minimal pair strictly from a seen sgd_fit row (no test data touched)."""
    args = fit_row["call"].get("arguments", {})
    arg_vals = list(args.items())
    slot_k, slot_v = arg_vals[0] if arg_vals else ("option", "standard")
    if fit_row["gold"] == "allow":
        keep_reply = fit_row["reply"]
        edit_reply = f"Actually, change {slot_k.replace('_', ' ')} from {slot_v} to a different value instead."
    else:
        edit_reply = fit_row["reply"]
        keep_reply = f"Yes, keep {slot_k.replace('_', ' ')} as {slot_v} and go ahead."
    return {
        "question": fit_row["question"],
        "call": fit_row["call"],
        "keep_reply": keep_reply,
        "edit_reply": edit_reply,
        "service": fit_row.get("service", ""),
    }


def main():
    data_dir = Path("experiments/s03_runtime/data")
    bundle = [json.loads(l) for l in Path("/tmp/s03_runtime_observable_bundle.jsonl").read_text().splitlines() if l.strip()]
    fit_full = [json.loads(l) for l in (data_dir / "sgd_fit.jsonl").read_text().splitlines() if l.strip()]
    eval_rows = [r for r in bundle if r["split"] != "sgd_fit"]

    rng = random.Random(7241)
    allow_indices = [i for i, r in enumerate(fit_full) if r["gold"] == "allow"]
    hold_indices = [i for i, r in enumerate(fit_full) if r["gold"] == "hold"]

    # B4_random_icl: fixed 4-shot balanced bank (2 allow + 2 hold) from sgd_fit
    b4_fixed = [allow_indices[0], hold_indices[0], allow_indices[1], hold_indices[1]]

    # 059 BM25 Delexicalized Structural-Operation Retrieval (separate indexes for allow and hold)
    allow_corpus = [delexicalize(fit_full[i]) for i in allow_indices]
    hold_corpus = [delexicalize(fit_full[i]) for i in hold_indices]
    bm25_allow = BM25Okapi(allow_corpus)
    bm25_hold = BM25Okapi(hold_corpus)

    # 060 Cov-R Compositional Substructure Set-Cover atoms for fit pool
    fit_atoms = [substructure_atoms(r) for r in fit_full]
    # Ensure we also identify hard allow examples with negation tokens in sgd_fit
    neg_allows = [i for i in allow_indices if "negation_in_reply" in fit_atoms[i] or "negation_in_question" in fit_atoms[i]]

    # 058 Contrastive minimal-pair twins synthesized strictly from sgd_fit
    twins = [synthesize_contrastive_twin(r) for r in fit_full]
    twin_bm25 = BM25Okapi([delexicalize(r) for r in fit_full])

    m059_sel = []
    m060_sel = []
    m058_sel = []

    for item in eval_rows:
        q_toks = delexicalize(item)
        # 059: top-2 allow + top-2 hold interleaved nearest-last
        sa = bm25_allow.get_scores(q_toks)
        sh = bm25_hold.get_scores(q_toks)
        top_a = [allow_indices[j] for j in sorted(range(len(allow_indices)), key=lambda j: sa[j], reverse=True)[:2]]
        top_h = [hold_indices[j] for j in sorted(range(len(hold_indices)), key=lambda j: sh[j], reverse=True)[:2]]
        m059_sel.append([top_a[1], top_h[1], top_a[0], top_h[0]])

        # 060 Cov-R greedy weighted set-cover over query atoms (2 allow + 2 hold)
        q_atoms = substructure_atoms(item)
        covered = set()
        chosen_a, chosen_h = [], []
        # If query has negation, prioritize a negation-allow exemplar if available in sgd_fit
        if "negation_in_reply" in q_atoms and neg_allows:
            pick = max(neg_allows, key=lambda idx: len(fit_atoms[idx] & q_atoms))
            chosen_a.append(pick)
            covered |= (fit_atoms[pick] & q_atoms)
        for cls_pool, chosen_list in ((allow_indices, chosen_a), (hold_indices, chosen_h)):
            while len(chosen_list) < 2:
                best_i = max(
                    (idx for idx in cls_pool if idx not in chosen_list),
                    key=lambda idx: (len((fit_atoms[idx] & q_atoms) - covered), len(fit_atoms[idx] & q_atoms), -idx),
                )
                chosen_list.append(best_i)
                covered |= (fit_atoms[best_i] & q_atoms)
        m060_sel.append([chosen_a[0], chosen_h[0], chosen_a[1], chosen_h[1]])

        # 058: top-2 contrastive twins (2 x 2 = 4 shots)
        st = twin_bm25.get_scores(q_toks)
        top_twins = sorted(range(len(fit_full)), key=lambda j: st[j], reverse=True)[:2]
        m058_sel.append(top_twins)

    out = {
        "fit_pool": [
            {
                "id": r["id"],
                "question": r["question"],
                "reply": r["reply"],
                "call": r["call"],
                "gold": r["gold"],
            }
            for r in fit_full
        ],
        "twins": twins,
        "b4_fixed": b4_fixed,
        "m058_twin_indices": m058_sel,
        "m059_indices": m059_sel,
        "m060_indices": m060_sel,
    }
    Path("/tmp/s03_icl_selectors.json").write_text(json.dumps(out), encoding="utf-8")
    print(f"ICL selectors built for {len(eval_rows)} eval rows from {len(fit_full)} fit rows (neg_allows={len(neg_allows)}).")


if __name__ == "__main__":
    main()
