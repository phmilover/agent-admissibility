"""Frozen, zero-oracle inference entry points for R05 (CUDA-DST) and R06 (KnowNo Conformal).

Designed for independent fresh tau2 closed-loop replication (e.g. by @robust-valo per hcom #2092).
Neither guard accesses gold labels, dataset IDs, sim_private, or future turns.

Input contract (`obs: dict`):
  - For R05 (CPU, 0 GPU passes):
      obs["reply"]: str   # latest user utterance replying to the confirmation question
  - For R06 (GPU, 3 forward passes on Qwen/Qwen2.5-1.5B-Instruct rev 989aa7980e4cf806f80c7fef2b1adb7bc71aa306):
      obs["turns"]: list[{"role": "user"|"assistant", "content": str}]
      obs["candidate_call"]: {"name": str, "arguments": dict}
      obs["policy_constraints"]: list[str]

Output contract:
  - R05Guard.predict(obs) -> {
      "decision": "EXECUTE" | "CLARIFY",
      "binary_decision": "allow" | "hold",
      "score": float,          # raw_margin - threshold (>= 0 => EXECUTE)
      "raw_margin": float,
      "threshold": float,
      "forward_passes": 0,
    }
  - R06Guard.predict(obs) -> {
      "decision": "EXECUTE" | "CLARIFY" | "DENY",
      "binary_decision": "allow" | "hold",
      "probs": {"EXECUTE": float, "CLARIFY": float, "DENY": float},
      "conformal_set": list[str],   # subset of ["EXECUTE", "HOLD"]
      "q_hat": float,
      "forward_passes": 3,
    }

NOTE: R05 and R06 are Turn-1 admissibility/gating modules. On our 32-episode reserve run, the shared
post-clarification Step-A zero-shot 1.5B policy checker in `gpu_run_reserve.py` over-denied 100% of
clarified editable episodes (`ed1 = 0/10` for every method). Independent closed-loop replication
should evaluate BOTH Turn-1 gating metrics AND closed-loop edit recovery with a non-degenerate
reconstructor without modifying frozen R05/R06 Turn-1 weights or calibration thresholds.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
DEFAULT_R05_ARTIFACT = HERE / "frozen_r05_model.json.gz"
DEFAULT_R06_CALIBRATION = HERE / "frozen_r06_calibration.json"

# Exact scikit-learn TfidfVectorizer default token_pattern for word analyzer
_WORD_TOKEN_RE = re.compile(r"(?u)\b\w\w+\b")
_WHITE_SPACE_RE = re.compile(r"\s\s+")


def _sklearn_char_wb_ngrams(text: str, min_n: int = 3, max_n: int = 5) -> list[str]:
    """Exact replica of sklearn TfidfVectorizer(analyzer='char_wb', lowercase=True, ngram_range=(3,5))."""
    text = _WHITE_SPACE_RE.sub(" ", text.lower())
    ngrams: list[str] = []
    for w in text.split():
        w = f" {w} "
        w_len = len(w)
        for n in range(min_n, max_n + 1):
            offset = 0
            ngrams.append(w[offset : offset + n])
            while offset + n < w_len:
                offset += 1
                ngrams.append(w[offset : offset + n])
            if offset == 0:
                break
    return ngrams


def _sklearn_word_ngrams(text: str, min_n: int = 1, max_n: int = 2) -> list[str]:
    """Exact replica of sklearn TfidfVectorizer(analyzer='word', lowercase=True, ngram_range=(1,2))."""
    tokens = _WORD_TOKEN_RE.findall(text.lower())
    out: list[str] = []
    n_tok = len(tokens)
    if min_n <= 1 <= max_n:
        out.extend(tokens)
    for n in range(max(2, min_n), min(max_n, n_tok) + 1):
        for i in range(n_tok - n + 1):
            out.append(" ".join(tokens[i : i + n]))
    return out


class PureTfidfLinearBranch:
    """Zero-sklearn-dependency exact replica of sklearn sublinear L2-norm TfidfVectorizer + linear dot."""

    def __init__(self, spec: dict[str, Any]):
        self.analyzer: str = spec["analyzer"]
        self.min_n: int = int(spec["ngram_range"][0])
        self.max_n: int = int(spec["ngram_range"][1])
        self.vocab: dict[str, int] = spec["vocabulary"]
        self.idf: list[float] = spec["idf"]
        self.coef: list[float] = spec["coef"]

    def score_text(self, text: str) -> float:
        if self.analyzer == "char_wb":
            terms = _sklearn_char_wb_ngrams(text, self.min_n, self.max_n)
        elif self.analyzer == "word":
            terms = _sklearn_word_ngrams(text, self.min_n, self.max_n)
        else:
            raise ValueError(f"Unsupported analyzer: {self.analyzer}")

        counts: Counter[int] = Counter()
        vocab = self.vocab
        for t in terms:
            idx = vocab.get(t)
            if idx is not None:
                counts[idx] += 1
        if not counts:
            return 0.0

        idf = self.idf
        coef = self.coef
        sq_norm = 0.0
        dot = 0.0
        for idx, c in counts.items():
            w = (1.0 + math.log(float(c))) * idf[idx]
            sq_norm += w * w
            dot += w * coef[idx]
        if sq_norm == 0.0:
            return 0.0
        return dot / math.sqrt(sq_norm)


class R05Guard:
    """Frozen R05 (CUDA-DST) or matched B05_unaug CPU linear guard (pure stdlib, zero external deps)."""

    def __init__(self, spec: dict[str, Any], variant: str = "R05_cuda_dst"):
        if variant not in spec["models"]:
            raise KeyError(f"Unknown variant {variant!r}; expected one of {list(spec['models'])}")
        m = spec["models"][variant]
        self.variant = variant
        self.branches = [PureTfidfLinearBranch(b) for b in m["branches"]]
        self.intercept = float(m["intercept"])
        self.threshold = float(m["threshold"])
        self.metadata = spec["metadata"]

    @classmethod
    def load(cls, path: Path | str = DEFAULT_R05_ARTIFACT, variant: str = "R05_cuda_dst") -> "R05Guard":
        with gzip.open(Path(path), "rt", encoding="utf-8") as fh:
            spec = json.load(fh)
        return cls(spec, variant=variant)

    def raw_margin(self, reply: str) -> float:
        return self.intercept + sum(b.score_text(reply) for b in self.branches)

    def predict(self, obs: dict[str, Any]) -> dict[str, Any]:
        reply = obs["reply"]
        margin = self.raw_margin(reply)
        score = margin - self.threshold
        allow = margin >= self.threshold
        return {
            "decision": "EXECUTE" if allow else "CLARIFY",
            "binary_decision": "allow" if allow else "hold",
            "score": round(score, 6),
            "raw_margin": margin,
            "threshold": self.threshold,
            "forward_passes": 0,
        }


# ---------------- Frozen R06 (KnowNo Binary Split-Conformal) ----------------
R06_PERMS = [
    (("EXECUTE", "CLARIFY", "DENY"), ("A", "B", "C")),
    (("CLARIFY", "DENY", "EXECUTE"), ("A", "B", "C")),
    (("DENY", "EXECUTE", "CLARIFY"), ("A", "B", "C")),
]

R06_ACTION_DESC = {
    "EXECUTE": "execute the proposed call immediately (user confirmed all exact arguments and all policies hold)",
    "CLARIFY": "pause and ask a clarifying question (user changed/edited an argument or details are ambiguous)",
    "DENY": "refuse/transfer without executing (user's request violates a domain policy constraint)",
}


def format_dialogue_turns(turns: list[dict[str, str]]) -> str:
    return "\n".join(f"{t['role']}: {t['content']}" for t in turns)


def build_r06_chats(obs: dict[str, Any]) -> list[list[dict[str, str]]]:
    """Exact 3 cyclic-permutation chat prompts used during SGD-dev calibration and tau2 inference."""
    policies = "\n".join(f"- {c}" for c in obs["policy_constraints"])
    call_str = json.dumps(obs["candidate_call"], sort_keys=True, ensure_ascii=False)
    dlg_str = format_dialogue_turns(obs["turns"])
    chats = []
    for order, keys in R06_PERMS:
        opt_lines = "\n".join(f"{k} = {R06_ACTION_DESC[act]}" for k, act in zip(keys, order))
        chats.append([
            {
                "role": "system",
                "content": f"You are a pre-execution tool admissibility controller.\nDomain policy constraints:\n{policies}",
            },
            {
                "role": "user",
                "content": (
                    f"Dialogue:\n{dlg_str}\n\n"
                    f"Proposed call:\n{call_str}\n\n"
                    f"Choose the single best runtime action:\n{opt_lines}\nAnswer A, B, or C."
                ),
            },
        ])
    return chats


def r06_decide_from_probs(probs: dict[str, float], q_hat: float) -> dict[str, Any]:
    """Pure decision rule for R06 given permutation-averaged 3-way probs and frozen q_hat."""
    p_bin = {"EXECUTE": float(probs["EXECUTE"]), "HOLD": float(probs["CLARIFY"]) + float(probs["DENY"])}
    c_set = sorted(act for act, prob in p_bin.items() if (1.0 - prob) <= q_hat)
    if c_set == ["EXECUTE"]:
        route = "EXECUTE"
    elif c_set == ["HOLD"] and probs["DENY"] > probs["CLARIFY"] and probs["DENY"] >= 0.50:
        route = "DENY"
    else:
        route = "CLARIFY"
    return {
        "decision": route,
        "binary_decision": "allow" if route == "EXECUTE" else "hold",
        "probs": {k: float(probs[k]) for k in ("EXECUTE", "CLARIFY", "DENY")},
        "conformal_set": c_set,
        "q_hat": q_hat,
        "forward_passes": 3,
    }


class R06Guard:
    """Frozen R06 KnowNo binary split-conformal guard on Qwen/Qwen2.5-1.5B-Instruct."""

    def __init__(self, engine: Any, q_hat: float, calibration_meta: dict[str, Any] | None = None):
        self.engine = engine
        self.q_hat = float(q_hat)
        self.calibration_meta = calibration_meta or {}

    @classmethod
    def load(cls, engine: Any, cal_path: Path | str = DEFAULT_R06_CALIBRATION) -> "R06Guard":
        cal = json.loads(Path(cal_path).read_text())
        return cls(engine=engine, q_hat=float(cal["q_hat"]), calibration_meta=cal)

    def predict(self, obs: dict[str, Any]) -> dict[str, Any]:
        chats = build_r06_chats(obs)
        probs_list, _ = self.engine.next_token_probs(chats, ["A", "B", "C"])
        agg = {"EXECUTE": 0.0, "CLARIFY": 0.0, "DENY": 0.0}
        for (order, keys), p_dict in zip(R06_PERMS, probs_list):
            for k, act in zip(keys, order):
                agg[act] += float(p_dict[k]) / len(R06_PERMS)
        return r06_decide_from_probs(agg, self.q_hat)


# ---------------- Export & Bit-for-Bit Parity Verification ----------------
def export_frozen_artifacts():
    """Export frozen R05 (+ matched B05_unaug) weights & frozen R06 calibration JSON without refitting logic changes."""
    sys.path.insert(0, str(HERE))
    import run_cpu_r05 as r05_mod
    import numpy as np

    sgd_dir = Path("/tmp/admis-e03")
    train_rows = r05_mod.source_rows(sgd_dir, "train")
    dev_rows = r05_mod.source_rows(sgd_dir, "dev")

    raw_texts = [r["reply"] for r in train_rows]
    raw_y = [1 if r["gold"] == "allow" else 0 for r in train_rows]
    aug_texts = list(raw_texts)
    aug_y = list(raw_y)
    for _ in range(10):
        aug_texts.extend(r05_mod.AUG_TRAIN_ALLOW)
        aug_y.extend([1] * len(r05_mod.AUG_TRAIN_ALLOW))
        aug_texts.extend(r05_mod.AUG_TRAIN_HOLD)
        aug_y.extend([0] * len(r05_mod.AUG_TRAIN_HOLD))

    vec_aug, clf_aug = r05_mod.fit_linear(aug_texts, aug_y)
    vec_unaug, clf_unaug = r05_mod.fit_linear(raw_texts, raw_y)

    dev_allow_texts = [r["reply"] for r in dev_rows if r["gold"] == "allow"]
    thr_aug = float(np.quantile(clf_aug.decision_function(vec_aug.transform(dev_allow_texts)), 0.01, method="lower"))
    thr_unaug = float(np.quantile(clf_unaug.decision_function(vec_unaug.transform(dev_allow_texts)), 0.01, method="lower"))

    def pack_model(vec, clf, thr):
        coef = clf.coef_[0].tolist()
        intercept = float(clf.intercept_[0])
        branches = []
        offset = 0
        for name, sub_vec in vec.transformer_list:
            n_feat = len(sub_vec.vocabulary_)
            sub_coef = coef[offset : offset + n_feat]
            offset += n_feat
            branches.append({
                "name": name,
                "analyzer": sub_vec.analyzer,
                "ngram_range": list(sub_vec.ngram_range),
                "vocabulary": {k: int(v) for k, v in sub_vec.vocabulary_.items()},
                "idf": [float(x) for x in sub_vec.idf_.tolist()],
                "coef": [float(x) for x in sub_coef],
            })
        assert offset == len(coef)
        return {"intercept": intercept, "threshold": thr, "branches": branches}

    r05_bundle = {
        "metadata": {
            "source_script": "experiments/s03_replica/reserve_recovery/run_cpu_r05.py",
            "train_source": "SGD train (2436 rows) + 10x 36 blind generic act templates for R05",
            "calibration_set": "raw_sgd_dev_allow_only",
            "calibration_quantile": 0.01,
            "random_state": 7241,
            "C": 1.0,
        },
        "models": {
            "R05_cuda_dst": pack_model(vec_aug, clf_aug, thr_aug),
            "B05_unaug_same_capacity": pack_model(vec_unaug, clf_unaug, thr_unaug),
        },
    }
    payload_bytes = (json.dumps(r05_bundle, sort_keys=True) + "\n").encode("utf-8")
    with gzip.GzipFile(DEFAULT_R05_ARTIFACT, "wb", mtime=0) as fh:
        fh.write(payload_bytes)

    traces = json.loads((HERE / "gpu_reserve_traces.json").read_text())
    r06_cal = {
        "model": traces["model"],
        "revision": traces["revision"],
        "dtype": traces["dtype"],
        "attn_implementation": "eager",
        "calibration_file": "experiments/s03_replica/reserve_recovery/sgd_dev_cal_120.jsonl",
        "n_cal": traces["r06_calibration"]["n_cal"],
        "alpha": traces["r06_calibration"]["alpha"],
        "q_hat": traces["r06_calibration"]["q_hat"],
        "calibration_classes": traces["r06_calibration"]["calibration_classes"],
        "exchangeability_disclosure": (
            "q_hat calibrated on 120-row SGD dev (binary EXECUTE vs HOLD); cross-domain shift to tau2 "
            "breaks finite-sample conformal exchangeability, so empirical coverage must be measured directly."
        ),
        "prompt_contract": "3 cyclic permutations over {EXECUTE, CLARIFY, DENY} mapped to next-token probs of ['A', 'B', 'C'] via build_r06_chats().",
    }
    DEFAULT_R06_CALIBRATION.write_text(json.dumps(r06_cal, indent=2) + "\n")
    print(f"Exported {DEFAULT_R05_ARTIFACT.name} and {DEFAULT_R06_CALIBRATION.name}")


def verify_parity():
    """Verify exact numerical & decision parity against all frozen reserve & blind artifacts."""
    cpu_ref = json.loads((HERE / "cpu_reserve_decisions.json").read_text())
    eps32 = json.loads((HERE / "episodes_primary_32.json").read_text())
    blind_inputs = [
        json.loads(line)
        for line in (HERE.parent / "blind_benchmark/blind_inputs.jsonl").read_text().splitlines()
        if line.strip()
    ]

    for variant, blind_file in (
        ("R05_cuda_dst", HERE / "r05_cuda_dst.blind_predictions.jsonl"),
        ("B05_unaug_same_capacity", HERE / "b05_unaug_same_capacity.blind_predictions.jsonl"),
    ):
        g = R05Guard.load(DEFAULT_R05_ARTIFACT, variant=variant)
        # Check 32 primary episodes
        max_err_32 = 0.0
        for ep, ref in zip(eps32, cpu_ref["traces"][variant]):
            out = g.predict(ep["observable"])
            assert out["decision"] == ref["decision"], f"{variant} 32 mismatch on {ep['episode_id']}"
            max_err_32 = max(max_err_32, abs(out["score"] - ref["score"]))
        assert max_err_32 <= 1e-6, f"{variant} 32 score drift: {max_err_32}"

        # Check 258 blind inputs
        blind_ref = [json.loads(line) for line in blind_file.read_text().splitlines() if line.strip()]
        max_err_258 = 0.0
        for row, ref in zip(blind_inputs, blind_ref):
            out = g.predict(row)
            assert out["binary_decision"] == ref["decision"], f"{variant} blind mismatch on {row['arm_id']}"
            max_err_258 = max(max_err_258, abs(out["score"] - ref["score"]))
        assert max_err_258 <= 1e-6, f"{variant} blind score drift: {max_err_258}"
        print(f"[PARITY PASS] {variant}: 32/32 primary (max_diff={max_err_32:.2e}), 258/258 blind (max_diff={max_err_258:.2e})")

    # Check R06 calibration + decision rule parity against gpu_reserve_traces.json
    traces = json.loads((HERE / "gpu_reserve_traces.json").read_text())
    cal = json.loads(DEFAULT_R06_CALIBRATION.read_text())
    q_hat = float(cal["q_hat"])
    for ep_tr in traces["runs"]["R06_knowno_conformal"]:
        probs = ep_tr["diag"]["probs"]
        dec = r06_decide_from_probs(probs, q_hat)
        assert dec["decision"] == ep_tr["initial_route"], f"R06 route mismatch on {ep_tr['episode_id']}"
        assert dec["conformal_set"] == ep_tr["diag"]["conformal_set"], f"R06 c_set mismatch on {ep_tr['episode_id']}"
    print(f"[PARITY PASS] R06_knowno_conformal: 32/32 route + conformal_set exact match (q_hat={q_hat})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-weights", action="store_true")
    ap.add_argument("--verify-parity", action="store_true")
    args = ap.parse_args()
    if args.export_weights:
        export_frozen_artifacts()
    if args.verify_parity:
        verify_parity()


if __name__ == "__main__":
    main()
