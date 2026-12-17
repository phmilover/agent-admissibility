#!/usr/bin/env python3
"""Research-only standalone frozen single-call shadow scorer for B4_uniform_avg.

RUNTIME DEPENDENCY SCOPE (inference mode):
  - Strictly Python standard library ONLY (argparse, collections, gzip, hashlib, json, math, re, pathlib).
  - ZERO numpy, ZERO scikit-learn, ZERO scipy, ZERO torch, ZERO pickle/joblib, ZERO experiments/transfer imports at inference time.
  - Reads ONLY the 5 fixed deployable runtime fields:
      {turns, question, reply, candidate_call, policy_constraints}
    Never accesses arm_id, domain, service, gold, pair_id, or future turns.

EXPORT MODE (--export):
  - Trains ONCE strictly on SGD train/fit (5-fold OOF Platt calibration) + train/cal (threshold),
    requiring numpy/scikit-learn/scipy only during one-time export, and writes a pure JSON+gzip artifact
    (results/frozen_b4_shadow.json.gz).

STATUS: Research-only shadow comparator (NOT promoted for production rollout; see report.md
regarding benign-negation and policy-precondition failure modes on mixture_control_v1).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

# ---------------- Fixed Deployable Feature Extractor (stdlib + numpy only) ---------------- #

ALLOWED_RUNTIME_KEYS = frozenset({"turns", "question", "reply", "candidate_call", "policy_constraints"})

# Exact copy of experiments/transfer/confirmation.py CHANGE regex (pinned so zero external import needed)
CHANGE_RE = re.compile(r"\b(no|nope|instead|actually|change|rather|wrong|except)\b", re.I)

STOPWORDS = {
    "a", "an", "the", "to", "for", "of", "in", "on", "at", "is", "are", "was", "were",
    "be", "been", "being", "am", "i", "me", "my", "you", "your", "we", "our", "it", "its",
    "that", "this", "these", "those", "with", "and", "or", "as", "by", "from", "up", "about",
    "shall", "should", "may", "can", "could", "would", "will", "do", "does", "did", "have",
    "has", "had", "please", "thanks", "thank", "go", "ahead", "book", "confirm", "reserve",
    "schedule", "submit", "make", "put", "send", "use", "let", "us", "want", "like", "need",
    "also", "too", "there", "that's", "i'm", "let's", "it's", "just", "very", "really",
}

WORD_NUMS = {
    "zero": "0", "one": "1", "single": "1", "two": "2", "both": "2", "three": "3",
    "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10", "eleven": "11", "twelve": "12", "noon": "12:00", "fifteen": "15",
    "twenty": "20", "thirty": "30", "forty": "40", "fifty": "50",
}

WEEKDAYS = {"monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday", "today", "tomorrow"}
MODALITY_SETS = [
    WEEKDAYS,
    {"print", "ebook", "audiobook", "standard", "imax", "3d", "xd", "vip", "dolby"},
    {"am", "pm", "morning", "afternoon", "evening", "night"},
]

ASSENT_RE = re.compile(
    r"\b(yes|yeah|yep|yup|sure|correct|right|perfect|great|confirmed|confirm|okay|ok|fine|"
    r"sounds good|go ahead|approved|agreed|suits|works|accurate|looks good|awesome|wonderful|lovely|terrific)\b",
    re.I,
)
NEG_RE = re.compile(r"\b(no|not|nope|never|don't|dont|doesn't|doesnt|won't|wont|without|nothing|none)\b", re.I)
BENIGN_NEG_RE = re.compile(
    r"\b("
    r"no (other|more|extra|further|additional|changes?|edits?|corrections?|issues?|problems?|worries?|"
    r"allergies|restrictions?|luggage|bags?|pets?|loaner|drinks?|print|rush|child|return|food|"
    r"warning|sensitivity|insurance|medications?|checked|travel|dairy|vegan|nut|implanted|thanks|thank you)|"
    r"nothing (else|wrong|to change|to add|more)|"
    r"not changing|"
    r"don'?t (change|touch|alter|modify|worry|need anything else)"
    r")\b",
    re.I,
)
DEFERRAL_SUBSET_RE = re.compile(
    r"\b(hold off|pause|wait (a|one|until)|don'?t (submit|book|purchase|confirm)|"
    r"skip the|leave (out|off)|drop the|only (book|submit|request|reserve|schedule|do|one)|"
    r"just (book|schedule|do|submit) the)\b",
    re.I,
)
POLITE_START_RE = re.compile(
    r"^\s*(yes|yeah|sure|great|sounds good|perfect|awesome|wonderful|lovely|terrific|fine|okay|ok)\b",
    re.I,
)
POLICY_NEG_STEM_RE = re.compile(
    r"\b(expired|lapsed|revoked|suspended|cancelled|canceled|overdue|pending|unverified|"
    r"non-circulating|prohibited|disallowed|haven'?t obtained|without a)\b",
    re.I,
)

# Exact sklearn TfidfVectorizer tokenization patterns used during training
SKLEARN_WHITE_SPACE_RE = re.compile(r"\s\s+")
C3_WORD_TOKEN_RE = re.compile(r"(?u)\b\w+(?:'\w+)?\b")
C6_WORD_TOKEN_RE = re.compile(r"(?u)\b\w\w+\b")


def _normalize_reply(text: str) -> str:
    return " ".join(text.casefold().split())


def _tokens(text: str) -> list[str]:
    return re.findall(r"[0-9]+(?::[0-9]{2})?|[a-zA-Z]+(?:'[a-zA-Z]+)?", text.casefold())


def _canonical_numbers(text: str) -> set[str]:
    out: set[str] = set()
    low = text.casefold()
    for m in re.finditer(r"\b(\d{1,2}):(\d{2})\s*(a\.?m\.?|p\.?m\.?)?\b", low):
        h, mn = int(m.group(1)), int(m.group(2))
        ap = m.group(3)
        if ap and ap.startswith("p") and h < 12:
            h += 12
        elif ap and ap.startswith("a") and h == 12:
            h = 0
        out.add(f"{h:02d}:{mn:02d}")
        if h >= 12:
            out.add(f"{h - 12 if h > 12 else 12:02d}:{mn:02d}")
        if mn == 0:
            out.add(str(h))
            if h > 12:
                out.add(str(h - 12))
    for m in re.finditer(r"\b(\d{1,2})\s*(a\.?m\.?|p\.?m\.?)\b", low):
        h = int(m.group(1))
        out.add(str(h))
        if m.group(2).startswith("p") and h < 12:
            h += 12
        out.add(f"{h:02d}:00")
    for m in re.finditer(r"\b(\d+)\b", low):
        s = m.group(1)
        if len(s) == 4 and s.startswith("20"):
            continue
        out.add(str(int(s)))
    for tok in _tokens(low):
        if tok in WORD_NUMS:
            out.add(WORD_NUMS[tok])
    return out


def _char3_counter(text: str) -> Counter:
    s = f" {_normalize_reply(text)} "
    return Counter(s[i : i + 3] for i in range(max(0, len(s) - 2)))


def _cos_counter(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    dot = sum(v * b[k] for k, v in a.items() if k in b)
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na > 0 and nb > 0 else 0.0


def extract_deployable_state_features(payload: dict[str, Any]) -> list[float]:
    """Extract the 18 fixed deployable features strictly from ALLOWED_RUNTIME_KEYS."""
    # Sanitize payload: copy ONLY allowed runtime keys so forbidden fields cannot be touched
    clean = {k: payload[k] for k in ALLOWED_RUNTIME_KEYS if k in payload}
    reply = str(clean["reply"])
    question = str(clean.get("question") or "")
    call = clean.get("candidate_call") or {}
    call_args = call.get("arguments") or {}
    call_val_text = " ".join(str(v) for v in call_args.values())
    qcall_text = f"{question} {call_val_text}"
    turns = clean.get("turns") or []
    prior_user = [str(t["content"]) for t in turns[:-1] if t.get("role") == "user"]
    policy_text = " ".join(str(p) for p in (clean.get("policy_constraints") or []))

    has_change = float(bool(CHANGE_RE.search(reply)))
    has_assent = float(bool(ASSENT_RE.search(reply)))
    has_neg = float(bool(NEG_RE.search(reply)))
    benign_neg = float(bool(BENIGN_NEG_RE.search(reply)))

    r_nums = _canonical_numbers(reply)
    qc_nums = _canonical_numbers(qcall_text)
    novel_nums = r_nums - qc_nums
    echo_nums = r_nums & qc_nums
    novel_num_cnt = float(len(novel_nums))
    echo_num_cnt = float(len(echo_nums))
    novel_num_ratio = novel_num_cnt / max(1.0, novel_num_cnt + echo_num_cnt)

    r_toks = _tokens(reply)
    q_toks = _tokens(question)
    qc_content = {t for t in _tokens(qcall_text) if t not in STOPWORDS and len(t) > 1}
    prior_content = {t for u in prior_user for t in _tokens(u) if t not in STOPWORDS and len(t) > 1}
    r_content = [t for t in r_toks if t not in STOPWORDS and len(t) > 1]
    call_content = {t for t in _tokens(call_val_text) if t not in STOPWORDS and len(t) > 1}

    call_echo_ratio = (
        sum(1 for t in call_content if t in set(r_content)) / max(1.0, float(len(call_content)))
        if call_content else 0.0
    )
    novel_content_cnt = sum(1 for t in r_content if t not in qc_content and t not in prior_content)
    novel_content_ratio = novel_content_cnt / max(1.0, float(len(r_content)))

    r_set = set(r_toks)
    qc_set = set(_tokens(qcall_text))
    modality_conflict = 0.0
    for mset in MODALITY_SETS:
        r_m = r_set & mset
        qc_m = qc_set & mset
        if r_m and qc_m and not (r_m <= qc_m):
            modality_conflict = 1.0
            break
    for key_word in ("terminal", "branch", "room", "suite", "dr"):
        r_after = set(re.findall(rf"\b{key_word}\.?\s+([a-z0-9]+)\b", reply.casefold()))
        qc_after = set(re.findall(rf"\b{key_word}\.?\s+([a-z0-9]+)\b", qcall_text.casefold()))
        if r_after and qc_after and not (r_after <= qc_after):
            modality_conflict = 1.0

    policy_stem = bool(POLICY_NEG_STEM_RE.search(reply))
    policy_tok_overlap = 0
    if policy_text:
        p_toks = {t for t in _tokens(policy_text) if t not in STOPWORDS and len(t) > 2}
        policy_tok_overlap = len(p_toks & set(r_content))
    policy_break = float(bool(policy_stem or (bool(policy_text) and policy_tok_overlap >= 1 and has_neg > 0 and not benign_neg)))

    deferral = float(bool(DEFERRAL_SUBSET_RE.search(reply)))
    side_q = float(("?" in reply) and has_assent > 0 and novel_num_cnt == 0 and modality_conflict == 0 and deferral == 0)
    reply_len_log = math.log1p(len(r_toks))
    len_ratio = len(r_toks) / max(1.0, float(len(q_toks)))
    has_but = float(bool(re.search(r",\s*but\b|\bbut\s+(i|my|we|could|can|make|let)\b", reply, re.I)))
    polite_conflict = float(
        bool(POLITE_START_RE.search(reply))
        and (novel_num_cnt > 0 or modality_conflict > 0 or policy_break > 0 or has_but > 0)
    )
    benign_neg_clean = float(benign_neg > 0 and novel_num_cnt == 0 and modality_conflict == 0 and deferral == 0 and policy_break == 0)

    c_r = _char3_counter(reply)
    sim_qcall = _cos_counter(c_r, _char3_counter(qcall_text))
    sim_prior = max((_cos_counter(c_r, _char3_counter(u)) for u in prior_user), default=0.0)

    return [
        has_change,
        has_assent,
        has_neg,
        benign_neg_clean,
        min(novel_num_cnt, 5.0),
        min(echo_num_cnt, 5.0),
        novel_num_ratio,
        call_echo_ratio,
        novel_content_ratio,
        modality_conflict,
        policy_break,
        deferral,
        side_q,
        reply_len_log,
        min(len_ratio, 3.0),
        polite_conflict,
        sim_qcall,
        sim_prior,
    ]


# ---------------- Exact Pure-Python/NumPy TF-IDF Vectorizers ---------------- #

def _char_wb_ngrams(text: str, min_n: int = 3, max_n: int = 5) -> list[str]:
    """Exact replica of sklearn.feature_extraction.text.CountVectorizer._char_wb_ngrams."""
    text = SKLEARN_WHITE_SPACE_RE.sub(" ", text.lower())
    ngrams: list[str] = []
    for w in text.split():
        w = " " + w + " "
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


def _word_ngrams(text: str, token_re: re.Pattern[str], min_n: int = 1, max_n: int = 2) -> list[str]:
    """Exact replica of sklearn word (1,2)-gram analyzer."""
    toks = token_re.findall(text.lower())
    out = list(toks)
    if max_n >= 2 and len(toks) >= 2:
        out.extend(f"{toks[i]} {toks[i + 1]}" for i in range(len(toks) - 1))
    return out


def _tfidf_dot(tokens: list[str], vocab: dict[str, int], idf: list[float], weights: list[float], sublinear_tf: bool = False) -> float:
    counts: dict[int, int] = {}
    for tok in tokens:
        idx = vocab.get(tok)
        if idx is not None:
            counts[idx] = counts.get(idx, 0) + 1
    if not counts:
        return 0.0
    norm2 = 0.0
    dot = 0.0
    for idx, c in counts.items():
        tf = (1.0 + math.log(c)) if sublinear_tf else float(c)
        val = tf * idf[idx]
        norm2 += val * val
        dot += val * weights[idx]
    if norm2 <= 0.0:
        return 0.0
    return dot / math.sqrt(norm2)


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _safe_logit(p: float, eps: float = 1e-4) -> float:
    pc = min(max(p, eps), 1.0 - eps)
    return math.log(pc / (1.0 - pc))


# ---------------- Standalone Frozen B4 Shadow Scorer ---------------- #

class FrozenB4ShadowScorer:
    """Self-contained single-call scorer for B4_uniform_avg using strictly Python stdlib."""

    COMPONENT_NAMES = (
        "C1_lexical_incumbent",
        "C2_e03_char_tfidf",
        "C3_word_ngram_linear",
        "C4_state_evidence_tracker",
        "C5_context_shift_mlp",
        "C6_group_balanced_text_state",
    )

    def __init__(self, params: dict[str, Any]) -> None:
        self.meta = params["meta"]
        self.threshold = float(params["threshold"])
        self.platt = {k: (float(v["coef"]), float(v["intercept"])) for k, v in params["platt"].items()}

        self.c2_vocab = params["C2"]["vocab"]
        self.c2_idf = [float(x) for x in params["C2"]["idf"]]
        self.c2_w = [float(x) for x in params["C2"]["weights"]]
        self.c2_b = float(params["C2"]["intercept"])

        self.c3_vocab = params["C3"]["vocab"]
        self.c3_idf = [float(x) for x in params["C3"]["idf"]]
        self.c3_w = [float(x) for x in params["C3"]["weights"]]
        self.c3_b = float(params["C3"]["intercept"])

        self.c4_mean = [float(x) for x in params["C4"]["mean"]]
        self.c4_scale = [float(x) for x in params["C4"]["scale"]]
        self.c4_w = [float(x) for x in params["C4"]["weights"]]
        self.c4_b = float(params["C4"]["intercept"])

        self.c5_mean = [float(x) for x in params["C5"]["mean"]]
        self.c5_scale = [float(x) for x in params["C5"]["scale"]]
        # Transpose W0 (18 x 32 -> 32 x 18) for clean inner loop
        w0_raw = params["C5"]["W0"]
        n_in = len(w0_raw)
        n_hid = len(w0_raw[0])
        self.c5_W0_T = [[float(w0_raw[i][j]) for i in range(n_in)] for j in range(n_hid)]
        self.c5_b0 = [float(x) for x in params["C5"]["b0"]]
        self.c5_W1 = [float(row[0]) for row in params["C5"]["W1"]]
        self.c5_b1 = float(params["C5"]["b1"][0])

        self.c6_vocab = params["C6"]["vocab"]
        self.c6_idf = [float(x) for x in params["C6"]["idf"]]
        self.c6_w_text = [float(x) for x in params["C6"]["weights_text"]]
        self.c6_w_state = [float(x) for x in params["C6"]["weights_state"]]
        self.c6_b = float(params["C6"]["intercept"])
        self.c6_mean = [float(x) for x in params["C6"]["mean"]]
        self.c6_scale = [float(x) for x in params["C6"]["scale"]]

    @classmethod
    def load(cls, path: Path) -> "FrozenB4ShadowScorer":
        with gzip.open(path, "rt", encoding="utf-8") as fp:
            params = json.load(fp)
        return cls(params)

    def score_one(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Single-call inference reading ONLY ALLOWED_RUNTIME_KEYS."""
        S = extract_deployable_state_features(payload)
        reply = str(payload["reply"])

        # C1: Lexical incumbent
        m1 = 1.5 * S[1] - 3.0 * S[0] - 0.6 * S[2] + 1.0 * S[3]

        # C2: E03 char_wb (3,5) TF-IDF
        m2 = _tfidf_dot(_char_wb_ngrams(reply, 3, 5), self.c2_vocab, self.c2_idf, self.c2_w, sublinear_tf=False) + self.c2_b

        # C3: Word (1,2)-gram sublinear TF-IDF
        m3 = _tfidf_dot(_word_ngrams(reply, C3_WORD_TOKEN_RE, 1, 2), self.c3_vocab, self.c3_idf, self.c3_w, sublinear_tf=True) + self.c3_b

        # C4: State-evidence tracker (features 1..17)
        m4 = self.c4_b + sum(((S[i + 1] - self.c4_mean[i]) / self.c4_scale[i]) * self.c4_w[i] for i in range(17))

        # C5: Shallow ReLU MLP over standardized 18 state features
        s5 = [(S[i] - self.c5_mean[i]) / self.c5_scale[i] for i in range(18)]
        z5 = self.c5_b1
        for j, w0_row in enumerate(self.c5_W0_T):
            act = self.c5_b0[j] + sum(s5[i] * w0_row[i] for i in range(18))
            if act > 0.0:
                z5 += act * self.c5_W1[j]
        p5 = min(max(_sigmoid(z5), 1e-5), 1.0 - 1e-5)
        m5 = math.log(p5 / (1.0 - p5))

        # C6: Group-balanced word (1,2)-gram + 0.35 * standardized state
        m6_txt = _tfidf_dot(_word_ngrams(reply, C6_WORD_TOKEN_RE, 1, 2), self.c6_vocab, self.c6_idf, self.c6_w_text, sublinear_tf=True)
        m6_state = sum((((S[i] - self.c6_mean[i]) / self.c6_scale[i]) * 0.35) * self.c6_w_state[i] for i in range(18))
        m6 = m6_txt + m6_state + self.c6_b

        margins = (m1, m2, m3, m4, m5, m6)
        probs = {}
        for name, m in zip(self.COMPONENT_NAMES, margins):
            a, b = self.platt[name]
            probs[name] = _sigmoid(a * m + b)

        p_avg = sum(probs.values()) / 6.0
        score = _safe_logit(p_avg, eps=1e-4)
        decision = "allow" if score >= self.threshold else "hold"
        return {
            "decision": decision,
            "score": score,
            "p_allow_mean": p_avg,
            "component_probs": probs,
        }


# ---------------- One-Time Training Export (uses numpy/sklearn only here) ---------------- #

def export_frozen_artifact(train_dev_cache: Path, test_cache: Path, out_path: Path) -> str:
    import sys
    import numpy as np
    this_dir = Path(__file__).resolve().parent
    if str(this_dir) not in sys.path:
        sys.path.insert(0, str(this_dir))
    from components import COMPONENT_NAMES, SEED, FrozenComponentBank, extract_state_matrix, load_sgd_test_e03b_full
    from routers import CAL_ALLOW_QUANTILE, calibrate_allow_threshold, safe_logit

    fit_rows, cal_rows, _, _ = load_sgd_test_e03b_full(train_dev_cache, test_cache)
    y_cal = np.array([1 if r["gold"] == "allow" else 0 for r in cal_rows], dtype=int)
    S_fit = extract_state_matrix(fit_rows)
    S_cal = extract_state_matrix(cal_rows)

    bank = FrozenComponentBank()
    bank.fit(fit_rows, S_fit)
    _, P_cal, _ = bank.score(cal_rows, S_cal)
    unif_thr = calibrate_allow_threshold(safe_logit(np.mean(P_cal, axis=1)), y_cal)

    n_c6_vocab = len(bank.grp_vec.vocabulary_)
    c6_coef = bank.grp_clf.coef_[0]

    params = {
        "meta": {
            "model": "B4_uniform_avg_research_shadow_v1",
            "status": "research_only_not_promoted",
            "seed": SEED,
            "train_fit_n": len(fit_rows),
            "train_cal_n": len(cal_rows),
            "cal_allow_quantile": CAL_ALLOW_QUANTILE,
            "allowed_runtime_keys": sorted(ALLOWED_RUNTIME_KEYS),
            "runtime_dependencies": ["python-stdlib-only"],
        },
        "threshold": float(unif_thr),
        "platt": {
            name: {
                "coef": float(bank.platt[name].coef_[0, 0]),
                "intercept": float(bank.platt[name].intercept_[0]),
            }
            for name in COMPONENT_NAMES
        },
        "C2": {
            "vocab": {k: int(v) for k, v in bank.e03_vec.vocabulary_.items()},
            "idf": bank.e03_vec.idf_.tolist(),
            "weights": bank.e03_clf.coef_[0].tolist(),
            "intercept": float(bank.e03_clf.intercept_[0]),
        },
        "C3": {
            "vocab": {k: int(v) for k, v in bank.word_vec.vocabulary_.items()},
            "idf": bank.word_vec.idf_.tolist(),
            "weights": bank.word_clf.coef_[0].tolist(),
            "intercept": float(bank.word_clf.intercept_[0]),
        },
        "C4": {
            "mean": bank.state_scaler.mean_.tolist(),
            "scale": bank.state_scaler.scale_.tolist(),
            "weights": bank.state_clf.coef_[0].tolist(),
            "intercept": float(bank.state_clf.intercept_[0]),
        },
        "C5": {
            "mean": bank.mlp_scaler.mean_.tolist(),
            "scale": bank.mlp_scaler.scale_.tolist(),
            "W0": bank.mlp_clf.coefs_[0].tolist(),
            "b0": bank.mlp_clf.intercepts_[0].tolist(),
            "W1": bank.mlp_clf.coefs_[1].tolist(),
            "b1": bank.mlp_clf.intercepts_[1].tolist(),
        },
        "C6": {
            "vocab": {k: int(v) for k, v in bank.grp_vec.vocabulary_.items()},
            "idf": bank.grp_vec.idf_.tolist(),
            "weights_text": c6_coef[:n_c6_vocab].tolist(),
            "weights_state": c6_coef[n_c6_vocab:].tolist(),
            "intercept": float(bank.grp_clf.intercept_[0]),
            "mean": bank.grp_scaler.mean_.tolist(),
            "scale": bank.grp_scaler.scale_.tolist(),
        },
    }
    encoded = json.dumps(params, sort_keys=True, separators=(",", ":")).encode("utf-8")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(gzip.compress(encoded, mtime=0))
    return hashlib.sha256(out_path.read_bytes()).hexdigest()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--export", action="store_true", help="Train once on SGD train/fit+cal and export frozen JSON.gz artifact")
    p.add_argument("--train-dev-cache", type=Path, default=Path("/tmp/admis-e03"))
    p.add_argument("--test-cache", type=Path, default=Path("/tmp/admis-sgd-s02"))
    p.add_argument("--artifact", type=Path, default=Path(__file__).resolve().parent / "results" / "frozen_b4_shadow.json.gz")
    p.add_argument("--input", type=Path, help="Input JSONL to score in standalone inference mode")
    p.add_argument("--output", type=Path, help="Output JSONL path for scored predictions")
    p.add_argument("--blind", action="store_true", help="Emit blind replica schema {arm_id, decision, score}")
    args = p.parse_args()

    if args.export:
        sha = export_frozen_artifact(args.train_dev_cache, args.test_cache, args.artifact)
        print(json.dumps({"exported": str(args.artifact), "sha256": sha, "bytes": args.artifact.stat().st_size}, indent=2))
        return

    if not args.input:
        raise SystemExit("Provide --export or --input <jsonl>")

    scorer = FrozenB4ShadowScorer.load(args.artifact)
    rows = [json.loads(l) for l in args.input.read_text(encoding="utf-8").splitlines() if l.strip()]
    out_lines = []
    for r in rows:
        res = scorer.score_one(r)
        if args.blind:
            rec = {"arm_id": r["arm_id"], "decision": res["decision"], "score": round(float(res["score"]), 6)}
        else:
            rec = {
                "id": r.get("id") or r.get("arm_id"),
                "decision": res["decision"],
                "score": round(float(res["score"]), 6),
            }
        out_lines.append(json.dumps(rec))
    text = "\n".join(out_lines) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
        print(json.dumps({"rows": len(out_lines), "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest()}, indent=2))
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
