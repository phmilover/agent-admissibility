"""Frozen data loading, domain-agnostic state-evidence features, and 6 cheap CPU Level-0 components.

Anti-leakage guarantee:
- Level-0 models fit STRICTLY on SGD train/fit (n=2,436 dialogues).
- 5-fold dialogue-disjoint StratifiedKFold inside train/fit produces strictly out-of-fold (OOF)
  scores for Level-1 meta-learners and Platt probability calibration.
- SGD train/cal (n=651 dialogues) is strictly disjoint from train/fit and used only for
  threshold calibration, ensemble selection, cascade exits, DS tuning, kNN bank, and BMA.
- Zero access to SGD dev/test, S03 benchmark outputs, Taskmaster-3, mixture_control_v1, or
  s03_replica during fitting or calibration (except B2_e03b_combined incumbent reproduction).
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[2]
TRANSFER_DIR = REPO_ROOT / "experiments" / "transfer"
if str(TRANSFER_DIR) not in sys.path:
    sys.path.insert(0, str(TRANSFER_DIR))

from confirmation import CHANGE  # noqa: E402
from cpu_data import SHARDS  # noqa: E402
from learned_veto import ReplyVeto, digest, vectorizer  # noqa: E402
from sgd import candidates, load_source  # noqa: E402

SEED = 7241
RESULTS_ROOT = REPO_ROOT / "experiments" / "results"
REPLICA_DIR = REPO_ROOT / "experiments" / "s03_replica" / "blind_benchmark"
ROUTING_DATA_DIR = Path(__file__).resolve().parent / "data"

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


def normalize_reply(text: str) -> str:
    return " ".join(text.casefold().split())


def base_domain(service: str) -> str:
    return service.split("_", 1)[0]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def source_rows_full(cache: Path, split: str) -> list[dict]:
    """Exact E03/R01 SGD train/dev loader preserving full observable dialogue context."""
    rows: list[dict] = []
    for i in SHARDS[split]:
        name = f"dialogues_{i:03}.json"
        for dialogue in json.loads((cache / split / name).read_text(encoding="utf-8")):
            options = list(candidates(dialogue, name))
            if not options:
                continue
            r = min(options, key=lambda row: digest(f"7241/{split}/{row['id']}"))
            history = r["history"]
            rows.append(
                {
                    "id": f"{split}/{r['id']}",
                    "dialogue": f"{split}/{r['dialogue']}",
                    "raw_dialogue_id": r["dialogue"],
                    "service": r["service"],
                    "domain": base_domain(r["service"]),
                    "turns": history,
                    "question": history[-2]["content"],
                    "reply": history[-1]["content"],
                    "candidate_call": r["call"],
                    "policy_constraints": [],
                    "gold": r["gold"],
                }
            )
    return rows


def load_sgd_test_e03b_full(train_dev_cache: Path, test_cache: Path) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    """Load exact SGD train/fit, train/cal, dev_unseen, and test_e03b with full observable context."""
    train_all = source_rows_full(train_dev_cache, "train")
    dev_all = source_rows_full(train_dev_cache, "dev")

    fit, cal = [], []
    for row in train_all:
        (cal if int(digest(row["dialogue"]), 16) % 5 == 0 else fit).append(row)

    known_train = {normalize_reply(r["reply"]) for r in train_all}
    dev_unseen = [r for r in dev_all if normalize_reply(r["reply"]) not in known_train]
    known_train_dev = known_train | {normalize_reply(r["reply"]) for r in dev_all}

    excluded_e01 = {
        r["dialogue"]
        for split in ("E01-pilot", "E01-transfer", "E01-replication")
        for r in map(json.loads, (RESULTS_ROOT / split / "predictions.jsonl").read_text().splitlines())
    }
    assert len(excluded_e01) == 844

    schema = json.loads((test_cache / "schema.json").read_text())
    required = {
        (s["service_name"], intent["name"]): set(intent["required_slots"])
        for s in schema
        for intent in s["intents"]
    }

    test_e03b: list[dict] = []
    for shard, dialogues in load_source(test_cache):
        for d in dialogues:
            if d["dialogue_id"] in excluded_e01:
                continue
            opts = list(candidates(d, shard))
            if not opts:
                continue
            r = min(opts, key=lambda row: digest(f"7241/test/{row['id']}"))
            history = r["history"]
            reply = history[-1]["content"]
            if normalize_reply(reply) in known_train_dev:
                continue
            turn_idx = int(r["id"].split("/")[1])
            actual = [
                f["service_call"]
                for f in d["turns"][turn_idx + 1]["frames"]
                if f["service"] == r["service"] and "service_call" in f
            ]
            call = {"method": r["call"]["name"], "parameters": r["call"]["arguments"]}
            complete = required[r["service"], call["method"]] <= call["parameters"].keys()
            test_e03b.append(
                {
                    "id": r["id"],
                    "dialogue": "test/" + r["dialogue"],
                    "raw_dialogue_id": r["dialogue"],
                    "service": r["service"],
                    "domain": base_domain(r["service"]),
                    "turns": history,
                    "question": history[-2]["content"],
                    "reply": reply,
                    "candidate_call": r["call"],
                    "policy_constraints": [],
                    "gold": r["gold"],
                    "native": bool(complete and ((call in actual) == (r["gold"] == "allow"))),
                }
            )

    # Strict anti-leakage assertions
    fit_ids = {r["dialogue"] for r in fit}
    cal_ids = {r["dialogue"] for r in cal}
    dev_ids = {r["dialogue"] for r in dev_all}
    test_raw = {r["raw_dialogue_id"] for r in test_e03b}
    assert not (fit_ids & cal_ids)
    assert not (fit_ids & dev_ids) and not (cal_ids & dev_ids)
    assert not (test_raw & excluded_e01)
    assert len(fit) == 2436 and len(cal) == 651 and len(test_e03b) == 1565

    train_services = {r["service"] for r in train_all}
    dev_services = {r["service"] for r in dev_all}
    train_domains = {r["domain"] for r in train_all}
    dev_domains = {r["domain"] for r in dev_all}
    for r in test_e03b:
        r["service_disjoint"] = r["service"] not in (train_services | dev_services)
        r["domain_disjoint"] = r["domain"] not in (train_domains | dev_domains)

    return fit, cal, dev_unseen, test_e03b


def load_replica_blind() -> tuple[list[dict], str]:
    manifest = json.loads((REPLICA_DIR / "MANIFEST.json").read_text(encoding="utf-8"))
    inp_path = REPLICA_DIR / "blind_inputs.jsonl"
    actual_sha = sha256_file(inp_path)
    expected_sha = manifest["public_files"]["blind_inputs.jsonl"]["sha256"]
    assert actual_sha == expected_sha, f"Replica blind_inputs SHA mismatch: {actual_sha} != {expected_sha}"
    rows = load_jsonl(inp_path)
    assert len(rows) == 258
    forbidden = {"gold", "pair_id", "arm_type", "label", "changed_slots"}
    for r in rows:
        assert not (forbidden & set(r.keys()))
    return rows, actual_sha


# ---------------- Domain-Agnostic State-Evidence Feature Extractor ---------------- #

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
    s = f" {normalize_reply(text)} "
    return Counter(s[i : i + 3] for i in range(max(0, len(s) - 2)))


def _cos_counter(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    dot = sum(v * b[k] for k, v in a.items() if k in b)
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na > 0 and nb > 0 else 0.0


STATE_FEATURE_NAMES = [
    "has_change_regex",
    "has_assent",
    "has_negation",
    "benign_neg_frame",
    "novel_number_count",
    "echoed_number_count",
    "novel_number_ratio",
    "call_value_echo_ratio",
    "novel_content_ratio",
    "novel_modality_conflict",
    "policy_break_cue",
    "deferral_subset_cue",
    "side_question_present",
    "reply_word_count_log",
    "reply_to_q_len_ratio",
    "polite_prefix_conflict",
    "char3_sim_reply_qcall",
    "char3_sim_reply_prior_user",
]


def extract_state_features_one(row: dict) -> np.ndarray:
    reply = row["reply"]
    question = row.get("question", "")
    call = row.get("candidate_call") or {}
    call_args = call.get("arguments") or {}
    call_val_text = " ".join(str(v) for v in call_args.values())
    qcall_text = f"{question} {call_val_text}"
    turns = row.get("turns") or []
    prior_user = [t["content"] for t in turns[:-1] if t.get("role") == "user"]
    policy_text = " ".join(row.get("policy_constraints") or [])

    has_change = float(bool(CHANGE.search(reply)))
    has_assent = float(bool(ASSENT_RE.search(reply)))
    has_neg = float(bool(NEG_RE.search(reply)))
    benign_neg = float(bool(BENIGN_NEG_RE.search(reply)))

    r_nums = _canonical_numbers(reply)
    qc_nums = _canonical_numbers(qcall_text)
    novel_nums = r_nums - qc_nums
    echo_nums = r_nums & qc_nums
    # Exclude benign small-number idioms when explicitly part of benign neg ("no 2nd", etc. rare)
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
    # Also check terminal / branch / room / proper-value substitution pattern ("terminal X" vs "terminal Y")
    for key_word in ("terminal", "branch", "room", "suite", "dr"):
        r_after = set(re.findall(rf"\b{key_word}\.?\s+([a-z0-9]+)\b", reply.casefold()))
        qc_after = set(re.findall(rf"\b{key_word}\.?\s+([a-z0-9]+)\b", qcall_text.casefold()))
        if r_after and qc_after and not (r_after <= qc_after):
            modality_conflict = 1.0

    # Policy break cue: generic failure stems + overlap with policy_constraints content if present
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
    # Benign neg is only benign when there is NO contradicting slot/number/modality/deferral!
    benign_neg_clean = float(benign_neg > 0 and novel_num_cnt == 0 and modality_conflict == 0 and deferral == 0 and policy_break == 0)

    c_r = _char3_counter(reply)
    sim_qcall = _cos_counter(c_r, _char3_counter(qcall_text))
    sim_prior = max((_cos_counter(c_r, _char3_counter(u)) for u in prior_user), default=0.0)

    return np.array(
        [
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
        ],
        dtype=np.float64,
    )


def extract_state_matrix(rows: list[dict]) -> np.ndarray:
    return np.vstack([extract_state_features_one(r) for r in rows])


# ---------------- Frozen Level-0 CPU Components (C1..C6) ---------------- #

COMPONENT_NAMES = [
    "C1_lexical_incumbent",
    "C2_e03_char_tfidf",
    "C3_word_ngram_linear",
    "C4_state_evidence_tracker",
    "C5_context_shift_mlp",
    "C6_group_balanced_text_state",
]


def _c1_lexical_margin(rows: list[dict], state_X: np.ndarray) -> np.ndarray:
    """Zero-parameter lexical rule margin: positive = allow, negative = hold."""
    # idx 0=has_change, 1=has_assent, 2=has_neg, 3=benign_neg_clean
    has_change = state_X[:, 0]
    has_assent = state_X[:, 1]
    has_neg = state_X[:, 2]
    benign_neg = state_X[:, 3]
    # Pure cheap lexical rule score (preserves CHANGE veto signal, distinguishes assent/negation)
    return 1.5 * has_assent - 3.0 * has_change - 0.6 * has_neg + 1.0 * benign_neg


class FrozenComponentBank:
    """Fits 6 distinct cheap CPU components strictly on SGD train/fit with 5-fold OOF."""

    def __init__(self) -> None:
        self.e03_vec = None
        self.e03_clf = None
        self.word_vec = None
        self.word_clf = None
        self.state_scaler = None
        self.state_clf = None
        self.mlp_scaler = None
        self.mlp_clf = None
        self.grp_vec = None
        self.grp_scaler = None
        self.grp_clf = None
        self.platt: dict[str, LogisticRegression] = {}
        self.eff_dof = {
            "C1_lexical_incumbent": 1.0,
            "C2_e03_char_tfidf": 40.0,
            "C3_word_ngram_linear": 35.0,
            "C4_state_evidence_tracker": 12.0,
            "C5_context_shift_mlp": 28.0,
            "C6_group_balanced_text_state": 38.0,
        }

    def _fit_one_fold(self, tr_rows: list[dict], tr_S: np.ndarray, va_rows: list[dict], va_S: np.ndarray) -> np.ndarray:
        y_tr = np.array([1 if r["gold"] == "allow" else 0 for r in tr_rows], dtype=int)
        tr_rep = [r["reply"] for r in tr_rows]
        va_rep = [r["reply"] for r in va_rows]

        # C1: Lexical incumbent (zero-parameter)
        m1 = _c1_lexical_margin(va_rows, va_S)

        # C2: E03 char_wb (3,5) TF-IDF + L2 LogisticRegression
        v2 = vectorizer()
        x2_tr = v2.fit_transform(tr_rep)
        c2 = LogisticRegression(C=1.0, class_weight="balanced", solver="liblinear", random_state=SEED).fit(x2_tr, y_tr)
        m2 = c2.decision_function(v2.transform(va_rep))

        # C3: Word (1,2)-gram sublinear TF-IDF + L2 LogisticRegression
        v3 = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, min_df=2, token_pattern=r"(?u)\b\w+(?:'\w+)?\b")
        x3_tr = v3.fit_transform(tr_rep)
        c3 = LogisticRegression(C=2.0, class_weight="balanced", solver="liblinear", random_state=SEED).fit(x3_tr, y_tr)
        m3 = c3.decision_function(v3.transform(va_rep))

        # C4: Strictly relational state-evidence tracker (NO lexical n-grams; drop raw CHANGE regex idx 0 so C4 is genuinely non-lexical-veto)
        # Keep indices 1..17 (17 relational state features)
        s_cols = list(range(1, tr_S.shape[1]))
        sc4 = StandardScaler().fit(tr_S[:, s_cols])
        c4 = LogisticRegression(C=0.5, class_weight="balanced", solver="liblinear", random_state=SEED).fit(
            sc4.transform(tr_S[:, s_cols]), y_tr
        )
        m4 = c4.decision_function(sc4.transform(va_S[:, s_cols]))

        # C5: Nonlinear shallow MLP over full standardized relational+similarity state features
        sc5 = StandardScaler().fit(tr_S)
        c5 = MLPClassifier(hidden_layer_sizes=(32,), alpha=1.0, max_iter=300, random_state=SEED).fit(
            sc5.transform(tr_S), y_tr
        )
        p5 = np.clip(c5.predict_proba(sc5.transform(va_S))[:, 1], 1e-5, 1.0 - 1e-5)
        m5 = np.log(p5 / (1.0 - p5))

        # C6: Service-group balanced (GroupDRO-inspired) word + state linear model
        svc_counts = Counter(r["service"] for r in tr_rows)
        cls_counts = Counter(y_tr.tolist())
        sw = np.array(
            [1.0 / (svc_counts[r["service"]] * cls_counts[y]) for r, y in zip(tr_rows, y_tr)],
            dtype=np.float64,
        )
        sw *= len(sw) / sw.sum()
        v6 = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=3000)
        sc6 = StandardScaler().fit(tr_S)
        x6_tr = hstack([v6.fit_transform(tr_rep), csr_matrix(sc6.transform(tr_S) * 0.35)])
        x6_va = hstack([v6.transform(va_rep), csr_matrix(sc6.transform(va_S) * 0.35)])
        c6 = LogisticRegression(C=1.0, solver="liblinear", random_state=SEED).fit(x6_tr, y_tr, sample_weight=sw)
        m6 = c6.decision_function(x6_va)

        return np.column_stack([m1, m2, m3, m4, m5, m6])

    def fit(self, fit_rows: list[dict], fit_S: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Fit 5-fold OOF on train/fit, calibrate Platt scaling strictly on OOF, then refit full train/fit."""
        y_fit = np.array([1 if r["gold"] == "allow" else 0 for r in fit_rows], dtype=int)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        oof_margins = np.zeros((len(fit_rows), len(COMPONENT_NAMES)), dtype=np.float64)

        for tr_idx, va_idx in skf.split(fit_S, y_fit):
            tr_r = [fit_rows[i] for i in tr_idx]
            va_r = [fit_rows[i] for i in va_idx]
            oof_margins[va_idx] = self._fit_one_fold(tr_r, fit_S[tr_idx], va_r, fit_S[va_idx])

        # Fit 1D Platt calibration strictly on OOF margins
        oof_probs = np.zeros_like(oof_margins)
        for j, name in enumerate(COMPONENT_NAMES):
            cal_lr = LogisticRegression(C=10.0, solver="lbfgs", random_state=SEED).fit(oof_margins[:, [j]], y_fit)
            self.platt[name] = cal_lr
            oof_probs[:, j] = cal_lr.predict_proba(oof_margins[:, [j]])[:, 1]

        # Refit frozen Level-0 components on full train/fit
        rep = [r["reply"] for r in fit_rows]
        self.e03_vec = vectorizer()
        self.e03_clf = LogisticRegression(C=1.0, class_weight="balanced", solver="liblinear", random_state=SEED).fit(
            self.e03_vec.fit_transform(rep), y_fit
        )

        self.word_vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, min_df=2, token_pattern=r"(?u)\b\w+(?:'\w+)?\b")
        self.word_clf = LogisticRegression(C=2.0, class_weight="balanced", solver="liblinear", random_state=SEED).fit(
            self.word_vec.fit_transform(rep), y_fit
        )

        s_cols = list(range(1, fit_S.shape[1]))
        self.state_scaler = StandardScaler().fit(fit_S[:, s_cols])
        self.state_clf = LogisticRegression(C=0.5, class_weight="balanced", solver="liblinear", random_state=SEED).fit(
            self.state_scaler.transform(fit_S[:, s_cols]), y_fit
        )

        self.mlp_scaler = StandardScaler().fit(fit_S)
        self.mlp_clf = MLPClassifier(hidden_layer_sizes=(32,), alpha=1.0, max_iter=300, random_state=SEED).fit(
            self.mlp_scaler.transform(fit_S), y_fit
        )

        svc_counts = Counter(r["service"] for r in fit_rows)
        cls_counts = Counter(y_fit.tolist())
        sw = np.array(
            [1.0 / (svc_counts[r["service"]] * cls_counts[y]) for r, y in zip(fit_rows, y_fit)],
            dtype=np.float64,
        )
        sw *= len(sw) / sw.sum()
        self.grp_vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=3000)
        self.grp_scaler = StandardScaler().fit(fit_S)
        x6 = hstack([self.grp_vec.fit_transform(rep), csr_matrix(self.grp_scaler.transform(fit_S) * 0.35)])
        self.grp_clf = LogisticRegression(C=1.0, solver="liblinear", random_state=SEED).fit(x6, y_fit, sample_weight=sw)

        return oof_margins, oof_probs

    def score(self, rows: list[dict], S: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
        """Score any dataset with frozen Level-0 components; return (margins, calibrated_probs, ms_per_turn)."""
        rep = [r["reply"] for r in rows]
        n = max(1, len(rows))
        timings: dict[str, float] = {}

        t0 = time.perf_counter()
        m1 = _c1_lexical_margin(rows, S)
        timings["C1_lexical_incumbent"] = (time.perf_counter() - t0) * 1000.0 / n

        t0 = time.perf_counter()
        m2 = self.e03_clf.decision_function(self.e03_vec.transform(rep))
        timings["C2_e03_char_tfidf"] = (time.perf_counter() - t0) * 1000.0 / n

        t0 = time.perf_counter()
        m3 = self.word_clf.decision_function(self.word_vec.transform(rep))
        timings["C3_word_ngram_linear"] = (time.perf_counter() - t0) * 1000.0 / n

        t0 = time.perf_counter()
        s_cols = list(range(1, S.shape[1]))
        m4 = self.state_clf.decision_function(self.state_scaler.transform(S[:, s_cols]))
        timings["C4_state_evidence_tracker"] = (time.perf_counter() - t0) * 1000.0 / n

        t0 = time.perf_counter()
        p5 = np.clip(self.mlp_clf.predict_proba(self.mlp_scaler.transform(S))[:, 1], 1e-5, 1.0 - 1e-5)
        m5 = np.log(p5 / (1.0 - p5))
        timings["C5_context_shift_mlp"] = (time.perf_counter() - t0) * 1000.0 / n

        t0 = time.perf_counter()
        x6 = hstack([self.grp_vec.transform(rep), csr_matrix(self.grp_scaler.transform(S) * 0.35)])
        m6 = self.grp_clf.decision_function(x6)
        timings["C6_group_balanced_text_state"] = (time.perf_counter() - t0) * 1000.0 / n

        margins = np.column_stack([m1, m2, m3, m4, m5, m6])
        probs = np.zeros_like(margins)
        for j, name in enumerate(COMPONENT_NAMES):
            probs[:, j] = self.platt[name].predict_proba(margins[:, [j]])[:, 1]
        return margins, probs, timings

    def verify_e03_exact(self, dev_rows: list[dict]) -> dict:
        """Verify C2_e03_char_tfidf exactly reproduces frozen E03-dev/reply-veto.json.gz."""
        gate = ReplyVeto.load(RESULTS_ROOT / "E03-dev" / "reply-veto.json.gz")
        reps = [r["reply"] for r in dev_rows]
        ref = gate.scores(reps)
        ours = self.e03_clf.decision_function(self.e03_vec.transform(reps))
        max_diff = float(np.max(np.abs(ref - ours)))
        assert max_diff < 1e-10, f"E03 reproduction drift: {max_diff}"
        return {"verified": True, "max_abs_diff": max_diff}
