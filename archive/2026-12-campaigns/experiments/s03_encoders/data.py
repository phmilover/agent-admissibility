"""Leak-free data loader, fit-only vocabulary/PPMI-SVD, and observable encoders for S03 encoders track.

STRICT ANTI-LEAKAGE RULES:
- Never opens s03_blinded_suite/reference_key.jsonl, checklist_key.jsonl, or Taskmaster-3 audit/corrected labels.
- Vocabulary, IDF weights, and PPMI-SVD embeddings are fit STRICTLY on sgd_fit (N=2,436).
- Calibration split sgd_cal_disjoint (N=441) has zero dialogue overlap and zero normalized reply overlap with sgd_fit.
- Evaluation suites (sgd_dev_unseen, sgd_test_e03b, taskmaster3_audited, mixture_control_v1,
  s02_independent_pairs, s03_blinded_suite) are strictly projected to observable fields before model scoring.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.sparse import lil_matrix
from sklearn.utils.extmath import randomized_svd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "experiments" / "transfer"))

_vdata_spec = importlib.util.spec_from_file_location(
    "s03_validation_data", REPO_ROOT / "experiments" / "s03_validation" / "data.py"
)
vdata = importlib.util.module_from_spec(_vdata_spec)
assert _vdata_spec.loader is not None
_vdata_spec.loader.exec_module(vdata)

ROUTING_DATA_DIR = Path(
    "/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-routing-20261202/experiments/s03_routing/data"
)
TM3_PATH = ROUTING_DATA_DIR / "taskmaster3_audited.jsonl"
TM3_EXPECTED_SHA256 = "0812e42a5a27a08bb058584e772eb3e09d7ee5026d02d0342a4eef191425ac05"
MIX_PATH = ROUTING_DATA_DIR / "mixture_control_v1.jsonl"
MIX_EXPECTED_SHA256 = "b099ea842e468d8f8405d29afe0854240b91a94bcd075471a3821b6b69162805"

BLINDED_SUITE_DIR = REPO_ROOT / "experiments" / "s03_validation" / "blinded_suite"

TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?|[?!.,]")

PAD_ID = 0
UNK_ID = 1

MAX_Q_LEN = 48
MAX_R_LEN = 32
MAX_TURNS = 6
MAX_U_LEN = 32
FASTTEXT_BUCKETS = 4096
DUET_CHAR_BUCKETS = 512
EMBED_DIM = 32


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.casefold())


def norm_reply(text: str) -> str:
    return " ".join(text.casefold().split())


def base_domain(service: str) -> str:
    return service.split("_", 1)[0]


def stable_hash_bucket(token: str, n_buckets: int) -> int:
    h = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(h, "little") % n_buckets


def char_trigram_buckets(token: str, n_buckets: int = DUET_CHAR_BUCKETS) -> list[int]:
    padded = f"<{token}>"
    if len(padded) < 3:
        return [stable_hash_bucket(padded, n_buckets)]
    return [stable_hash_bucket(padded[i : i + 3], n_buckets) for i in range(len(padded) - 2)]


def fasttext_feature_ids(q_toks: list[str], r_toks: list[str], n_buckets: int = FASTTEXT_BUCKETS) -> list[int]:
    """Role-prefixed word 1-3-grams hashed deterministically into fixed buckets (Joulin 2017)."""
    feats: list[int] = []
    for prefix, toks in (("q", q_toks[:MAX_Q_LEN]), ("r", r_toks[:MAX_R_LEN])):
        n = len(toks)
        for i in range(n):
            feats.append(stable_hash_bucket(f"{prefix}1:{toks[i]}", n_buckets))
            if i + 1 < n:
                feats.append(stable_hash_bucket(f"{prefix}2:{toks[i]}_{toks[i+1]}", n_buckets))
            if i + 2 < n:
                feats.append(stable_hash_bucket(f"{prefix}3:{toks[i]}_{toks[i+1]}_{toks[i+2]}", n_buckets))
    return feats if feats else [0]


def strip_to_observable(rec: dict) -> dict:
    """Strictly remove labels, domain/service names, audit tags, and pair metadata before inference."""
    turns = rec.get("turns")
    question = rec.get("question", "")
    reply = rec.get("reply", "")
    if not turns:
        turns = [
            {"role": "assistant", "content": question},
            {"role": "user", "content": reply},
        ]
    return {
        "id": rec.get("id") or rec.get("arm_id"),
        "turns": [{"role": t.get("role", ""), "content": t.get("content", "")} for t in turns],
        "question": question,
        "reply": reply,
    }


def _load_jsonl_checked(path: Path, expected_sha: str) -> list[dict]:
    actual = sha256_file(path)
    if actual != expected_sha:
        raise ValueError(f"SHA-256 mismatch for {path.name}: {actual} != {expected_sha}")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_all_datasets() -> dict:
    """Load frozen SGD splits, pre-existing independent matched suites, and routing-team external sets.

    Note: s03_blinded_suite returns ONLY observable inputs (blind_inputs.jsonl, checklist_blind.jsonl);
    sealed key files are NEVER read here.
    """
    sgd = vdata.load_sgd_splits()
    fit = sgd["fit"]
    cal_disjoint = sgd["cal"]
    cal_full = sgd["cal_full"]
    dev_unseen = sgd["dev"]
    test_e03b = sgd["test"]

    train_services = set(sgd["train_services"])
    dev_services = {r["service"] for r in dev_unseen}
    train_domains = {base_domain(s) for s in train_services}
    dev_domains = {base_domain(s) for s in dev_services}

    for r in fit + cal_disjoint + dev_unseen + test_e03b:
        r["domain"] = base_domain(r["service"])

    dev_service_disjoint = [r for r in dev_unseen if r["service"] not in train_services]
    test_service_disjoint = [r for r in test_e03b if r["service"] not in (train_services | dev_services)]
    test_domain_disjoint = [r for r in test_e03b if r["domain"] not in (train_domains | dev_domains)]

    # Anti-leakage assertions
    fit_replies = {norm_reply(r["reply"]) for r in fit}
    cal_replies = {norm_reply(r["reply"]) for r in cal_disjoint}
    dev_replies = {norm_reply(r["reply"]) for r in dev_unseen}
    test_replies = {norm_reply(r["reply"]) for r in test_e03b}
    assert not (fit_replies & cal_replies), "fit/cal_disjoint reply overlap!"
    assert not (fit_replies & dev_replies), "fit/dev_unseen reply overlap!"
    assert not ((fit_replies | dev_replies) & test_replies), "train+dev/test_e03b reply overlap!"

    # Pre-existing independent matched pairs (S02: E01c 12p + E04 16p + E05 12p + E05_transfer 12p = 104 arms)
    s02_pairs = vdata.load_s02_independent_pairs()

    # S03 blinded suite (observable only, MANIFEST verified)
    manifest = json.loads((BLINDED_SUITE_DIR / "MANIFEST.json").read_text(encoding="utf-8"))
    for fname in ("blind_inputs.jsonl", "checklist_blind.jsonl"):
        actual = sha256_file(BLINDED_SUITE_DIR / fname)
        expected = manifest["files"][fname]["sha256"]
        if actual != expected:
            raise ValueError(f"MANIFEST SHA-256 mismatch for {fname}: {actual} != {expected}")
    blind_main, blind_checklist = vdata.load_s03_blinded_inputs()

    # Routing-team fresh external Taskmaster-3 (N=384) and mixture_control_v1 (N=120, 60 pairs)
    tm3_raw = _load_jsonl_checked(TM3_PATH, TM3_EXPECTED_SHA256)
    mix_raw = _load_jsonl_checked(MIX_PATH, MIX_EXPECTED_SHA256)

    integrity = {
        "sgd_fit": {"n": len(fit), "allow": sum(r["gold"] == "allow" for r in fit), "hold": sum(r["gold"] == "hold" for r in fit)},
        "sgd_cal_disjoint": {"n": len(cal_disjoint), "allow": sum(r["gold"] == "allow" for r in cal_disjoint), "hold": sum(r["gold"] == "hold" for r in cal_disjoint)},
        "sgd_dev_unseen": {"n": len(dev_unseen), "allow": sum(r["gold"] == "allow" for r in dev_unseen), "hold": sum(r["gold"] == "hold" for r in dev_unseen)},
        "sgd_dev_service_disjoint": {"n": len(dev_service_disjoint), "allow": sum(r["gold"] == "allow" for r in dev_service_disjoint), "hold": sum(r["gold"] == "hold" for r in dev_service_disjoint)},
        "sgd_test_e03b": {"n": len(test_e03b), "allow": sum(r["gold"] == "allow" for r in test_e03b), "hold": sum(r["gold"] == "hold" for r in test_e03b)},
        "sgd_test_service_disjoint": {"n": len(test_service_disjoint), "allow": sum(r["gold"] == "allow" for r in test_service_disjoint), "hold": sum(r["gold"] == "hold" for r in test_service_disjoint)},
        "sgd_test_domain_disjoint": {"n": len(test_domain_disjoint), "allow": sum(r["gold"] == "allow" for r in test_domain_disjoint), "hold": sum(r["gold"] == "hold" for r in test_domain_disjoint)},
        "taskmaster3_audited": {"n": len(tm3_raw), "sha256": TM3_EXPECTED_SHA256},
        "mixture_control_v1": {"n": len(mix_raw), "sha256": MIX_EXPECTED_SHA256},
        "s02_independent_pairs": {"n": len(s02_pairs)},
        "s03_blinded_main": {"n": len(blind_main), "sha256": manifest["files"]["blind_inputs.jsonl"]["sha256"]},
        "s03_blinded_checklist": {"n": len(blind_checklist), "sha256": manifest["files"]["checklist_blind.jsonl"]["sha256"]},
    }

    return {
        "sgd_fit": fit,
        "sgd_cal_disjoint": cal_disjoint,
        "sgd_cal_full": cal_full,
        "sgd_dev_unseen": dev_unseen,
        "sgd_dev_service_disjoint": dev_service_disjoint,
        "sgd_test_e03b": test_e03b,
        "sgd_test_service_disjoint": test_service_disjoint,
        "sgd_test_domain_disjoint": test_domain_disjoint,
        "taskmaster3_audited": tm3_raw,
        "mixture_control_v1": mix_raw,
        "s02_independent_pairs": s02_pairs,
        "s03_blinded_main": blind_main,
        "s03_blinded_checklist": blind_checklist,
        "integrity": integrity,
    }


class FitResources:
    """Strictly sgd_fit-derived vocabulary, IDF table, and deterministic PPMI-SVD embeddings."""

    def __init__(self, fit_rows: list[dict], min_freq: int = 2, embed_dim: int = EMBED_DIM, seed: int = 7241):
        self.min_freq = min_freq
        self.embed_dim = embed_dim
        self.seed = seed

        tok_counts: Counter[str] = Counter()
        doc_freq: Counter[str] = Counter()
        n_docs = len(fit_rows)

        fit_turn_toks: list[list[str]] = []
        for r in fit_rows:
            doc_set: set[str] = set()
            for t in r["turns"][-MAX_TURNS:]:
                toks = tokenize(t["content"])
                tok_counts.update(toks)
                doc_set.update(toks)
                fit_turn_toks.append(toks)
            for w in doc_set:
                doc_freq[w] += 1

        self.vocab: dict[str, int] = {"<PAD>": PAD_ID, "<UNK>": UNK_ID}
        for w, c in sorted(tok_counts.items()):
            if c >= min_freq:
                self.vocab[w] = len(self.vocab)
        self.vocab_size = len(self.vocab)

        # Smoothed IDF strictly on sgd_fit
        self.idf = np.zeros(self.vocab_size, dtype=np.float32)
        self.idf[UNK_ID] = math.log((1.0 + n_docs) / 1.0) + 1.0
        for w, idx in self.vocab.items():
            if idx >= 2:
                df = doc_freq.get(w, 0)
                self.idf[idx] = math.log((1.0 + n_docs) / (1.0 + df)) + 1.0
        # Normalize IDF to ~[0, 1] scale for stable gating
        self.idf_norm = self.idf / max(1e-6, float(self.idf.max()))

        # Deterministic PPMI-SVD embeddings strictly on sgd_fit (window=4) for DRMM & K-NRM init
        self.ppmi_embeddings = self._build_ppmi_svd(fit_turn_toks, window=4)

    def _build_ppmi_svd(self, sequences: list[list[str]], window: int = 4) -> np.ndarray:
        V = self.vocab_size
        cooc: Counter[tuple[int, int]] = Counter()
        word_cnt = np.zeros(V, dtype=np.float64)
        total_pairs = 0.0

        for seq in sequences:
            ids = [self.vocab.get(w, UNK_ID) for w in seq]
            n = len(ids)
            for i, wi in enumerate(ids):
                word_cnt[wi] += 1.0
                lo = max(0, i - window)
                hi = min(n, i + window + 1)
                for j in range(lo, hi):
                    if i == j:
                        continue
                    cooc[(wi, ids[j])] += 1
                    total_pairs += 1.0

        mat = lil_matrix((V, V), dtype=np.float32)
        total_w = float(word_cnt.sum()) + 1e-12
        for (i, j), cij in cooc.items():
            if i == PAD_ID or j == PAD_ID:
                continue
            p_ij = cij / max(1.0, total_pairs)
            p_i = word_cnt[i] / total_w
            p_j = word_cnt[j] / total_w
            pmi = math.log(max(1e-12, p_ij / max(1e-12, p_i * p_j)))
            if pmi > 0.0:
                mat[i, j] = float(pmi)

        U, S, _ = randomized_svd(mat.tocsr(), n_components=self.embed_dim, n_iter=7, random_state=self.seed)
        emb = (U * np.sqrt(np.maximum(S, 1e-8))[None, :]).astype(np.float32)
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        # Assign small deterministic unit vectors to any zero-norm non-PAD rows
        rng = np.random.default_rng(self.seed)
        zero_mask = (norms[:, 0] < 1e-8)
        zero_mask[PAD_ID] = False
        if zero_mask.any():
            rand_v = rng.standard_normal((int(zero_mask.sum()), self.embed_dim)).astype(np.float32)
            rand_v /= np.maximum(1e-8, np.linalg.norm(rand_v, axis=1, keepdims=True))
            emb[zero_mask] = rand_v
            norms = np.linalg.norm(emb, axis=1, keepdims=True)
        emb = emb / np.maximum(1e-8, norms)
        emb[PAD_ID] = 0.0
        return emb

    def encode_dataset(self, obs_rows: list[dict]) -> dict[str, np.ndarray]:
        """Pre-encode observable records into deterministic padded numpy arrays for all 12 architectures."""
        n = len(obs_rows)
        q_ids = np.zeros((n, MAX_Q_LEN), dtype=np.int64)
        q_mask = np.zeros((n, MAX_Q_LEN), dtype=np.float32)
        r_ids = np.zeros((n, MAX_R_LEN), dtype=np.int64)
        r_mask = np.zeros((n, MAX_R_LEN), dtype=np.float32)
        r_idf = np.zeros((n, MAX_R_LEN), dtype=np.float32)

        # Exact raw-token match matrix (OOV-safe): X_exact[b, i, j] = 1 iff q_tok[i] == r_tok[j]
        exact_qr = np.zeros((n, MAX_Q_LEN, MAX_R_LEN), dtype=np.float32)
        # Precomputed DRMM 11-bin log-count histogram per reply term against Q using frozen PPMI + OOV exact match
        drmm_hist = np.zeros((n, MAX_R_LEN, 11), dtype=np.float32)

        # Multi-turn history for SMN: last T=6 turns BEFORE final user reply
        u_ids = np.zeros((n, MAX_TURNS, MAX_U_LEN), dtype=np.int64)
        u_mask = np.zeros((n, MAX_TURNS, MAX_U_LEN), dtype=np.float32)
        u_turn_mask = np.zeros((n, MAX_TURNS), dtype=np.float32)

        # DUET distributed char-trigram bag-of-ngraphs per token (multi-hot normalized, G=512)
        # Store as sparse index list per token (up to 12 trigrams per token) for fast vectorized embedding bag
        max_ng = 12
        q_char_idx = np.zeros((n, MAX_Q_LEN, max_ng), dtype=np.int64)
        q_char_len = np.zeros((n, MAX_Q_LEN), dtype=np.float32)
        r_char_idx = np.zeros((n, MAX_R_LEN, max_ng), dtype=np.int64)
        r_char_len = np.zeros((n, MAX_R_LEN), dtype=np.float32)

        # fastText hashed word 1-3-gram indices (padded to fixed max length 192)
        max_ft = 192
        ft_ids = np.zeros((n, max_ft), dtype=np.int64)
        ft_mask = np.zeros((n, max_ft), dtype=np.float32)

        # Precompute bin edges for DRMM: 10 uniform bins in [-1.0, 1.0) plus bin 10 for exact match (>= 0.9999)
        bin_edges = np.linspace(-1.0, 1.0, 11, dtype=np.float32)  # 10 intervals

        ppmi = self.ppmi_embeddings

        for idx, rec in enumerate(obs_rows):
            obs = strip_to_observable(rec)
            q_toks = tokenize(obs["question"])[:MAX_Q_LEN]
            r_toks = tokenize(obs["reply"])[:MAX_R_LEN]
            if not q_toks:
                q_toks = ["<unk>"]
            if not r_toks:
                r_toks = ["<unk>"]

            q_wids = [self.vocab.get(w, UNK_ID) for w in q_toks]
            r_wids = [self.vocab.get(w, UNK_ID) for w in r_toks]

            lq, lr = len(q_wids), len(r_wids)
            q_ids[idx, :lq] = q_wids
            q_mask[idx, :lq] = 1.0
            r_ids[idx, :lr] = r_wids
            r_mask[idx, :lr] = 1.0
            r_idf[idx, :lr] = self.idf_norm[r_wids]

            # Exact OOV-safe raw token match matrix
            for i, qt in enumerate(q_toks):
                for j, rt in enumerate(r_toks):
                    if qt == rt:
                        exact_qr[idx, i, j] = 1.0

            # DRMM log-count histogram: for each reply term j against all question terms i
            q_emb = ppmi[q_wids]  # (lq, d), L2-normalized
            r_emb = ppmi[r_wids]  # (lr, d), L2-normalized
            sim_rq = r_emb @ q_emb.T  # (lr, lq)
            sim_rq = np.clip(sim_rq, -1.0, 0.999)
            # Pin exact raw string matches (including OOV tokens!) to exact-match bin 10
            exact_rq = exact_qr[idx, :lq, :lr].T  # (lr, lq)
            for j in range(lr):
                counts = np.zeros(11, dtype=np.float32)
                ex_mask = exact_rq[j] > 0.5
                counts[10] = float(ex_mask.sum())
                non_ex = sim_rq[j, ~ex_mask]
                if len(non_ex) > 0:
                    b_idx = np.clip(np.searchsorted(bin_edges, non_ex, side="right") - 1, 0, 9)
                    for b in b_idx:
                        counts[b] += 1.0
                drmm_hist[idx, j] = np.log1p(counts)

            # Multi-turn history (last T=6 turns prior to user reply; right-aligned so turn T-1 is always Q)
            prior_turns = obs["turns"][:-1] if len(obs["turns"]) >= 2 else [{"role": "assistant", "content": obs["question"]}]
            prior_turns = prior_turns[-MAX_TURNS:]
            offset = MAX_TURNS - len(prior_turns)
            for t_i, turn in enumerate(prior_turns):
                slot = offset + t_i
                u_toks = tokenize(turn["content"])[:MAX_U_LEN]
                if not u_toks:
                    u_toks = ["<unk>"]
                u_wids = [self.vocab.get(w, UNK_ID) for w in u_toks]
                lu = len(u_wids)
                u_ids[idx, slot, :lu] = u_wids
                u_mask[idx, slot, :lu] = 1.0
                u_turn_mask[idx, slot] = 1.0

            # DUET char-trigram buckets
            for i, qt in enumerate(q_toks):
                cb = char_trigram_buckets(qt)[:max_ng]
                q_char_idx[idx, i, : len(cb)] = cb
                q_char_len[idx, i] = float(len(cb))
            for j, rt in enumerate(r_toks):
                cb = char_trigram_buckets(rt)[:max_ng]
                r_char_idx[idx, j, : len(cb)] = cb
                r_char_len[idx, j] = float(len(cb))

            # fastText hashed word 1-3-grams
            f_ids = fasttext_feature_ids(q_toks, r_toks)[:max_ft]
            lf = len(f_ids)
            ft_ids[idx, :lf] = f_ids
            ft_mask[idx, :lf] = 1.0

        return {
            "q_ids": q_ids,
            "q_mask": q_mask,
            "r_ids": r_ids,
            "r_mask": r_mask,
            "r_idf": r_idf,
            "exact_qr": exact_qr,
            "drmm_hist": drmm_hist,
            "u_ids": u_ids,
            "u_mask": u_mask,
            "u_turn_mask": u_turn_mask,
            "q_char_idx": q_char_idx,
            "q_char_len": q_char_len,
            "r_char_idx": r_char_idx,
            "r_char_len": r_char_len,
            "ft_ids": ft_ids,
            "ft_mask": ft_mask,
        }
