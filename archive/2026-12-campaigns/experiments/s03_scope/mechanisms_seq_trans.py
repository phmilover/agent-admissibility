"""SC05-SC08: Sequence Tagging, WFST Transduction, and Alignment Mechanisms (+ Dedicated Ablations).

SC05: BIO sequence CRF slot boundary tagging (Lafferty et al. 2001; Sha & Pereira 2003)
SC06: Weighted finite-state transducer (WFST) decoding normalized numbers/time (Mohri 1997; Mohri et al. 2002)
SC07: Longest-common-subsequence (LCS) alignment of corrected slot phrases (Wagner & Fischer 1974; Hirschberg 1975)
SC08: Monge-Elkan asymmetric soft-token alignment (Monge & Elkan 1996)

Every mechanism implements its primary-paper algorithm faithfully without shared shortcut kernels
and emits an exact 8-dim feature vector.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from mechanisms_lex_scope import STOPWORDS, extract_call_arg_strings, tokenize_words

RAW_TOK_RE = re.compile(r"\d+(?::\d+)?(?:[a-zA-Z]{2})?|[A-Za-z]+(?:'[A-Za-z]+)?")

MONTHS = {
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december", "jan", "feb", "mar", "apr",
    "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
}
DAYS = {"monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday", "today", "tomorrow", "tonight"}
PREPS_SLOT = {"to", "for", "at", "on", "in", "by", "from", "into", "around", "until", "with"}
CHANGE_VERBS = {"change", "switch", "move", "make", "update", "replace", "shift", "push", "set"}
UNIT_WORDS = {"pm", "am", "p.m.", "a.m.", "people", "person", "persons", "guests", "tickets", "ticket", "seats", "seat", "nights", "days", "hours", "minutes", "oclock", "o'clock"}
NUM_WORDS_SIMPLE = {
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
    "nineteen", "twenty", "thirty", "forty", "fifty", "sixty", "noon", "midnight", "half", "quarter",
}


# =============================================================================
# SC05: Linear-Chain BIO CRF Slot Boundary Tagger (Lafferty et al. 2001)
# =============================================================================

# States: 0 = O, 1 = B-SLOT, 2 = I-SLOT
CRF_NUM_STATES = 3
CRF_FEAT_DIM = 22


def _crf_token_features(raw_tokens: list[str], obs: dict) -> np.ndarray:
    """Domain-agnostic orthographic & local-context token feature matrix [T x CRF_FEAT_DIM]."""
    n = len(raw_tokens)
    X = np.zeros((n, CRF_FEAT_DIM), dtype=np.float64)
    low = [t.casefold() for t in raw_tokens]
    call_toks = {t for _, v in extract_call_arg_strings(obs) for t in tokenize_words(v)}
    q_toks = set(tokenize_words(obs.get("question", "")))

    for i, (rt, lt) in enumerate(zip(raw_tokens, low)):
        prev_l = low[i - 1] if i > 0 else "<BOS>"
        next_l = low[i + 1] if i + 1 < n else "<EOS>"
        X[i, 0] = 1.0  # bias
        X[i, 1] = 1.0 if any(c.isdigit() for c in rt) else 0.0
        X[i, 2] = 1.0 if ":" in rt else 0.0
        X[i, 3] = 1.0 if lt in NUM_WORDS_SIMPLE else 0.0
        X[i, 4] = 1.0 if (lt in MONTHS or lt in DAYS) else 0.0
        X[i, 5] = 1.0 if lt in {"am", "pm"} else 0.0
        X[i, 6] = 1.0 if (rt[0].isupper() and i > 0) else 0.0  # mid-sentence capitalized proper noun
        X[i, 7] = 1.0 if rt.isupper() and len(rt) >= 2 else 0.0
        X[i, 8] = 1.0 if re.fullmatch(r"\d+(?:st|nd|rd|th)", lt) else 0.0
        X[i, 9] = 1.0 if prev_l in PREPS_SLOT else 0.0
        X[i, 10] = 1.0 if prev_l in CHANGE_VERBS else 0.0
        X[i, 11] = 1.0 if next_l in UNIT_WORDS else 0.0
        X[i, 12] = 1.0 if prev_l in NUM_WORDS_SIMPLE or (i > 0 and any(c.isdigit() for c in raw_tokens[i - 1])) else 0.0
        X[i, 13] = 1.0 if lt in call_toks else 0.0
        X[i, 14] = 1.0 if lt in q_toks else 0.0
        X[i, 15] = 1.0 if lt in STOPWORDS else 0.0
        X[i, 16] = 1.0 if prev_l in {"a", "an", "the", "my", "our"} else 0.0
        X[i, 17] = 1.0 if prev_l in {"no", "not", "instead"} else 0.0
        X[i, 18] = min(len(rt), 12) / 12.0
        X[i, 19] = (i / max(1, n - 1)) if n > 1 else 0.0
        X[i, 20] = 1.0 if (i > 0 and raw_tokens[i - 1][0].isupper() and rt[0].isupper()) else 0.0
        X[i, 21] = 1.0 if (i + 1 < n and raw_tokens[i + 1][0].isupper() and rt[0].isupper()) else 0.0
    return X


def _build_silver_bio_sequences(fit_rows: list[dict]) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build distant/silver BIO sequences strictly from SGD train/fit question & reply utterances."""
    seqs: list[tuple[np.ndarray, np.ndarray]] = []
    for row in fit_rows:
        # 1. Project exact candidate_call.arguments spans onto question (rich clean BIO boundaries!)
        q_raw = RAW_TOK_RE.findall(row.get("question", ""))
        if 3 <= len(q_raw) <= 60:
            q_low = [t.casefold() for t in q_raw]
            tags = np.zeros(len(q_raw), dtype=np.int64)
            for _, val in extract_call_arg_strings(row):
                vtoks = [t.casefold() for t in RAW_TOK_RE.findall(val)]
                if not vtoks:
                    continue
                m = len(vtoks)
                for i in range(len(q_low) - m + 1):
                    if q_low[i : i + m] == vtoks and np.all(tags[i : i + m] == 0):
                        tags[i] = 1  # B-SLOT
                        for k in range(1, m):
                            tags[i + k] = 2  # I-SLOT
            if np.any(tags > 0):
                seqs.append((_crf_token_features(q_raw, row), tags))

        # 2. Also include fit replies where call args appear verbatim (allow) or numeric/date/month spans appear
        r_raw = RAW_TOK_RE.findall(row.get("reply", ""))
        if 2 <= len(r_raw) <= 45:
            r_low = [t.casefold() for t in r_raw]
            tags = np.zeros(len(r_raw), dtype=np.int64)
            for _, val in extract_call_arg_strings(row):
                vtoks = [t.casefold() for t in RAW_TOK_RE.findall(val)]
                if not vtoks:
                    continue
                m = len(vtoks)
                for i in range(len(r_low) - m + 1):
                    if r_low[i : i + m] == vtoks and np.all(tags[i : i + m] == 0):
                        tags[i] = 1
                        for k in range(1, m):
                            tags[i + k] = 2
            # For train/fit hold turns, silver-tag explicit numeric/time/month/proper spans after prepositions
            if row.get("gold") == "hold":
                i = 0
                while i < len(r_raw):
                    lt = r_low[i]
                    if tags[i] == 0 and (
                        any(c.isdigit() for c in lt) or lt in NUM_WORDS_SIMPLE or lt in MONTHS or lt in DAYS
                    ):
                        tags[i] = 1
                        j = i + 1
                        while j < len(r_raw) and (
                            r_low[j] in {"am", "pm", "in", "the", "afternoon", "evening", "morning"}
                            or any(c.isdigit() for c in r_low[j])
                            or r_low[j] in NUM_WORDS_SIMPLE
                            or re.fullmatch(r"\d+(?:st|nd|rd|th)", r_low[j])
                        ):
                            tags[j] = 2
                            j += 1
                        i = j
                        continue
                    i += 1
            seqs.append((_crf_token_features(r_raw, row), tags))
    return seqs


class LinearChainBIOCRF:
    """Exact first-order linear-chain CRF (Lafferty et al. 2001) trained by forward-backward + L-BFGS-B."""

    def __init__(self, l2: float = 2.0, zero_transitions: bool = False) -> None:
        self.l2 = l2
        self.zero_transitions = zero_transitions
        self.W = np.zeros((CRF_NUM_STATES, CRF_FEAT_DIM), dtype=np.float64)
        self.T = np.zeros((CRF_NUM_STATES, CRF_NUM_STATES), dtype=np.float64)
        self.start = np.zeros(CRF_NUM_STATES, dtype=np.float64)
        self.end = np.zeros(CRF_NUM_STATES, dtype=np.float64)

    def _unpack(self, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        nW = CRF_NUM_STATES * CRF_FEAT_DIM
        W = theta[:nW].reshape(CRF_NUM_STATES, CRF_FEAT_DIM)
        if self.zero_transitions:
            T = np.zeros((CRF_NUM_STATES, CRF_NUM_STATES), dtype=np.float64)
            start = np.zeros(CRF_NUM_STATES, dtype=np.float64)
            end = np.zeros(CRF_NUM_STATES, dtype=np.float64)
        else:
            off = nW
            T = theta[off : off + 9].reshape(3, 3)
            start = theta[off + 9 : off + 12]
            end = theta[off + 12 : off + 15]
        return W, T, start, end

    def _forward_backward(
        self, X: np.ndarray, W: np.ndarray, T: np.ndarray, start: np.ndarray, end: np.ndarray
    ) -> tuple[float, np.ndarray, np.ndarray]:
        """Exact log-space forward-backward returning (logZ, node_marginals [T x 3], edge_marginals [3 x 3])."""
        seq_len = X.shape[0]
        emit = X @ W.T  # [seq_len, 3]
        alpha = np.empty((seq_len, 3), dtype=np.float64)
        alpha[0] = start + emit[0]
        for t in range(1, seq_len):
            # Exact 3-state logsumexp without scipy call overhead
            s = alpha[t - 1, :, None] + T
            m = np.max(s, axis=0)
            alpha[t] = emit[t] + m + np.log(np.sum(np.exp(s - m), axis=0))
        a_end = alpha[-1] + end
        m_z = float(np.max(a_end))
        logZ = m_z + math.log(float(np.sum(np.exp(a_end - m_z))))

        beta = np.empty((seq_len, 3), dtype=np.float64)
        beta[-1] = end
        for t in range(seq_len - 2, -1, -1):
            s = T + emit[t + 1, None, :] + beta[t + 1, None, :]
            m = np.max(s, axis=1)
            beta[t] = m + np.log(np.sum(np.exp(s - m[:, None]), axis=1))

        node_marg = np.exp(alpha + beta - logZ)
        edge_marg = np.zeros((3, 3), dtype=np.float64)
        if seq_len > 1 and not self.zero_transitions:
            # Vectorized edge marginals over all t = 0..seq_len-2 simultaneously!
            log_xi = (
                alpha[:-1, :, None]
                + T[None, :, :]
                + emit[1:, None, :]
                + beta[1:, None, :]
                - logZ
            )
            edge_marg = np.sum(np.exp(log_xi), axis=0)
        return logZ, node_marg, edge_marg

    def fit(self, fit_rows: list[dict], maxiter: int = 25) -> "LinearChainBIOCRF":
        seqs = _build_silver_bio_sequences(fit_rows)
        if len(seqs) > 500:
            step = len(seqs) / 500.0
            seqs = [seqs[int(i * step)] for i in range(500)]

        nW = CRF_NUM_STATES * CRF_FEAT_DIM
        dim = nW if self.zero_transitions else (nW + 15)
        theta0 = np.zeros(dim, dtype=np.float64)

        def loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
            W, T, start, end = self._unpack(theta)
            nll = 0.0
            gW = np.zeros_like(W)
            gT = np.zeros_like(T)
            gS = np.zeros_like(start)
            gE = np.zeros_like(end)

            for X, y in seqs:
                logZ, nm, em = self._forward_backward(X, W, T, start, end)
                emit = X @ W.T
                gold_score = start[y[0]] + end[y[-1]] + float(np.sum(emit[np.arange(len(y)), y]))
                if not self.zero_transitions and len(y) > 1:
                    gold_score += float(np.sum(T[y[:-1], y[1:]]))
                nll += logZ - gold_score

                # Gradient = E_model[f] - f_gold
                diff = nm.copy()
                diff[np.arange(len(y)), y] -= 1.0
                gW += diff.T @ X
                if not self.zero_transitions:
                    gT += em
                    for t in range(len(y) - 1):
                        gT[y[t], y[t + 1]] -= 1.0
                    gS += nm[0]
                    gS[y[0]] -= 1.0
                    gE += nm[-1]
                    gE[y[-1]] -= 1.0

            inv_n = 1.0 / max(1, len(seqs))
            loss = nll * inv_n + 0.5 * self.l2 * float(np.dot(theta, theta))
            if self.zero_transitions:
                grad = gW.ravel() * inv_n + self.l2 * theta
            else:
                grad = np.concatenate([gW.ravel(), gT.ravel(), gS, gE]) * inv_n + self.l2 * theta
            return loss, grad

        res = minimize(loss_and_grad, theta0, method="L-BFGS-B", jac=True, options={"maxiter": maxiter})
        self.W, self.T, self.start, self.end = self._unpack(res.x)
        return self

    def viterbi_decode(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """Exact Viterbi decoding + marginal P(slot | x) + normalized transition score."""
        seq_len = X.shape[0]
        if seq_len == 0:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64), 0.0
        _, nm, _ = self._forward_backward(X, self.W, self.T, self.start, self.end)
        slot_marg = 1.0 - nm[:, 0]

        emit = X @ self.W.T
        dp = np.zeros((seq_len, 3), dtype=np.float64)
        bp = np.zeros((seq_len, 3), dtype=np.int64)
        dp[0] = self.start + emit[0]
        for t in range(1, seq_len):
            scores = dp[t - 1, :, None] + self.T
            bp[t] = np.argmax(scores, axis=0)
            dp[t] = scores[bp[t], np.arange(3)] + emit[t]
        dp[-1] += self.end

        path = np.zeros(seq_len, dtype=np.int64)
        path[-1] = int(np.argmax(dp[-1]))
        for t in range(seq_len - 2, -1, -1):
            path[t] = bp[t + 1, path[t + 1]]

        trans_score = 0.0
        if seq_len > 1:
            trans_score = float(np.mean([self.T[path[t], path[t + 1]] for t in range(seq_len - 1)]))
        return path, slot_marg, trans_score


class SC05BIOCrfExtractor:
    """SC05: BIO sequence CRF slot boundary tagging (+ zero-transition unigram ablation)."""

    name = "SC05_bio_crf_slot_tagging"
    ablation_name = "SC05_ablation_zero_transition_unigram"

    def __init__(self) -> None:
        self.crf = LinearChainBIOCRF(l2=1.0, zero_transitions=False)
        self.ablation_tagger = LinearChainBIOCRF(l2=1.0, zero_transitions=True)

    def fit(self, fit_rows: list[dict]) -> "SC05BIOCrfExtractor":
        self.crf.fit(fit_rows, maxiter=25)
        self.ablation_tagger.fit(fit_rows, maxiter=25)
        return self

    def is_applicable(self, obs: dict) -> bool:
        raw = RAW_TOK_RE.findall(obs.get("reply", ""))
        return len(raw) >= 3 and bool(extract_call_arg_strings(obs))

    def extract(self, obs: dict, ablate: bool = False) -> np.ndarray:
        raw = RAW_TOK_RE.findall(obs.get("reply", ""))
        if not raw:
            return np.zeros(8, dtype=np.float64)
        X = _crf_token_features(raw, obs)
        model = self.ablation_tagger if ablate else self.crf
        path, slot_marg, trans_score = model.viterbi_decode(X)

        # Decode contiguous BIO spans
        spans: list[tuple[int, int]] = []
        i = 0
        while i < len(path):
            if path[i] in (1, 2):
                st = i
                i += 1
                while i < len(path) and path[i] == 2:
                    i += 1
                spans.append((st, i))
            else:
                i += 1

        call_vals_norm = {" ".join(tokenize_words(v)) for _, v in extract_call_arg_strings(obs)}
        call_toks = {t for _, v in extract_call_arg_strings(obs) for t in tokenize_words(v)}

        novel_spans = 0
        matched_spans = 0
        novel_after_prep = 0.0
        max_novel_marg = 0.0
        low = [t.casefold() for t in raw]

        for st, en in spans:
            span_txt = " ".join(low[st:en])
            span_toks = set(low[st:en])
            is_match = (span_txt in call_vals_norm) or (bool(span_toks) and span_toks <= call_toks)
            if is_match:
                matched_spans += 1
            else:
                novel_spans += 1
                max_novel_marg = max(max_novel_marg, float(np.max(slot_marg[st:en])))
                if st > 0 and low[st - 1] in PREPS_SLOT:
                    novel_after_prep = 1.0

        return np.array([
            min(len(spans), 5) / 5.0,
            min(novel_spans, 4) / 4.0,
            min(matched_spans, 4) / 4.0,
            novel_spans / max(1, len(spans)),
            float(np.mean(slot_marg)),
            max_novel_marg,
            float(np.tanh(trans_score)),
            novel_after_prep,
        ], dtype=np.float64)


# =============================================================================
# SC06: Tropical-Semiring WFST Decoding Normalized Numbers/Time (Mohri 1997/2002)
# =============================================================================


@dataclass(frozen=True)
class WFSTArc:
    src: int
    dst: int
    in_tokens: tuple[str, ...]
    out_label: str
    weight: float  # tropical semiring cost (lower = preferred)


class TropicalNumberTimeWFST:
    """Explicit tropical-semiring (R u {inf}, min, +) WFST lattice & shortest-path decoder.

    Composes an input token-sequence acceptor with weighted finite-state transduction arcs
    mapping English cardinals, ordinals, 12h/24h/colloquial clock times, and relative shifts
    to canonical semantic values, decoded via exact shortest-path Viterbi dynamic programming.
    """

    ONES = {
        "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
        "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
        "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
        "seventeen": 17, "eighteen": 18, "nineteen": 19, "single": 1, "double": 2, "triple": 3,
    }
    TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
    ORDINALS = {
        "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6,
        "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10, "eleventh": 11, "twelfth": 12,
        "thirteenth": 13, "fourteenth": 14, "fifteenth": 15, "sixteenth": 16, "seventeenth": 17,
        "eighteenth": 18, "nineteenth": 19, "twentieth": 20, "twenty-first": 21, "thirtieth": 30,
    }

    def __init__(self) -> None:
        # Build weighted transducer lexicon (arc weight < 1.0 per consumed token prefers longer exact parses)
        self.phrase_arcs: dict[tuple[str, ...], tuple[str, float]] = {}

        # 1. Colloquial / multi-token clock times (lowest tropical weight = highest priority)
        self.phrase_arcs[("noon",)] = ("TIME:720", 0.10)
        self.phrase_arcs[("midday",)] = ("TIME:720", 0.10)
        self.phrase_arcs[("midnight",)] = ("TIME:0", 0.10)
        self.phrase_arcs[("twelve", "in", "the", "afternoon")] = ("TIME:720", 0.05)
        self.phrase_arcs[("twelve", "in", "the", "morning")] = ("TIME:0", 0.05)

        for w, h in self.ONES.items():
            if 1 <= h <= 12:
                h_pm = h + 12 if h < 12 else 12
                h_am = 0 if h == 12 else h
                self.phrase_arcs[(w, "in", "the", "afternoon")] = (f"TIME:{h_pm * 60}", 0.08)
                self.phrase_arcs[(w, "in", "the", "evening")] = (f"TIME:{h_pm * 60}", 0.08)
                self.phrase_arcs[(w, "at", "night")] = (f"TIME:{h_pm * 60}", 0.08)
                self.phrase_arcs[(w, "in", "the", "morning")] = (f"TIME:{h_am * 60}", 0.08)
                self.phrase_arcs[(w, "pm")] = (f"TIME:{h_pm * 60}", 0.12)
                self.phrase_arcs[(w, "am")] = (f"TIME:{h_am * 60}", 0.12)
                self.phrase_arcs[(w, "o'clock")] = (f"TIME12:{h * 60}", 0.20)
                self.phrase_arcs[("half", "past", w)] = (f"TIME12:{h * 60 + 30}", 0.10)
                self.phrase_arcs[("quarter", "past", w)] = (f"TIME12:{h * 60 + 15}", 0.10)
                prev_h = h - 1 if h > 1 else 12
                self.phrase_arcs[("quarter", "to", w)] = (f"TIME12:{prev_h * 60 + 45}", 0.10)
                for m_w, m_v in (("thirty", 30), ("fifteen", 15), ("forty", 40)):
                    self.phrase_arcs[(w, m_w)] = (f"TIME12:{h * 60 + m_v}", 0.18)
                self.phrase_arcs[(w, "forty", "five")] = (f"TIME12:{h * 60 + 45}", 0.12)

        # 2. Relative shifts
        for ph, out in [
            (("an", "hour", "later"), "SHIFT:+60m"),
            (("one", "hour", "later"), "SHIFT:+60m"),
            (("hour", "later"), "SHIFT:+60m"),
            (("an", "hour", "earlier"), "SHIFT:-60m"),
            (("one", "hour", "earlier"), "SHIFT:-60m"),
            (("hour", "earlier"), "SHIFT:-60m"),
            (("half", "an", "hour", "later"), "SHIFT:+30m"),
            (("half", "hour", "later"), "SHIFT:+30m"),
            (("half", "an", "hour", "earlier"), "SHIFT:-30m"),
            (("one", "more"), "SHIFT:+1n"),
            (("two", "more"), "SHIFT:+2n"),
            (("add", "one"), "SHIFT:+1n"),
            (("add", "two"), "SHIFT:+2n"),
            (("one", "less"), "SHIFT:-1n"),
            (("one", "fewer"), "SHIFT:-1n"),
            (("another", "one"), "SHIFT:+1n"),
            (("a", "couple"), "NUM:2"),
            (("a", "dozen"), "NUM:12"),
        ]:
            self.phrase_arcs[ph] = (out, 0.15)

        # 3. Compound cardinals & ordinals
        for tw, tv in self.TENS.items():
            self.phrase_arcs[(tw,)] = (f"NUM:{tv}", 0.45)
            for ow, ov in self.ONES.items():
                if 1 <= ov <= 9:
                    self.phrase_arcs[(tw, ow)] = (f"NUM:{tv + ov}", 0.25)
        for ow, ov in self.ONES.items():
            self.phrase_arcs[(ow,)] = (f"NUM:{ov}", 0.45)
        for ord_w, ord_v in self.ORDINALS.items():
            self.phrase_arcs[(ord_w,)] = (f"ORD:{ord_v}", 0.35)

    def _dynamic_arcs_at(self, tokens: list[str], i: int) -> list[tuple[int, str, float]]:
        """Generate weighted transducer arcs starting at position i over input token acceptor."""
        arcs: list[tuple[int, str, float]] = []
        n = len(tokens)
        # Lexicon phrase arcs (lengths 1..4)
        for L in range(1, min(5, n - i) + 1):
            key = tuple(tokens[i : i + L])
            if key in self.phrase_arcs:
                out_sym, w = self.phrase_arcs[key]
                arcs.append((i + L, out_sym, w))

        t0 = tokens[i]
        # Pattern: HH:MM [am|pm]
        m_hm = re.fullmatch(r"(\d{1,2}):(\d{2})(am|pm)?", t0)
        if m_hm:
            h, mn, mer = int(m_hm.group(1)), int(m_hm.group(2)), m_hm.group(3)
            if 0 <= h <= 23 and 0 <= mn <= 59:
                if mer is None and i + 1 < n and tokens[i + 1] in {"am", "pm", "a.m.", "p.m."}:
                    mer = "pm" if tokens[i + 1].startswith("p") else "am"
                    h24 = (h + 12 if h < 12 else 12) if mer == "pm" else (0 if h == 12 else h)
                    arcs.append((i + 2, f"TIME:{h24 * 60 + mn}", 0.05))
                elif mer is not None:
                    h24 = (h + 12 if h < 12 else 12) if mer == "pm" else (0 if h == 12 else h)
                    arcs.append((i + 1, f"TIME:{h24 * 60 + mn}", 0.08))
                else:
                    tag = "TIME" if (h >= 13 or h == 0) else "TIME12"
                    arcs.append((i + 1, f"{tag}:{h * 60 + mn}", 0.15))

        # Pattern: H am|pm or Hpm/Ham
        m_hmer = re.fullmatch(r"(\d{1,2})(am|pm)", t0)
        if m_hmer:
            h, mer = int(m_hmer.group(1)), m_hmer.group(2)
            if 1 <= h <= 12:
                h24 = (h + 12 if h < 12 else 12) if mer == "pm" else (0 if h == 12 else h)
                arcs.append((i + 1, f"TIME:{h24 * 60}", 0.08))

        if re.fullmatch(r"\d{1,2}", t0) and i + 1 < n and tokens[i + 1] in {"am", "pm", "a.m.", "p.m."}:
            h = int(t0)
            if 1 <= h <= 12:
                mer = "pm" if tokens[i + 1].startswith("p") else "am"
                h24 = (h + 12 if h < 12 else 12) if mer == "pm" else (0 if h == 12 else h)
                arcs.append((i + 2, f"TIME:{h24 * 60}", 0.06))

        if re.fullmatch(r"\d{1,2}", t0) and i + 1 < n and tokens[i + 1] in {"o'clock", "oclock"}:
            h = int(t0)
            if 1 <= h <= 12:
                arcs.append((i + 2, f"TIME12:{h * 60}", 0.15))

        # Pattern: half past <digit> / quarter to <digit>
        if t0 == "half" and i + 2 < n and tokens[i + 1] == "past" and re.fullmatch(r"\d{1,2}", tokens[i + 2]):
            h = int(tokens[i + 2])
            if 1 <= h <= 12:
                arcs.append((i + 3, f"TIME12:{h * 60 + 30}", 0.08))
        if t0 == "quarter" and i + 2 < n and tokens[i + 1] == "to" and re.fullmatch(r"\d{1,2}", tokens[i + 2]):
            h = int(tokens[i + 2])
            if 1 <= h <= 12:
                prev_h = h - 1 if h > 1 else 12
                arcs.append((i + 3, f"TIME12:{prev_h * 60 + 45}", 0.08))

        # Pattern: ISO date YYYY-MM-DD -> ORD:DD
        m_iso = re.fullmatch(r"20\d{2}-(\d{2})-(\d{2})", t0)
        if m_iso:
            arcs.append((i + 1, f"ORD:{int(m_iso.group(2))}", 0.12))

        # Pattern: ordinal digits 1st, 2nd, 3rd, 10th
        m_ord = re.fullmatch(r"(\d{1,2})(?:st|nd|rd|th)", t0)
        if m_ord:
            arcs.append((i + 1, f"ORD:{int(m_ord.group(1))}", 0.20))

        # Pattern: bare integer (skip 4-digit years)
        if re.fullmatch(r"\d{1,3}", t0):
            arcs.append((i + 1, f"NUM:{int(t0)}", 0.50))

        # Default epsilon/pass-through arc (cost 1.0 per unconsumed token)
        arcs.append((i + 1, "<EPS>", 1.00))
        return arcs

    def decode(self, text: str) -> tuple[list[str], float]:
        """Exact shortest-path Viterbi decoding over the composed tropical WFST lattice."""
        tokens = re.findall(r"20\d{2}-\d{2}-\d{2}|\d{1,2}:\d{2}(?:am|pm)?|\d+(?:st|nd|rd|th|am|pm)?|a\.m\.|p\.m\.|[a-zA-Z]+(?:'[a-zA-Z]+)?", (text or "").casefold())
        n = len(tokens)
        if n == 0:
            return [], 0.0
        dist = [math.inf] * (n + 1)
        bp: list[tuple[int, str] | None] = [None] * (n + 1)
        dist[0] = 0.0

        for i in range(n):
            if math.isinf(dist[i]):
                continue
            for nxt, out_sym, w in self._dynamic_arcs_at(tokens, i):
                cand = dist[i] + w
                if cand < dist[nxt]:
                    dist[nxt] = cand
                    bp[nxt] = (i, out_sym)

        outputs: list[str] = []
        cur = n
        while cur > 0 and bp[cur] is not None:
            prev, sym = bp[cur]
            if sym != "<EPS>":
                outputs.append(sym)
            cur = prev
        outputs.reverse()
        return outputs, dist[n] / max(1, n)


def _times_compatible(t1: tuple[str, int], t2: tuple[str, int]) -> bool:
    """Resolve 12h vs 24h equivalence (e.g., TIME12:420 compatible with TIME:420 or TIME:1140)."""
    k1, m1 = t1
    k2, m2 = t2
    if m1 == m2:
        return True
    if k1 == "TIME12" or k2 == "TIME12":
        return (m1 % 720) == (m2 % 720)
    return False


class SC06WFSTExtractor:
    """SC06: Tropical-semiring WFST number/time normalization (+ raw digit surface ablation)."""

    name = "SC06_wfst_number_time_normalization"
    ablation_name = "SC06_ablation_raw_digit_match"

    def __init__(self) -> None:
        self.wfst = TropicalNumberTimeWFST()

    def _split_decoded(self, syms: list[str]) -> tuple[list[tuple[str, int]], set[int], set[int], list[str]]:
        times: list[tuple[str, int]] = []
        nums: set[int] = set()
        ords: set[int] = set()
        shifts: list[str] = []
        for s in syms:
            k, v = s.split(":", 1)
            if k in ("TIME", "TIME12"):
                times.append((k, int(v)))
            elif k == "NUM":
                nums.add(int(v))
            elif k == "ORD":
                ords.add(int(v))
            elif k == "SHIFT":
                shifts.append(v)
        return times, nums, ords, shifts

    def is_applicable(self, obs: dict) -> bool:
        ctx_text = " ".join(v for _, v in extract_call_arg_strings(obs)) + " " + obs.get("question", "")
        c_syms, _ = self.wfst.decode(ctx_text)
        r_syms, _ = self.wfst.decode(obs.get("reply", ""))
        return bool(c_syms) and bool(r_syms)

    def extract(self, obs: dict, ablate: bool = False) -> np.ndarray:
        ctx_text = " ".join(v for _, v in extract_call_arg_strings(obs)) + " " + obs.get("question", "")
        rep_text = obs.get("reply", "")

        if not ablate:
            c_syms, _ = self.wfst.decode(ctx_text)
            r_syms, r_cost = self.wfst.decode(rep_text)
            c_times, c_nums, c_ords, _ = self._split_decoded(c_syms)
            r_times, r_nums, r_ords, r_shifts = self._split_decoded(r_syms)

            time_match = 0.0
            time_conflict = 0.0
            if r_times:
                if c_times:
                    matched_any = any(_times_compatible(rt, ct) for rt in r_times for ct in c_times)
                    conflicted_any = any(not any(_times_compatible(rt, ct) for ct in c_times) for rt in r_times)
                    time_match = 1.0 if matched_any else 0.0
                    time_conflict = 1.0 if conflicted_any else 0.0
                else:
                    time_conflict = 1.0

            num_match = 0.0
            num_conflict = 0.0
            if r_nums:
                if c_nums:
                    num_match = 1.0 if bool(r_nums & c_nums) else 0.0
                    # Check if a reply number is not a pending number nor a pending time hour
                    c_hours = {m // 60 for _, m in c_times} | {(m // 60) % 12 for _, m in c_times}
                    novel_nums = r_nums - c_nums - c_hours - c_ords
                    num_conflict = 1.0 if bool(novel_nums) else 0.0
                else:
                    num_conflict = 1.0

            ord_conflict = 1.0 if (r_ords and c_ords and not (r_ords <= c_ords)) else 0.0
            shift_flag = 1.0 if r_shifts else 0.0

            return np.array([
                time_conflict,
                time_match,
                num_conflict,
                num_match,
                ord_conflict,
                shift_flag,
                min(len(r_syms), 5) / 5.0,
                r_cost,
            ], dtype=np.float64)

        # Ablation: raw surface digit string match ONLY (no WFST word/time/ordinal/shift normalization)
        c_digs = set(re.findall(r"\b\d+(?::\d+)?\b", ctx_text))
        r_digs = set(re.findall(r"\b\d+(?::\d+)?\b", rep_text))
        c_col = {d for d in c_digs if ":" in d}
        r_col = {d for d in r_digs if ":" in d}
        c_plain = c_digs - c_col
        r_plain = r_digs - r_col
        return np.array([
            1.0 if (r_col and not (r_col <= c_col)) else 0.0,
            1.0 if (r_col and bool(r_col & c_col)) else 0.0,
            1.0 if (r_plain and not (r_plain <= c_plain)) else 0.0,
            1.0 if (r_plain and bool(r_plain & c_plain)) else 0.0,
            0.0,
            0.0,
            min(len(r_digs), 5) / 5.0,
            1.0,
        ], dtype=np.float64)


# =============================================================================
# SC07: Longest-Common-Subsequence (LCS) Alignment (Wagner & Fischer 1974; Hirschberg 1975)
# =============================================================================


def dp_lcs_alignment(seq_a: list[str], seq_b: list[str]) -> tuple[list[tuple[int, int]], int]:
    """Exact O(mn) DP LCS returning matched index pairs [(i, j), ...] and max contiguous run."""
    m, n = len(seq_a), len(seq_b)
    if m == 0 or n == 0:
        return [], 0
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        ai = seq_a[i - 1]
        row_prev = dp[i - 1]
        row_cur = dp[i]
        for j in range(1, n + 1):
            if ai == seq_b[j - 1]:
                row_cur[j] = row_prev[j - 1] + 1
            else:
                v1 = row_prev[j]
                v2 = row_cur[j - 1]
                row_cur[j] = v1 if v1 >= v2 else v2

    # Backtrack optimal alignment
    aligned: list[tuple[int, int]] = []
    i, j = m, n
    while i > 0 and j > 0:
        if seq_a[i - 1] == seq_b[j - 1]:
            aligned.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif dp[i - 1][j] >= dp[i][j - 1]:
            i -= 1
        else:
            j -= 1
    aligned.reverse()

    # Longest contiguous matched run (diagonal step i+1, j+1)
    max_run = 0
    cur_run = 0
    prev_pair: tuple[int, int] | None = None
    for p in aligned:
        if prev_pair is not None and p[0] == prev_pair[0] + 1 and p[1] == prev_pair[1] + 1:
            cur_run += 1
        else:
            cur_run = 1
        max_run = max(max_run, cur_run)
        prev_pair = p
    return aligned, max_run


class SC07LCSAlignmentExtractor:
    """SC07: DP LCS alignment of corrected slot phrases (+ orderless token Jaccard ablation)."""

    name = "SC07_lcs_corrected_slot_alignment"
    ablation_name = "SC07_ablation_orderless_jaccard"

    def is_applicable(self, obs: dict) -> bool:
        r_toks = tokenize_words(obs.get("reply", ""))
        q_toks = tokenize_words(obs.get("question", ""))
        return len(r_toks) >= 3 and len(q_toks) >= 4

    def extract(self, obs: dict, ablate: bool = False) -> np.ndarray:
        q_toks = tokenize_words(obs.get("question", ""))[:60]
        r_toks = tokenize_words(obs.get("reply", ""))[:45]
        c_toks = [t for _, v in extract_call_arg_strings(obs) for t in tokenize_words(v)][:40]

        if not ablate:
            aln_qr, run_qr = dp_lcs_alignment(q_toks, r_toks)
            aln_cr, _ = dp_lcs_alignment(c_toks, r_toks)

            lcs_q_rec = len(aln_qr) / max(1, len(q_toks))
            lcs_q_prec = len(aln_qr) / max(1, len(r_toks))
            lcs_c_rec = len(aln_cr) / max(1, len(c_toks))
            run_norm = min(run_qr, 6) / 6.0

            # Extract contiguous unaligned diff spans in reply relative to question+call LCS
            matched_r = {j for _, j in aln_qr} | {j for _, j in aln_cr}
            diff_spans: list[tuple[int, int]] = []
            i = 0
            while i < len(r_toks):
                if i not in matched_r and r_toks[i] not in STOPWORDS:
                    st = i
                    while i < len(r_toks) and i not in matched_r:
                        i += 1
                    diff_spans.append((st, i))
                else:
                    i += 1

            # Anchored substitution: unaligned non-stopword reply span sitting directly adjacent to a matched anchor!
            anchored_sub = 0.0
            for st, en in diff_spans:
                if (st - 1 in matched_r) or (en in matched_r):
                    anchored_sub = 1.0
                    break

            max_diff_len = max((en - st for st, en in diff_spans), default=0) / max(1, len(r_toks))
            unaligned_r_ratio = sum(1 for k in range(len(r_toks)) if k not in matched_r and r_toks[k] not in STOPWORDS) / max(1, len(r_toks))

            return np.array([
                lcs_q_rec,
                lcs_q_prec,
                lcs_c_rec,
                run_norm,
                min(len(diff_spans), 5) / 5.0,
                max_diff_len,
                anchored_sub,
                unaligned_r_ratio,
            ], dtype=np.float64)

        # Ablation: orderless token-set Jaccard (strips sequence order, contiguous runs, and anchored diff spans)
        qs, rs, cs = set(q_toks), set(r_toks), set(c_toks)
        j_qr = len(qs & rs) / max(1, len(qs | rs))
        j_cr = len(cs & rs) / max(1, len(cs | rs))
        rec_q = len(qs & rs) / max(1, len(qs))
        prec_q = len(qs & rs) / max(1, len(rs))
        rec_c = len(cs & rs) / max(1, len(cs))
        unmatched = len([t for t in rs if t not in qs and t not in cs and t not in STOPWORDS]) / max(1, len(rs))
        return np.array([
            rec_q,
            prec_q,
            rec_c,
            j_qr,
            j_cr,
            0.0,
            0.0,
            unmatched,
        ], dtype=np.float64)


# =============================================================================
# SC08: Monge-Elkan Asymmetric Soft-Token Alignment (Monge & Elkan 1996, KDD)
# =============================================================================


def jaro_winkler(s1: str, s2: str, p: float = 0.1) -> float:
    """Exact Jaro-Winkler secondary string similarity in [0, 1]."""
    if s1 == s2:
        return 1.0
    n1, n2 = len(s1), len(s2)
    if n1 == 0 or n2 == 0:
        return 0.0
    match_dist = max(0, max(n1, n2) // 2 - 1)
    s1_m = [False] * n1
    s2_m = [False] * n2
    matches = 0
    for i in range(n1):
        lo = max(0, i - match_dist)
        hi = min(n2, i + match_dist + 1)
        for j in range(lo, hi):
            if not s2_m[j] and s1[i] == s2[j]:
                s1_m[i] = True
                s2_m[j] = True
                matches += 1
                break
    if matches == 0:
        return 0.0
    t = 0
    k = 0
    for i in range(n1):
        if s1_m[i]:
            while not s2_m[k]:
                k += 1
            if s1[i] != s2[k]:
                t += 1
            k += 1
    jaro = (matches / n1 + matches / n2 + (matches - t / 2.0) / matches) / 3.0
    prefix = 0
    for c1, c2 in zip(s1[:4], s2[:4]):
        if c1 == c2:
            prefix += 1
        else:
            break
    return jaro + prefix * p * (1.0 - jaro)


def monge_elkan_directed(tokens_a: list[str], tokens_b: list[str]) -> tuple[float, list[float]]:
    """Exact Monge-Elkan (1996) directed asymmetric soft similarity ME(A -> B)."""
    if not tokens_a:
        return 0.0, []
    if not tokens_b:
        return 0.0, [0.0] * len(tokens_a)
    max_sims = [max(jaro_winkler(a, b) for b in tokens_b) for a in tokens_a]
    return float(np.mean(max_sims)), max_sims


class SC08MongeElkanExtractor:
    """SC08: Monge-Elkan asymmetric soft-token alignment (+ symmetric exact Jaccard ablation)."""

    name = "SC08_monge_elkan_asymmetric_alignment"
    ablation_name = "SC08_ablation_symmetric_exact_jaccard"

    def is_applicable(self, obs: dict) -> bool:
        c_toks = [t for _, v in extract_call_arg_strings(obs) for t in tokenize_words(v) if t not in STOPWORDS]
        r_toks = [t for t in tokenize_words(obs.get("reply", "")) if t not in STOPWORDS]
        return bool(c_toks) and bool(r_toks)

    def extract(self, obs: dict, ablate: bool = False) -> np.ndarray:
        arg_pairs = extract_call_arg_strings(obs)
        call_toks = [t for _, v in arg_pairs for t in tokenize_words(v) if t not in STOPWORDS]
        q_toks = [t for t in tokenize_words(obs.get("question", "")) if t not in STOPWORDS]
        ctx_toks = list(dict.fromkeys(call_toks + q_toks))[:40]
        r_toks = [t for t in tokenize_words(obs.get("reply", "")) if t not in STOPWORDS][:30]

        if not ablate:
            me_c2r, _ = monge_elkan_directed(call_toks, r_toks)
            me_r2ctx, r2ctx_sims = monge_elkan_directed(r_toks, ctx_toks)
            asym_gap = me_c2r - me_r2ctx

            unmatched_soft_frac = (
                sum(1 for s in r2ctx_sims if s < 0.85) / max(1, len(r2ctx_sims))
                if r2ctx_sims else 0.0
            )
            near_miss_cnt = sum(1 for s in r2ctx_sims if 0.55 <= s < 0.92)
            exact_r2ctx = (
                sum(1 for t in r_toks if t in set(ctx_toks)) / max(1, len(r_toks))
                if r_toks else 0.0
            )
            soft_lift = me_r2ctx - exact_r2ctx

            # Per-slot Monge-Elkan preservation across call fields
            slot_mes: list[float] = []
            for _, v in arg_pairs:
                vt = [t for t in tokenize_words(v) if t not in STOPWORDS]
                if vt:
                    val_me, _ = monge_elkan_directed(vt, r_toks)
                    slot_mes.append(val_me)
            min_slot_me = min(slot_mes) if slot_mes else 0.0
            max_slot_me = max(slot_mes) if slot_mes else 0.0

            return np.array([
                me_c2r,
                me_r2ctx,
                asym_gap,
                unmatched_soft_frac,
                min(near_miss_cnt, 5) / 5.0,
                soft_lift,
                min_slot_me,
                max_slot_me,
            ], dtype=np.float64)

        # Ablation: symmetric exact token Jaccard / Dice (no asymmetry, no Jaro-Winkler soft matching)
        cs, ctxs, rs = set(call_toks), set(ctx_toks), set(r_toks)
        j_cr = len(cs & rs) / max(1, len(cs | rs))
        j_ctxr = len(ctxs & rs) / max(1, len(ctxs | rs))
        dice_cr = 2.0 * len(cs & rs) / max(1, len(cs) + len(rs))
        dice_ctxr = 2.0 * len(ctxs & rs) / max(1, len(ctxs) + len(rs))
        return np.array([
            j_cr,
            j_ctxr,
            0.0,  # symmetric: zero asymmetry gap
            1.0 - j_ctxr if rs else 0.0,
            0.0,  # no near-miss soft band
            0.0,  # no soft lift
            dice_cr,
            dice_ctxr,
        ], dtype=np.float64)
