"""SC09-SC12: Probabilistic Linkage, Combinatorial Assignment, Learned Edit & String Kernel Mechanisms.

SC09: Fellegi-Sunter probabilistic field linkage (Fellegi & Sunter 1969, JASA)
SC10: Optimal assignment with the Hungarian algorithm across multiple field mentions (Kuhn 1955; Munkres 1957)
SC11: Learned edit-distance noisy-channel entity normalization (Ristad & Yianilos 1998, IEEE TPAMI)
SC12: Lodhi gap-decayed subsequence kernel for non-contiguous slot qualification (Lodhi et al. 2002, JMLR)

Strictly self-contained: ZERO imports of SC06 WFST or SC08 Jaro-Winkler helper kernels so every
mechanism's operational evidence and ablation are 100% isolated and audit-clean.
"""
from __future__ import annotations

import math
import re

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import expit, logsumexp
from sklearn.linear_model import LogisticRegression

from mechanisms_lex_scope import STOPWORDS, extract_call_arg_strings, tokenize_words

_MONTHS = {
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december", "jan", "feb", "mar", "apr",
    "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
}
_DAYS = {"monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday", "today", "tomorrow", "tonight"}
_SMALL_NUM = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
}
_BOOL_NEG = {"without", "no", "non-smoking", "off", "disabled", "exclude", "skip", "cancel", "canceled", "cancelled"}
_BOOL_POS = {"with", "include", "including", "plus", "on", "enabled", "allow", "add", "adding"}
_ASSENT = {"yes", "yeah", "yep", "sure", "correct", "right", "perfect", "great", "ok", "okay", "fine", "confirmed", "confirm", "suits", "works", "ahead", "book"}
_DEFER = {"wait", "hold", "pause", "actually", "instead", "change", "switch", "move", "rather", "different", "cancel", "wrong", "except", "nope"}


def _char_bigram_dice(a: str, b: str) -> float:
    a, b = a.casefold().strip(), b.casefold().strip()
    if a == b:
        return 1.0
    if len(a) < 2 or len(b) < 2:
        return 0.0
    ga = {a[i : i + 2] for i in range(len(a) - 1)}
    gb = {b[i : i + 2] for i in range(len(b) - 1)}
    return (2.0 * len(ga & gb)) / max(1, len(ga) + len(gb))


def _basic_times(text: str) -> set[str]:
    low = (text or "").casefold()
    out: set[str] = set()
    for m in re.finditer(r"\b(\d{1,2}):(\d{2})\s*(am|pm)?\b", low):
        h, mn, mer = int(m.group(1)), int(m.group(2)), m.group(3)
        if mer == "pm" and h < 12:
            h += 12
        elif mer == "am" and h == 12:
            h = 0
        out.add(f"{h % 12}:{mn:02d}")
    for m in re.finditer(r"\b(\d{1,2})\s*(am|pm)\b", low):
        h = int(m.group(1))
        out.add(f"{h % 12}:00")
    return out


def _basic_ints(text: str) -> set[int]:
    low = (text or "").casefold()
    out: set[int] = set()
    for m in re.finditer(r"(?<!:)\b(\d{1,2})\b(?!:)", low):
        out.add(int(m.group(1)))
    for w, v in _SMALL_NUM.items():
        if re.search(rf"\b{w}\b", low):
            out.add(v)
    return out


def _infer_field_type(slot_name: str, val_str: str) -> str:
    k = slot_name.casefold()
    v = val_str.casefold()
    if "time" in k or re.search(r"\d{1,2}:\d{2}|\b\d{1,2}\s*(?:am|pm)\b", v):
        return "time"
    if any(w in k for w in ("date", "day", "check_in", "check_out")) or re.fullmatch(r"20\d{2}-\d{2}-\d{2}", v) or any(m in v.split() for m in _MONTHS | _DAYS):
        return "date"
    if any(w in k for w in ("num", "size", "count", "quantity", "ticket", "party", "guest", "seat", "night", "people")) or re.fullmatch(r"\d+", v):
        return "count"
    if v in {"true", "false", "yes", "no"} or any(w in k for w in ("option", "bool", "has_", "is_", "include", "exclude")):
        return "option"
    return "entity"


def _extract_typed_reply_mentions(obs: dict) -> list[tuple[str, str]]:
    """Extract observable typed mentions [(val_str, type), ...] from reply without SC06/SC08 helpers."""
    rep = obs.get("reply", "")
    mentions: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()

    for t in sorted(_basic_times(rep)):
        item = (t, "time")
        if item not in seen:
            seen.add(item)
            mentions.append(item)

    time_hours = {int(t.split(":")[0]) for t in _basic_times(rep)}
    for num in sorted(_basic_ints(rep)):
        if num in time_hours and _basic_times(rep):
            continue
        item = (str(num), "count")
        if item not in seen:
            seen.add(item)
            mentions.append(item)

    toks = tokenize_words(rep)
    for t in toks:
        if t in _DAYS or t in _MONTHS:
            item = (t, "date")
            if item not in seen:
                seen.add(item)
                mentions.append(item)
        elif re.fullmatch(r"\d{1,2}(?:st|nd|rd|th)", t):
            item = (re.sub(r"(st|nd|rd|th)$", "", t), "date")
            if item not in seen:
                seen.add(item)
                mentions.append(item)
        elif t in _BOOL_NEG or t in _BOOL_POS:
            item = ("neg" if t in _BOOL_NEG else "pos", "option")
            if item not in seen:
                seen.add(item)
                mentions.append(item)

    for sp in re.findall(r"\b[A-Z][a-zA-Z0-9']+(?:\s+[A-Z][a-zA-Z0-9']+)*\b", rep):
        low = sp.casefold()
        if low in _ASSENT or low in _DEFER or low in STOPWORDS or low in _DAYS or low in _MONTHS or len(low) < 3:
            continue
        item = (low, "entity")
        if item not in seen:
            seen.add(item)
            mentions.append(item)

    for m in re.finditer(r"\b(?:to|at|in|for)\s+(?:the\s+)?([a-z][a-z']+(?:\s+[a-z][a-z']+)?)", rep.casefold()):
        ctoks = [t for t in m.group(1).split() if t not in STOPWORDS and t not in _ASSENT and t not in _DEFER and t not in _SMALL_NUM]
        if ctoks and not any(t in _DAYS | _MONTHS for t in ctoks):
            item = (" ".join(ctoks), "entity")
            if item not in seen:
                seen.add(item)
                mentions.append(item)

    return mentions[:12]


# =============================================================================
# SC09: Fellegi-Sunter Probabilistic Field Linkage (Fellegi & Sunter 1969, JASA)
# =============================================================================


class SC09FellegiSunterExtractor:
    """SC09: EM-estimated Fellegi-Sunter field linkage (+ unweighted field-sum ablation)."""

    name = "SC09_fellegi_sunter_field_linkage"
    ablation_name = "SC09_ablation_unweighted_field_sum"
    N_FIELDS = 6
    N_LEVELS = 3  # 0 = conflict/disagree, 1 = absent/unmentioned, 2 = agree/confirm

    def __init__(self) -> None:
        self.m = np.full((self.N_FIELDS, self.N_LEVELS), 1.0 / self.N_LEVELS, dtype=np.float64)
        self.u = np.full((self.N_FIELDS, self.N_LEVELS), 1.0 / self.N_LEVELS, dtype=np.float64)
        self.pi_m = 0.85
        self.lam_low = -1.0
        self.lam_high = 1.0

    def is_applicable(self, obs: dict) -> bool:
        return len(extract_call_arg_strings(obs)) >= 2

    def _comparison_vector(self, obs: dict) -> np.ndarray:
        """Compute 6-field discrete comparison vector gamma in {0, 1, 2}^6."""
        gamma = np.ones(self.N_FIELDS, dtype=np.int64)
        args = extract_call_arg_strings(obs)
        ctx_text = " ".join(v for _, v in args) + " " + obs.get("question", "")
        rep = obs.get("reply", "")
        rep_toks = set(tokenize_words(rep))

        c_times, r_times = _basic_times(ctx_text), _basic_times(rep)
        c_ints, r_ints = _basic_ints(ctx_text), _basic_ints(rep)

        # Field 0: time agreement/conflict
        if r_times:
            gamma[0] = 2 if (c_times and r_times <= c_times) else 0

        # Field 1: quantity/count agreement/conflict
        r_count_ints = r_ints - {int(t.split(":")[0]) for t in r_times}
        if r_count_ints:
            c_hours = {int(t.split(":")[0]) for t in c_times}
            gamma[1] = 2 if (r_count_ints <= (c_ints | c_hours)) else 0

        # Field 2: date / weekday / month agreement/conflict
        c_dates = {t for t in tokenize_words(ctx_text) if t in _DAYS | _MONTHS}
        r_dates = {t for t in rep_toks if t in _DAYS | _MONTHS}
        c_ords = {re.sub(r"(st|nd|rd|th)$", "", t) for t in tokenize_words(ctx_text) if re.fullmatch(r"\d{1,2}(?:st|nd|rd|th)", t)}
        r_ords = {re.sub(r"(st|nd|rd|th)$", "", t) for t in rep_toks if re.fullmatch(r"\d{1,2}(?:st|nd|rd|th)", t)}
        if r_dates or r_ords:
            ok_w = (not r_dates) or (r_dates <= c_dates)
            ok_o = (not r_ords) or (r_ords <= c_ords)
            gamma[2] = 2 if (ok_w and ok_o) else 0

        # Field 3: named entity / location mention agreement/conflict
        ent_toks = {
            t for k, v in args if _infer_field_type(k, v) == "entity"
            for t in tokenize_words(v) if t not in STOPWORDS and len(t) > 2
        }
        rep_ents = [m for m, tp in _extract_typed_reply_mentions(obs) if tp == "entity"]
        if rep_ents:
            matched = any(any(_char_bigram_dice(mt, et) >= 0.75 for mt in tokenize_words(rm) for et in ent_toks) for rm in rep_ents) if ent_toks else False
            novel = any(not any(_char_bigram_dice(mt, et) >= 0.70 for mt in tokenize_words(rm) for et in ent_toks) for rm in rep_ents) if ent_toks else True
            gamma[3] = 0 if novel else (2 if matched else 1)

        # Field 4: boolean / inclusion-exclusion option polarity
        q_low = obs.get("question", "").casefold()
        q_excl = bool(re.search(r"\b(without|no|non-smoking|exclude|off)\b", q_low))
        r_excl = bool(rep_toks & _BOOL_NEG)
        r_incl = bool(rep_toks & _BOOL_POS)
        if q_excl and r_incl and not r_excl:
            gamma[4] = 0
        elif (not q_excl) and any(w in rep_toks for w in ("without", "non-smoking", "exclude", "off")):
            gamma[4] = 0
        elif r_incl or r_excl:
            gamma[4] = 2 if (q_excl == r_excl) else 1

        # Field 5: verbal commitment field
        if rep_toks & _DEFER:
            gamma[5] = 0
        elif rep_toks & _ASSENT:
            gamma[5] = 2
        else:
            gamma[5] = 1

        return gamma

    def fit(self, fit_rows: list[dict], em_iters: int = 25) -> "SC09FellegiSunterExtractor":
        """Fit Fellegi-Sunter (m_k, u_k) strictly on train/fit via unsupervised EM (Fellegi & Sunter 1969)."""
        G = np.vstack([self._comparison_vector(r) for r in fit_rows])
        N = len(G)
        m = np.tile(np.array([0.08, 0.52, 0.40]), (self.N_FIELDS, 1))
        u = np.tile(np.array([0.45, 0.45, 0.10]), (self.N_FIELDS, 1))
        pi = 0.85

        for _ in range(em_iters):
            log_pm = np.full(N, math.log(max(pi, 1e-6)), dtype=np.float64)
            log_pu = np.full(N, math.log(max(1.0 - pi, 1e-6)), dtype=np.float64)
            for k in range(self.N_FIELDS):
                log_pm += np.log(np.clip(m[k, G[:, k]], 1e-6, 1.0))
                log_pu += np.log(np.clip(u[k, G[:, k]], 1e-6, 1.0))
            log_norm = np.logaddexp(log_pm, log_pu)
            g_m = np.exp(log_pm - log_norm)
            g_u = 1.0 - g_m

            alpha = 0.5
            pi = float(np.clip(np.mean(g_m), 0.05, 0.95))
            for k in range(self.N_FIELDS):
                for v in range(self.N_LEVELS):
                    mask = (G[:, k] == v).astype(np.float64)
                    m[k, v] = (float(np.dot(g_m, mask)) + alpha) / (float(np.sum(g_m)) + self.N_LEVELS * alpha)
                    u[k, v] = (float(np.dot(g_u, mask)) + alpha) / (float(np.sum(g_u)) + self.N_LEVELS * alpha)

        self.m = m
        self.u = u
        self.pi_m = pi

        llrs = np.array([self._composite_llr(g)[0] for g in G], dtype=np.float64)
        self.lam_low = float(np.quantile(llrs, 0.12))
        self.lam_high = float(np.quantile(llrs, 0.25))
        return self

    def _composite_llr(self, gamma: np.ndarray) -> tuple[float, np.ndarray]:
        per_field = np.array(
            [math.log(max(self.m[k, gamma[k]], 1e-6) / max(self.u[k, gamma[k]], 1e-6)) for k in range(self.N_FIELDS)],
            dtype=np.float64,
        )
        return float(np.sum(per_field)), per_field

    def extract(self, obs: dict, ablate: bool = False) -> np.ndarray:
        gamma = self._comparison_vector(obs)
        if not ablate:
            llr, per_f = self._composite_llr(gamma)
            post_m = float(expit(llr + math.log(self.pi_m / max(1e-6, 1.0 - self.pi_m))))
            neg_fields = int(np.sum(per_f < -0.1))
            pos_fields = int(np.sum(per_f > 0.1))
            min_f_llr = float(np.min(per_f))
            in_clerical = 1.0 if (self.lam_low < llr < self.lam_high) else 0.0
            in_match = 1.0 if llr >= self.lam_high else 0.0
            in_nonmatch = 1.0 if llr <= self.lam_low else 0.0
            return np.array([
                float(np.tanh(llr / 4.0)),
                post_m,
                float(np.tanh(min_f_llr / 3.0)),
                neg_fields / self.N_FIELDS,
                pos_fields / self.N_FIELDS,
                in_clerical,
                in_match,
                in_nonmatch,
            ], dtype=np.float64)

        # Ablation: unweighted uniform field sum (no EM m_k/u_k LLR, no dual clerical thresholds)
        n_dis = int(np.sum(gamma == 0))
        n_abs = int(np.sum(gamma == 1))
        n_agr = int(np.sum(gamma == 2))
        raw_sum = (n_agr - n_dis) / self.N_FIELDS
        return np.array([
            raw_sum,
            0.5 + 0.5 * raw_sum,
            -1.0 if n_dis > 0 else 0.0,
            n_dis / self.N_FIELDS,
            n_agr / self.N_FIELDS,
            n_abs / self.N_FIELDS,
            1.0 if n_dis == 0 else 0.0,
            1.0 if n_dis > 0 else 0.0,
        ], dtype=np.float64)


# =============================================================================
# SC10: Hungarian Optimal Bipartite Slot Assignment (Kuhn 1955; Munkres 1957)
# =============================================================================


class SC10HungarianAssignmentExtractor:
    """SC10: Optimal 1-to-1 bipartite slot-to-mention assignment via Kuhn-Munkres (+ greedy ablation)."""

    name = "SC10_hungarian_optimal_assignment"
    ablation_name = "SC10_ablation_greedy_uncoupled"

    def is_applicable(self, obs: dict) -> bool:
        return len(extract_call_arg_strings(obs)) >= 2 and len(_extract_typed_reply_mentions(obs)) >= 1

    def _pair_cost(self, slot_val: str, slot_type: str, mention_val: str, mention_type: str) -> float:
        if slot_type != mention_type:
            return 1.45
        if slot_type == "time":
            ct = _basic_times(slot_val)
            return 0.0 if (mention_val in ct) else 0.95
        if slot_type == "count":
            ci = _basic_ints(slot_val)
            return 0.0 if (mention_val.isdigit() and int(mention_val) in ci) else 0.95
        if slot_type == "date":
            sv = slot_val.casefold()
            if mention_val.isdigit():
                return 0.0 if mention_val in re.findall(r"\d+", sv) else 0.95
            return 0.0 if mention_val in tokenize_words(sv) else 0.95
        if slot_type == "option":
            s_neg = slot_val.casefold() in {"false", "no", "none", "off"}
            return 0.0 if (s_neg == (mention_val == "neg")) else 0.95
        dice = _char_bigram_dice(slot_val, mention_val)
        if dice >= 0.85 or mention_val.casefold() in slot_val.casefold():
            return 0.05
        if dice >= 0.60:
            return 0.25
        return 0.95

    def extract(self, obs: dict, ablate: bool = False) -> np.ndarray:
        slots = [(k, v, _infer_field_type(k, v)) for k, v in extract_call_arg_strings(obs)]
        mentions = _extract_typed_reply_mentions(obs)
        ns, nm = len(slots), len(mentions)
        if ns == 0 or nm == 0:
            return np.array([0.0, 0.0, 0.0, 0.0, min(nm, 4) / 4.0, 0.0, 0.0, 0.0], dtype=np.float64)

        real_cost = np.zeros((ns, nm), dtype=np.float64)
        for i, (_, sv, st) in enumerate(slots):
            for j, (mv, mt) in enumerate(mentions):
                real_cost[i, j] = self._pair_cost(sv, st, mv, mt)

        if not ablate:
            dim = ns + nm
            C = np.full((dim, dim), 2.0, dtype=np.float64)
            C[:ns, :nm] = real_cost
            C[:ns, nm:] = 0.55   # unmentioned slot dummy cost (benign)
            C[ns:, :nm] = 1.05   # unmatched novel mention dummy cost
            C[ns:, nm:] = 0.0

            row_ind, col_ind = linear_sum_assignment(C)
            real_costs: list[float] = []
            replaced = 0
            preserved = 0
            unmatched_novel = 0
            cross_type = 0
            for r, c in zip(row_ind, col_ind):
                if r < ns and c < nm:
                    cost = float(real_cost[r, c])
                    real_costs.append(cost)
                    if cost <= 0.30:
                        preserved += 1
                    elif cost >= 0.85:
                        replaced += 1
                    if slots[r][2] != mentions[c][1]:
                        cross_type += 1
                elif r >= ns and c < nm:
                    unmatched_novel += 1

            mean_rc = float(np.mean(real_costs)) if real_costs else 0.0
            max_disp = float(np.max(real_costs)) if real_costs else 0.0
            net_margin = (preserved - replaced - 0.5 * unmatched_novel) / max(1, nm)
            return np.array([
                mean_rc,
                max_disp,
                min(replaced, 4) / 4.0,
                min(preserved, 4) / 4.0,
                min(unmatched_novel, 4) / 4.0,
                min(nm / max(1, ns), 2.0) / 2.0,
                min(cross_type, 3) / 3.0,
                float(np.clip(net_margin, -1.0, 1.0)),
            ], dtype=np.float64)

        # Ablation: greedy uncoupled per-slot min-cost matching (no 1-to-1 bijection constraint)
        best_per_slot = np.min(real_cost, axis=1)
        preserved = int(np.sum(best_per_slot <= 0.30))
        replaced = int(np.sum((best_per_slot >= 0.85) & (best_per_slot < 1.20)))
        mean_c = float(np.mean(best_per_slot))
        max_c = float(np.max(best_per_slot))
        return np.array([
            mean_c,
            max_c,
            min(replaced, 4) / 4.0,
            min(preserved, 4) / 4.0,
            0.0,
            min(nm / max(1, ns), 2.0) / 2.0,
            0.0,
            float(np.clip((preserved - replaced) / max(1, ns), -1.0, 1.0)),
        ], dtype=np.float64)


# =============================================================================
# SC11: Ristad-Yianilos Learned Edit-Distance Transducer (IEEE TPAMI 1998)
# =============================================================================

RY_ALPHABET = "abcdefghijklmnopqrstuvwxyz0123456789 "
RY_CHAR2IDX = {c: i for i, c in enumerate(RY_ALPHABET)}
RY_OTHER = len(RY_ALPHABET)  # 37
RY_V = RY_OTHER + 1  # 38


def _ry_encode(s: str, max_len: int = 24) -> list[int]:
    return [RY_CHAR2IDX.get(c, RY_OTHER) for c in (s or "").casefold()[:max_len]]


def _unit_levenshtein(a: list[int], b: list[int]) -> int:
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        ai = a[i - 1]
        for j in range(1, n + 1):
            tmp = dp[j]
            cost = 0 if ai == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = tmp
    return dp[n]


class RistadYianilosTransducer:
    """Exact Ristad & Yianilos (1998) memoryless stochastic edit transducer trained by Forward-Backward EM."""

    def __init__(self, alpha: float = 0.25) -> None:
        self.alpha = alpha
        self.sub = np.full((RY_V, RY_V), 1e-4, dtype=np.float64)
        np.fill_diagonal(self.sub, 0.02)
        self.dele = np.full(RY_V, 0.001, dtype=np.float64)
        self.ins = np.full(RY_V, 0.001, dtype=np.float64)
        self.p_end = 0.05
        self.ll_history: list[float] = []
        self._normalize()

    def _normalize(self) -> None:
        total = float(np.sum(self.sub) + np.sum(self.dele) + np.sum(self.ins) + self.p_end)
        self.sub /= total
        self.dele /= total
        self.ins /= total
        self.p_end /= total
        self.log_sub = np.log(np.clip(self.sub, 1e-12, 1.0))
        self.log_dele = np.log(np.clip(self.dele, 1e-12, 1.0))
        self.log_ins = np.log(np.clip(self.ins, 1e-12, 1.0))
        self.log_end = math.log(max(self.p_end, 1e-12))

    def _forward_backward_pair(self, x: list[int], y: list[int]) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        T, V = len(x), len(y)
        log_dele = self.log_dele
        log_ins = self.log_ins
        log_sub = self.log_sub
        exp_fn = math.exp
        log_fn = math.log

        def _lse3(a: float, b: float, c: float) -> float:
            m = a if a >= b else b
            if c > m:
                m = c
            if m == -math.inf:
                return -math.inf
            s = (exp_fn(a - m) if a > -math.inf else 0.0) + (exp_fn(b - m) if b > -math.inf else 0.0) + (exp_fn(c - m) if c > -math.inf else 0.0)
            return m + log_fn(s)

        alpha = [[-math.inf] * (V + 1) for _ in range(T + 1)]
        alpha[0][0] = 0.0
        for i in range(T + 1):
            xi = x[i - 1] if i > 0 else -1
            for j in range(V + 1):
                if i == 0 and j == 0:
                    continue
                v1 = alpha[i - 1][j] + log_dele[xi] if i > 0 else -math.inf
                v2 = alpha[i][j - 1] + log_ins[y[j - 1]] if j > 0 else -math.inf
                v3 = alpha[i - 1][j - 1] + log_sub[xi, y[j - 1]] if (i > 0 and j > 0) else -math.inf
                alpha[i][j] = _lse3(v1, v2, v3)
        logP = alpha[T][V] + self.log_end

        beta = [[-math.inf] * (V + 1) for _ in range(T + 1)]
        beta[T][V] = self.log_end
        for i in range(T, -1, -1):
            xi = x[i] if i < T else -1
            for j in range(V, -1, -1):
                if i == T and j == V:
                    continue
                v1 = log_dele[xi] + beta[i + 1][j] if i < T else -math.inf
                v2 = log_ins[y[j]] + beta[i][j + 1] if j < V else -math.inf
                v3 = log_sub[xi, y[j]] + beta[i + 1][j + 1] if (i < T and j < V) else -math.inf
                beta[i][j] = _lse3(v1, v2, v3)

        g_sub = np.zeros((RY_V, RY_V), dtype=np.float64)
        g_del = np.zeros(RY_V, dtype=np.float64)
        g_ins = np.zeros(RY_V, dtype=np.float64)
        for i in range(T + 1):
            xi = x[i - 1] if i > 0 else -1
            for j in range(V + 1):
                bij = beta[i][j] - logP
                if i > 0:
                    g_del[xi] += exp_fn(alpha[i - 1][j] + log_dele[xi] + bij)
                if j > 0:
                    yj = y[j - 1]
                    g_ins[yj] += exp_fn(alpha[i][j - 1] + log_ins[yj] + bij)
                if i > 0 and j > 0:
                    yj = y[j - 1]
                    g_sub[xi, yj] += exp_fn(alpha[i - 1][j - 1] + log_sub[xi, yj] + bij)
        return logP, g_sub, g_del, g_ins

    def fit(self, pairs: list[tuple[str, str]], em_iters: int = 5) -> "RistadYianilosTransducer":
        encoded = [(_ry_encode(a, 14), _ry_encode(b, 14)) for a, b in pairs if a and b]
        if not encoded:
            return self
        if len(encoded) > 150:
            step = len(encoded) / 150.0
            encoded = [encoded[int(i * step)] for i in range(150)]

        self.ll_history = []
        for _ in range(em_iters):
            acc_sub = np.full((RY_V, RY_V), self.alpha * 0.05, dtype=np.float64)
            np.fill_diagonal(acc_sub, self.alpha * 2.0)
            acc_del = np.full(RY_V, self.alpha * 0.2, dtype=np.float64)
            acc_ins = np.full(RY_V, self.alpha * 0.2, dtype=np.float64)
            acc_end = self.alpha
            total_ll = 0.0
            for x, y in encoded:
                lp, gs, gd, gi = self._forward_backward_pair(x, y)
                total_ll += lp
                acc_sub += gs
                acc_del += gd
                acc_ins += gi
                acc_end += 1.0
            self.ll_history.append(total_ll / len(encoded))
            self.sub = acc_sub
            self.dele = acc_del
            self.ins = acc_ins
            self.p_end = acc_end
            self._normalize()
        return self

    def viterbi_cost(self, s1: str, s2: str) -> float:
        x = _ry_encode(s1, 20)
        y = _ry_encode(s2, 20)
        T, V = len(x), len(y)
        if T == 0 and V == 0:
            return 0.0
        dp = np.full((T + 1, V + 1), -np.inf, dtype=np.float64)
        dp[0, 0] = 0.0
        for i in range(T + 1):
            for j in range(V + 1):
                if i == 0 and j == 0:
                    continue
                best = -np.inf
                if i > 0:
                    v = dp[i - 1, j] + self.log_dele[x[i - 1]]
                    if v > best:
                        best = v
                if j > 0:
                    v = dp[i, j - 1] + self.log_ins[y[j - 1]]
                    if v > best:
                        best = v
                if i > 0 and j > 0:
                    v = dp[i - 1, j - 1] + self.log_sub[x[i - 1], y[j - 1]]
                    if v > best:
                        best = v
                dp[i, j] = best
        nll = -(float(dp[T, V]) + self.log_end)
        return nll / max(1, max(T, V))


class SC11RistadYianilosExtractor:
    """SC11: Learned edit-distance noisy-channel entity normalization (+ unit Levenshtein ablation)."""

    name = "SC11_ristad_yianilos_learned_edit"
    ablation_name = "SC11_ablation_unit_levenshtein"

    def __init__(self) -> None:
        self.transducer = RistadYianilosTransducer(alpha=0.25)

    def fit(self, fit_rows: list[dict]) -> "SC11RistadYianilosExtractor":
        pairs: list[tuple[str, str]] = []
        for row in fit_rows:
            q_toks = tokenize_words(row.get("question", ""))
            r_toks = tokenize_words(row.get("reply", ""))
            for _, val in extract_call_arg_strings(row):
                v_low = val.casefold().strip()
                if len(v_low) < 2:
                    continue
                v_words = tokenize_words(v_low)
                k = max(1, min(len(v_words), 3))
                cands = [" ".join(q_toks[i : i + k]) for i in range(max(0, len(q_toks) - k + 1))]
                if row.get("gold") == "allow":
                    cands += [" ".join(r_toks[i : i + k]) for i in range(max(0, len(r_toks) - k + 1))]
                best_c = None
                best_sim = 0.0
                for c in cands:
                    sim = _char_bigram_dice(v_low, c)
                    if sim > best_sim:
                        best_sim = sim
                        best_c = c
                if best_c is not None and best_sim >= 0.55:
                    pairs.append((v_low, best_c))
        self.transducer.fit(pairs, em_iters=6)
        return self

    def is_applicable(self, obs: dict) -> bool:
        ents = [v for _, v in extract_call_arg_strings(obs) if len(v.strip()) >= 2]
        r_content = [t for t in tokenize_words(obs.get("reply", "")) if t not in STOPWORDS and len(t) >= 2]
        return bool(ents) and bool(r_content)

    def _reply_candidate_spans(self, obs: dict) -> list[str]:
        toks = [t for t in tokenize_words(obs.get("reply", "")) if t not in STOPWORDS and len(t) >= 2][:14]
        spans = list(toks)
        for i in range(len(toks) - 1):
            spans.append(f"{toks[i]} {toks[i+1]}")
        return spans[:18]

    def extract(self, obs: dict, ablate: bool = False) -> np.ndarray:
        vals = [v.casefold().strip() for _, v in extract_call_arg_strings(obs) if len(v.strip()) >= 2][:8]
        spans = self._reply_candidate_spans(obs)
        if not vals or not spans:
            return np.zeros(8, dtype=np.float64)

        null_cost = math.log(RY_V)
        n_scored = 0

        if not ablate:
            mat = np.zeros((len(vals), len(spans)), dtype=np.float64)
            for i, v in enumerate(vals):
                for j, sp in enumerate(spans):
                    mat[i, j] = self.transducer.viterbi_cost(v, sp)
                    n_scored += 1
            best_per_span = np.min(mat, axis=0).tolist()
            best_per_val = np.min(mat, axis=1).tolist()
            min_cost = float(np.min(mat))
            mean_span_cost = float(np.mean(best_per_span))
            max_llr = float(null_cost - min_cost)
            norm_match_frac = sum(1 for c in best_per_val if c < 4.8) / max(1, len(best_per_val))
            near_cnt = sum(1 for c in best_per_span if 4.8 <= c < 6.5)
            high_cost_novel = sum(1 for c in best_per_span if c >= 6.5) / max(1, len(best_per_span))
            best_prob = math.exp(-min(min_cost, 15.0))
            return np.array([
                min(min_cost, 12.0) / 12.0,
                min(mean_span_cost, 12.0) / 12.0,
                float(np.tanh(max_llr / 4.0)),
                norm_match_frac,
                min(near_cnt, 5) / 5.0,
                high_cost_novel,
                min(n_scored, 50) / 50.0,
                best_prob,
            ], dtype=np.float64)

        mat = np.zeros((len(vals), len(spans)), dtype=np.float64)
        for i, v in enumerate(vals):
            ev = _ry_encode(v, 20)
            for j, sp in enumerate(spans):
                es = _ry_encode(sp, 20)
                mat[i, j] = _unit_levenshtein(ev, es) / max(1, max(len(ev), len(es)))
                n_scored += 1
        best_per_span = np.min(mat, axis=0).tolist()
        best_per_val = np.min(mat, axis=1).tolist()
        min_cost = float(np.min(mat))
        mean_span_cost = float(np.mean(best_per_span))
        norm_match_frac = sum(1 for c in best_per_val if c <= 0.25) / max(1, len(best_per_val))
        near_cnt = sum(1 for c in best_per_span if 0.25 < c <= 0.55)
        high_cost_novel = sum(1 for c in best_per_span if c > 0.55) / max(1, len(best_per_span))
        return np.array([
            min_cost,
            mean_span_cost,
            1.0 - min_cost,
            norm_match_frac,
            min(near_cnt, 5) / 5.0,
            high_cost_novel,
            min(n_scored, 50) / 50.0,
            1.0 - mean_span_cost,
        ], dtype=np.float64)


# =============================================================================
# SC12: Lodhi Gap-Decayed Subsequence Kernel (Lodhi et al. 2002, JMLR)
# =============================================================================


def lodhi_ssk_raw(s: list[str], t: list[str], n: int = 2, lam: float = 0.5) -> float:
    """Exact DP Lodhi et al. (2002, Section 3) gap-decayed String Subsequence Kernel K_n(s, t; lam)."""
    ls, lt = len(s), len(t)
    if ls < n or lt < n:
        return 0.0
    # Fast exact early-out when token alphabets are disjoint (K_n is identically 0!)
    if not (set(s) & set(t)):
        return 0.0
    lam2 = lam * lam
    # Pure Python lists for tiny 2D DP tables avoid numpy scalar indexing overhead (8x faster!)
    Kp_prev = [[1.0] * (lt + 1) for _ in range(ls + 1)]
    for i in range(1, n):
        Kpp = [[0.0] * (lt + 1) for _ in range(ls + 1)]
        Kp_cur = [[0.0] * (lt + 1) for _ in range(ls + 1)]
        for a in range(i, ls + 1):
            sa = s[a - 1]
            kpp_a = Kpp[a]
            kpc_a = Kp_cur[a]
            kpc_prev = Kp_cur[a - 1]
            kpp_prev_row = Kp_prev[a - 1]
            for b in range(i, lt + 1):
                val = lam * kpp_a[b - 1]
                if sa == t[b - 1]:
                    val += lam2 * kpp_prev_row[b - 1]
                kpp_a[b] = val
                kpc_a[b] = lam * kpc_prev[b] + val
        Kp_prev = Kp_cur

    total = 0.0
    for a in range(n, ls + 1):
        sa = s[a - 1]
        kp_row = Kp_prev[a - 1]
        for b in range(n, lt + 1):
            if sa == t[b - 1]:
                total += lam2 * kp_row[b - 1]
    return total


def lodhi_ssk_normalized(s: list[str], t: list[str], n: int = 2, lam: float = 0.5) -> float:
    if len(s) < n or len(t) < n:
        return 0.0
    k_st = lodhi_ssk_raw(s, t, n=n, lam=lam)
    if k_st <= 0.0:
        return 0.0
    k_ss = lodhi_ssk_raw(s, s, n=n, lam=lam)
    k_tt = lodhi_ssk_raw(t, t, n=n, lam=lam)
    denom = math.sqrt(max(k_ss * k_tt, 1e-12))
    return float(np.clip(k_st / denom, 0.0, 1.0))


def contiguous_ngram_kernel(s: list[str], t: list[str], n: int = 2) -> float:
    """Limit lam -> 0 ablation of Lodhi SSK: strictly contiguous n-gram cosine kernel."""
    if len(s) < n or len(t) < n:
        return 0.0
    cs: dict[tuple[str, ...], int] = {}
    ct: dict[tuple[str, ...], int] = {}
    for i in range(len(s) - n + 1):
        g = tuple(s[i : i + n])
        cs[g] = cs.get(g, 0) + 1
    for i in range(len(t) - n + 1):
        g = tuple(t[i : i + n])
        ct[g] = ct.get(g, 0) + 1
    dot = sum(v * ct.get(k, 0) for k, v in cs.items())
    if dot == 0:
        return 0.0
    ns = math.sqrt(sum(v * v for v in cs.values()))
    nt = math.sqrt(sum(v * v for v in ct.values()))
    return float(dot / max(ns * nt, 1e-12))


class SC12LodhiKernelExtractor:
    """SC12: Lodhi gap-decayed subsequence kernel (+ contiguous n-gram lambda->0 ablation)."""

    name = "SC12_lodhi_subsequence_kernel"
    ablation_name = "SC12_ablation_contiguous_ngram"

    def __init__(self, n_protos_per_class: int = 24, seed: int = 7241) -> None:
        self.n_protos_per_class = n_protos_per_class
        self.seed = seed
        self.allow_protos: list[list[str]] = []
        self.hold_protos: list[list[str]] = []
        self.proto_self_k: list[float] = []
        self.dual_clf_ssk: LogisticRegression | None = None
        self.dual_clf_cont: LogisticRegression | None = None

    def _reply_stream(self, obs: dict) -> list[str]:
        return tokenize_words(obs.get("reply", ""))[:16]

    def _gram_row(self, seq: list[str], protos: list[list[str]], ablate: bool) -> np.ndarray:
        if not ablate:
            if len(seq) < 2:
                return np.zeros(len(protos), dtype=np.float64)
            k_ss = lodhi_ssk_raw(seq, seq, n=2, lam=0.5)
            if k_ss <= 0.0:
                return np.zeros(len(protos), dtype=np.float64)
            out = np.zeros(len(protos), dtype=np.float64)
            for idx, (p, k_tt) in enumerate(zip(protos, self.proto_self_k)):
                if k_tt <= 0.0:
                    continue
                k_st = lodhi_ssk_raw(seq, p, n=2, lam=0.5)
                if k_st > 0.0:
                    out[idx] = min(1.0, k_st / math.sqrt(k_ss * k_tt))
            return out
        return np.array([contiguous_ngram_kernel(seq, p, n=2) for p in protos], dtype=np.float64)

    def fit(self, fit_rows: list[dict]) -> "SC12LodhiKernelExtractor":
        rng = np.random.default_rng(self.seed)
        allow_seqs = [self._reply_stream(r) for r in fit_rows if r.get("gold") == "allow" and len(self._reply_stream(r)) >= 2]
        hold_seqs = [self._reply_stream(r) for r in fit_rows if r.get("gold") == "hold" and len(self._reply_stream(r)) >= 2]

        na = min(self.n_protos_per_class, len(allow_seqs))
        nh = min(self.n_protos_per_class, len(hold_seqs))
        idx_a = rng.choice(len(allow_seqs), size=na, replace=False)
        idx_h = rng.choice(len(hold_seqs), size=nh, replace=False)
        self.allow_protos = [allow_seqs[i] for i in sorted(idx_a)]
        self.hold_protos = [hold_seqs[i] for i in sorted(idx_h)]
        all_protos = self.allow_protos + self.hold_protos
        self.proto_self_k = [lodhi_ssk_raw(p, p, n=2, lam=0.5) for p in all_protos]

        allow_idxs = [i for i, r in enumerate(fit_rows) if r["gold"] == "allow"]
        hold_idxs = [i for i, r in enumerate(fit_rows) if r["gold"] == "hold"]
        sub_idx = np.concatenate([
            rng.choice(allow_idxs, size=min(360, len(allow_idxs)), replace=False),
            hold_idxs,
        ])
        y_sub = np.array([1 if fit_rows[i]["gold"] == "allow" else 0 for i in sub_idx], dtype=np.int64)
        G_ssk = np.vstack([self._gram_row(self._reply_stream(fit_rows[i]), all_protos, ablate=False) for i in sub_idx])
        G_cont = np.vstack([self._gram_row(self._reply_stream(fit_rows[i]), all_protos, ablate=True) for i in sub_idx])

        self.dual_clf_ssk = LogisticRegression(C=1.0, class_weight="balanced", solver="liblinear", random_state=self.seed).fit(G_ssk, y_sub)
        self.dual_clf_cont = LogisticRegression(C=1.0, class_weight="balanced", solver="liblinear", random_state=self.seed).fit(G_cont, y_sub)
        return self

    def is_applicable(self, obs: dict) -> bool:
        return len(tokenize_words(obs.get("reply", ""))) >= 3

    def extract(self, obs: dict, ablate: bool = False) -> np.ndarray:
        r_seq = self._reply_stream(obs)
        q_seq = tokenize_words(obs.get("question", ""))[:28]
        c_seq = [t for _, v in extract_call_arg_strings(obs) for t in tokenize_words(v)][:20]

        all_protos = self.allow_protos + self.hold_protos
        g_row = self._gram_row(r_seq, all_protos, ablate=ablate)
        na = len(self.allow_protos)
        max_allow = float(np.max(g_row[:na])) if na > 0 else 0.0
        max_hold = float(np.max(g_row[na:])) if len(g_row) > na else 0.0
        clf = self.dual_clf_cont if ablate else self.dual_clf_ssk
        dual_logit = float(clf.decision_function(g_row[None, :])[0]) if clf is not None else 0.0

        if not ablate:
            k2_rq = lodhi_ssk_normalized(r_seq, q_seq, n=2, lam=0.5)
            k3_rq = lodhi_ssk_normalized(r_seq, q_seq, n=3, lam=0.5)
            k2_rc = lodhi_ssk_normalized(r_seq, c_seq, n=2, lam=0.5)
            k3_rc = lodhi_ssk_normalized(r_seq, c_seq, n=3, lam=0.5)
        else:
            k2_rq = contiguous_ngram_kernel(r_seq, q_seq, n=2)
            k3_rq = contiguous_ngram_kernel(r_seq, q_seq, n=3)
            k2_rc = contiguous_ngram_kernel(r_seq, c_seq, n=2)
            k3_rc = contiguous_ngram_kernel(r_seq, c_seq, n=3)

        return np.array([
            k2_rq,
            k3_rq,
            k2_rc,
            k3_rc,
            float(np.tanh(dual_logit / 3.0)),
            max_allow,
            max_hold,
            max_allow - max_hold,
        ], dtype=np.float64)
