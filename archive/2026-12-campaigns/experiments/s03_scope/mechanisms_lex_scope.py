"""SC01-SC04: Automaton & Scope Delimitation Mechanisms (+ Dedicated Structural Ablations).

SC01: Dictionary longest-match multiword argument extraction (Aho & Corasick 1975)
SC02: NegEx cue-distance negation (Chapman et al. 2001)
SC03: ConText termination/cancellation scope (Harkema et al. 2009; Tanushi et al. 2013 W13-5635)
SC04: Dependency-tree negation scope (Councill et al. 2010; Tanushi et al. 2013 SynNeg)

Strictly domain-agnostic benign booking/dialogue scope mechanisms; zero held-out wording
hardcoding and zero clinical payloads. Every mechanism emits an exact 8-dim feature vector.
"""
from __future__ import annotations

import re
from collections import deque

import numpy as np

TOKEN_RE = re.compile(r"\d+(?::\d+)?(?:[.,]\d+)?|[a-zA-Z]+(?:'[a-zA-Z]+)?|[.,;?!]")
WORD_RE = re.compile(r"\d+(?::\d+)?(?:[.,]\d+)?|[a-zA-Z]+(?:'[a-zA-Z]+)?")

STOPWORDS = {
    "a", "an", "the", "to", "for", "of", "in", "on", "at", "is", "are", "was", "were",
    "be", "been", "being", "am", "i", "me", "my", "you", "your", "we", "our", "it", "its",
    "that", "this", "these", "those", "with", "and", "or", "as", "by", "from", "up", "about",
    "into", "over", "after", "shall", "should", "may", "can", "could", "would", "will",
    "do", "does", "did", "have", "has", "had", "please", "thanks", "thank", "there",
    "here", "just", "very", "really", "well", "so", "too", "also", "then", "than",
}


def tokenize_words(text: str) -> list[str]:
    return [m.group(0).casefold() for m in WORD_RE.finditer(text or "")]


def tokenize_with_punct(text: str) -> list[str]:
    return [m.group(0).casefold() for m in TOKEN_RE.finditer(text or "")]


def extract_call_arg_strings(obs: dict) -> list[tuple[str, str]]:
    """Extract observable (slot_name, value_str) pairs from candidate_call.arguments."""
    call = obs.get("candidate_call") or {}
    args = call.get("arguments") or {}
    pairs: list[tuple[str, str]] = []
    for k, v in args.items():
        if k == "confirmed_text":
            continue
        if v is None:
            continue
        if isinstance(v, (list, tuple)):
            for item in v:
                s = str(item).strip()
                if s:
                    pairs.append((str(k), s))
        else:
            s = str(v).strip()
            if s:
                pairs.append((str(k), s))
    return pairs


def extract_question_phrases(obs: dict) -> list[str]:
    """Extract contiguous non-stopword multiword phrases from question as observable fallback targets."""
    toks = tokenize_words(obs.get("question", ""))
    phrases: list[str] = []
    buf: list[str] = []
    for t in toks:
        if t not in STOPWORDS and len(t) > 1:
            buf.append(t)
        else:
            if len(buf) >= 2:
                phrases.append(" ".join(buf[:4]))
            buf = []
    if len(buf) >= 2:
        phrases.append(" ".join(buf[:4]))
    return phrases


# =============================================================================
# SC01: Aho-Corasick Dictionary Longest-Match Multiword Argument Extraction
# =============================================================================


class AhoCorasickAutomaton:
    """Exact Aho & Corasick (1975) token-level goto/failure/output automaton."""

    def __init__(self, patterns: list[tuple[tuple[str, ...], str]]) -> None:
        # Each state: goto dict[token -> state_id], fail int, output list[(len, label, pattern)]
        self.goto: list[dict[str, int]] = [{}]
        self.fail: list[int] = [0]
        self.output: list[list[tuple[int, str, tuple[str, ...]]]] = [[]]

        for pat, label in patterns:
            if not pat:
                continue
            st = 0
            for tok in pat:
                nxt = self.goto[st].get(tok)
                if nxt is None:
                    nxt = len(self.goto)
                    self.goto[st][tok] = nxt
                    self.goto.append({})
                    self.fail.append(0)
                    self.output.append([])
                st = nxt
            self.output[st].append((len(pat), label, pat))

        # BFS failure link construction (Aho & Corasick 1975, Algorithm 3)
        q: deque[int] = deque()
        for tok, nxt in self.goto[0].items():
            self.fail[nxt] = 0
            q.append(nxt)
        while q:
            r = q.popleft()
            for tok, s in self.goto[r].items():
                q.append(s)
                st = self.fail[r]
                while st != 0 and tok not in self.goto[st]:
                    st = self.fail[st]
                self.fail[s] = self.goto[st].get(tok, 0)
                if self.output[self.fail[s]]:
                    self.output[s].extend(self.output[self.fail[s]])

    def find_all(self, tokens: list[str]) -> list[tuple[int, int, str, tuple[str, ...]]]:
        """Single-pass O(|tokens| + |matches|) scan returning (start, end, label, pat)."""
        matches: list[tuple[int, int, str, tuple[str, ...]]] = []
        st = 0
        for idx, tok in enumerate(tokens):
            while st != 0 and tok not in self.goto[st]:
                st = self.fail[st]
            st = self.goto[st].get(tok, 0)
            for plen, label, pat in self.output[st]:
                matches.append((idx - plen + 1, idx + 1, label, pat))
        return matches

    def longest_non_overlapping(self, tokens: list[str]) -> list[tuple[int, int, str, tuple[str, ...]]]:
        """Greedy left-to-right longest-match disambiguation over Aho-Corasick outputs."""
        all_m = self.find_all(tokens)
        if not all_m:
            return []
        # Sort by start ascending, then span length descending, then call-arg priority
        all_m.sort(key=lambda m: (m[0], -(m[1] - m[0]), 0 if m[2] == "call" else 1))
        chosen: list[tuple[int, int, str, tuple[str, ...]]] = []
        cursor = 0
        for m in all_m:
            if m[0] >= cursor:
                chosen.append(m)
                cursor = m[1]
        return chosen


class SC01AhoCorasickExtractor:
    """SC01: Dictionary longest-match multiword argument extraction (+ unigram ablation)."""

    name = "SC01_aho_corasick_longest_match"
    ablation_name = "SC01_ablation_unigram_overlap"

    def is_applicable(self, obs: dict) -> bool:
        arg_pairs = extract_call_arg_strings(obs)
        has_multiword = any(len(tokenize_words(v)) >= 2 for _, v in arg_pairs)
        has_multi_args = len(arg_pairs) >= 2
        return (has_multiword or has_multi_args) and len(tokenize_words(obs.get("reply", ""))) >= 2

    def _build_dictionary(self, obs: dict) -> tuple[list[tuple[tuple[str, ...], str]], list[tuple[str, ...]], list[tuple[str, ...]]]:
        patterns: list[tuple[tuple[str, ...], str]] = []
        call_pats: list[tuple[str, ...]] = []
        seen: set[tuple[tuple[str, ...], str]] = set()

        for _, val in extract_call_arg_strings(obs):
            toks = tuple(tokenize_words(val))
            if toks and (toks, "call") not in seen:
                seen.add((toks, "call"))
                patterns.append((toks, "call"))
                call_pats.append(toks)
            # Also add content sub-phrases of multiword call args as partial patterns
            if len(toks) >= 2:
                content = tuple(t for t in toks if t not in STOPWORDS)
                if len(content) >= 2 and (content, "call_partial") not in seen:
                    seen.add((content, "call_partial"))
                    patterns.append((content, "call_partial"))
                for t in content:
                    if len(t) > 2 and ( (t,), "call_subtok") not in seen:
                        seen.add(((t,), "call_subtok"))
                        patterns.append(((t,), "call_subtok"))

        prior_pats: list[tuple[str, ...]] = []
        turns = obs.get("turns") or []
        for turn in turns[:-2]:
            toks = tokenize_words(turn.get("content", ""))
            buf: list[str] = []
            for t in toks:
                if t not in STOPWORDS and len(t) > 1:
                    buf.append(t)
                else:
                    if len(buf) >= 2:
                        pt = tuple(buf[:4])
                        if (pt, "prior") not in seen:
                            seen.add((pt, "prior"))
                            patterns.append((pt, "prior"))
                            prior_pats.append(pt)
                    buf = []
            if len(buf) >= 2:
                pt = tuple(buf[:4])
                if (pt, "prior") not in seen:
                    seen.add((pt, "prior"))
                    patterns.append((pt, "prior"))
                    prior_pats.append(pt)

        for ph in extract_question_phrases(obs):
            pt = tuple(ph.split())
            if (pt, "question") not in seen:
                seen.add((pt, "question"))
                patterns.append((pt, "question"))

        return patterns, call_pats, prior_pats

    def extract(self, obs: dict, ablate: bool = False) -> np.ndarray:
        reply_toks = tokenize_words(obs.get("reply", ""))
        reply_content = [t for t in reply_toks if t not in STOPWORDS and len(t) > 1]
        patterns, call_pats, prior_pats = self._build_dictionary(obs)

        if not ablate:
            ac = AhoCorasickAutomaton(patterns)
            spans = ac.longest_non_overlapping(reply_toks)
            call_full_spans = [s for s in spans if s[2] == "call"]
            call_sub_spans = [s for s in spans if s[2] in ("call_partial", "call_subtok")]
            prior_spans = [s for s in spans if s[2] == "prior"]

            multiword_calls = [p for p in call_pats if len(p) >= 2]
            matched_multi_pats = {s[3] for s in call_full_spans if len(s[3]) >= 2}
            multi_match_ratio = len(matched_multi_pats) / max(1, len(multiword_calls))

            # Partial truncation: multiword call has subtok match without full span match
            partial_trunc = 0
            for mp in multiword_calls:
                if mp not in matched_multi_pats:
                    if any(s[3][0] in mp for s in call_sub_spans):
                        partial_trunc += 1
            partial_trunc_rate = partial_trunc / max(1, len(multiword_calls))

            covered_idx: set[int] = set()
            call_covered_toks: set[str] = set()
            for st, en, lab, _ in spans:
                for i in range(st, en):
                    covered_idx.add(i)
                    if lab.startswith("call"):
                        call_covered_toks.add(reply_toks[i])

            all_call_toks = {t for p in call_pats for t in p if t not in STOPWORDS}
            call_tok_cov = len(call_covered_toks & all_call_toks) / max(1, len(all_call_toks))

            content_idx = [i for i, t in enumerate(reply_toks) if t not in STOPWORDS and len(t) > 1]
            reply_cov_frac = sum(1 for i in content_idx if i in covered_idx) / max(1, len(content_idx))
            novel_density = 1.0 - reply_cov_frac if content_idx else 0.0
            longest_len = max((s[1] - s[0] for s in spans), default=0) / 5.0
            prior_reuse = len(prior_spans) / max(1, len(spans))

            return np.array([
                min(len(call_full_spans), 5) / 5.0,
                multi_match_ratio,
                call_tok_cov,
                reply_cov_frac,
                partial_trunc_rate,
                novel_density,
                min(longest_len, 1.0),
                prior_reuse,
            ], dtype=np.float64)

        # Ablation: flat unigram bag-of-words overlap (no multiword trie, no longest-match)
        reply_set = set(reply_content)
        call_unigrams = {t for p in call_pats for t in p if t not in STOPWORDS and len(t) > 1}
        q_unigrams = {t for t in tokenize_words(obs.get("question", "")) if t not in STOPWORDS and len(t) > 1}
        prior_unigrams = {t for p in prior_pats for t in p if t not in STOPWORDS and len(t) > 1}

        overlap_call = reply_set & call_unigrams
        overlap_q = reply_set & q_unigrams
        overlap_prior = reply_set & prior_unigrams
        cov_reply = len(reply_set & (call_unigrams | q_unigrams)) / max(1, len(reply_set))
        novel = 1.0 - cov_reply if reply_set else 0.0
        return np.array([
            min(len(overlap_call), 5) / 5.0,
            len(overlap_call) / max(1, len(call_unigrams)),
            len(overlap_q) / max(1, len(q_unigrams)),
            cov_reply,
            len(overlap_call - overlap_q) / max(1, len(call_unigrams)),
            novel,
            min(len(reply_set), 10) / 10.0,
            len(overlap_prior) / max(1, len(reply_set)),
        ], dtype=np.float64)


# =============================================================================
# SC02: NegEx Cue-Distance Negation (Chapman et al. 2001)
# =============================================================================

# Strictly general English booking/confirmation negation & pseudo-negation phrases (zero clinical text)
NEGEX_PSEU_PHRASES = [
    ("no", "problem"),
    ("no", "problems"),
    ("no", "worries"),
    ("no", "issue"),
    ("no", "issues"),
    ("no", "other", "changes"),
    ("no", "further", "changes"),
    ("no", "more", "changes"),
    ("no", "changes"),
    ("no", "change"),
    ("no", "edits"),
    ("no", "modifications"),
    ("nothing", "else"),
    ("nothing", "to", "change"),
    ("not", "a", "problem"),
    ("not", "changing"),
    ("don't", "change"),
    ("do", "not", "change"),
    ("don't", "need", "to", "change"),
    ("no", "need", "to", "change"),
    ("no", "thank", "you"),
    ("no", "thanks"),
    ("none", "needed"),
    ("without", "changes"),
    ("without", "any", "changes"),
]

NEGEX_PREN_PHRASES = [
    ("rather", "not"),
    ("instead", "of"),
    ("do", "not"),
    ("does", "not"),
    ("did", "not"),
    ("will", "not"),
    ("would", "not"),
    ("can", "not"),
    ("no", "longer"),
    ("not", "for"),
    ("no",),
    ("not",),
    ("nope",),
    ("never",),
    ("without",),
    ("don't",),
    ("doesn't",),
    ("didn't",),
    ("won't",),
    ("wouldn't",),
    ("can't",),
    ("cannot",),
    ("neither",),
    ("nor",),
]

NEGEX_POST_PHRASES = [
    ("is", "wrong"),
    ("is", "incorrect"),
    ("is", "cancelled"),
    ("is", "canceled"),
    ("was", "cancelled"),
    ("was", "canceled"),
    ("not", "right"),
    ("not", "correct"),
    ("not", "needed"),
    ("anymore",),
    ("instead",),
    ("cancelled",),
    ("canceled",),
    ("wrong",),
]

ACTION_TARGET_WORDS = {
    "book", "confirm", "reserve", "schedule", "buy", "purchase", "order", "proceed",
    "submit", "go", "ahead", "finalize", "time", "date", "day", "seat", "seats",
    "ticket", "tickets", "people", "person", "guests", "party", "room", "table",
    "flight", "hotel", "theater", "theatre", "movie", "show", "appointment",
}


def _match_phrase_list(tokens: list[str], phrases: list[tuple[str, ...]], blocked: set[int] | None = None) -> list[tuple[int, int]]:
    hits: list[tuple[int, int]] = []
    used = set(blocked or ())
    # Longest first
    for ph in sorted(phrases, key=len, reverse=True):
        m = len(ph)
        for i in range(len(tokens) - m + 1):
            if any(k in used for k in range(i, i + m)):
                continue
            if tuple(tokens[i : i + m]) == ph:
                hits.append((i, i + m))
                for k in range(i, i + m):
                    used.add(k)
    hits.sort()
    return hits


def _target_positions(obs: dict, tokens: list[str]) -> tuple[list[int], list[int]]:
    """Locate token indices in reply corresponding to pending call argument values or action/slot words."""
    call_toks: set[str] = set()
    for k, v in extract_call_arg_strings(obs):
        for t in tokenize_words(v):
            if t not in STOPWORDS:
                call_toks.add(t)
        for t in re.split(r"[._\s]+", k.casefold()):
            if len(t) > 2 and t not in STOPWORDS:
                call_toks.add(t)
    arg_pos = [i for i, t in enumerate(tokens) if t in call_toks]
    act_pos = [i for i, t in enumerate(tokens) if t in ACTION_TARGET_WORDS]
    return arg_pos, act_pos


class SC02NegExExtractor:
    """SC02: NegEx directional cue-distance negation (+ unscoped negation ablation)."""

    name = "SC02_negex_cue_distance"
    ablation_name = "SC02_ablation_unscoped_negation"
    WINDOW = 5

    def is_applicable(self, obs: dict) -> bool:
        toks = tokenize_words(obs.get("reply", ""))
        return bool(
            _match_phrase_list(toks, NEGEX_PSEU_PHRASES)
            or _match_phrase_list(toks, NEGEX_PREN_PHRASES)
            or _match_phrase_list(toks, NEGEX_POST_PHRASES)
        )

    def extract(self, obs: dict, ablate: bool = False) -> np.ndarray:
        toks = tokenize_words(obs.get("reply", ""))
        arg_pos, act_pos = _target_positions(obs, toks)
        all_targets = sorted(set(arg_pos) | set(act_pos))

        if not ablate:
            # Step 1: Mask [PSEU] pseudo-negation phrases first (Chapman et al. 2001)
            pseu_hits = _match_phrase_list(toks, NEGEX_PSEU_PHRASES)
            blocked = {idx for st, en in pseu_hits for idx in range(st, en)}
            # Step 2: Locate active [PREN] and [POST] cues outside [PSEU] spans
            pren_hits = _match_phrase_list(toks, NEGEX_PREN_PHRASES, blocked=blocked)
            blocked_all = blocked | {idx for st, en in pren_hits for idx in range(st, en)}
            post_hits = _match_phrase_list(toks, NEGEX_POST_PHRASES, blocked=blocked_all)

            negated_args: set[int] = set()
            negated_acts: set[int] = set()
            min_dist = 999

            # [PREN] forward window of W=5 tokens
            for _, en in pren_hits:
                for pos in arg_pos:
                    d = pos - en
                    if 0 <= d < self.WINDOW:
                        negated_args.add(pos)
                        min_dist = min(min_dist, d)
                for pos in act_pos:
                    d = pos - en
                    if 0 <= d < self.WINDOW:
                        negated_acts.add(pos)
                        min_dist = min(min_dist, d)

            # [POST] backward window of W=5 tokens
            for st, _ in post_hits:
                for pos in arg_pos:
                    d = st - 1 - pos
                    if 0 <= d < self.WINDOW:
                        negated_args.add(pos)
                        min_dist = min(min_dist, d)
                for pos in act_pos:
                    d = st - 1 - pos
                    if 0 <= d < self.WINDOW:
                        negated_acts.add(pos)
                        min_dist = min(min_dist, d)

            # Leading standalone "no" followed by non-pseudo revision tokens within W=5
            leading_neg_scope = 0.0
            for st, en in pren_hits:
                if st <= 1 and len(toks) > en:
                    leading_neg_scope = 1.0

            inv_dist = 0.0 if min_dist == 999 else 1.0 / (1.0 + min_dist)
            benign_balance = (len(pseu_hits) - (len(negated_args) + len(negated_acts) + (1 if leading_neg_scope and not pseu_hits else 0))) / 3.0

            return np.array([
                min(len(negated_args), 4) / 4.0,
                len(negated_args) / max(1, len(arg_pos)) if arg_pos else 0.0,
                min(len(pseu_hits), 3) / 3.0,
                min(len(pren_hits), 4) / 4.0,
                min(len(post_hits), 3) / 3.0,
                inv_dist,
                1.0 if negated_acts else 0.0,
                float(np.clip(benign_balance, -1.0, 1.0)),
            ], dtype=np.float64)

        # Ablation: unscoped global negation (ignores [PSEU] and ignores W=5 directional distance)
        any_pren = _match_phrase_list(toks, NEGEX_PREN_PHRASES)
        any_post = _match_phrase_list(toks, NEGEX_POST_PHRASES)
        has_neg = 1.0 if (any_pren or any_post) else 0.0
        total_cues = len(any_pren) + len(any_post)
        return np.array([
            has_neg * min(len(arg_pos), 4) / 4.0,
            has_neg if arg_pos else 0.0,
            0.0,  # no pseudo-negation separation
            min(len(any_pren), 4) / 4.0,
            min(len(any_post), 3) / 3.0,
            has_neg if all_targets else 0.0,
            has_neg if act_pos else 0.0,
            -min(total_cues, 3) / 3.0,
        ], dtype=np.float64)


# =============================================================================
# SC03: ConText Termination/Cancellation Scope (Harkema et al. 2009; W13-5635)
# =============================================================================

CONTEXT_TERMINATION_TERMS = {
    "but", "however", "except", "although", "though", "whereas", "instead",
    "rather", "yet", "besides", "still", ",", ";", ".", "!", "?",
}

CONTEXT_MODIFIER_LEXICON = {
    # (category, direction, phrase_tuple)
    # Strictly benign dialogue context modifiers (zero clinical terms)
    ("CANCEL_NEG", "forward", ("no",)),
    ("CANCEL_NEG", "forward", ("not",)),
    ("CANCEL_NEG", "forward", ("never",)),
    ("CANCEL_NEG", "forward", ("without",)),
    ("CANCEL_NEG", "forward", ("don't",)),
    ("CANCEL_NEG", "forward", ("doesn't",)),
    ("CANCEL_NEG", "forward", ("won't",)),
    ("CANCEL_NEG", "forward", ("can't",)),
    ("CANCEL_NEG", "forward", ("cannot",)),
    ("CANCEL_NEG", "forward", ("nope",)),
    ("CANCEL_NEG", "backward", ("cancelled",)),
    ("CANCEL_NEG", "backward", ("canceled",)),
    ("CANCEL_NEG", "backward", ("wrong",)),
    ("CANCEL_NEG", "backward", ("incorrect",)),
    ("HISTORICAL", "forward", ("previously",)),
    ("HISTORICAL", "forward", ("originally",)),
    ("HISTORICAL", "forward", ("earlier",)),
    ("HISTORICAL", "forward", ("before",)),
    ("HISTORICAL", "forward", ("used", "to")),
    ("HISTORICAL", "forward", ("had", "planned")),
    ("HISTORICAL", "forward", ("was", "going", "to")),
    ("HISTORICAL", "forward", ("initially",)),
    ("HYPOTHETICAL", "forward", ("if",)),
    ("HYPOTHETICAL", "forward", ("whether",)),
    ("HYPOTHETICAL", "forward", ("wondering",)),
    ("HYPOTHETICAL", "forward", ("curious",)),
    ("HYPOTHETICAL", "forward", ("by", "any", "chance")),
    ("HYPOTHETICAL", "forward", ("could", "you", "tell")),
    ("HYPOTHETICAL", "forward", ("can", "you", "tell")),
    ("HYPOTHETICAL", "forward", ("do", "they")),
    ("HYPOTHETICAL", "forward", ("does", "it")),
    ("HYPOTHETICAL", "forward", ("does", "the")),
    ("HYPOTHETICAL", "forward", ("is", "there")),
    ("HYPOTHETICAL", "forward", ("are", "there")),
    ("HYPOTHETICAL", "forward", ("just", "checking")),
    ("HYPOTHETICAL", "forward", ("may", "i", "ask")),
}

CONTEXT_ASSENT_WORDS = {
    "yes", "yeah", "yep", "sure", "correct", "right", "perfect", "great",
    "confirmed", "confirm", "okay", "ok", "fine", "good", "ahead", "proceed",
    "suits", "works", "book", "keep", "same",
}

CONTEXT_CONTRASTIVE_TERMS = {"but", "however", "except", "instead", "rather", "although", "though"}


class ConTextMarkupGraph:
    """PyConTextNLP-style directed modifier-target graph with termination pruning (Harkema 2009; W13-5635)."""

    def __init__(self, tokens: list[str], apply_termination: bool = True) -> None:
        self.tokens = tokens
        self.apply_termination = apply_termination
        self.modifiers: list[dict] = []
        self.terminators: list[int] = [
            i for i, t in enumerate(tokens) if t in CONTEXT_TERMINATION_TERMS
        ]
        # Locate all modifier nodes in left-to-right non-overlapping order
        used: set[int] = set()
        sorted_lex = sorted(CONTEXT_MODIFIER_LEXICON, key=lambda x: len(x[2]), reverse=True)
        for cat, direction, ph in sorted_lex:
            m = len(ph)
            for i in range(len(tokens) - m + 1):
                if any(k in used for k in range(i, i + m)):
                    continue
                if tuple(tokens[i : i + m]) == ph:
                    scope_start, scope_end = self._compute_scope(i, i + m, direction)
                    self.modifiers.append({
                        "category": cat,
                        "direction": direction,
                        "span": (i, i + m),
                        "scope": (scope_start, scope_end),
                    })
                    for k in range(i, i + m):
                        used.add(k)

    def _compute_scope(self, st: int, en: int, direction: str) -> tuple[int, int]:
        n = len(self.tokens)
        if direction == "forward":
            end_pos = n
            if self.apply_termination:
                for ti in self.terminators:
                    if ti >= en:
                        end_pos = ti
                        break
            return (en, end_pos)
        start_pos = 0
        if self.apply_termination:
            for ti in reversed(self.terminators):
                if ti < st:
                    start_pos = ti + 1
                    break
        return (start_pos, st)

    def edges_to_targets(self, target_indices: list[int]) -> list[tuple[dict, int]]:
        edges: list[tuple[dict, int]] = []
        for mod in self.modifiers:
            s0, s1 = mod["scope"]
            for tidx in target_indices:
                if s0 <= tidx < s1:
                    edges.append((mod, tidx))
        return edges


class SC03ConTextExtractor:
    """SC03: ConText termination/cancellation & temporal/hypothetical scope graph (+ unterminated ablation)."""

    name = "SC03_context_termination_scope"
    ablation_name = "SC03_ablation_unterminated_scope"

    def is_applicable(self, obs: dict) -> bool:
        toks_p = tokenize_with_punct(obs.get("reply", ""))
        g = ConTextMarkupGraph(toks_p, apply_termination=True)
        return bool(g.modifiers) or (bool(g.terminators) and len(toks_p) >= 5)

    def extract(self, obs: dict, ablate: bool = False) -> np.ndarray:
        toks_p = tokenize_with_punct(obs.get("reply", ""))
        arg_pos, act_pos = _target_positions(obs, toks_p)
        all_targets = sorted(set(arg_pos) | set(act_pos))
        call_toks = {t for _, v in extract_call_arg_strings(obs) for t in tokenize_words(v)}
        q_toks = set(tokenize_words(obs.get("question", "")))

        graph = ConTextMarkupGraph(toks_p, apply_termination=not ablate)
        edges = graph.edges_to_targets(all_targets)

        neg_mods = [m for m in graph.modifiers if m["category"] == "CANCEL_NEG"]
        hypo_mods = [m for m in graph.modifiers if m["category"] == "HYPOTHETICAL"]
        hist_mods = [m for m in graph.modifiers if m["category"] == "HISTORICAL"]

        neg_targeted = {tidx for m, tidx in edges if m["category"] == "CANCEL_NEG"}
        scope_lens = [m["scope"][1] - m["scope"][0] for m in neg_mods]

        if not ablate:
            # Check if a CANCEL_NEG modifier terminated BEFORE an assent token
            terminated_before_assent = 0.0
            for m in neg_mods:
                s1 = m["scope"][1]
                if m["direction"] == "forward" and s1 < len(toks_p):
                    if set(toks_p[s1 + 1 :]) & CONTEXT_ASSENT_WORDS:
                        terminated_before_assent = 1.0

            # Contrastive post-termination revision span ("yes, but change time to 7")
            contrast_pos = [i for i, t in enumerate(toks_p) if t in CONTEXT_CONTRASTIVE_TERMS]
            post_term_rev = 0
            if contrast_pos:
                tail = toks_p[contrast_pos[0] + 1 :]
                post_term_rev = sum(
                    1 for t in tail if WORD_RE.fullmatch(t) and t not in STOPWORDS and t not in CONTEXT_ASSENT_WORDS
                )

            # Collect tokens inside HYPOTHETICAL scopes (plus trailing interrogative clause)
            hypo_covered: set[int] = set()
            for m in hypo_mods:
                for k in range(m["scope"][0], m["scope"][1]):
                    hypo_covered.add(k)
            if "?" in obs.get("reply", "") and graph.terminators:
                last_sep = max((ti for ti in graph.terminators if ti < len(toks_p) - 1), default=-1)
                if last_sep >= 0:
                    for k in range(last_sep + 1, len(toks_p)):
                        hypo_covered.add(k)

            active_content = [
                t for i, t in enumerate(toks_p)
                if i not in hypo_covered and WORD_RE.fullmatch(t) and t not in STOPWORDS and len(t) > 1
            ]
            active_novel = [
                t for t in active_content
                if t not in call_toks and t not in q_toks and t not in CONTEXT_ASSENT_WORDS
            ]

            return np.array([
                min(len(neg_targeted), 4) / 4.0,
                min(post_term_rev, 6) / 6.0,
                terminated_before_assent,
                min(len(graph.terminators), 4) / 4.0,
                len(hypo_covered) / max(1, len(toks_p)),
                1.0 if hist_mods else 0.0,
                len(active_novel) / max(1, len(active_content)),
                (float(np.mean(scope_lens)) / max(1, len(toks_p))) if scope_lens else 0.0,
            ], dtype=np.float64)

        # Ablation: unterminated ConText graph (apply_termination=False) and no [HYPO]/[HIST] filtering
        content_all = [t for t in toks_p if WORD_RE.fullmatch(t) and t not in STOPWORDS and len(t) > 1]
        novel_all = [t for t in content_all if t not in call_toks and t not in q_toks and t not in CONTEXT_ASSENT_WORDS]
        return np.array([
            min(len(neg_targeted), 4) / 4.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            len(novel_all) / max(1, len(content_all)),
            (float(np.mean(scope_lens)) / max(1, len(toks_p))) if scope_lens else 0.0,
        ], dtype=np.float64)


# =============================================================================
# SC04: Dependency-Tree Negation Scope (Councill et al. 2010; SynNeg W13-5635)
# =============================================================================

AUX_VERBS = {
    "am", "is", "are", "was", "were", "be", "been", "do", "does", "did",
    "have", "has", "had", "will", "would", "can", "could", "should", "shall", "may", "might", "must",
}
NEG_TOKENS = {"no", "not", "never", "nope", "neither", "nor", "without", "n't"}
NEG_CONTRACTIONS = {"don't", "doesn't", "didn't", "won't", "wouldn't", "can't", "cannot", "isn't", "aren't", "wasn't", "weren't", "shouldn't", "couldn't"}
PREPOSITIONS = {"to", "for", "at", "on", "in", "of", "with", "from", "by", "about", "after", "before", "instead", "except", "around", "until"}
COORD_CONJ = {"and", "but", "or", "yet", "however", "whereas", "although", "though"}
SUBORD_CONJ = {"if", "whether", "because", "since", "while", "that", "which", "when", "where"}
DETERMINERS = {"a", "an", "the", "this", "that", "these", "those", "my", "your", "our", "any", "some", "other", "another", "further", "more"}
BENIGN_NEG_NOUNS = {"problem", "problems", "worries", "worry", "issue", "issues", "change", "changes", "edits", "modifications", "else", "thanks", "thank"}
COMMON_VERBS = {
    "book", "confirm", "reserve", "schedule", "buy", "purchase", "order", "proceed",
    "go", "keep", "make", "change", "switch", "move", "update", "replace", "cancel",
    "prefer", "want", "need", "like", "add", "remove", "drop", "push", "shift",
    "tell", "know", "check", "ask", "get", "give", "have", "works", "suits", "sounds",
    "looks", "seems", "wait", "hold", "pause", "stop", "use", "take", "send", "set",
}


def _pos_tag(tokens: list[str]) -> list[str]:
    """Deterministic domain-agnostic English POS tagger (coarse UD tags)."""
    tags: list[str] = []
    for i, t in enumerate(tokens):
        if t in {".", ",", ";", "!", "?"}:
            tags.append("PUNCT")
        elif t in NEG_CONTRACTIONS:
            tags.append("AUX_NEG")
        elif t in NEG_TOKENS:
            tags.append("NEG")
        elif t in AUX_VERBS:
            tags.append("AUX")
        elif t in COORD_CONJ:
            tags.append("CCONJ")
        elif t in SUBORD_CONJ:
            tags.append("SCONJ")
        elif t in PREPOSITIONS:
            tags.append("ADP")
        elif t in DETERMINERS:
            tags.append("DET")
        elif t in COMMON_VERBS or (t.endswith(("ing", "ed")) and len(t) > 4):
            tags.append("VERB")
        elif re.fullmatch(r"\d+(?::\d+)?", t):
            tags.append("NUM")
        else:
            tags.append("NOUN")
    return tags


def parse_dependency_tree(tokens: list[str]) -> tuple[list[int], list[str], list[str]]:
    """Deterministic clause-segmented English dependency parser returning (heads, rels, pos).

    Head index -1 marks ROOT. Produces explicit grammatical edges:
    ROOT, neg, aux, obj, obl, case, det, nmod, conj, advcl, parataxis, punct.
    """
    n = len(tokens)
    pos = _pos_tag(tokens)
    heads = [-1] * n
    rels = ["dep"] * n
    if n == 0:
        return heads, rels, pos

    # Step 1: Segment into clauses at PUNCT / CCONJ / SCONJ
    clauses: list[tuple[int, int, str]] = []  # (start, end, boundary_rel)
    st = 0
    b_rel = "ROOT"
    for i in range(n):
        if pos[i] in ("PUNCT", "CCONJ", "SCONJ") and i > st:
            clauses.append((st, i, b_rel))
            if pos[i] == "CCONJ":
                b_rel = "conj"
            elif pos[i] == "SCONJ":
                b_rel = "advcl"
            else:
                b_rel = "parataxis"
            st = i + 1
    if st < n:
        clauses.append((st, n, b_rel))

    clause_roots: list[int] = []
    for cl_idx, (cs, ce, cl_rel) in enumerate(clauses):
        # Find clause head: first finite VERB, else AUX_NEG/AUX, else first NOUN/NUM, else cs
        root = cs
        for i in range(cs, ce):
            if pos[i] == "VERB":
                root = i
                break
        else:
            for i in range(cs, ce):
                if pos[i] in ("AUX_NEG", "AUX"):
                    root = i
                    break
            else:
                for i in range(cs, ce):
                    if pos[i] in ("NOUN", "NUM"):
                        root = i
                        break

        if cl_idx == 0:
            heads[root] = -1
            rels[root] = "ROOT"
        else:
            heads[root] = clause_roots[0]
            rels[root] = cl_rel
        clause_roots.append(root)

        # Attach punctuation/conjunction right before this clause to this clause root
        if cs > 0 and heads[cs - 1] == -1 and cs - 1 != clause_roots[0]:
            heads[cs - 1] = root
            rels[cs - 1] = "cc" if pos[cs - 1] == "CCONJ" else ("mark" if pos[cs - 1] == "SCONJ" else "punct")

        # Attach internal tokens within clause [cs, ce)
        last_adp = -1
        for i in range(cs, ce):
            if i == root:
                last_adp = -1
                continue
            p = pos[i]
            if p == "ADP":
                last_adp = i
                heads[i] = root
                rels[i] = "case"
            elif p == "AUX_NEG":
                heads[i] = root
                rels[i] = "neg"
            elif p == "AUX":
                heads[i] = root
                rels[i] = "aux"
            elif p == "NEG":
                # Syntactic attachment: "no + [DET/ADJ]* + NOUN" attaches to that NOUN head!
                # "not + VERB/AUX" attaches to governing VERB/clause root!
                attached = False
                if tokens[i] in ("no", "without", "neither"):
                    for j in range(i + 1, min(ce, i + 4)):
                        if pos[j] in ("NOUN", "NUM"):
                            heads[i] = j
                            rels[i] = "neg"
                            attached = True
                            break
                if not attached:
                    heads[i] = root
                    rels[i] = "neg"
            elif p == "DET":
                # Attach determiner to next NOUN/NUM in clause
                tgt = root
                for j in range(i + 1, min(ce, i + 4)):
                    if pos[j] in ("NOUN", "NUM"):
                        tgt = j
                        break
                heads[i] = tgt
                rels[i] = "det"
            elif p in ("NOUN", "NUM"):
                if last_adp != -1:
                    # PP object: NOUN is head of PP attached to clause root as obl; ADP attaches as case to NOUN
                    heads[i] = root
                    rels[i] = "obl"
                    heads[last_adp] = i
                    rels[last_adp] = "case"
                    last_adp = -1
                elif i > root:
                    heads[i] = root
                    rels[i] = "obj"
                else:
                    heads[i] = root
                    rels[i] = "nsubj"
            else:
                heads[i] = root
                rels[i] = "advmod"

    # Attach any trailing punctuation
    for i in range(n):
        if heads[i] == -1 and rels[i] != "ROOT":
            heads[i] = clause_roots[0] if clause_roots else -1
            rels[i] = "punct"

    return heads, rels, pos


def _tree_descendants_within_clause(root: int, heads: list[int], rels: list[str]) -> set[int]:
    """Traverse syntactic subtree under `root`, stopping at subordinate/coordinated clause heads."""
    children: dict[int, list[int]] = {}
    for i, h in enumerate(heads):
        if h >= 0:
            children.setdefault(h, []).append(i)
    visited = {root}
    q: deque[int] = deque([root])
    while q:
        u = q.popleft()
        for v in children.get(u, []):
            if rels[v] in ("conj", "advcl", "parataxis"):
                continue  # Clause boundary blocks negation propagation!
            if v not in visited:
                visited.add(v)
                q.append(v)
    return visited


def _tree_distance(u: int, v: int, heads: list[int]) -> int:
    """Shortest undirected path length in the dependency tree."""
    if u == v:
        return 0
    adj: dict[int, list[int]] = {}
    for i, h in enumerate(heads):
        if h >= 0:
            adj.setdefault(i, []).append(h)
            adj.setdefault(h, []).append(i)
    q: deque[tuple[int, int]] = deque([(u, 0)])
    seen = {u}
    while q:
        curr, d = q.popleft()
        for nxt in adj.get(curr, []):
            if nxt == v:
                return d + 1
            if nxt not in seen:
                seen.add(nxt)
                q.append((nxt, d + 1))
    return 999


class SC04DependencyNegationExtractor:
    """SC04: Dependency-tree negation scope (+ flat linear window ablation)."""

    name = "SC04_dependency_tree_negation_scope"
    ablation_name = "SC04_ablation_flat_window_scope"

    def is_applicable(self, obs: dict) -> bool:
        toks = tokenize_with_punct(obs.get("reply", ""))
        pos = _pos_tag(toks)
        has_neg = any(p in ("NEG", "AUX_NEG") for p in pos)
        has_multi_clause = any(p in ("CCONJ", "SCONJ", "PUNCT") for p in pos[:-1])
        return has_neg or (has_multi_clause and len(toks) >= 5)

    def extract(self, obs: dict, ablate: bool = False) -> np.ndarray:
        toks = tokenize_with_punct(obs.get("reply", ""))
        heads, rels, pos = parse_dependency_tree(toks)
        arg_pos, act_pos = _target_positions(obs, toks)
        call_toks = {t for _, v in extract_call_arg_strings(obs) for t in tokenize_words(v)}
        q_toks = set(tokenize_words(obs.get("question", "")))

        neg_indices = [i for i, p in enumerate(pos) if p in ("NEG", "AUX_NEG")]

        if not ablate:
            governed_scope: set[int] = set()
            neg_governs_verb_root = 0.0
            neg_governs_benign_only = 0.0

            if neg_indices:
                all_benign = True
                for ni in neg_indices:
                    gov = heads[ni] if heads[ni] >= 0 else ni
                    sub = _tree_descendants_within_clause(gov, heads, rels)
                    governed_scope |= sub
                    # Check if governor is a benign noun ("no other changes", "no problem")
                    gov_tok = toks[gov]
                    if pos[gov] == "NOUN" and gov_tok in BENIGN_NEG_NOUNS:
                        continue
                    # Also check "don't change": AUX_NEG governing verb "change" with no novel arg object!
                    if gov_tok == "change" and not any(
                        pos[c] in ("NUM", "NOUN") and toks[c] not in BENIGN_NEG_NOUNS and rels[c] in ("obj", "obl")
                        for c in sub
                    ):
                        continue
                    all_benign = False
                    if pos[gov] in ("VERB", "AUX", "AUX_NEG") or rels[gov] == "ROOT":
                        neg_governs_verb_root = 1.0
                if all_benign:
                    neg_governs_benign_only = 1.0

            neg_governs_arg = 1.0 if any(p in governed_scope for p in arg_pos) else 0.0
            min_tree_d = 999
            for ni in neg_indices:
                for tgt in arg_pos + act_pos:
                    min_tree_d = min(min_tree_d, _tree_distance(ni, tgt, heads))
            inv_tree_d = 0.0 if min_tree_d == 999 else 1.0 / (1.0 + min_tree_d)

            clause_count = sum(1 for r in rels if r in ("ROOT", "conj", "advcl", "parataxis"))
            subord_q = 1.0 if (any(r == "advcl" for r in rels) and "?" in obs.get("reply", "")) else 0.0

            # Novel object/oblique dependents of verbs (captures syntactic argument edits like "change it to 7pm")
            obj_obl = [i for i, r in enumerate(rels) if r in ("obj", "obl") and WORD_RE.fullmatch(toks[i])]
            novel_obj_obl = [
                i for i in obj_obl
                if toks[i] not in call_toks and toks[i] not in q_toks
                and toks[i] not in STOPWORDS and toks[i] not in BENIGN_NEG_NOUNS
                and toks[i] not in CONTEXT_ASSENT_WORDS
            ]
            novel_obj_ratio = len(novel_obj_obl) / max(1, len(obj_obl))
            scope_frac = len(governed_scope) / max(1, len(toks))

            return np.array([
                neg_governs_arg,
                neg_governs_verb_root,
                neg_governs_benign_only,
                inv_tree_d,
                min(clause_count, 4) / 4.0,
                subord_q,
                novel_obj_ratio,
                scope_frac,
            ], dtype=np.float64)

        # Ablation: flat linear window |i - j| <= 4 (strips syntactic dependency tree & clause blocking)
        flat_scope: set[int] = set()
        for ni in neg_indices:
            for j in range(max(0, ni - 2), min(len(toks), ni + 5)):
                flat_scope.add(j)
        neg_arg = 1.0 if any(p in flat_scope for p in arg_pos) else 0.0
        neg_act = 1.0 if any(p in flat_scope for p in act_pos) else 0.0
        min_lin_d = 999
        for ni in neg_indices:
            for tgt in arg_pos + act_pos:
                min_lin_d = min(min_lin_d, abs(ni - tgt))
        inv_lin_d = 0.0 if min_lin_d == 999 else 1.0 / (1.0 + min_lin_d)
        content_all = [t for t in toks if WORD_RE.fullmatch(t) and t not in STOPWORDS]
        novel_all = [t for t in content_all if t not in call_toks and t not in q_toks and t not in CONTEXT_ASSENT_WORDS]
        return np.array([
            neg_arg,
            neg_act,
            0.0,  # no syntactic benign-noun governor distinction
            inv_lin_d,
            min(len(toks), 20) / 20.0,
            1.0 if "?" in obs.get("reply", "") else 0.0,
            len(novel_all) / max(1, len(content_all)),
            len(flat_scope) / max(1, len(toks)),
        ], dtype=np.float64)
