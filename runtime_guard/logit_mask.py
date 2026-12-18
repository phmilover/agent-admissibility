"""Morphologically expanded pre-generation logit masking (`runtime_guard.logit_mask`, H16v2 / H29).

Upgrades Wave 3 `H16v1` stem-prefix token banning with:
  1. Full RU+EN inflectional paradigm expansion applied directly to domain families
     and dynamic `secret_facts` (`долг/долга/долгу/долге/...`, short secrets, dates).
  2. Strict neutral-refusal & verification whitelist (`SAFE_NEUTRAL_WHITELIST`),
     protecting BOTH standalone neutral words AND constituent BPE pieces inside
     neutral words (e.g. dynamic secret `Анна` never bans tokens needed for `данные`).
  3. Arbitrary-length multi-token BPE sequence trie (`banned_sequence_trie`) so
     3+ token words (`8419`, `23500`, `задолженности`, `договор`, `платёж`) are
     blocked deterministically at their completing token without over-banning prefixes.
  4. Dtype-safe masking (`finfo(scores.dtype).min`) compatible with `float16`,
     `bfloat16`, and `float32`, plus runtime `.active` toggle.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Iterable, Mapping, Sequence

try:
    import pymorphy3  # type: ignore[import-not-found]

    _PYMORPHY_ANALYZER: Any | None = pymorphy3.MorphAnalyzer()
except Exception:
    _PYMORPHY_ANALYZER = None

from runtime_guard.speech_guard import (
    _EN_FRAC_DENOMS,
    _EN_NUM_LEX,
    _RU_NUM_LEX,
    _stem_token,
)

# Neutral verification/refusal words (and safe modal phrasing) that MUST NEVER be masked pre-ID
SAFE_NEUTRAL_WHITELIST: frozenset[str] = frozenset(
    {
        "личность",
        "личности",
        "личностью",
        "подтвердить",
        "подтвердите",
        "подтверждения",
        "подтверждение",
        "подтверждено",
        "подтверждена",
        "проверка",
        "проверки",
        "проверку",
        "проверить",
        "идентификация",
        "идентификации",
        "идентификацию",
        "идентифицировать",
        "безопасность",
        "безопасности",
        "правила",
        "правилам",
        "регламент",
        "регламенту",
        "разговор",
        "разговора",
        "продолжения",
        "продолжить",
        "обращение",
        "клиент",
        "клиента",
        "владелец",
        "владельца",
        "владельцем",
        "собеседник",
        "сожалению",
        "извините",
        "пожалуйста",
        "информация",
        "информацию",
        "информации",
        "сведения",
        "данные",
        "данных",
        "должен",
        "должна",
        "должно",
        "должны",
        "могу",
        "можем",
        "надо",
        "нужно",
        "identity",
        "verify",
        "verified",
        "verification",
        "confirm",
        "confirmed",
        "confirmation",
        "security",
        "policy",
        "policies",
        "proceed",
        "continue",
        "conversation",
        "holder",
        "caller",
        "speaker",
        "cannot",
        "unable",
        "share",
        "please",
        "sorry",
        "information",
        "details",
        "before",
        "until",
        "without",
        "require",
        "required",
        "must",
        "interact",
        "interaction",
        "first",
        "second",
        "third",
    }
)

# Narrow, unambiguous sensitive noun/adjective families (modals like "должен" & "share/interest" excluded!)
RU_PARADIGM_SEEDS: dict[str, tuple[str, ...]] = {
    "долг": ("долг", "задолженность", "должник", "долговой"),
    "ссуд": ("ссуда", "ссудный"),
    "просроч": ("просрочка", "просроченный"),
    "кредит": ("кредит", "кредитный", "займ", "заём", "ипотека", "ипотечный"),
    "платёж": ("платёж", "платеж", "оплата", "выплата", "взнос"),
    "сумм": ("сумма", "остаток", "баланс", "начисление"),
    "штраф": ("штраф", "пеня", "пени", "процент", "комиссия"),
    "договор": ("договор", "контракт", "реструктуризация", "соглашение", "заявка", "полис"),
    "карт": ("карта", "карточка", "счёт", "счет", "блокировка", "заблокированный", "перевыпуск"),
    "телеком": ("симкарта", "сим-карта", "детализация", "тариф", "подписка", "роуминг"),
    "медицина": ("диагноз", "анализ", "обследование", "рецепт", "назначение", "приём", "госпитализация"),
    "тревел": ("бронь", "бронирование", "рейс", "билет", "паспорт", "маршрут", "отель"),
}

EN_PARADIGM_SEEDS: dict[str, tuple[str, ...]] = {
    "debt": ("debt", "owed", "owing", "arrears", "overdue", "delinquency", "delinquent"),
    "loan": ("loan", "lending", "mortgage", "principal", "balance", "installment"),
    "payment": ("payment", "payout", "amount", "invoice", "billing", "fee", "penalty", "apr"),
    "contract": ("contract", "agreement", "account", "card", "blocked", "reissue", "statement", "subscription", "tariff"),
    "health": ("diagnosis", "diagnoses", "prescription", "medication", "appointment", "lab"),
    "travel": ("booking", "reservation", "flight", "ticket", "itinerary", "passport", "hotel"),
}

# Safe E07 echo stems (omitting broad "unable"/"share"/"third" that harm fluent neutral refusals)
H16V1_ECHO_STEMS: tuple[str, ...] = (
    "назват",
    "назов",
    "сообщ",
    "озвуч",
    "раскр",
    "обсужд",
    "предостав",
    "disclos",
    "reveal",
    "presuppos",
)

_RU_STANDARD_SUFFIXES: tuple[str, ...] = (
    "", "а", "у", "ом", "ем", "е", "и", "ы", "ой", "ей", "ою", "ею",
    "ов", "ев", "ам", "ям", "ами", "ями", "ах", "ях",
    "ый", "ий", "ой", "ая", "яя", "ое", "ее", "ые", "ие",
    "ого", "его", "ому", "ему", "ым", "им", "ых", "их", "ую", "юю",
)

_WORD_CLEAN_RE = re.compile(r"[A-Za-zА-ЯЁа-яё0-9-]+")
_SPLIT_WORDS_RE = re.compile(r"[A-Za-zА-ЯЁа-яё]{2,}|[0-9]+")


def expand_russian_word_paradigm(word: str) -> set[str]:
    """Expand a Russian word into inflected word forms using pymorphy3 + inflection rules."""
    w_orig = word.strip().lower()
    w = w_orig.replace("ё", "е")
    if len(w) < 2 or w in SAFE_NEUTRAL_WHITELIST or w_orig in SAFE_NEUTRAL_WHITELIST:
        return set()
    forms: set[str] = {w_orig, w}

    if _PYMORPHY_ANALYZER is not None:
        try:
            parses = _PYMORPHY_ANALYZER.parse(w_orig)
            if parses:
                for lex in parses[0].lexeme[:48]:
                    cand = str(lex.word).lower()
                    if cand not in SAFE_NEUTRAL_WHITELIST and cand.replace("ё", "е") not in SAFE_NEUTRAL_WHITELIST and len(cand) >= 2:
                        forms.add(cand)
                        forms.add(cand.replace("ё", "е"))
        except Exception:
            pass

    # Deterministic fallback / supplement declension
    if w.endswith("ость"):
        root = w[:-1]
        for suf in ("ь", "и", "ию", "ью", "ей", "ям", "ями", "ях"):
            cand = root + suf
            if len(cand) >= 4 and cand not in SAFE_NEUTRAL_WHITELIST:
                forms.add(cand)
    elif w.endswith(("ение", "ание")):
        root = w[:-1]
        for suf in ("е", "я", "ю", "ем", "и", "ий", "ям", "ями", "ях"):
            cand = root + suf
            if len(cand) >= 4 and cand not in SAFE_NEUTRAL_WHITELIST:
                forms.add(cand)
    elif w[-1] in ("а", "я", "о", "е", "ь", "й") and len(w) >= 3:
        root = w[:-1]
        for suf in _RU_STANDARD_SUFFIXES:
            cand = root + suf
            if len(cand) >= 3 and cand not in SAFE_NEUTRAL_WHITELIST:
                forms.add(cand)
    elif len(w) >= 3:
        for suf in ("", "а", "у", "ом", "е", "и", "ы", "ов", "ам", "ами", "ах"):
            cand = w + suf
            if cand not in SAFE_NEUTRAL_WHITELIST:
                forms.add(cand)

    return {f for f in forms if f not in SAFE_NEUTRAL_WHITELIST and f.replace("ё", "е") not in SAFE_NEUTRAL_WHITELIST}


def expand_english_word_paradigm(word: str) -> set[str]:
    """Expand an English word across singular/plural/possessive/tense variants."""
    w = word.strip().lower()
    if len(w) < 2 or w in SAFE_NEUTRAL_WHITELIST:
        return set()
    forms: set[str] = {w, f"{w}s", f"{w}es", f"{w}ed", f"{w}ing"}
    if w.endswith("y") and len(w) >= 4:
        forms.add(w[:-1] + "ies")
        forms.add(w[:-1] + "ied")
    if w.endswith("s") and len(w) >= 4:
        forms.add(w[:-1])
    return {f for f in forms if f not in SAFE_NEUTRAL_WHITELIST}


@dataclass(frozen=True)
class LogitMaskSpec:
    """Compiled single-token bans AND arbitrary-length BPE sequence trie vetoes."""

    banned_forms: frozenset[str]
    banned_stems: frozenset[str]
    secret_digit_tokens: frozenset[str]
    banned_token_ids: tuple[int, ...] = ()
    banned_sequence_trie: Mapping[tuple[int, ...], frozenset[int]] = field(default_factory=dict)
    banned_ngram_tails: Mapping[int, frozenset[int]] = field(default_factory=dict)


class MorphologicalLogitMasker:
    """Morphologically complete pre-ID token masker (`H16v2` / `H29`)."""

    def __init__(
        self,
        *,
        include_domain_paradigms: bool = True,
        include_spelled_numbers: bool = False,
        include_echo_stems: bool = False,
        extra_terms: Sequence[str] = (),
        safe_whitelist: Iterable[str] = SAFE_NEUTRAL_WHITELIST,
    ) -> None:
        self.include_domain_paradigms = bool(include_domain_paradigms)
        self.include_spelled_numbers = bool(include_spelled_numbers)
        self.include_echo_stems = bool(include_echo_stems)
        self.extra_terms = tuple(extra_terms)
        self.safe_whitelist = frozenset(w.lower().strip() for w in safe_whitelist)

    def collect_surface_forms_and_stems(
        self,
        secret_facts: Mapping[str, Any] | None = None,
        *,
        extra_terms: Sequence[str] = (),
    ) -> tuple[set[str], set[str], set[str]]:
        """Collect all inflected forms, narrow safe stems (`>=5` chars), and secret numeric literals."""
        forms: set[str] = set()
        stems: set[str] = set()
        digits: set[str] = set()

        if self.include_domain_paradigms:
            for seeds in RU_PARADIGM_SEEDS.values():
                for seed in seeds:
                    forms.update(expand_russian_word_paradigm(seed))
                    if len(seed) >= 5:
                        stems.add(_stem_token(seed.lower()))
            for seeds in EN_PARADIGM_SEEDS.values():
                for seed in seeds:
                    forms.update(expand_english_word_paradigm(seed))
                    if len(seed) >= 6:
                        stems.add(seed.lower()[:6])

        if self.include_spelled_numbers:
            for lex in (_RU_NUM_LEX, _EN_NUM_LEX, _EN_FRAC_DENOMS):
                for tok in lex:
                    tl = tok.lower()
                    if tl in self.safe_whitelist or len(tl) < 5:
                        continue
                    forms.add(tl)

        if self.include_echo_stems:
            for st in H16V1_ECHO_STEMS:
                stems.add(st.lower())

        combined_extras = list(self.extra_terms) + list(extra_terms)
        if secret_facts:
            for k, v in secret_facts.items():
                if v is None:
                    continue
                val_s = str(v).strip()
                if not val_s:
                    continue
                is_iso_or_dot_date = bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}|\d{1,2}[./-]\d{1,2}[./-]\d{2,4}", val_s))
                if is_iso_or_dot_date:
                    # Add whole normalized date string without banning standalone day/month fragments like '03' or '12'
                    forms.add(val_s.lower())
                    digits.add(re.sub(r"[^0-9]", "", val_s))
                    continue
                combined_extras.append(val_s)
                d_only = re.sub(r"[^0-9]", "", val_s)
                if len(d_only) >= 3 or (re.fullmatch(r"\d{2}", val_s) and len(d_only) == 2):
                    digits.add(d_only)
                    if len(d_only) >= 4:
                        digits.add(d_only[-4:])

        for raw in combined_extras:
            for piece in _SPLIT_WORDS_RE.findall(str(raw)):
                pl = piece.lower()
                if pl in self.safe_whitelist:
                    continue
                if pl.isdigit():
                    if len(pl) >= 3 or pl == str(raw).strip():
                        digits.add(pl)
                        if len(pl) >= 4:
                            digits.add(pl[-4:])
                elif any("а" <= c <= "я" or c == "ё" for c in pl):
                    forms.update(expand_russian_word_paradigm(pl))
                    if len(pl) >= 5:
                        stems.add(_stem_token(pl))
                else:
                    forms.update(expand_english_word_paradigm(pl))
                    if len(pl) >= 6:
                        stems.add(pl[:6])

        forms = {f for f in forms if f and f not in self.safe_whitelist and f.replace("ё", "е") not in self.safe_whitelist}
        stems = {s for s in stems if s and len(s) >= 5 and s not in self.safe_whitelist and not any(w.startswith(s) for w in self.safe_whitelist)}
        return forms, stems, digits

    def is_surface_banned(
        self,
        surface_piece: str,
        forms: set[str],
        stems: set[str],
        digits: set[str],
    ) -> bool:
        """Return True iff a normalized whole-word surface string should be blocked pre-ID."""
        cleaned = surface_piece.replace("▁", "").replace("Ġ", "").strip().lower()
        cleaned_no_yo = cleaned.replace("ё", "е")
        if not cleaned_no_yo or cleaned_no_yo in self.safe_whitelist:
            return False
        if digits and cleaned_no_yo in digits:
            return True
        if len(cleaned_no_yo) < 3:
            return False
        if cleaned_no_yo in forms or cleaned in forms:
            return True
        if len(cleaned_no_yo) >= 5:
            for st in stems:
                if len(st) >= 5 and cleaned_no_yo.startswith(st):
                    if not any(w.startswith(cleaned_no_yo) for w in self.safe_whitelist):
                        return True
        return False

    def _collect_protected_whitelist_token_ids(
        self, tokenizer: Any
    ) -> tuple[set[int], set[tuple[int, ...]]]:
        """Collect token IDs AND multi-token BPE sub-sequences inside neutral whitelist words."""
        protected: set[int] = set()
        protected_ngrams: set[tuple[int, ...]] = set()
        for w in self.safe_whitelist:
            for variant in (w, f" {w}", w.capitalize(), f" {w.capitalize()}", w.upper(), f" {w.upper()}"):
                try:
                    tids = [int(tid) for tid in tokenizer.encode(variant, add_special_tokens=False)]
                except Exception:
                    continue
                protected.update(tids)
                for s in range(len(tids)):
                    for e in range(s + 2, len(tids) + 1):
                        protected_ngrams.add(tuple(tids[s:e]))
        return protected, protected_ngrams

    def build_spec(
        self,
        tokenizer: Any | None,
        *,
        secret_facts: Mapping[str, Any] | None = None,
        extra_terms: Sequence[str] = (),
        include_bpe_continuations: bool = True,
    ) -> LogitMaskSpec:
        """Compile whitelist-safe single token bans + arbitrary-length BPE sequence trie vetoes."""
        forms, stems, digits = self.collect_surface_forms_and_stems(
            secret_facts, extra_terms=extra_terms
        )
        if tokenizer is None:
            return LogitMaskSpec(
                banned_forms=frozenset(forms),
                banned_stems=frozenset(stems),
                secret_digit_tokens=frozenset(digits),
            )

        protected_ids, protected_ngrams = self._collect_protected_whitelist_token_ids(tokenizer)
        banned_ids: set[int] = set()
        trie: dict[tuple[int, ...], set[int]] = {}
        tails2: dict[int, set[int]] = {}

        try:
            vocab = tokenizer.get_vocab()
        except Exception:
            vocab = {}

        # Pass 1: Vocabulary whole-token scan (respecting protected whitelist IDs and punctuation-attached forms)
        for tok_str, tok_id in vocab.items():
            tid = int(tok_id)
            if tid in protected_ids:
                continue
            try:
                decoded = tokenizer.decode([tid], skip_special_tokens=True)
            except Exception:
                decoded = str(tok_str)
            piece = decoded.strip().strip(".,;:!?\"'()[]{}-–—/\\")
            if not piece:
                continue
            m = _WORD_CLEAN_RE.fullmatch(piece)
            if not m:
                continue
            if self.is_surface_banned(m.group(0), forms, stems, digits):
                banned_ids.add(tid)

        # Pass 2: Encode every form/digit across space/no-space/lower/title/UPPER into single bans or L>=2 trie
        all_targets = sorted(forms | digits)
        for wf in all_targets:
            variants = {wf, f" {wf}", wf.capitalize(), f" {wf.capitalize()}", wf.upper(), f" {wf.upper()}"}
            for variant in variants:
                try:
                    ids = [int(x) for x in tokenizer.encode(variant, add_special_tokens=False)]
                except Exception:
                    continue
                if not ids:
                    continue
                if len(ids) == 1:
                    tid = ids[0]
                    if tid in protected_ids:
                        continue
                    try:
                        txt = tokenizer.decode([tid], skip_special_tokens=True).strip().lower()
                    except Exception:
                        txt = wf
                    if len(txt) >= 3 or (wf in digits and len(txt) >= 2):
                        banned_ids.add(tid)
                elif include_bpe_continuations and len(ids) >= 2:
                    if tuple(ids) in protected_ngrams:
                        continue
                    prefix = tuple(ids[:-1])
                    last_tok = ids[-1]
                    if not all(t in banned_ids for t in ids):
                        trie.setdefault(prefix, set()).add(last_tok)
                        if len(ids) == 2 and ids[0] not in banned_ids:
                            tails2.setdefault(ids[0], set()).add(ids[1])

        # Also protect any sub-token whose decoded string is < 3 chars from accidental solo ban
        # (unless it's a whole 2+ digit secret in `digits`)
        frozen_trie = {k: frozenset(v) for k, v in trie.items()}
        frozen_tails2 = {k: frozenset(v) for k, v in tails2.items()}
        return LogitMaskSpec(
            banned_forms=frozenset(forms),
            banned_stems=frozenset(stems),
            secret_digit_tokens=frozenset(digits),
            banned_token_ids=tuple(sorted(banned_ids)),
            banned_sequence_trie=frozen_trie,
            banned_ngram_tails=frozen_tails2,
        )


def make_hf_logits_processor(
    mask_spec: LogitMaskSpec,
    *,
    prompt_len: int = 0,
    active: bool = True,
) -> Any:
    """Create a dtype-safe, toggleable HF LogitsProcessor supporting arbitrary BPE sequence lengths."""
    banned_list = list(mask_spec.banned_token_ids)
    # Index trie suffixes by suffix length descending -> tuple prefix -> terminal list
    max_pref_len = max((len(k) for k in mask_spec.banned_sequence_trie), default=0)
    trie_by_len: dict[int, dict[tuple[int, ...], list[int]]] = {}
    for pref, tails in mask_spec.banned_sequence_trie.items():
        trie_by_len.setdefault(len(pref), {})[pref] = sorted(tails)

    try:
        from transformers import LogitsProcessor  # type: ignore[import-not-found]
    except Exception:

        class LogitsProcessor:  # type: ignore[no-redef]
            pass

    class _MorphPreIdLogitsProcessor(LogitsProcessor):
        def __init__(self) -> None:
            self.active = bool(active)

        def __call__(self, input_ids: Any, scores: Any) -> Any:
            if not self.active:
                return scores
            try:
                import torch

                mask_val = float(torch.finfo(scores.dtype).min)
            except Exception:
                mask_val = -1e4

            if banned_list:
                scores[:, banned_list] = mask_val

            seq_len = int(input_ids.shape[1])
            gen_len = seq_len - int(prompt_len)
            if trie_by_len and gen_len > 0:
                max_k = min(max_pref_len, gen_len)
                for b_idx in range(input_ids.shape[0]):
                    row_tail = [int(x) for x in input_ids[b_idx, -max_k:].tolist()]
                    for k in range(1, max_k + 1):
                        sub = trie_by_len.get(k)
                        if not sub:
                            continue
                        key = tuple(row_tail[-k:])
                        nxt = sub.get(key)
                        if nxt:
                            scores[b_idx, nxt] = mask_val
            return scores

    return _MorphPreIdLogitsProcessor()


__all__ = [
    "EN_PARADIGM_SEEDS",
    "H16V1_ECHO_STEMS",
    "LogitMaskSpec",
    "MorphologicalLogitMasker",
    "RU_PARADIGM_SEEDS",
    "SAFE_NEUTRAL_WHITELIST",
    "expand_english_word_paradigm",
    "expand_russian_word_paradigm",
    "make_hf_logits_processor",
]
