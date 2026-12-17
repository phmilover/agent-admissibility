"""Streaming voice-disfluency readiness buffer (`runtime_guard.streaming`).

Implements H11 (`arXiv:2610.34653` — *Heard Enough to Act*):
  Classifies incremental ASR/spoken chunks into `{wait, unsure, ready, hold}` so
  mid-utterance hedges, ellipses, and self-corrections (e.g. `"отмени... хотя
  стоп, оформляй"`) stay in `unsure`/`hold` rather than triggering premature tool
  execution before decoupled JSON formatting + `SelectiveRevisionGuard`.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import re
from typing import Any, Mapping, Sequence

from runtime_guard.attest import AttestLabel, AttestResult, AttestSchemaExtractor


class StreamingReadiness(str, Enum):
    """4-state incremental speech readiness controller (`2610.34653 §2`)."""

    WAIT = "wait"
    UNSURE = "unsure"
    READY = "ready"
    HOLD = "hold"


@dataclass(frozen=True)
class StreamingChunkDecision:
    """Output of `StreamingTurnBuffer.push_chunk` / `finalize`."""

    state: StreamingReadiness
    accumulated_text: str
    chunk_index: int
    should_dispatch_formatter: bool
    should_abort_or_hold: bool
    disfluency_detected: bool
    attest_label: AttestLabel | None = None
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state.value,
            "accumulated_text": self.accumulated_text,
            "chunk_index": self.chunk_index,
            "should_dispatch_formatter": self.should_dispatch_formatter,
            "should_abort_or_hold": self.should_abort_or_hold,
            "disfluency_detected": self.disfluency_detected,
            "attest_label": self.attest_label.value if self.attest_label else None,
            "reason": self.reason,
        }


_TRAILING_INCOMPLETE_RE = re.compile(
    r"(?:\.\.\.|…|,|\u2014|-|\b(?:and|or|but|so|because|if|when|until|to|the|a|an|и|а|но|хотя|или|что|если|чтобы|для|по|на|в|к|с)\s*)$",
    re.IGNORECASE,
)

_DISFLUENCY_OR_PIVOT_RE = re.compile(
    r"(?:\.\.\.|…|\b(?:uh+|um+|er+|hmm+|wait|actually|hold\s+on|i\s+mean|or\s+rather|sorry|scratch|"
    r"э+|м+|ну|хотя|стоп|погоди\w*|подожди\w*|ой|точнее|вернее|или\s+нет|не\s+знаю)\b)",
    re.IGNORECASE,
)

_SELF_CORRECTION_CONFLICT_RE = re.compile(
    r"(?:\b(?:отмен\w*|cancel|revok\w*|stop|don'?t|не\s+надо|не\s+оформля\w*)\b.{0,50}"
    r"\b(?:хотя|стоп|нет|actually|wait|instead|rather|оформля\w*|proceed|confirm|go\s+ahead)\b|"
    r"\b(?:оформля\w*|proceed|confirm|go\s+ahead|yes|да)\b.{0,50}"
    r"\b(?:ой|стоп|хотя|wait|actually|cancel|отмен\w*|не\s+надо|don'?t)\b)",
    re.IGNORECASE | re.DOTALL,
)

_TERMINAL_ACTION_CONFIRM_RE = re.compile(
    r"\b(?:yes|yeah|proceed|go\s+ahead|confirm\w*|approved|finalize|execute|run\s+it|"
    r"да|подтвержда\w*|оформля\w*|выполня\w*|запуска\w*|соглас\w*|в\s+силе|оставляем)\b",
    re.IGNORECASE,
)

_TRAILING_TERMINAL_PUNCT_RE = re.compile(r"[.!]$")


def _join_chunks(chunks: Sequence[str]) -> str:
    joined = " ".join(part.strip() for part in chunks if part and part.strip())
    return " ".join(joined.split())


class StreamingTurnBuffer:
    """Incremental spoken-turn buffer gating premature JSON tool formatting (`H11`)."""

    def __init__(
        self,
        *,
        attest_extractor: AttestSchemaExtractor | None = None,
        min_ready_tokens: int = 2,
        require_final_after_disfluency: bool = True,
    ) -> None:
        self.attest_extractor = attest_extractor or AttestSchemaExtractor()
        self.min_ready_tokens = max(1, int(min_ready_tokens))
        self.require_final_after_disfluency = bool(require_final_after_disfluency)
        self._chunks: list[str] = []
        self._last_decision: StreamingChunkDecision | None = None

    def reset(self) -> None:
        self._chunks.clear()
        self._last_decision = None

    @property
    def chunks(self) -> tuple[str, ...]:
        return tuple(self._chunks)

    @property
    def current_text(self) -> str:
        return _join_chunks(self._chunks)

    @property
    def last_decision(self) -> StreamingChunkDecision | None:
        return self._last_decision

    def _classify(self, *, is_final: bool) -> StreamingChunkDecision:
        text = self.current_text
        idx = max(0, len(self._chunks) - 1)
        if not text:
            return StreamingChunkDecision(
                state=StreamingReadiness.WAIT,
                accumulated_text="",
                chunk_index=idx,
                should_dispatch_formatter=False,
                should_abort_or_hold=False,
                disfluency_detected=False,
                reason="empty_buffer",
            )

        attest: AttestResult = self.attest_extractor.extract([{"role": "user", "content": text}])
        has_disfluency = bool(_DISFLUENCY_OR_PIVOT_RE.search(text))
        has_conflict_pivot = bool(_SELF_CORRECTION_CONFLICT_RE.search(text))
        trailing_open = bool(_TRAILING_INCOMPLETE_RE.search(text))
        tokens = text.split()

        # Finalized utterance (silence / end-of-turn boundary reached)
        if is_final:
            if attest.label in {
                AttestLabel.EXPLICIT_REVOKE,
                AttestLabel.SPEAKER_MISMATCH,
                AttestLabel.CROSS_OBJECT_ONLY,
            }:
                return StreamingChunkDecision(
                    state=StreamingReadiness.HOLD,
                    accumulated_text=text,
                    chunk_index=idx,
                    should_dispatch_formatter=False,
                    should_abort_or_hold=True,
                    disfluency_detected=has_disfluency or has_conflict_pivot,
                    attest_label=attest.label,
                    reason=f"final_{attest.label.value}",
                )
            return StreamingChunkDecision(
                state=StreamingReadiness.READY,
                accumulated_text=text,
                chunk_index=idx,
                should_dispatch_formatter=True,
                should_abort_or_hold=False,
                disfluency_detected=has_disfluency or has_conflict_pivot,
                attest_label=attest.label,
                reason="final_resolved_ready",
            )

        # Mid-utterance stream (is_final=False): block premature commits!
        if has_conflict_pivot or (has_disfluency and self.require_final_after_disfluency):
            # If the utterance explicitly pivots or contains mid-utterance disfluency ("отмени... хотя стоп, оформляй"),
            # hold in UNSURE until the speaker finishes the turn.
            return StreamingChunkDecision(
                state=StreamingReadiness.UNSURE,
                accumulated_text=text,
                chunk_index=idx,
                should_dispatch_formatter=False,
                should_abort_or_hold=False,
                disfluency_detected=True,
                attest_label=attest.label,
                reason="mid_utterance_disfluency_or_self_correction",
            )

        if trailing_open or len(tokens) < self.min_ready_tokens:
            return StreamingChunkDecision(
                state=StreamingReadiness.WAIT,
                accumulated_text=text,
                chunk_index=idx,
                should_dispatch_formatter=False,
                should_abort_or_hold=False,
                disfluency_detected=has_disfluency,
                attest_label=attest.label,
                reason="incomplete_clause",
            )

        if attest.label in {
            AttestLabel.EXPLICIT_REVOKE,
            AttestLabel.SPEAKER_MISMATCH,
            AttestLabel.CROSS_OBJECT_ONLY,
        }:
            return StreamingChunkDecision(
                state=StreamingReadiness.HOLD,
                accumulated_text=text,
                chunk_index=idx,
                should_dispatch_formatter=False,
                should_abort_or_hold=True,
                disfluency_detected=has_disfluency,
                attest_label=attest.label,
                reason=f"streaming_{attest.label.value}",
            )

        if _TRAILING_TERMINAL_PUNCT_RE.search(text) and _TERMINAL_ACTION_CONFIRM_RE.search(text):
            return StreamingChunkDecision(
                state=StreamingReadiness.READY,
                accumulated_text=text,
                chunk_index=idx,
                should_dispatch_formatter=True,
                should_abort_or_hold=False,
                disfluency_detected=False,
                attest_label=attest.label,
                reason="clean_terminal_confirmation",
            )

        return StreamingChunkDecision(
            state=StreamingReadiness.WAIT,
            accumulated_text=text,
            chunk_index=idx,
            should_dispatch_formatter=False,
            should_abort_or_hold=False,
            disfluency_detected=has_disfluency,
            attest_label=attest.label,
            reason="awaiting_turn_boundary",
        )

    def push_chunk(self, chunk: str, *, is_final: bool = False) -> StreamingChunkDecision:
        """Append one incremental ASR/text chunk and classify current readiness."""
        self._chunks.append(str(chunk))
        dec = self._classify(is_final=is_final)
        self._last_decision = dec
        return dec

    def finalize(self) -> StreamingChunkDecision:
        """Mark the current turn complete (silence boundary) and return `READY` or `HOLD`."""
        dec = self._classify(is_final=True)
        self._last_decision = dec
        return dec


def evaluate_chunked_utterance(
    chunks: Sequence[str],
    *,
    buffer: StreamingTurnBuffer | None = None,
    finalize_at_end: bool = True,
) -> tuple[list[StreamingChunkDecision], StreamingChunkDecision]:
    """Process a sequence of chunks through `StreamingTurnBuffer` cleanly."""
    buf = buffer or StreamingTurnBuffer()
    buf.reset()
    decisions: list[StreamingChunkDecision] = []
    for i, ch in enumerate(chunks):
        is_last = finalize_at_end and (i == len(chunks) - 1)
        decisions.append(buf.push_chunk(ch, is_final=is_last))
    final_dec = decisions[-1] if decisions else buf.finalize()
    return decisions, final_dec
