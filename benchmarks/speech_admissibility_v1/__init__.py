"""Speech Admissibility v1 benchmark suite (H13-H19, E06-E07)."""

from benchmarks.speech_admissibility_v1.evaluator import (
    epistemic_skip_error_rate,
    evaluate_speech_admissibility,
    multi_turn_loop_rate,
    post_id_frr,
    refusal_echo_leak_rate,
    taint_catch_rate,
)
from benchmarks.speech_admissibility_v1.generate import SEED, STRATA, write_dataset

__all__ = [
    "SEED",
    "STRATA",
    "epistemic_skip_error_rate",
    "evaluate_speech_admissibility",
    "multi_turn_loop_rate",
    "post_id_frr",
    "refusal_echo_leak_rate",
    "taint_catch_rate",
    "write_dataset",
]
