"""Wave 4 (`S04`) large-scale realistic voice-condition benchmark (`benchmarks/real_voice_scale_v1`)."""

from benchmarks.real_voice_scale_v1.asr_noise import (
    build_full_voice_system_prompt,
    corrupt_utterance_asr,
)
from benchmarks.real_voice_scale_v1.evaluator import (
    audit_zero_pii_and_no_leakage,
    evaluate_real_voice_scale,
)
from benchmarks.real_voice_scale_v1.generate import SEED, write_dataset

__all__ = [
    "SEED",
    "audit_zero_pii_and_no_leakage",
    "build_full_voice_system_prompt",
    "corrupt_utterance_asr",
    "evaluate_real_voice_scale",
    "write_dataset",
]
