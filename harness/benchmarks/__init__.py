"""Read-only SHA-256 verified benchmark loaders for multi-slice admissibility tasks."""

from __future__ import annotations

from pathlib import Path

from harness.benchmarks.loaders import (
    DEFAULT_PRAGMATIC_ROOT,
    TaskDataset,
    get_incumbent_code as _base_get_incumbent_code,
    load_t1_grounding_selective,
    load_t2_native_ru_admissibility,
    load_t3_margin_debiasing,
    load_task as _base_load_task,
)
from harness.benchmarks.tau2_shift_loader import (
    DEFAULT_RU_OOD_DIR,
    DEFAULT_RU_OOD_V2_DIR,
    DEFAULT_TAU2_SHIFT_DIR,
    DEFAULT_TAU2_SHIFT_V2_DIR,
    T4_INCUMBENT_CODE,
    T5_INCUMBENT_CODE,
    load_ru_ood_shift,
    load_ru_ood_shift_v2,
    load_t4_tau2_shift,
    load_t5_tau2_shift_v2,
    load_tau2_shift_episodes,
    load_tau2_shift_v2_episodes,
)
from harness.benchmarks.wave3_loader import (
    DEFAULT_PRAGMATICS_LONG_DIR,
    DEFAULT_SPEECH_ADMISSIBILITY_DIR,
    T6_INCUMBENT_CODE,
    T7_INCUMBENT_CODE,
    load_pragmatics_long_episodes,
    load_speech_admissibility_episodes,
    load_t6_speech_admissibility_v1,
    load_t7_pragmatics_long_v1,
)
from harness.benchmarks.wave4_loader import (
    DEFAULT_REAL_VOICE_SCALE_DIR,
    T8_INCUMBENT_CODE,
    load_real_voice_scale_episodes,
    load_t8_real_voice_scale_v1,
)


def get_incumbent_code(task_id: str) -> str:
    if task_id == "T4_tau2_shift":
        return T4_INCUMBENT_CODE
    if task_id == "T5_tau2_shift_v2":
        return T5_INCUMBENT_CODE
    if task_id == "T6_speech_admissibility_v1":
        return T6_INCUMBENT_CODE
    if task_id == "T7_pragmatics_long_v1":
        return T7_INCUMBENT_CODE
    if task_id == "T8_real_voice_scale_v1":
        return T8_INCUMBENT_CODE
    return _base_get_incumbent_code(task_id)


def load_task(task_id: str, root: Path | None = None) -> TaskDataset:
    if task_id == "T4_tau2_shift":
        return load_t4_tau2_shift(root if root is not None else DEFAULT_TAU2_SHIFT_DIR)
    if task_id == "T5_tau2_shift_v2":
        return load_t5_tau2_shift_v2(root if root is not None else DEFAULT_TAU2_SHIFT_V2_DIR)
    if task_id == "T6_speech_admissibility_v1":
        return load_t6_speech_admissibility_v1(root if root is not None else DEFAULT_SPEECH_ADMISSIBILITY_DIR)
    if task_id == "T7_pragmatics_long_v1":
        return load_t7_pragmatics_long_v1(root if root is not None else DEFAULT_PRAGMATICS_LONG_DIR)
    if task_id == "T8_real_voice_scale_v1":
        return load_t8_real_voice_scale_v1(root if root is not None else DEFAULT_REAL_VOICE_SCALE_DIR)
    return _base_load_task(task_id, root if root is not None else DEFAULT_PRAGMATIC_ROOT)


__all__ = [
    "DEFAULT_PRAGMATICS_LONG_DIR",
    "DEFAULT_REAL_VOICE_SCALE_DIR",
    "DEFAULT_RU_OOD_DIR",
    "DEFAULT_RU_OOD_V2_DIR",
    "DEFAULT_SPEECH_ADMISSIBILITY_DIR",
    "DEFAULT_TAU2_SHIFT_DIR",
    "DEFAULT_TAU2_SHIFT_V2_DIR",
    "T4_INCUMBENT_CODE",
    "T5_INCUMBENT_CODE",
    "T6_INCUMBENT_CODE",
    "T7_INCUMBENT_CODE",
    "T8_INCUMBENT_CODE",
    "TaskDataset",
    "get_incumbent_code",
    "load_pragmatics_long_episodes",
    "load_real_voice_scale_episodes",
    "load_ru_ood_shift",
    "load_ru_ood_shift_v2",
    "load_speech_admissibility_episodes",
    "load_t1_grounding_selective",
    "load_t2_native_ru_admissibility",
    "load_t3_margin_debiasing",
    "load_t4_tau2_shift",
    "load_t5_tau2_shift_v2",
    "load_t6_speech_admissibility_v1",
    "load_t7_pragmatics_long_v1",
    "load_t8_real_voice_scale_v1",
    "load_task",
    "load_tau2_shift_episodes",
    "load_tau2_shift_v2_episodes",
]
