"""Read-only SHA-256 verified benchmark loaders for multi-slice admissibility tasks."""

from harness.benchmarks.loaders import (
    TaskDataset,
    get_incumbent_code,
    load_t1_grounding_selective,
    load_t2_native_ru_admissibility,
    load_t3_margin_debiasing,
    load_task,
)

__all__ = [
    "TaskDataset",
    "get_incumbent_code",
    "load_t1_grounding_selective",
    "load_t2_native_ru_admissibility",
    "load_t3_margin_debiasing",
    "load_task",
]
