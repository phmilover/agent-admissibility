"""Path 2 Compact Adapter & aLoRA/Probe Training Pipeline (STRICT `TRAIN_FIT` ONLY)."""

from async_authority_guard.training.build_train_dataset import (
    TrainManifestFirewall,
    build_all_training_datasets,
    build_contrastive_dpo_pairs,
    build_dual_mode_sft_examples,
    build_matched_testguard_sft_examples,
    default_train_fit_manifest,
    default_val_calibrate_manifest,
    extract_bootstrap_trajectories_from_tau2_train_fit,
    resolve_manifests_dir,
)
from async_authority_guard.training.train_alora_probe import (
    ALORA_INVOCATION_MARKER,
    LinearHiddenStateProbe,
    SuffixALoRAConfig,
    build_alora_suffix_mask,
    estimate_alora_incremental_mb,
    save_hidden_states_npz_with_provenance,
    verify_alora_kv_reuse_equivalence,
    verify_hidden_states_npz_provenance,
)
from async_authority_guard.training.train_compact_adapter import (
    CompactAdapterTrainConfig,
    DECISION_KEY_STRINGS,
    compute_decision_token_weights,
    estimate_lora_adapter_size_mb,
)

__all__ = [
    "ALORA_INVOCATION_MARKER",
    "CompactAdapterTrainConfig",
    "DECISION_KEY_STRINGS",
    "LinearHiddenStateProbe",
    "SuffixALoRAConfig",
    "TrainManifestFirewall",
    "build_all_training_datasets",
    "build_alora_suffix_mask",
    "build_contrastive_dpo_pairs",
    "build_dual_mode_sft_examples",
    "build_matched_testguard_sft_examples",
    "compute_decision_token_weights",
    "default_train_fit_manifest",
    "default_val_calibrate_manifest",
    "estimate_alora_incremental_mb",
    "estimate_lora_adapter_size_mb",
    "extract_bootstrap_trajectories_from_tau2_train_fit",
    "resolve_manifests_dir",
    "save_hidden_states_npz_with_provenance",
    "verify_alora_kv_reuse_equivalence",
    "verify_hidden_states_npz_provenance",
]
