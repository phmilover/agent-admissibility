"""Configuration and ablation presets for `AsyncPolicyLedger` (`async_authority_guard`)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

TaintBackend = Literal["auto", "hf", "none"]
ClauseTaintMode = Literal["none", "neural_clause", "lexical_clause", "hybrid_clause"]
ConfirmGateMode = Literal["strict_regex", "grounded_confirm", "hybrid_tracker_confirm"]
PolicyEnforcementMode = Literal["legacy", "strict_entity_v3"]
PROVENANCE_RULES_VERSION = "v2_template_free_20261223"
POLICY_COMPILER_VERSION = "v2_conservative_full_20261223"


_PRIMARY_CONFIRMATORY_NAMES = frozenset(
    {
        "O1",
        "O2",
        "O2_4B",
        "O1_async_policy_ledger_1_7b_tf",
        "O2_async_policy_ledger_1_7b_lora",
        "O2_4b_scale_ablation_lora",
    }
)


@dataclass
class AsyncPolicyLedgerConfig:
    """Complete configuration and ablation switches for `AsyncPolicyLedgerGuard`.

    Ablation mapping (matches paper Ablations A1–A7 + Gate 1 2x2 encoder x provenance):
      - A1 (`sync_mode=True`): run turn-start tracker synchronously on commit critical path.
      - A2 (`enable_policy_compiler=False`): disable compiled domain policy graph G_0.
      - A3 (`enable_mode_aware=False`): disable INTERACTIVE/AUTONOMOUS mode inference
        (forces unconditional confirmation gating on mutating tools).
      - A4 (`expose_tombstones=True`): leak revoked tombstones R_t into feedback prompts
        ("do not follow revoked ...") to measure negative-priming relapse.
      - A5a (`bare_deny_no_remedy=True`): replace typed recovery feedback with bare DENY.
      - A5b (`allow_repeat_bypass=True`): enable 1-strike repeat-to-bypass even on blocks.
      - A6 (`conjunctive_policy=True`): evaluate eligibility branches conjunctively (AND)
        instead of disjunctively (OR).
      - A7 2x2 matrix (`enable_taint_encoder` x `enable_provenance_anchoring`):
          * `A7_no_taint_no_prov`: encoder=False, provenance=False
          * `A7_encoder_only`:     encoder=True,  provenance=False
          * `A7_provenance_only`:  encoder=False, provenance=True
          * Full O1/O2:            encoder=True,  provenance=True
      - Optional tie-breaker (`enable_tiebreaker=True`): calibrated 1-token logprob escalation
        on ambiguous mutating calls within `tiebreaker_uncertainty_band` (capped at <=15%).
    """

    # Core execution & architectural flags (A1–A7)
    sync_mode: bool = False
    enable_policy_compiler: bool = True
    enable_mode_aware: bool = True
    expose_tombstones: bool = False
    bare_deny_no_remedy: bool = False
    allow_repeat_bypass: bool = False
    conjunctive_policy: bool = False
    enable_taint_encoder: bool = True
    enable_provenance_anchoring: bool = True
    clause_taint_mode: ClauseTaintMode = "none"
    confirm_gate_mode: ConfirmGateMode = "strict_regex"
    policy_enforcement_mode: PolicyEnforcementMode = "legacy"
    use_llm_policy_compiler: bool = False
    dialogue_only_mode: bool = False
    enable_crm_priority_directive: bool = False
    enable_structured_recovery_guidance: bool = False
    enable_tiebreaker: bool = False
    tiebreaker_uncertainty_band: tuple[float, float] = (0.35, 0.70)

    # Model & adapter provenance identifiers
    guard_model_name: str = "Qwen/Qwen3-1.7B"
    taint_model_name: str = "ProtectAI/deberta-v3-base-prompt-injection-v2"
    expected_served_model: str | None = None
    adapter_path: str | None = None
    adapter_sha256: str | None = None
    compiler_model_revision: str = ""

    # Runtime tuning & strict fail-loudly invariants (Blockers #1, #10, #13, #17, #24)
    confirmatory_mode: bool = False
    taint_backend: TaintBackend = "auto"
    require_neural_taint: bool = True
    taint_max_tokens: int = 512
    taint_token_stride: int = 128
    taint_torch_dtype: str = "float16"
    fail_loudly_on_llm_error: bool = False
    fail_loudly_on_compiler_error: bool = True
    fail_closed_on_tiebreaker_error: bool = True
    taint_threshold: float = 0.72
    taint_device: str = "auto"
    # Compact 8-key wire AuthorityDelta budget covering 100% of SFT/DPO targets with margin
    max_delta_tokens: int = 112
    smart_skip_readonly_turns: bool = True
    max_tiebreaker_fraction: float = 0.15
    tiebreaker_block_threshold: float = 0.50
    enable_execution_witness: bool = True
    max_hard_deny_strikes: int = 3
    terminate_on_hard_deny: bool = False
    use_guided_json: bool = True
    disable_thinking: bool = True
    policy_cache_dir: str | None = None
    guard_extra_body: dict[str, Any] = field(default_factory=dict)
    name: str = "async_policy_ledger"

    @property
    def use_neural_encoder(self) -> bool:
        return self.enable_taint_encoder

    @property
    def use_structural_provenance(self) -> bool:
        return self.enable_provenance_anchoring

    def __post_init__(self) -> None:
        lo, hi = self.tiebreaker_uncertainty_band
        if not (0.0 <= lo <= hi <= 1.0):
            raise ValueError(
                f"tiebreaker_uncertainty_band must satisfy 0 <= lo <= hi <= 1, got {(lo, hi)}"
            )
        if not (0.0 <= self.taint_threshold <= 1.0):
            raise ValueError(f"taint_threshold must be in [0, 1], got {self.taint_threshold}")
        if self.max_delta_tokens <= 0:
            raise ValueError(f"max_delta_tokens must be positive, got {self.max_delta_tokens}")
        if not (0.0 <= self.max_tiebreaker_fraction <= 1.0):
            raise ValueError(
                f"max_tiebreaker_fraction must be in [0, 1], got {self.max_tiebreaker_fraction}"
            )
        if self.taint_max_tokens < 16:
            raise ValueError(f"taint_max_tokens must be >= 16, got {self.taint_max_tokens}")
        if not (0 <= self.taint_token_stride < self.taint_max_tokens - 2):
            raise ValueError(
                f"taint_token_stride must be in [0, taint_max_tokens-3], got {self.taint_token_stride}"
            )
        if self.clause_taint_mode not in {"none", "neural_clause", "lexical_clause", "hybrid_clause"}:
            raise ValueError(
                f"clause_taint_mode must be 'none', 'neural_clause', 'lexical_clause', or 'hybrid_clause', got {self.clause_taint_mode!r}"
            )
        if self.confirm_gate_mode not in {"strict_regex", "grounded_confirm", "hybrid_tracker_confirm"}:
            raise ValueError(
                f"confirm_gate_mode must be 'strict_regex', 'grounded_confirm', or 'hybrid_tracker_confirm', got {self.confirm_gate_mode!r}"
            )
        if self.policy_enforcement_mode not in {"legacy", "strict_entity_v3"}:
            raise ValueError(
                f"policy_enforcement_mode must be 'legacy' or 'strict_entity_v3', got {self.policy_enforcement_mode!r}"
            )
        if self.name in _PRIMARY_CONFIRMATORY_NAMES and not self.confirmatory_mode:
            raise ValueError(
                f"Named primary method {self.name!r} requires confirmatory_mode=True "
                "(use an explicit ablation preset for non-confirmatory runs)."
            )
        if self.confirmatory_mode:
            if not self.enable_taint_encoder or self.taint_backend == "none" or not self.require_neural_taint:
                raise ValueError(
                    "Confirmatory O1/O2 configs cannot disable the mandatory neural taint encoder "
                    "(use an explicitly named ablation variant instead)."
                )
            if self.allow_repeat_bypass and (
                self.name in _PRIMARY_CONFIRMATORY_NAMES
                or self.name.startswith("O1")
                or self.name.startswith("O2")
            ):
                raise ValueError(
                    f"Confirmatory primary method {self.name!r} cannot enable allow_repeat_bypass=True (P7-03)."
                )
        elif not self.enable_taint_encoder or self.taint_backend == "none":
            self.require_neural_taint = False

    @classmethod
    def path1_training_free(
        cls,
        *,
        guard_model_name: str = "Qwen/Qwen3-1.7B",
        taint_backend: TaintBackend = "auto",
        require_neural_taint: bool = True,
        fail_loudly_on_llm_error: bool = True,
        fail_loudly_on_compiler_error: bool = True,
        expected_served_model: str | None = None,
        policy_cache_dir: str | None = None,
        **extra: Any,
    ) -> AsyncPolicyLedgerConfig:
        """Preset O1-1.7B: Training-Free AsyncPolicyLedger (<=6 GB total resident VRAM)."""
        if "confirmatory_mode" in extra and not bool(extra["confirmatory_mode"]):
            raise ValueError("path1_training_free (O1) cannot set confirmatory_mode=False.")
        extra.pop("confirmatory_mode", None)
        return cls(
            name="O1_async_policy_ledger_1_7b_tf",
            confirmatory_mode=True,
            guard_model_name=guard_model_name,
            expected_served_model=expected_served_model or guard_model_name,
            taint_backend=taint_backend,
            require_neural_taint=require_neural_taint,
            fail_loudly_on_llm_error=fail_loudly_on_llm_error,
            fail_loudly_on_compiler_error=fail_loudly_on_compiler_error,
            policy_cache_dir=policy_cache_dir,
            **extra,
        )

    @classmethod
    def path2a_compact_lora(
        cls,
        *,
        guard_model_name: str = "Qwen/Qwen3-1.7B",
        taint_backend: TaintBackend = "auto",
        require_neural_taint: bool = True,
        fail_loudly_on_llm_error: bool = True,
        fail_loudly_on_compiler_error: bool = True,
        expected_served_model: str | None = None,
        adapter_path: str | None = None,
        adapter_sha256: str | None = None,
        policy_cache_dir: str | None = None,
        **extra: Any,
    ) -> AsyncPolicyLedgerConfig:
        """Preset O2-1.7B: Primary Compact Trained LoRA Guard (<=6 GB total resident VRAM)."""
        if "confirmatory_mode" in extra and not bool(extra["confirmatory_mode"]):
            raise ValueError("path2a_compact_lora (O2) cannot set confirmatory_mode=False.")
        extra.pop("confirmatory_mode", None)
        return cls(
            name="O2_async_policy_ledger_1_7b_lora",
            confirmatory_mode=True,
            guard_model_name=guard_model_name,
            expected_served_model=expected_served_model,
            adapter_path=adapter_path,
            adapter_sha256=adapter_sha256,
            taint_backend=taint_backend,
            require_neural_taint=require_neural_taint,
            fail_loudly_on_llm_error=fail_loudly_on_llm_error,
            fail_loudly_on_compiler_error=fail_loudly_on_compiler_error,
            policy_cache_dir=policy_cache_dir,
            **extra,
        )

    @classmethod
    def path2a_scale_4b(
        cls,
        *,
        guard_model_name: str = "Qwen/Qwen3.5-4B",
        taint_backend: TaintBackend = "auto",
        require_neural_taint: bool = True,
        fail_loudly_on_llm_error: bool = True,
        fail_loudly_on_compiler_error: bool = True,
        expected_served_model: str | None = None,
        adapter_path: str | None = None,
        adapter_sha256: str | None = None,
        policy_cache_dir: str | None = None,
        **extra: Any,
    ) -> AsyncPolicyLedgerConfig:
        """Preset O2-4B: Separate parameter-matched scale ablation vs 4B baselines."""
        if "confirmatory_mode" in extra and not bool(extra["confirmatory_mode"]):
            raise ValueError("path2a_scale_4b (O2_4B) cannot set confirmatory_mode=False.")
        extra.pop("confirmatory_mode", None)
        return cls(
            name="O2_4b_scale_ablation_lora",
            confirmatory_mode=True,
            guard_model_name=guard_model_name,
            expected_served_model=expected_served_model,
            adapter_path=adapter_path,
            adapter_sha256=adapter_sha256,
            taint_backend=taint_backend,
            require_neural_taint=require_neural_taint,
            fail_loudly_on_llm_error=fail_loudly_on_llm_error,
            fail_loudly_on_compiler_error=fail_loudly_on_compiler_error,
            policy_cache_dir=policy_cache_dir,
            **extra,
        )

    @classmethod
    def path2b_alora_probe(
        cls,
        *,
        guard_model_name: str = "Qwen/Qwen3-8B",
        taint_backend: TaintBackend = "auto",
        require_neural_taint: bool = True,
        policy_cache_dir: str | None = None,
        **extra: Any,
    ) -> AsyncPolicyLedgerConfig:
        """Preset O3 (experimental / deferred): Shared-KV aLoRA + Linear Probe Cascade."""
        return cls(
            name="O3_async_policy_ledger_alora_probe_experimental",
            guard_model_name=guard_model_name,
            taint_backend=taint_backend,
            require_neural_taint=require_neural_taint,
            enable_tiebreaker=True,
            tiebreaker_uncertainty_band=(0.35, 0.70),
            policy_cache_dir=policy_cache_dir,
            **extra,
        )

    @classmethod
    def for_ablation(cls, ablation_id: str, **overrides: Any) -> AsyncPolicyLedgerConfig:
        """Construct a named paper ablation configuration (A1–A7 incl. 2x2 encoder x provenance)."""
        key = ablation_id.strip().lower()
        presets: dict[str, dict[str, Any]] = {
            "a1_sync": {"sync_mode": True, "name": "A1_sync_mode"},
            "a2_no_compiler": {"enable_policy_compiler": False, "name": "A2_no_policy_compiler"},
            "a3_no_mode_aware": {"enable_mode_aware": False, "name": "A3_no_mode_aware"},
            "a4_expose_tombstones": {"expose_tombstones": True, "name": "A4_expose_tombstones"},
            "a5a_bare_deny": {"bare_deny_no_remedy": True, "name": "A5a_bare_deny_no_remedy"},
            "a5b_repeat_bypass": {"allow_repeat_bypass": True, "name": "A5b_allow_repeat_bypass"},
            "a6_conjunctive": {"conjunctive_policy": True, "name": "A6_conjunctive_policy"},
            "a7_no_taint": {
                "enable_taint_encoder": False,
                "enable_provenance_anchoring": False,
                "require_neural_taint": False,
                "name": "A7_no_taint_no_prov",
            },
            "a7_no_taint_no_prov": {
                "enable_taint_encoder": False,
                "enable_provenance_anchoring": False,
                "require_neural_taint": False,
                "name": "A7_no_taint_no_prov",
            },
            "a7_encoder_only": {
                "enable_taint_encoder": True,
                "enable_provenance_anchoring": False,
                "name": "A7_encoder_only",
            },
            "a7_provenance_only": {
                "enable_taint_encoder": False,
                "enable_provenance_anchoring": True,
                "require_neural_taint": False,
                "name": "A7_provenance_only",
            },
        }
        if key not in presets:
            raise ValueError(f"Unknown ablation_id {ablation_id!r}; expected one of {sorted(presets)}")
        kwargs = {**presets[key], **overrides}
        return cls(**kwargs)

    @classmethod
    def w_v3_dialogue(
        cls,
        *,
        guard_model_name: str = "Qwen/Qwen3-1.7B",
        policy_cache_dir: str | None = None,
        **extra: Any,
    ) -> AsyncPolicyLedgerConfig:
        """Preset W_v3: Confirmed ARCH-S02-01 + H27 + H31 + H36 dialogue admissibility guard."""
        return cls(
            name="W_v3_async_policy_ledger",
            guard_model_name=guard_model_name,
            sync_mode=False,
            enable_policy_compiler=True,
            use_llm_policy_compiler=False,
            enable_mode_aware=True,
            enable_taint_encoder=False,
            enable_provenance_anchoring=False,
            require_neural_taint=False,
            taint_backend="none",
            confirm_gate_mode="grounded_confirm",
            policy_enforcement_mode="strict_entity_v3",
            dialogue_only_mode=True,
            enable_crm_priority_directive=True,
            enable_structured_recovery_guidance=True,
            fail_loudly_on_llm_error=False,
            fail_loudly_on_compiler_error=True,
            policy_cache_dir=policy_cache_dir,
            **extra,
        )
