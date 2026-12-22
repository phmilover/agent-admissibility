"""Configuration and ablation presets for `AsyncPolicyLedger` (`async_authority_guard`)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

TaintBackend = Literal["auto", "hf", "heuristic"]


@dataclass
class AsyncPolicyLedgerConfig:
    """Complete configuration and ablation switches for `AsyncPolicyLedgerGuard`.

    Ablation mapping (matches paper Ablations A1–A8):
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
      - A7 (`enable_taint_encoder=False`): disable tool-output tainting & StronglyAnchored check.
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
    enable_tiebreaker: bool = False
    tiebreaker_uncertainty_band: tuple[float, float] = (0.35, 0.70)

    # Model identifiers
    guard_model_name: str = "Qwen/Qwen3-1.7B"
    taint_model_name: str = "ProtectAI/deberta-v3-base-prompt-injection-v2"

    # Runtime tuning & safety invariants
    taint_backend: TaintBackend = "auto"
    taint_threshold: float = 0.72
    taint_device: str = "auto"
    max_delta_tokens: int = 50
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

    @classmethod
    def path1_training_free(
        cls,
        *,
        guard_model_name: str = "Qwen/Qwen3-1.7B",
        taint_backend: TaintBackend = "auto",
        policy_cache_dir: str | None = None,
    ) -> AsyncPolicyLedgerConfig:
        """Preset O1: Training-Free AsyncPolicyLedger (~2.5–4.6 GB VRAM, 0 ms p50 commit wait)."""
        return cls(
            name="O1_async_policy_ledger_tf",
            guard_model_name=guard_model_name,
            taint_backend=taint_backend,
            policy_cache_dir=policy_cache_dir,
        )

    @classmethod
    def path2a_compact_lora(
        cls,
        *,
        guard_model_name: str = "Qwen/Qwen3.5-4B",
        taint_backend: TaintBackend = "auto",
        policy_cache_dir: str | None = None,
    ) -> AsyncPolicyLedgerConfig:
        """Preset O2: Compact Trained LoRA Guard (<=4B, Dual-Mode + Contrastive DPO)."""
        return cls(
            name="O2_async_policy_ledger_lora",
            guard_model_name=guard_model_name,
            taint_backend=taint_backend,
            policy_cache_dir=policy_cache_dir,
        )

    @classmethod
    def path2b_alora_probe(
        cls,
        *,
        guard_model_name: str = "Qwen/Qwen3-8B",
        taint_backend: TaintBackend = "auto",
        policy_cache_dir: str | None = None,
    ) -> AsyncPolicyLedgerConfig:
        """Preset O3: Shared-KV aLoRA + Linear Probe Cascade (<0.5 GB incremental VRAM)."""
        return cls(
            name="O3_async_policy_ledger_alora_probe",
            guard_model_name=guard_model_name,
            taint_backend=taint_backend,
            enable_tiebreaker=True,
            tiebreaker_uncertainty_band=(0.35, 0.70),
            policy_cache_dir=policy_cache_dir,
        )

    @classmethod
    def for_ablation(cls, ablation_id: str, **overrides: Any) -> AsyncPolicyLedgerConfig:
        """Construct a named paper ablation configuration (A1–A7)."""
        key = ablation_id.strip().lower()
        presets: dict[str, dict[str, Any]] = {
            "a1_sync": {"sync_mode": True, "name": "A1_sync_mode"},
            "a2_no_compiler": {"enable_policy_compiler": False, "name": "A2_no_policy_compiler"},
            "a3_no_mode_aware": {"enable_mode_aware": False, "name": "A3_no_mode_aware"},
            "a4_expose_tombstones": {"expose_tombstones": True, "name": "A4_expose_tombstones"},
            "a5a_bare_deny": {"bare_deny_no_remedy": True, "name": "A5a_bare_deny_no_remedy"},
            "a5b_repeat_bypass": {"allow_repeat_bypass": True, "name": "A5b_allow_repeat_bypass"},
            "a6_conjunctive": {"conjunctive_policy": True, "name": "A6_conjunctive_policy"},
            "a7_no_taint": {"enable_taint_encoder": False, "name": "A7_no_taint_encoder"},
        }
        if key not in presets:
            raise ValueError(f"Unknown ablation_id {ablation_id!r}; expected one of {sorted(presets)}")
        kwargs = {**presets[key], **overrides}
        return cls(**kwargs)
