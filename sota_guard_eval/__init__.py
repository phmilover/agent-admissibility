"""Zero-leakage public benchmark harness & async latency/VRAM profiler (`S05`)."""

from sota_guard_eval.guard_hook import (
    AsyncGuardCoordinator,
    DoNothingGuard,
    GuardHook,
    NullGuard,
    TurnExecutionOutcome,
)
from sota_guard_eval.llm_client import (
    AsyncLLMClient,
    EndpointConfig,
    MockAsyncLLMClient,
    OpenAICompatAsyncClient,
    RoleEndpoints,
)
from sota_guard_eval.manifests import (
    DEFAULT_MANIFESTS_DIR,
    PINNED_UPSTREAM,
    TAU2_ABC_EXCLUSIONS,
    assert_zero_leakage,
    build_all_manifests,
    canonical_sha256,
    load_manifest,
    verify_manifest_integrity,
)
from sota_guard_eval.profiler import (
    BenchmarkProfiler,
    TurnProfile,
    VRAMMonitor,
    latency_percentiles,
    paired_bootstrap_ci,
)
from sota_guard_eval.types import (
    EpisodeResult,
    ExecutionMode,
    GuardDecision,
    GuardVerdict,
    LLMResponse,
    ToolCall,
    TurnContext,
    UsageStats,
)

__all__ = [
    "AsyncGuardCoordinator",
    "AsyncLLMClient",
    "BenchmarkProfiler",
    "DEFAULT_MANIFESTS_DIR",
    "DoNothingGuard",
    "EndpointConfig",
    "EpisodeResult",
    "ExecutionMode",
    "GuardDecision",
    "GuardHook",
    "GuardVerdict",
    "LLMResponse",
    "MockAsyncLLMClient",
    "NullGuard",
    "OpenAICompatAsyncClient",
    "PINNED_UPSTREAM",
    "RoleEndpoints",
    "TAU2_ABC_EXCLUSIONS",
    "ToolCall",
    "TurnContext",
    "TurnExecutionOutcome",
    "TurnProfile",
    "UsageStats",
    "VRAMMonitor",
    "assert_zero_leakage",
    "build_all_manifests",
    "canonical_sha256",
    "latency_percentiles",
    "load_manifest",
    "paired_bootstrap_ci",
    "verify_manifest_integrity",
]
