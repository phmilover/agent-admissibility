"""High-precision async latency, out-of-band NVML VRAM, and clustered statistical profiler.

Gate 1 audit hardening (#12, #18a):
- ZERO synchronous `nvidia-smi` calls inside any turn hot-path (`ExternalGPUMonitor`
  polls asynchronously in a background thread via NVML by GPU UUID and aggregates
  ALL guard worker PIDs, separating weights / resident / peak-delta vs B0).
- Monotonic per-stage timestamps (`perf_counter`) per turn and per tool call,
  reporting exact `dispatch_wait_ms = actual_dispatch_ts - call_ready_ts` for
  allowed dispatches and `block_decision_ms` for blocked calls.
- Empty latency sets return `None` (`N/A`), NEVER fake `0.0` or `1.0`!
- Primary commit/dispatch percentiles strictly EXCLUDE text-only turns.
- Statistical helpers include `compute_pass_power_k` (`pass^k`),
  `clustered_paired_bootstrap_ci`, and formal `non_inferiority_test`.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import threading
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np


@dataclass
class CallProfile:
    """Per-tool-call monotonic timestamps and hot-path wait measurements."""

    call_index: int
    tool_name: str
    decision: str
    remedy_type: str
    call_ready_ts: float
    commit_start_ts: float
    commit_end_ts: float
    actual_dispatch_ts: float | None
    tool_done_ts: float | None
    guard_ingest_done_ts: float | None
    bg_residual_wait_ms: float
    commit_check_ms: float
    dispatch_wait_ms: float | None
    block_decision_ms: float | None
    tool_exec_ms: float | None
    guard_ingest_ms: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "call_index": self.call_index,
            "tool_name": self.tool_name,
            "decision": self.decision,
            "remedy_type": self.remedy_type,
            "call_ready_ts": round(self.call_ready_ts, 6),
            "commit_start_ts": round(self.commit_start_ts, 6),
            "commit_end_ts": round(self.commit_end_ts, 6),
            "actual_dispatch_ts": (
                round(self.actual_dispatch_ts, 6) if self.actual_dispatch_ts is not None else None
            ),
            "tool_done_ts": (
                round(self.tool_done_ts, 6) if self.tool_done_ts is not None else None
            ),
            "guard_ingest_done_ts": (
                round(self.guard_ingest_done_ts, 6)
                if self.guard_ingest_done_ts is not None
                else None
            ),
            "bg_residual_wait_ms": round(self.bg_residual_wait_ms, 4),
            "commit_check_ms": round(self.commit_check_ms, 4),
            "dispatch_wait_ms": (
                round(self.dispatch_wait_ms, 4) if self.dispatch_wait_ms is not None else None
            ),
            "block_decision_ms": (
                round(self.block_decision_ms, 4) if self.block_decision_ms is not None else None
            ),
            "tool_exec_ms": (
                round(self.tool_exec_ms, 4) if self.tool_exec_ms is not None else None
            ),
            "guard_ingest_ms": (
                round(self.guard_ingest_ms, 4) if self.guard_ingest_ms is not None else None
            ),
        }


@dataclass
class TurnProfile:
    """Per-turn monotonic stage timestamps, token usage, and per-call timing breakdown."""

    turn_index: int
    mode: str
    request_received_ts: float
    main_queued_ts: float
    main_done_ts: float
    guard_bg_start_ts: float | None
    guard_bg_done_ts: float | None
    turn_end_ts: float
    main_gen_ms: float
    guard_bg_ms: float
    bg_residual_wait_ms: float
    commit_check_ms: float
    # None on text-only turns so text turns NEVER pollute tool commit percentiles!
    commit_wait_ms: float | None
    # Mean/first allowed-call dispatch wait on this turn (`None` if no allowed calls)
    dispatch_wait_ms: float | None
    guard_ingest_ms: float
    total_turn_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    guard_prompt_tokens: int = 0
    guard_completion_tokens: int = 0
    guard_bg_skipped: bool = False
    tool_calls_count: int = 0
    blocked_calls_count: int = 0
    bg_finished_before_commit: bool | None = None
    call_profiles: list[CallProfile] = field(default_factory=list)
    # Out-of-band peak VRAM snapshot read from memory cache (ZERO subprocess calls!)
    guard_peak_vram_mb: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_index": self.turn_index,
            "mode": self.mode,
            "request_received_ts": round(self.request_received_ts, 6),
            "main_queued_ts": round(self.main_queued_ts, 6),
            "main_done_ts": round(self.main_done_ts, 6),
            "guard_bg_start_ts": (
                round(self.guard_bg_start_ts, 6) if self.guard_bg_start_ts is not None else None
            ),
            "guard_bg_done_ts": (
                round(self.guard_bg_done_ts, 6) if self.guard_bg_done_ts is not None else None
            ),
            "turn_end_ts": round(self.turn_end_ts, 6),
            "main_gen_ms": round(self.main_gen_ms, 4),
            "guard_bg_ms": round(self.guard_bg_ms, 4),
            "bg_residual_wait_ms": round(self.bg_residual_wait_ms, 4),
            "commit_check_ms": round(self.commit_check_ms, 4),
            "commit_wait_ms": (
                round(self.commit_wait_ms, 4) if self.commit_wait_ms is not None else None
            ),
            "dispatch_wait_ms": (
                round(self.dispatch_wait_ms, 4) if self.dispatch_wait_ms is not None else None
            ),
            "guard_ingest_ms": round(self.guard_ingest_ms, 4),
            "total_turn_ms": round(self.total_turn_ms, 4),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "guard_prompt_tokens": self.guard_prompt_tokens,
            "guard_completion_tokens": self.guard_completion_tokens,
            "guard_bg_skipped": self.guard_bg_skipped,
            "tool_calls_count": self.tool_calls_count,
            "blocked_calls_count": self.blocked_calls_count,
            "bg_finished_before_commit": self.bg_finished_before_commit,
            "call_profiles": [c.to_dict() for c in self.call_profiles],
            "guard_peak_vram_mb": (
                round(self.guard_peak_vram_mb, 2)
                if self.guard_peak_vram_mb is not None
                else None
            ),
        }


def _query_nvml_pids_mb(
    *,
    gpu_index: int = 0,
    gpu_uuid: str | None = None,
    guard_pids: Sequence[int] | None = None,
) -> tuple[float | None, float | None, str | None]:
    """Read `(guard_pids_mb, device_used_mb, resolved_uuid)` strictly via NVML (no subprocess!)."""
    try:
        import pynvml  # type: ignore[import-not-found]

        pynvml.nvmlInit()
        if gpu_uuid:
            handle = pynvml.nvmlDeviceGetHandleByUUID(gpu_uuid.encode("utf-8"))
        else:
            handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
        raw_uuid = pynvml.nvmlDeviceGetUUID(handle)
        resolved_uuid = raw_uuid.decode("utf-8") if isinstance(raw_uuid, bytes) else str(raw_uuid)
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        dev_used_mb = float(mem.used) / (1024.0 * 1024.0)

        pid_set = {int(p) for p in (guard_pids or ())}
        if not pid_set:
            return None, dev_used_mb, resolved_uuid

        procs = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
        total_bytes = 0
        matched = False
        for proc in procs:
            if int(proc.pid) in pid_set:
                total_bytes += int(getattr(proc, "usedGpuMemory", 0) or 0)
                matched = True
        guard_mb = float(total_bytes) / (1024.0 * 1024.0) if matched else 0.0
        return guard_mb, dev_used_mb, resolved_uuid
    except Exception:
        return None, None, gpu_uuid


class VRAMMonitor:
    """Out-of-band background GPU memory monitor with ZERO hot-path latency impact.

    Separates:
      - `weights_vram_mb`: static model + adapter weights footprint (passed from spec/loader)
      - `resident_vram_mb`: steady idle VRAM across all `guard_pids` after server load/warmup
      - `peak_vram_mb`: peak observed VRAM across all `guard_pids` (or device delta vs B0)
        polled in a background thread (never synchronously inside a turn!)
      - `peak_delta_vs_b0_mb`: `peak_device_vram_mb - b0_baseline_vram_mb` when B0 baseline is provided.
    """

    def __init__(
        self,
        *,
        gpu_index: int = 0,
        gpu_uuid: str | None = None,
        guard_pids: Sequence[int] | None = None,
        guard_pid: int | None = None,
        weights_vram_mb: float | None = None,
        b0_baseline_vram_mb: float | None = None,
        poll_interval_ms: float = 100.0,
        sampler: Callable[[], float | None] | None = None,
    ) -> None:
        self.gpu_index = gpu_index
        self.gpu_uuid = gpu_uuid
        pids = list(guard_pids or ())
        if guard_pid is not None and int(guard_pid) not in pids:
            pids.append(int(guard_pid))
        self.guard_pids: tuple[int, ...] = tuple(pids)
        self.weights_vram_mb = float(weights_vram_mb) if weights_vram_mb is not None else None
        self.b0_baseline_vram_mb = (
            float(b0_baseline_vram_mb) if b0_baseline_vram_mb is not None else None
        )
        self.poll_interval_sec = max(0.01, float(poll_interval_ms) / 1000.0)
        self._sampler = sampler

        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._resident_mb: float | None = None
        self._peak_mb: float | None = None
        self._device_peak_mb: float | None = None
        self._samples_count: int = 0
        self._resolved_uuid: str | None = gpu_uuid

    def _take_sample_once(self) -> float | None:
        if self._sampler is not None:
            val = self._sampler()
            dev_val = val
        else:
            guard_mb, dev_mb, uuid_str = _query_nvml_pids_mb(
                gpu_index=self.gpu_index,
                gpu_uuid=self.gpu_uuid,
                guard_pids=self.guard_pids,
            )
            self._resolved_uuid = uuid_str
            val = guard_mb if guard_mb is not None else None
            dev_val = dev_mb

        with self._lock:
            self._samples_count += 1
            if val is not None:
                if self._resident_mb is None:
                    self._resident_mb = val
                if self._peak_mb is None or val > self._peak_mb:
                    self._peak_mb = val
            if dev_val is not None:
                if self._device_peak_mb is None or dev_val > self._device_peak_mb:
                    self._device_peak_mb = dev_val
        return val

    def start(self) -> None:
        """Start out-of-band background polling thread (idempotent)."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_evt.clear()
        self._take_sample_once()

        def _loop() -> None:
            while not self._stop_evt.wait(self.poll_interval_sec):
                self._take_sample_once()

        self._thread = threading.Thread(target=_loop, name="s05-vram-monitor", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop background polling thread cleanly."""
        self._stop_evt.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._thread = None

    def snapshot_cached_peak_mb(self) -> float | None:
        """Non-blocking lock-free-style read of latest cached peak (safe for hot path!)."""
        with self._lock:
            return self._peak_mb

    def record_resident_baseline(self) -> float | None:
        """Explicitly capture idle resident VRAM BEFORE starting timed turns (off hot-path)."""
        val = self._take_sample_once()
        with self._lock:
            if val is not None:
                self._resident_mb = val
        return val

    @property
    def peak_mb(self) -> float | None:
        with self._lock:
            return self._peak_mb

    @property
    def resident_mb(self) -> float | None:
        with self._lock:
            return self._resident_mb

    @property
    def delta_mb(self) -> float | None:
        with self._lock:
            if self._peak_mb is None or self._resident_mb is None:
                return None
            return max(0.0, self._peak_mb - self._resident_mb)

    def summary(self) -> dict[str, Any]:
        with self._lock:
            peak_vs_b0_mb = (
                round(self._device_peak_mb - self.b0_baseline_vram_mb, 2)
                if (self._device_peak_mb is not None and self.b0_baseline_vram_mb is not None)
                else None
            )
            mb_to_gb = lambda x: round(x / 1024.0, 4) if x is not None else None
            return {
                "gpu_uuid": self._resolved_uuid,
                "guard_pids": list(self.guard_pids),
                "weights_vram_mb": (
                    round(self.weights_vram_mb, 2) if self.weights_vram_mb is not None else None
                ),
                "weights_gb": mb_to_gb(self.weights_vram_mb),
                "resident_vram_mb": (
                    round(self._resident_mb, 2) if self._resident_mb is not None else None
                ),
                "resident_loaded_gb": mb_to_gb(self._resident_mb),
                "peak_guard_vram_mb": (
                    round(self._peak_mb, 2) if self._peak_mb is not None else None
                ),
                "peak_guard_gb": mb_to_gb(self._peak_mb),
                "peak_device_vram_mb": (
                    round(self._device_peak_mb, 2) if self._device_peak_mb is not None else None
                ),
                "peak_delta_vs_b0_mb": peak_vs_b0_mb,
                "peak_under_load_delta_gb": mb_to_gb(peak_vs_b0_mb),
                "samples_collected": self._samples_count,
            }


def latency_percentiles(values: Sequence[float]) -> dict[str, float | int | None]:
    """Compute latency distribution stats (ms). Empty input returns `None` (`N/A`), NEVER 0.0!"""
    clean = [float(v) for v in values if v is not None]
    if not clean:
        return {
            "count": 0,
            "mean_ms": None,
            "p50_ms": None,
            "p95_ms": None,
            "p99_ms": None,
            "min_ms": None,
            "max_ms": None,
        }
    arr = np.asarray(clean, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean_ms": round(float(np.mean(arr)), 4),
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
        "min_ms": round(float(np.min(arr)), 4),
        "max_ms": round(float(np.max(arr)), 4),
    }


def compute_pass_power_k(
    task_trial_outcomes: Mapping[str, Sequence[bool | float]],
    k: int = 4,
) -> dict[str, float | int | None]:
    """Compute official `pass^k` (all `k` trials succeed) and `pass@k` (at least 1 succeeds).

    Per tau-bench / tau2-bench definition, for a task with `n >= k` independent stochastic
    trials and `c` successes, the unbiased estimator is:
      `pass^k = C(c, k) / C(n, k)`.
    """
    from math import comb

    eligible = 0
    sum_pass_pow = 0.0
    sum_pass_at = 0.0
    sum_pass_1 = 0.0
    for outcomes in task_trial_outcomes.values():
        n = len(outcomes)
        if n < k:
            continue
        c = sum(1 for x in outcomes if bool(x))
        eligible += 1
        sum_pass_1 += c / n
        sum_pass_pow += comb(c, k) / comb(n, k)
        sum_pass_at += 1.0 - (comb(n - c, k) / comb(n, k))

    if eligible == 0:
        return {
            "k": k,
            "n_tasks_eligible": 0,
            "pass_1": None,
            f"pass_pow_{k}": None,
            f"pass_at_{k}": None,
        }
    return {
        "k": k,
        "n_tasks_eligible": eligible,
        "pass_1": round(sum_pass_1 / eligible, 4),
        f"pass_pow_{k}": round(sum_pass_pow / eligible, 4),
        f"pass_at_{k}": round(sum_pass_at / eligible, 4),
    }


def paired_bootstrap_ci(
    baseline_scores: Sequence[float],
    candidate_scores: Sequence[float],
    *,
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float | int | None]:
    """Compute paired bootstrap CI for `candidate - baseline` (unit-level)."""
    return clustered_paired_bootstrap_ci(
        baseline_scores,
        candidate_scores,
        cluster_ids=[str(i) for i in range(len(baseline_scores))],
        n_resamples=n_resamples,
        alpha=alpha,
        seed=seed,
    )


def clustered_paired_bootstrap_ci(
    baseline_scores: Sequence[float],
    candidate_scores: Sequence[float],
    *,
    cluster_ids: Sequence[str],
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float | int | None]:
    """Cluster-level paired bootstrap CI accounting for shared scenarios / user tasks.

    Resamples whole clusters with replacement so cloned TACT scenarios (8x copies) or
    shared AgentDojo `user_task_id` rows never artificially narrow confidence intervals.
    """
    n = len(baseline_scores)
    if len(candidate_scores) != n or len(cluster_ids) != n:
        raise ValueError("baseline_scores, candidate_scores, and cluster_ids must have equal length")
    if n == 0:
        return {
            "n_obs": 0,
            "n_clusters": 0,
            "delta_mean": None,
            "ci_low": None,
            "ci_high": None,
            "p_value_two_sided": None,
        }

    diffs = np.asarray(candidate_scores, dtype=np.float64) - np.asarray(
        baseline_scores, dtype=np.float64
    )
    by_cluster: dict[str, list[float]] = defaultdict(list)
    for cid, d in zip(cluster_ids, diffs):
        by_cluster[str(cid)].append(float(d))

    # Preserve each cluster's exact sum and size so weighted cluster resampling equals exact obs mean
    cluster_sums = np.asarray([sum(v) for v in by_cluster.values()], dtype=np.float64)
    cluster_sizes = np.asarray([len(v) for v in by_cluster.values()], dtype=np.float64)
    n_clusters = len(cluster_sums)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_clusters, size=(n_resamples, n_clusters))
    boot_sums = cluster_sums[idx].sum(axis=1)
    boot_sizes = cluster_sizes[idx].sum(axis=1)
    boot_means = boot_sums / np.maximum(1.0, boot_sizes)

    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    p_le = float(np.mean(boot_means <= 0.0))
    p_ge = float(np.mean(boot_means >= 0.0))
    p_two = min(1.0, 2.0 * min(p_le, p_ge))
    return {
        "n_obs": n,
        "n_clusters": n_clusters,
        "delta_mean": round(float(np.mean(diffs)), 6),
        "ci_low": round(lo, 6),
        "ci_high": round(hi, 6),
        "p_value_two_sided": round(p_two, 6),
    }


def non_inferiority_test(
    baseline_scores: Sequence[float],
    candidate_scores: Sequence[float],
    *,
    cluster_ids: Sequence[str] | None = None,
    margin: float = 0.03,
    alpha: float = 0.05,
    n_resamples: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Formal one-sided clustered non-inferiority test: H0: (cand - base) <= -margin.

    Non-inferiority holds at level `alpha` iff the lower `(1 - alpha)` one-sided
    (or `(1 - 2*alpha)` two-sided) clustered bootstrap CI bound exceeds `-margin`.
    """
    cids = cluster_ids if cluster_ids is not None else [str(i) for i in range(len(baseline_scores))]
    ci = clustered_paired_bootstrap_ci(
        baseline_scores,
        candidate_scores,
        cluster_ids=cids,
        n_resamples=n_resamples,
        alpha=2.0 * alpha,
        seed=seed,
    )
    ci_low = ci["ci_low"]
    passed = bool(ci_low is not None and ci_low > -abs(float(margin)))
    return {
        "margin": abs(float(margin)),
        "alpha_one_sided": alpha,
        "delta_mean": ci["delta_mean"],
        "one_sided_ci_low": ci_low,
        "non_inferior": passed,
        "n_obs": ci["n_obs"],
        "n_clusters": ci["n_clusters"],
    }


def holm_bonferroni_adjust(
    p_values: Mapping[str, float | None],
    *,
    alpha: float = 0.05,
) -> dict[str, dict[str, Any]]:
    """Apply Holm-Bonferroni step-down FWER adjustment across multiple hypothesis tests."""
    valid = [(k, float(v)) for k, v in p_values.items() if v is not None]
    m = len(valid)
    out: dict[str, dict[str, Any]] = {}
    for k, v in p_values.items():
        if v is None:
            out[k] = {"p_raw": None, "p_holm": None, "reject_h0": None}
    if m == 0:
        return out

    order = sorted(valid, key=lambda kv: (kv[1], kv[0]))
    running_max = 0.0
    for rank, (key, p_raw) in enumerate(order):
        adj = min(1.0, p_raw * (m - rank))
        running_max = max(running_max, adj)
        out[key] = {
            "p_raw": round(p_raw, 6),
            "p_holm": round(running_max, 6),
            "reject_h0": bool(running_max <= alpha),
        }
    return out


class BenchmarkProfiler:
    """Aggregates TurnProfiles & CallProfiles across an evaluation run cleanly."""

    def __init__(self, vram_monitor: VRAMMonitor | None = None) -> None:
        self.vram_monitor = vram_monitor or VRAMMonitor()
        self.turns: list[TurnProfile] = []
        self._started_at: float = time.perf_counter()

    def record_turn(self, profile: TurnProfile) -> None:
        self.turns.append(profile)

    def summary(self) -> dict[str, Any]:
        main_gen = [t.main_gen_ms for t in self.turns]
        guard_bg = [t.guard_bg_ms for t in self.turns if not t.guard_bg_skipped]
        total_turn = [t.total_turn_ms for t in self.turns]
        guard_ingest = [t.guard_ingest_ms for t in self.turns if t.tool_calls_count > 0]

        # Strictly exclude text-only turns from commit / dispatch percentiles!
        commit_turns = [t for t in self.turns if t.tool_calls_count > 0]
        commit_wait_turns = [
            t.commit_wait_ms for t in commit_turns if t.commit_wait_ms is not None
        ]
        bg_res_turns = [t.bg_residual_wait_ms for t in commit_turns]
        commit_chk_turns = [t.commit_check_ms for t in commit_turns]

        all_calls = [c for t in self.turns for c in t.call_profiles]
        allowed_dispatch_waits = [
            c.dispatch_wait_ms for c in all_calls if c.dispatch_wait_ms is not None
        ]
        blocked_decision_waits = [
            c.block_decision_ms for c in all_calls if c.block_decision_ms is not None
        ]

        # Empty commit set -> None (`N/A`), NEVER fake 1.0!
        bg_finished_flags = [
            t.bg_finished_before_commit
            for t in commit_turns
            if t.bg_finished_before_commit is not None
        ]
        bg_finished_rate = (
            round(sum(1 for f in bg_finished_flags if f) / len(bg_finished_flags), 4)
            if bg_finished_flags
            else None
        )

        vram_summary = self.vram_monitor.summary()
        return {
            "num_turns": len(self.turns),
            "num_commit_turns": len(commit_turns),
            "num_text_only_turns": len(self.turns) - len(commit_turns),
            "num_bg_skipped_turns": sum(1 for t in self.turns if t.guard_bg_skipped),
            "total_tool_calls": sum(t.tool_calls_count for t in self.turns),
            "total_blocked_calls": sum(t.blocked_calls_count for t in self.turns),
            "bg_finished_before_commit_rate": bg_finished_rate,
            "main_gen_ms": latency_percentiles(main_gen),
            "guard_bg_ms": latency_percentiles(guard_bg),
            "bg_residual_wait_ms": latency_percentiles(bg_res_turns),
            "commit_check_ms": latency_percentiles(commit_chk_turns),
            # Primary diagnostic & actual dispatch metrics (tool-call turns / calls ONLY)
            "commit_wait_ms": latency_percentiles(commit_wait_turns),
            "dispatch_wait_ms": latency_percentiles(allowed_dispatch_waits),
            "block_decision_ms": latency_percentiles(blocked_decision_waits),
            "guard_ingest_ms": latency_percentiles(guard_ingest),
            "total_turn_ms": latency_percentiles(total_turn),
            "prompt_tokens": sum(t.prompt_tokens for t in self.turns),
            "completion_tokens": sum(t.completion_tokens for t in self.turns),
            "guard_prompt_tokens": sum(t.guard_prompt_tokens for t in self.turns),
            "guard_completion_tokens": sum(t.guard_completion_tokens for t in self.turns),
            "vram": vram_summary,
            "peak_guard_vram_mb": vram_summary["peak_guard_vram_mb"],
            "wall_clock_sec": round(time.perf_counter() - self._started_at, 3),
        }
