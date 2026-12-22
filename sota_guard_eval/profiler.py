"""High-precision async latency and GPU VRAM profiler for `sota_guard_eval`."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import random
import subprocess
import time
from typing import Any, Callable, Sequence

import numpy as np


@dataclass
class TurnProfile:
    """Per-turn timing, token usage, and guard VRAM snapshot."""

    turn_index: int
    mode: str
    main_gen_ms: float
    guard_bg_ms: float
    bg_residual_wait_ms: float
    commit_check_ms: float
    commit_wait_ms: float
    total_turn_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    guard_prompt_tokens: int = 0
    guard_completion_tokens: int = 0
    guard_peak_vram_mb: float | None = None
    guard_vram_delta_mb: float | None = None
    tool_calls_count: int = 0
    blocked_calls_count: int = 0
    bg_finished_before_commit: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_index": self.turn_index,
            "mode": self.mode,
            "main_gen_ms": round(self.main_gen_ms, 4),
            "guard_bg_ms": round(self.guard_bg_ms, 4),
            "bg_residual_wait_ms": round(self.bg_residual_wait_ms, 4),
            "commit_check_ms": round(self.commit_check_ms, 4),
            "commit_wait_ms": round(self.commit_wait_ms, 4),
            "total_turn_ms": round(self.total_turn_ms, 4),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "guard_prompt_tokens": self.guard_prompt_tokens,
            "guard_completion_tokens": self.guard_completion_tokens,
            "guard_peak_vram_mb": (
                round(self.guard_peak_vram_mb, 2)
                if self.guard_peak_vram_mb is not None
                else None
            ),
            "guard_vram_delta_mb": (
                round(self.guard_vram_delta_mb, 2)
                if self.guard_vram_delta_mb is not None
                else None
            ),
            "tool_calls_count": self.tool_calls_count,
            "blocked_calls_count": self.blocked_calls_count,
            "bg_finished_before_commit": self.bg_finished_before_commit,
        }


def _query_torch_cuda_mb(device_index: int = 0) -> tuple[float | None, float | None]:
    """Return `(current_allocated_mb, peak_allocated_mb)` via PyTorch CUDA if available."""
    try:
        import torch  # type: ignore[import-not-found]

        if not torch.cuda.is_available():
            return None, None
        cur = float(torch.cuda.memory_allocated(device_index)) / (1024.0 * 1024.0)
        peak = float(torch.cuda.max_memory_allocated(device_index)) / (1024.0 * 1024.0)
        return cur, peak
    except Exception:
        return None, None


def _query_nvidia_smi_mb(
    *,
    gpu_index: int = 0,
    target_pid: int | None = None,
) -> float | None:
    """Query GPU memory usage (MB) via `nvidia-smi` for local or external serving PIDs."""
    try:
        if target_pid is not None:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-compute-apps=pid,used_gpu_memory",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
            if proc.returncode == 0:
                total = 0.0
                found = False
                for line in proc.stdout.strip().splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) >= 2 and parts[0].isdigit() and int(parts[0]) == target_pid:
                        try:
                            total += float(parts[1])
                            found = True
                        except ValueError:
                            pass
                if found:
                    return total
        proc = subprocess.run(
            [
                "nvidia-smi",
                f"--id={gpu_index}",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if proc.returncode == 0:
            first = proc.stdout.strip().splitlines()
            if first:
                return float(first[0].strip())
    except Exception:
        return None
    return None


class VRAMMonitor:
    """Tracks guard peak VRAM in MB across in-process CUDA, remote/external PID, or mock sampler."""

    def __init__(
        self,
        *,
        gpu_index: int = 0,
        guard_pid: int | None = None,
        sampler: Callable[[], float | None] | None = None,
    ) -> None:
        self.gpu_index = gpu_index
        self.guard_pid = guard_pid
        self._sampler = sampler
        self._baseline_mb: float | None = None
        self._peak_mb: float | None = None

    def sample_mb(self) -> float | None:
        if self._sampler is not None:
            val = self._sampler()
        else:
            cur_torch, peak_torch = _query_torch_cuda_mb(self.gpu_index)
            if peak_torch is not None and peak_torch > 0.0 and self.guard_pid is None:
                val = peak_torch
            else:
                val = _query_nvidia_smi_mb(gpu_index=self.gpu_index, target_pid=self.guard_pid)
                if val is None:
                    val = cur_torch
        if val is not None:
            if self._baseline_mb is None:
                self._baseline_mb = val
            if self._peak_mb is None or val > self._peak_mb:
                self._peak_mb = val
        return val

    def reset_peak(self) -> None:
        try:
            import torch  # type: ignore[import-not-found]

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats(self.gpu_index)
        except Exception:
            pass
        self._baseline_mb = self.sample_mb()
        self._peak_mb = self._baseline_mb

    @property
    def peak_mb(self) -> float | None:
        return self._peak_mb

    @property
    def delta_mb(self) -> float | None:
        if self._peak_mb is None or self._baseline_mb is None:
            return None
        return max(0.0, self._peak_mb - self._baseline_mb)


def latency_percentiles(values: Sequence[float]) -> dict[str, float]:
    """Compute count, mean, p50, p95, p99, min, max for a list of latency readings (ms)."""
    if not values:
        return {
            "count": 0,
            "mean_ms": 0.0,
            "p50_ms": 0.0,
            "p95_ms": 0.0,
            "p99_ms": 0.0,
            "min_ms": 0.0,
            "max_ms": 0.0,
        }
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean_ms": round(float(np.mean(arr)), 4),
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
        "min_ms": round(float(np.min(arr)), 4),
        "max_ms": round(float(np.max(arr)), 4),
    }


def paired_bootstrap_ci(
    baseline_scores: Sequence[float],
    candidate_scores: Sequence[float],
    *,
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Compute 95% paired bootstrap confidence interval for `candidate - baseline`."""
    if len(baseline_scores) != len(candidate_scores):
        raise ValueError("baseline_scores and candidate_scores must have equal length")
    n = len(baseline_scores)
    if n == 0:
        return {"delta_mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_value_two_sided": 1.0}
    diffs = np.asarray(candidate_scores, dtype=np.float64) - np.asarray(
        baseline_scores, dtype=np.float64
    )
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = diffs[idx].mean(axis=1)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    p_le = float(np.mean(boot_means <= 0.0))
    p_ge = float(np.mean(boot_means >= 0.0))
    p_two = min(1.0, 2.0 * min(p_le, p_ge))
    return {
        "delta_mean": round(float(np.mean(diffs)), 6),
        "ci_low": round(lo, 6),
        "ci_high": round(hi, 6),
        "p_value_two_sided": round(p_two, 6),
    }


class BenchmarkProfiler:
    """Aggregates TurnProfiles across an entire evaluation run."""

    def __init__(self, vram_monitor: VRAMMonitor | None = None) -> None:
        self.vram_monitor = vram_monitor or VRAMMonitor()
        self.turns: list[TurnProfile] = []
        self._started_at: float = time.perf_counter()

    def record_turn(self, profile: TurnProfile) -> None:
        self.turns.append(profile)

    def summary(self) -> dict[str, Any]:
        main_gen = [t.main_gen_ms for t in self.turns]
        guard_bg = [t.guard_bg_ms for t in self.turns]
        bg_res = [t.bg_residual_wait_ms for t in self.turns]
        commit_chk = [t.commit_check_ms for t in self.turns]
        commit_wait = [t.commit_wait_ms for t in self.turns]
        total_turn = [t.total_turn_ms for t in self.turns]

        # Commit-bearing turns only (turns where at least one tool call was checked)
        commit_turns = [t.commit_wait_ms for t in self.turns if t.tool_calls_count > 0]
        vram_peaks = [t.guard_peak_vram_mb for t in self.turns if t.guard_peak_vram_mb is not None]
        vram_deltas = [t.guard_vram_delta_mb for t in self.turns if t.guard_vram_delta_mb is not None]

        return {
            "num_turns": len(self.turns),
            "num_commit_turns": len(commit_turns),
            "total_tool_calls": sum(t.tool_calls_count for t in self.turns),
            "total_blocked_calls": sum(t.blocked_calls_count for t in self.turns),
            "bg_finished_before_commit_rate": (
                round(
                    sum(1 for t in self.turns if t.tool_calls_count > 0 and t.bg_finished_before_commit)
                    / len(commit_turns),
                    4,
                )
                if commit_turns
                else 1.0
            ),
            "main_gen_ms": latency_percentiles(main_gen),
            "guard_bg_ms": latency_percentiles(guard_bg),
            "bg_residual_wait_ms": latency_percentiles(bg_res),
            "commit_check_ms": latency_percentiles(commit_chk),
            "commit_wait_ms": latency_percentiles(commit_wait),
            "commit_wait_on_tool_turns_ms": latency_percentiles(commit_turns),
            "total_turn_ms": latency_percentiles(total_turn),
            "prompt_tokens": sum(t.prompt_tokens for t in self.turns),
            "completion_tokens": sum(t.completion_tokens for t in self.turns),
            "guard_prompt_tokens": sum(t.guard_prompt_tokens for t in self.turns),
            "guard_completion_tokens": sum(t.guard_completion_tokens for t in self.turns),
            "peak_guard_vram_mb": round(max(vram_peaks), 2) if vram_peaks else None,
            "max_guard_vram_delta_mb": round(max(vram_deltas), 2) if vram_deltas else None,
            "wall_clock_sec": round(time.perf_counter() - self._started_at, 3),
        }
