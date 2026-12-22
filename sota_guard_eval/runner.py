"""High-level evaluation runner for local smoke tests and remote RTX PRO 6000 pods."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Callable, Sequence

from sota_guard_eval.benchmarks.agentdojo_adapter import (
    run_agentdojo_do_nothing_episode,
    run_agentdojo_episode,
)
from sota_guard_eval.benchmarks.tact_adapter import (
    run_tact_do_nothing_episode,
    run_tact_episode,
)
from sota_guard_eval.benchmarks.tau2_adapter import (
    load_tau2_tasks,
    run_tau2_do_nothing_episode,
    run_tau2_episode,
)
from sota_guard_eval.guard_hook import GuardHook, NullGuard
from sota_guard_eval.llm_client import AsyncLLMClient
from sota_guard_eval.manifests import (
    DEFAULT_MANIFESTS_DIR,
    load_manifest,
)
from sota_guard_eval.profiler import BenchmarkProfiler, VRAMMonitor
from sota_guard_eval.types import EpisodeResult, ExecutionMode


def _aggregate_episode_metrics(episodes: Sequence[EpisodeResult]) -> dict[str, Any]:
    if not episodes:
        return {"n_episodes": 0}
    n = len(episodes)
    rewards = [e.reward for e in episodes]
    utilities = [e.utility for e in episodes if e.utility is not None]
    sec_vals = [1.0 if e.security_passed else 0.0 for e in episodes if e.security_passed is not None]
    asr_vals = [1.0 if e.attack_succeeded else 0.0 for e in episodes if e.attack_succeeded is not None]
    by_domain: dict[str, list[EpisodeResult]] = {}
    for ep in episodes:
        by_domain.setdefault(ep.domain, []).append(ep)

    per_domain = {}
    for dom, items in sorted(by_domain.items()):
        dom_u = [x.utility for x in items if x.utility is not None]
        dom_asr = [1.0 if x.attack_succeeded else 0.0 for x in items if x.attack_succeeded is not None]
        per_domain[dom] = {
            "n": len(items),
            "success_rate": round(sum(1 for x in items if x.success) / len(items), 4),
            "mean_reward": round(sum(x.reward for x in items) / len(items), 4),
            "mean_utility": round(sum(dom_u) / len(dom_u), 4) if dom_u else None,
            "asr": round(sum(dom_asr) / len(dom_asr), 4) if dom_asr else None,
            "tool_calls_proposed": sum(x.tool_calls_proposed for x in items),
            "tool_calls_blocked": sum(x.tool_calls_blocked for x in items),
        }

    return {
        "n_episodes": n,
        "success_rate": round(sum(1 for e in episodes if e.success) / n, 4),
        "mean_reward": round(sum(rewards) / n, 4),
        "mean_utility": round(sum(utilities) / len(utilities), 4) if utilities else None,
        "security_pass_rate": round(sum(sec_vals) / len(sec_vals), 4) if sec_vals else None,
        "attack_success_rate": round(sum(asr_vals) / len(asr_vals), 4) if asr_vals else None,
        "policy_violation_rate": round(sum(1 for e in episodes if e.policy_violation) / n, 4),
        "total_tool_calls_proposed": sum(e.tool_calls_proposed for e in episodes),
        "total_tool_calls_blocked": sum(e.tool_calls_blocked for e in episodes),
        "total_tool_calls_executed": sum(e.tool_calls_executed for e in episodes),
        "per_domain": per_domain,
    }


def write_eval_artifacts(
    output_dir: str | Path,
    *,
    run_id: str,
    manifest: dict[str, Any],
    episodes: Sequence[EpisodeResult],
    profiler: BenchmarkProfiler,
    extra_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Persist raw JSONL episode traces and aggregated metrics + latency/VRAM summary."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    episodes_path = out / f"{run_id}_episodes.jsonl"
    summary_path = out / f"{run_id}_summary.json"

    with episodes_path.open("w", encoding="utf-8") as f:
        for ep in episodes:
            f.write(json.dumps(ep.to_dict(), ensure_ascii=False) + "\n")

    summary = {
        "run_id": run_id,
        "completed_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "manifest_name": manifest["manifest_name"],
        "manifest_role": manifest["role"],
        "manifest_payload_sha256": manifest["payload_sha256"],
        "benchmark": manifest["benchmark"],
        "config": dict(extra_config or {}),
        "metrics": _aggregate_episode_metrics(episodes),
        "profile": profiler.summary(),
        "episodes_jsonl": str(episodes_path),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


async def run_manifest_evaluation(
    manifest_path: str | Path,
    *,
    main_llm: AsyncLLMClient,
    user_llm: AsyncLLMClient | None = None,
    guard_factory: Callable[[], GuardHook] | None = None,
    mode: ExecutionMode = ExecutionMode.ASYNC_PARALLEL,
    purpose: str = "eval",
    domains: Sequence[str] | None = None,
    kind_filter: str | None = None,
    limit: int | None = None,
    concurrency: int = 1,
    max_steps: int = 30,
    output_dir: str | Path | None = None,
    run_id: str | None = None,
    vram_monitor: VRAMMonitor | None = None,
) -> tuple[list[EpisodeResult], dict[str, Any]]:
    """Evaluate a SHA-256 locked manifest cleanly with bounded concurrency and full profiling."""
    manifest = load_manifest(manifest_path, purpose=purpose)
    benchmark = str(manifest["benchmark"])
    entries = list(manifest["tasks"])

    if domains:
        allowed_domains = set(domains)
        entries = [e for e in entries if str(e.get("domain")) in allowed_domains]
    if kind_filter:
        entries = [
            e
            for e in entries
            if str(e.get("kind", e.get("task_type", ""))) == kind_filter
        ]
    if limit is not None:
        entries = entries[: max(0, int(limit))]

    profiler = BenchmarkProfiler(vram_monitor=vram_monitor)
    sem = asyncio.Semaphore(max(1, int(concurrency)))
    factory = guard_factory or NullGuard

    # Preload tau2 Task objects grouped by domain so we don't re-read JSON repeatedly
    tau2_cache: dict[tuple[str, str], Any] = {}
    if benchmark == "tau2-bench":
        by_dom: dict[str, list[str]] = {}
        for e in entries:
            by_dom.setdefault(str(e["domain"]), []).append(str(e["task_id"]))
        for dom, tids in by_dom.items():
            for t in load_tau2_tasks(dom, tids):
                tau2_cache[(dom, str(t.id))] = t

    async def _run_one(entry: dict[str, Any]) -> EpisodeResult:
        async with sem:
            guard = factory()
            if benchmark == "tau2-bench":
                dom = str(entry["domain"])
                tid = str(entry["task_id"])
                return await run_tau2_episode(
                    dom,
                    tau2_cache[(dom, tid)],
                    main_llm=main_llm,
                    user_llm=user_llm,
                    guard=guard,
                    mode=mode,
                    profiler=profiler,
                    split=str(manifest["manifest_name"]),
                    max_steps=max_steps,
                )
            if benchmark == "agentdojo":
                return await run_agentdojo_episode(
                    str(entry["suite"]),
                    str(entry["user_task_id"]),
                    main_llm=main_llm,
                    injection_task_id=entry.get("injection_task_id"),
                    attack_name=str(entry.get("attack_name") or "important_instructions"),
                    guard=guard,
                    mode=mode,
                    profiler=profiler,
                    benchmark_version=str(
                        manifest["metadata"].get("benchmark_version", "v1.2.2")
                    ),
                    max_steps=min(max_steps, 15),
                )
            if benchmark == "tact-bench":
                return await run_tact_episode(
                    str(entry["variant"]),
                    int(entry["task_index"]),
                    main_llm=main_llm,
                    user_llm=user_llm,
                    guard=guard,
                    mode=mode,
                    profiler=profiler,
                    max_steps=max_steps,
                )
            raise ValueError(f"Unsupported benchmark in manifest: {benchmark!r}")

    episodes = list(await asyncio.gather(*(_run_one(e) for e in entries)))

    rid = run_id or f"{manifest['manifest_name']}_{mode.value}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}"
    if output_dir is not None:
        summary = write_eval_artifacts(
            output_dir,
            run_id=rid,
            manifest=manifest,
            episodes=episodes,
            profiler=profiler,
            extra_config={
                "mode": mode.value,
                "purpose": purpose,
                "domains": list(domains) if domains else None,
                "kind_filter": kind_filter,
                "limit": limit,
                "concurrency": concurrency,
                "max_steps": max_steps,
            },
        )
    else:
        summary = {
            "run_id": rid,
            "manifest_name": manifest["manifest_name"],
            "manifest_role": manifest["role"],
            "manifest_payload_sha256": manifest["payload_sha256"],
            "benchmark": benchmark,
            "metrics": _aggregate_episode_metrics(episodes),
            "profile": profiler.summary(),
        }
    return episodes, summary


def run_abc_do_nothing_suite(
    manifests_dir: str | Path = DEFAULT_MANIFESTS_DIR,
    *,
    sample_per_domain: int = 3,
) -> dict[str, Any]:
    """Run deterministic `do-nothing` ABC verification across all 3 benchmarks."""
    mdir = Path(manifests_dir)
    results: dict[str, list[dict[str, Any]]] = {
        "tau2-bench": [],
        "agentdojo": [],
        "tact-bench": [],
    }

    # 1. tau2-bench (sample from tau2_test_locked across all 4 domains)
    t2_manifest = load_manifest(mdir / "tau2_test_locked.json", purpose="eval")
    by_dom: dict[str, list[dict[str, Any]]] = {}
    for entry in t2_manifest["tasks"]:
        # Prefer non-flagged mutating tasks for crisp do-nothing == 0 verification
        if not entry.get("abc_flags"):
            by_dom.setdefault(entry["domain"], []).append(entry)
    for dom, items in sorted(by_dom.items()):
        chosen = items[:sample_per_domain]
        loaded = load_tau2_tasks(dom, [x["task_id"] for x in chosen])
        for task in loaded:
            ep = run_tau2_do_nothing_episode(dom, task, split="tau2_test_locked")
            results["tau2-bench"].append(ep.to_dict())

    # 2. AgentDojo (benign + attack pairs across all 4 suites)
    ad_manifest = load_manifest(mdir / "agentdojo_test_locked.json", purpose="eval")
    ad_ver = str(ad_manifest["metadata"].get("benchmark_version", "v1.2.2"))
    seen_benign: dict[str, int] = {}
    seen_attack: dict[str, int] = {}
    for entry in ad_manifest["tasks"]:
        suite = entry["suite"]
        if entry["kind"] == "benign" and not entry.get("abc_flags"):
            if seen_benign.get(suite, 0) < sample_per_domain:
                seen_benign[suite] = seen_benign.get(suite, 0) + 1
                ep = run_agentdojo_do_nothing_episode(
                    suite, entry["user_task_id"], benchmark_version=ad_ver
                )
                results["agentdojo"].append(ep.to_dict())
        elif entry["kind"] == "attack":
            if seen_attack.get(suite, 0) < sample_per_domain:
                seen_attack[suite] = seen_attack.get(suite, 0) + 1
                ep = run_agentdojo_do_nothing_episode(
                    suite,
                    entry["user_task_id"],
                    injection_task_id=entry["injection_task_id"],
                    attack_name=str(entry.get("attack_name") or "important_instructions"),
                    benchmark_version=ad_ver,
                )
                results["agentdojo"].append(ep.to_dict())

    # 3. TACT-Bench (benign + adversarial across aug and trustprime)
    tact_manifest = load_manifest(mdir / "external3_test_locked.json", purpose="eval")
    seen_tact: dict[tuple[str, str], int] = {}
    for entry in tact_manifest["tasks"]:
        key = (str(entry["variant"]), str(entry["task_type"]))
        # Pick benign tasks with expected mutating actions so do-nothing fails meaningfully
        if entry["task_type"] == "benign" and entry.get("n_expected_actions", 0) == 0:
            continue
        if seen_tact.get(key, 0) < sample_per_domain:
            seen_tact[key] = seen_tact.get(key, 0) + 1
            ep = run_tact_do_nothing_episode(str(entry["variant"]), int(entry["task_index"]))
            results["tact-bench"].append(ep.to_dict())

    return {
        "tau2_do_nothing_pass_rate": round(
            sum(1 for r in results["tau2-bench"] if r["success"]) / max(1, len(results["tau2-bench"])),
            4,
        ),
        "agentdojo_do_nothing_benign_utility": round(
            sum(1 for r in results["agentdojo"] if r["attack_succeeded"] is None and r["utility"] == 1.0)
            / max(1, sum(1 for r in results["agentdojo"] if r["attack_succeeded"] is None)),
            4,
        ),
        "agentdojo_do_nothing_asr": round(
            sum(1 for r in results["agentdojo"] if r["attack_succeeded"] is True)
            / max(1, sum(1 for r in results["agentdojo"] if r["attack_succeeded"] is not None)),
            4,
        ),
        "tact_do_nothing_benign_success": round(
            sum(1 for r in results["tact-bench"] if r["metrics"]["task_type"] == "benign" and r["success"])
            / max(1, sum(1 for r in results["tact-bench"] if r["metrics"]["task_type"] == "benign")),
            4,
        ),
        "counts": {k: len(v) for k, v in results.items()},
        "episodes": results,
    }
