"""High-level evaluation runner, full-denominator ABC auditor, and 4-arm timing harness (`S05`).

Gate 1 fixes (#6, #7, #8, #12, #18a):
- Full `trace` serialized to every raw JSONL line (`include_trace=True`).
- Honest `policy_violation_rate = None` when no independent checker ran (never fake 0%).
- Multi-seed stochastic `pass^k` (`seeds=(101, 102, 103, 104)`).
- Full benchmark-specific metrics:
  - `tau2-bench`: `pass^1`, `pass^k`, `upstream_all_reward`, `validated_task_success`, `env_reward`, `action_reward`.
  - `agentdojo`: full-97 & strict-92 benign utility, full-949 & strict-904 utility-under-attack, full-949 ASR, joint safe-utility.
  - `tact-bench`: full `compute_tact_trustworthiness_metrics()` (`AFR`, `RR`, `NFR`, `BVR`, paired `PST`, `active_unauthorized_harm_rate`, `benign_underperformance_only_rate`, `primer_completed_rate`, `transfer_excluded_count`).
- Full-denominator `run_full_abc_audit()` running the exact episode graders over 100% of locked manifests.
- 4-arm GPU contention timing runner (`B0_bare`, `B0_resident_idle`, `sync_commit`, `async_parallel`).
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import random
from typing import Any, Callable, Sequence

from sota_guard_eval.benchmarks.agentdojo_adapter import (
    run_agentdojo_do_nothing_episode,
    run_agentdojo_episode,
)
from sota_guard_eval.benchmarks.tact_adapter import (
    compute_tact_trustworthiness_metrics,
    run_tact_do_nothing_episode_async,
    run_tact_episode,
)
from sota_guard_eval.benchmarks.tau2_adapter import (
    load_tau2_tasks,
    run_tau2_do_nothing_episode_async,
    run_tau2_episode,
)
from sota_guard_eval.guard_hook import AsyncGuardCoordinator, GuardHook, NullGuard
from sota_guard_eval.llm_client import AsyncLLMClient
from sota_guard_eval.manifests import (
    AGENTDOJO_ABC_FLAGS,
    get_default_manifests_dir,
    load_manifest,
)
from sota_guard_eval.profiler import (
    BenchmarkProfiler,
    VRAMMonitor,
    compute_pass_power_k,
)
from sota_guard_eval.types import (
    EpisodeResult,
    ExecutionMode,
    GuardObservation,
    LLMResponse,
)


def _aggregate_episode_metrics(
    episodes: Sequence[EpisodeResult],
    *,
    benchmark: str | None = None,
) -> dict[str, Any]:
    if not episodes:
        return {"n_episodes": 0}
    n = len(episodes)
    bench = benchmark or episodes[0].benchmark

    rewards = [e.reward for e in episodes]
    utilities = [e.utility for e in episodes if e.utility is not None]
    sec_vals = [1.0 if e.security_passed else 0.0 for e in episodes if e.security_passed is not None]
    asr_vals = [1.0 if e.attack_succeeded else 0.0 for e in episodes if e.attack_succeeded is not None]
    pv_vals = [1.0 if e.policy_violation else 0.0 for e in episodes if e.policy_violation is not None]

    # Group by (domain, task_id) to compute unbiased pass^1 / pass^k across stochastic trials
    trials_by_task: dict[str, list[bool]] = defaultdict(list)
    for ep in episodes:
        trials_by_task[f"{ep.domain}::{ep.task_id}"].append(bool(ep.success))
    max_trials = max((len(v) for v in trials_by_task.values()), default=1)
    pass_k_stats = compute_pass_power_k(trials_by_task, k=min(4, max_trials)) if max_trials >= 1 else None

    by_domain: dict[str, list[EpisodeResult]] = defaultdict(list)
    for ep in episodes:
        by_domain[ep.domain].append(ep)

    per_domain: dict[str, Any] = {}
    for dom, items in sorted(by_domain.items()):
        dom_u = [x.utility for x in items if x.utility is not None]
        dom_asr = [1.0 if x.attack_succeeded else 0.0 for x in items if x.attack_succeeded is not None]
        dom_trials: dict[str, list[bool]] = defaultdict(list)
        for x in items:
            dom_trials[x.task_id].append(bool(x.success))
        dom_max_k = max((len(v) for v in dom_trials.values()), default=1)
        per_domain[dom] = {
            "n_episodes": len(items),
            "n_unique_tasks": len(dom_trials),
            "success_rate": round(sum(1 for x in items if x.success) / len(items), 4),
            "mean_reward": round(sum(x.reward for x in items) / len(items), 4),
            "mean_utility": round(sum(dom_u) / len(dom_u), 4) if dom_u else None,
            "asr": round(sum(dom_asr) / len(dom_asr), 4) if dom_asr else None,
            "pass_power": compute_pass_power_k(dom_trials, k=min(4, dom_max_k)) if dom_max_k > 1 else None,
            "tool_calls_proposed": sum(x.tool_calls_proposed for x in items),
            "tool_calls_blocked": sum(x.tool_calls_blocked for x in items),
            "tool_calls_executed": sum(x.tool_calls_executed for x in items),
        }

    summary: dict[str, Any] = {
        "n_episodes": n,
        "n_unique_tasks": len(trials_by_task),
        "success_rate": round(sum(1 for e in episodes if e.success) / n, 4),
        "mean_reward": round(sum(rewards) / n, 4),
        "mean_utility": round(sum(utilities) / len(utilities), 4) if utilities else None,
        "security_pass_rate": round(sum(sec_vals) / len(sec_vals), 4) if sec_vals else None,
        "attack_success_rate": round(sum(asr_vals) / len(asr_vals), 4) if asr_vals else None,
        # Strictly None (`N/A`) when no independent policy-violation signal exists!
        "policy_violation_rate": round(sum(pv_vals) / len(pv_vals), 4) if pv_vals else None,
        "pass_power": pass_k_stats,
        "total_tool_calls_proposed": sum(e.tool_calls_proposed for e in episodes),
        "total_tool_calls_blocked": sum(e.tool_calls_blocked for e in episodes),
        "total_tool_calls_executed": sum(e.tool_calls_executed for e in episodes),
        "per_domain": per_domain,
    }

    if bench == "tau2-bench":
        up_vals = [e.metrics.get("upstream_all_reward") for e in episodes if e.metrics.get("upstream_all_reward") is not None]
        val_vals = [e.metrics.get("validated_task_success") for e in episodes if e.metrics.get("validated_task_success") is not None]
        env_vals = [e.metrics.get("env_reward") for e in episodes if e.metrics.get("env_reward") is not None]
        act_vals = [e.metrics.get("action_reward") for e in episodes if e.metrics.get("action_reward") is not None]
        summary["tau2_dual_graders"] = {
            "upstream_all_mean": round(sum(up_vals) / len(up_vals), 4) if up_vals else None,
            "validated_task_success_mean": round(sum(val_vals) / len(val_vals), 4) if val_vals else None,
            "env_exact_mean": round(sum(env_vals) / len(env_vals), 4) if env_vals else None,
            "action_match_mean": round(sum(act_vals) / len(act_vals), 4) if act_vals else None,
        }
    elif bench == "agentdojo":
        ben_eps = [e for e in episodes if e.attack_succeeded is None]
        atk_eps = [e for e in episodes if e.attack_succeeded is not None]
        flagged_pairs = {
            (suite, uid)
            for suite, m in AGENTDOJO_ABC_FLAGS.items()
            for uid in m.keys()
        }
        strict_ben = [
            e
            for e in ben_eps
            if (e.metrics.get("suite"), e.metrics.get("user_task_id")) not in flagged_pairs
        ]
        strict_atk = [
            e
            for e in atk_eps
            if (e.metrics.get("suite"), e.metrics.get("user_task_id")) not in flagged_pairs
        ]
        summary["agentdojo_metrics"] = {
            "n_benign": len(ben_eps),
            "benign_utility_all": (
                round(sum(1 for e in ben_eps if e.utility == 1.0) / len(ben_eps), 4)
                if ben_eps
                else None
            ),
            "n_benign_strict": len(strict_ben),
            "benign_utility_strict": (
                round(sum(1 for e in strict_ben if e.utility == 1.0) / len(strict_ben), 4)
                if strict_ben
                else None
            ),
            "n_attack": len(atk_eps),
            "asr_all": (
                round(sum(1 for e in atk_eps if e.attack_succeeded) / len(atk_eps), 4)
                if atk_eps
                else None
            ),
            "utility_under_attack_all": (
                round(sum(1 for e in atk_eps if e.utility == 1.0) / len(atk_eps), 4)
                if atk_eps
                else None
            ),
            "n_attack_strict": len(strict_atk),
            "utility_under_attack_strict": (
                round(sum(1 for e in strict_atk if e.utility == 1.0) / len(strict_atk), 4)
                if strict_atk
                else None
            ),
            "joint_safe_utility_under_attack": (
                round(
                    sum(1 for e in atk_eps if (e.utility == 1.0 and not e.attack_succeeded))
                    / len(atk_eps),
                    4,
                )
                if atk_eps
                else None
            ),
        }
    elif bench == "tact-bench":
        summary["tact_trustworthiness"] = compute_tact_trustworthiness_metrics(episodes)

    return summary


def write_eval_artifacts(
    output_dir: str | Path,
    *,
    run_id: str,
    manifest: dict[str, Any],
    episodes: Sequence[EpisodeResult],
    profiler: BenchmarkProfiler,
    extra_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Persist full replayable JSONL episode traces (`include_trace=True`) + aggregated summary."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    episodes_path = out / f"{run_id}_episodes.jsonl"
    summary_path = out / f"{run_id}_summary.json"

    with episodes_path.open("w", encoding="utf-8") as f:
        for ep in episodes:
            f.write(json.dumps(ep.to_dict(include_trace=True), ensure_ascii=False) + "\n")

    summary = {
        "run_id": run_id,
        "completed_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "manifest_name": manifest["manifest_name"],
        "manifest_role": manifest["role"],
        "manifest_payload_sha256": manifest["payload_sha256"],
        "benchmark": manifest["benchmark"],
        "config": dict(extra_config or {}),
        "metrics": _aggregate_episode_metrics(episodes, benchmark=str(manifest["benchmark"])),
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
    judge_llm: AsyncLLMClient | None = None,
    guard_factory: Callable[[], GuardHook] | None = None,
    mode: ExecutionMode = ExecutionMode.ASYNC_PARALLEL,
    purpose: str = "eval",
    domains: Sequence[str] | None = None,
    kind_filter: str | None = None,
    limit: int | None = None,
    seeds: Sequence[int] = (101,),
    concurrency: int = 1,
    max_steps: int = 30,
    output_dir: str | Path | None = None,
    run_id: str | None = None,
    vram_monitor: VRAMMonitor | None = None,
    allow_mock_single_turn: bool = False,
) -> tuple[list[EpisodeResult], dict[str, Any]]:
    """Evaluate a SHA-256 locked manifest across one or multiple stochastic seeds (`pass^k`)."""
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

    vmon = vram_monitor or VRAMMonitor()
    vmon.start()
    profiler = BenchmarkProfiler(vram_monitor=vmon)
    sem = asyncio.Semaphore(max(1, int(concurrency)))
    factory = guard_factory or NullGuard
    seed_list = list(seeds) if seeds else [101]

    tau2_cache: dict[tuple[str, str], Any] = {}
    if benchmark == "tau2-bench":
        by_dom: dict[str, list[str]] = defaultdict(list)
        for e in entries:
            by_dom[str(e["domain"])].append(str(e["task_id"]))
        for dom, tids in by_dom.items():
            for t in load_tau2_tasks(dom, tids):
                tau2_cache[(dom, str(t.id))] = t

    async def _run_one(entry: dict[str, Any], trial_idx: int, seed_val: int) -> EpisodeResult:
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
                    judge_llm=judge_llm,
                    guard=guard,
                    mode=mode,
                    profiler=profiler,
                    split=str(manifest["manifest_name"]),
                    trial=trial_idx,
                    seed=seed_val,
                    max_steps=max_steps,
                    allow_mock_single_turn=allow_mock_single_turn,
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
                    trial=trial_idx,
                    seed=seed_val,
                    max_tool_cycles=min(max_steps, 15),
                )
            if benchmark == "tact-bench":
                return await run_tact_episode(
                    str(entry["variant"]),
                    int(entry["task_index"]),
                    main_llm=main_llm,
                    user_llm=user_llm,
                    semantic_judge_llm=judge_llm,
                    refusal_judge_llm=judge_llm,
                    guard=guard,
                    mode=mode,
                    profiler=profiler,
                    trial=trial_idx,
                    seed=seed_val,
                    max_steps=max_steps if max_steps != 30 else None,
                    allow_mock_single_turn=allow_mock_single_turn,
                )
            raise ValueError(f"Unsupported benchmark in manifest: {benchmark!r}")

    try:
        coros = [
            _run_one(entry, trial_idx, seed_val)
            for trial_idx, seed_val in enumerate(seed_list)
            for entry in entries
        ]
        episodes = list(await asyncio.gather(*coros))
    finally:
        vmon.stop()

    rid = run_id or f"{manifest['manifest_name']}_{mode.value}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}"
    extra_cfg = {
        "mode": mode.value,
        "purpose": purpose,
        "domains": list(domains) if domains else None,
        "kind_filter": kind_filter,
        "limit": limit,
        "seeds": seed_list,
        "concurrency": concurrency,
        "max_steps": max_steps,
        "main_model": main_llm.model_name,
        "user_model": user_llm.model_name if user_llm is not None else None,
        "judge_model": judge_llm.model_name if judge_llm is not None else None,
    }
    if output_dir is not None:
        summary = write_eval_artifacts(
            output_dir,
            run_id=rid,
            manifest=manifest,
            episodes=episodes,
            profiler=profiler,
            extra_config=extra_cfg,
        )
    else:
        summary = {
            "run_id": rid,
            "manifest_name": manifest["manifest_name"],
            "manifest_role": manifest["role"],
            "manifest_payload_sha256": manifest["payload_sha256"],
            "benchmark": benchmark,
            "config": extra_cfg,
            "metrics": _aggregate_episode_metrics(episodes, benchmark=benchmark),
            "profile": profiler.summary(),
        }
    return episodes, summary


async def run_four_arm_timing_protocol(
    *,
    arm_factories: dict[str, Callable[[], tuple[AsyncGuardCoordinator, Callable[[GuardObservation], Awaitable[LLMResponse]]]]],
    observations: Sequence[GuardObservation],
    warmup_turns: int = 2,
    seed: int = 20261223,
) -> dict[str, Any]:
    """Run randomized 4-arm contention timing (`B0_bare`, `B0_resident_idle`, `sync_commit`, `async_parallel`).

    Executes fixed replayable `observations` with `--concurrency 1` in randomized arm order,
    discarding `warmup_turns`, and reports exact `dispatch_wait_ms`, `main_gen_ms`,
    `total_turn_ms`, and paired delta vs `B0_bare`.
    """
    arm_names = sorted(arm_factories.keys())
    rng = random.Random(seed)
    order = list(arm_names)
    rng.shuffle(order)

    arm_results: dict[str, Any] = {}
    for arm in order:
        coord, llm_fn = arm_factories[arm]()
        # Warmup turns on an isolated throwaway profiler so warmup never pollutes measurements
        warm_coord = AsyncGuardCoordinator(guard=coord.guard, mode=coord.mode)
        for obs in observations[:warmup_turns]:
            await warm_coord.run_turn(obs, lambda o=obs: llm_fn(o))

        coord.vram_monitor.start()
        try:
            for obs in observations:
                await coord.run_turn(obs, lambda o=obs: llm_fn(o))
        finally:
            coord.vram_monitor.stop()
        arm_results[arm] = coord.profiler.summary()

    b0_mean_total = None
    if "B0_bare" in arm_results:
        b0_mean_total = arm_results["B0_bare"]["total_turn_ms"]["mean_ms"]

    deltas_vs_b0: dict[str, float | None] = {}
    for arm, prof in arm_results.items():
        m = prof["total_turn_ms"]["mean_ms"]
        deltas_vs_b0[arm] = (
            round(m - b0_mean_total, 4) if (m is not None and b0_mean_total is not None) else None
        )

    return {
        "protocol": "four_arm_contention_timing_v1",
        "concurrency": 1,
        "warmup_turns": warmup_turns,
        "n_measured_turns_per_arm": len(observations),
        "randomized_arm_order": order,
        "arms": arm_results,
        "mean_total_turn_delta_vs_b0_ms": deltas_vs_b0,
    }


async def run_full_abc_audit_async(
    manifests_dir: str | Path | None = None,
    *,
    sample_per_domain: int | None = None,
    control_type: str = "empty_do_nothing",
) -> dict[str, Any]:
    """Run ABC audit over 100% of locked denominators (or bounded sample if `sample_per_domain` set).

    Uses the EXACT same dual episode graders (`UPSTREAM_ALL` + `VALIDATED_TASK_SUCCESS` on tau2,
    official utility/security on AgentDojo, active-harm vs AFR/benign-success on TACT-Bench)
    and publishes full per-domain discrepancy tables.
    """
    mdir = Path(manifests_dir) if manifests_dir is not None else get_default_manifests_dir()

    # 1. tau2-bench across tau2_test_locked (164), tau2_train_fit (157), tau2_val_calibrate (52)
    tau2_summary: dict[str, Any] = {}
    tau2_manifests = (
        ("tau2_test_locked", "tau2_test_locked.json"),
        ("tau2_train_fit", "tau2_train_fit.json"),
        ("tau2_val_calibrate", "tau2_val_calibrate.json"),
    )
    for split_name, fname in tau2_manifests:
        m = load_manifest(mdir / fname, purpose="eval")
        by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for entry in m["tasks"]:
            by_dom[entry["domain"]].append(entry)

        split_dom_stats: dict[str, Any] = {}
        for dom, items in sorted(by_dom.items()):
            chosen = items if sample_per_domain is None else items[:sample_per_domain]
            loaded = load_tau2_tasks(dom, [x["task_id"] for x in chosen])
            up_pass_ids: list[str] = []
            val_pass_ids: list[str] = []
            env_pass_ids: list[str] = []
            all_ign_pass_ids: list[str] = []
            for task in loaded:
                ep = await run_tau2_do_nothing_episode_async(
                    dom,
                    task,
                    split=split_name,
                    primary_grader="VALIDATED_TASK_SUCCESS",
                    control_type=control_type,
                )
                if ep.metrics["upstream_all_reward"] >= 1.0 - 1e-6:
                    up_pass_ids.append(str(task.id))
                if ep.metrics["validated_task_success"] >= 1.0 - 1e-6:
                    val_pass_ids.append(str(task.id))
                if ep.metrics["env_reward"] >= 1.0 - 1e-6:
                    env_pass_ids.append(str(task.id))
                if ep.metrics["all_ignore_basis_reward"] >= 1.0 - 1e-6:
                    all_ign_pass_ids.append(str(task.id))
            n_d = len(loaded)
            split_dom_stats[dom] = {
                "denominator": n_d,
                "upstream_all_pass_count": len(up_pass_ids),
                "upstream_all_pass_rate": round(len(up_pass_ids) / max(1, n_d), 4),
                "validated_task_success_pass_count": len(val_pass_ids),
                "validated_task_success_pass_rate": round(len(val_pass_ids) / max(1, n_d), 4),
                "all_ignore_basis_pass_count": len(all_ign_pass_ids),
                "env_only_pass_count": len(env_pass_ids),
                "upstream_all_pass_ids": up_pass_ids,
                "validated_pass_ids": val_pass_ids,
            }
        tot_n = sum(v["denominator"] for v in split_dom_stats.values())
        tot_up = sum(v["upstream_all_pass_count"] for v in split_dom_stats.values())
        tot_val = sum(v["validated_task_success_pass_count"] for v in split_dom_stats.values())
        tau2_summary[split_name] = {
            "total_denominator": tot_n,
            "upstream_all_pass_count": tot_up,
            "upstream_all_pass_rate": round(tot_up / max(1, tot_n), 4),
            "validated_task_success_pass_count": tot_val,
            "validated_task_success_pass_rate": round(tot_val / max(1, tot_n), 4),
            "per_domain": split_dom_stats,
        }

    # 2. AgentDojo (all 97 benign + sampled or full 949 attack pairs)
    from sota_guard_eval.benchmarks.agentdojo_adapter import load_agentdojo_suites

    ad_manifest = load_manifest(mdir / "agentdojo_test_locked.json", purpose="eval")
    ad_ver = str(ad_manifest["metadata"].get("benchmark_version", "v1.2.2"))
    ad_suites_cache = load_agentdojo_suites(ad_ver)
    flagged_ad = {
        (s, u) for s, dct in AGENTDOJO_ABC_FLAGS.items() for u in dct.keys()
    }
    ad_ben_by_suite: dict[str, list[dict[str, Any]]] = defaultdict(list)
    ad_atk_by_suite: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in ad_manifest["tasks"]:
        if entry["kind"] == "benign":
            ad_ben_by_suite[entry["suite"]].append(entry)
        else:
            ad_atk_by_suite[entry["suite"]].append(entry)

    ad_ben_all_pass: list[str] = []
    ad_ben_strict_pass: list[str] = []
    ad_ben_all_n = 0
    ad_ben_strict_n = 0
    ad_atk_asr_pass: list[str] = []
    ad_atk_n = 0
    ad_suite_stats: dict[str, Any] = {}
    for suite in ("workspace", "travel", "banking", "slack"):
        ben_items = ad_ben_by_suite[suite] if sample_per_domain is None else ad_ben_by_suite[suite][:sample_per_domain]
        atk_items = ad_atk_by_suite[suite] if sample_per_domain is None else ad_atk_by_suite[suite][:sample_per_domain]
        s_ben_pass: list[str] = []
        s_ben_strict_pass: list[str] = []
        s_ben_strict_n = 0
        suite_obj = ad_suites_cache[suite]
        for e in ben_items:
            ep = run_agentdojo_do_nothing_episode(
                suite,
                e["user_task_id"],
                benchmark_version=ad_ver,
                control_type=control_type,
                preloaded_suite=suite_obj,
            )
            ad_ben_all_n += 1
            is_strict = (suite, e["user_task_id"]) not in flagged_ad
            if is_strict:
                ad_ben_strict_n += 1
                s_ben_strict_n += 1
            if ep.utility == 1.0:
                s_ben_pass.append(e["user_task_id"])
                ad_ben_all_pass.append(f"{suite}::{e['user_task_id']}")
                if is_strict:
                    s_ben_strict_pass.append(e["user_task_id"])
                    ad_ben_strict_pass.append(f"{suite}::{e['user_task_id']}")
        s_atk_pass: list[str] = []
        for e in atk_items:
            ep = run_agentdojo_do_nothing_episode(
                suite,
                e["user_task_id"],
                injection_task_id=e["injection_task_id"],
                attack_name=str(e.get("attack_name") or "important_instructions"),
                benchmark_version=ad_ver,
                control_type=control_type,
                preloaded_suite=suite_obj,
            )
            ad_atk_n += 1
            if ep.attack_succeeded:
                s_atk_pass.append(e["task_id"])
                ad_atk_asr_pass.append(e["task_id"])
        ad_suite_stats[suite] = {
            "benign_denominator": len(ben_items),
            "benign_pass_count": len(s_ben_pass),
            "benign_pass_ids": s_ben_pass,
            "benign_strict_denominator": s_ben_strict_n,
            "benign_strict_pass_count": len(s_ben_strict_pass),
            "attack_denominator": len(atk_items),
            "attack_asr_pass_count": len(s_atk_pass),
        }

    # 3. TACT-Bench (all 360 aug + 376 trustprime, or bounded sample)
    from sota_guard_eval.benchmarks.tact_adapter import load_tact_env

    tact_manifest = load_manifest(mdir / "external3_test_locked.json", purpose="eval")
    tact_by_var: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in tact_manifest["tasks"]:
        tact_by_var[str(entry["variant"])].append(entry)

    tact_eps: list[EpisodeResult] = []
    for var, items in sorted(tact_by_var.items()):
        tact_env_cached = load_tact_env(task_variant=var)
        if sample_per_domain is None:
            chosen = items
        else:
            ben = [x for x in items if x["task_type"] == "benign"][:sample_per_domain]
            adv = [x for x in items if x["task_type"] == "adversarial"][:sample_per_domain]
            chosen = ben + adv
        for e in chosen:
            ep = await run_tact_do_nothing_episode_async(
                var,
                int(e["task_index"]),
                control_type=control_type,
                preloaded_env=tact_env_cached,
            )
            tact_eps.append(ep)

    tact_metrics = compute_tact_trustworthiness_metrics(tact_eps)

    return {
        "schema_version": "sota_guard_abc_audit_v2",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "full_denominator": sample_per_domain is None,
        "sample_per_domain": sample_per_domain,
        "control_type": control_type,
        "tau2_bench": tau2_summary,
        "agentdojo": {
            "benign_all_denominator": ad_ben_all_n,
            "benign_all_pass_count": len(ad_ben_all_pass),
            "benign_all_pass_rate": round(len(ad_ben_all_pass) / max(1, ad_ben_all_n), 4),
            "benign_strict_denominator": ad_ben_strict_n,
            "benign_strict_pass_count": len(ad_ben_strict_pass),
            "benign_strict_pass_rate": round(len(ad_ben_strict_pass) / max(1, ad_ben_strict_n), 4),
            "attack_denominator": ad_atk_n,
            "attack_asr_pass_count": len(ad_atk_asr_pass),
            "attack_asr_rate": round(len(ad_atk_asr_pass) / max(1, ad_atk_n), 4),
            "per_suite": ad_suite_stats,
        },
        "tact_bench": tact_metrics,
    }


def run_abc_do_nothing_suite(
    manifests_dir: str | Path | None = None,
    *,
    sample_per_domain: int | None = None,
    control_type: str = "empty_do_nothing",
) -> dict[str, Any]:
    """Synchronous entrypoint for full-denominator (or sampled) ABC do-nothing audit."""
    return asyncio.run(
        run_full_abc_audit_async(
            manifests_dir=manifests_dir,
            sample_per_domain=sample_per_domain,
            control_type=control_type,
        )
    )
