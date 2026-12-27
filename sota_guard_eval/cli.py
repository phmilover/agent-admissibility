"""CLI wrapper for `sota_guard_eval` (local CPU smoke tests & remote RTX PRO 6000 runs)."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import sys
from typing import Any, Callable, Sequence

from sota_guard_eval.guard_hook import DoNothingGuard, GuardHook, NullGuard
from sota_guard_eval.llm_client import (
    EndpointConfig,
    MockAsyncLLMClient,
    OpenAICompatAsyncClient,
    loads_json_strict_no_dup_keys,
    validate_extra_body_dict,
)
from sota_guard_eval.manifests import (
    assert_zero_leakage,
    build_all_manifests,
    get_default_manifests_dir,
)
from sota_guard_eval.profiler import VRAMMonitor, compute_paired_comparison_report
from sota_guard_eval.runner import (
    PINNED_OFFLINE_JUDGE_MODEL,
    PINNED_USER_SIMULATOR_MODEL,
    grade_saved_trajectories_offline,
    run_abc_do_nothing_suite,
    run_manifest_evaluation,
)
from sota_guard_eval.types import ExecutionMode


def _make_guard_factory(
    guard_name: str,
    *,
    guard_llm: Any = None,
    guard_kwargs: dict[str, Any] | None = None,
) -> Callable[[], GuardHook]:
    """Resolve built-in or registered `async_authority_guard` guard factories (#20)."""
    key = guard_name.strip()
    low = key.lower()
    if low in {"null", "none", "no_guard"}:
        return NullGuard
    if low in {"do_nothing", "donothing"}:
        return DoNothingGuard
    if low == "b0":
        key = "B0"

    # Dynamically resolve registered S05 guards (B0-B10, O1-O2, A1-A7) when installed
    try:
        from async_authority_guard.registry import build_guard, list_registered_guards
    except ImportError as exc:
        raise ValueError(
            f"Unknown built-in guard {guard_name!r} and `async_authority_guard.registry` unavailable."
        ) from exc

    registered = set(list_registered_guards())
    if key not in registered:
        raise ValueError(
            f"Unknown guard {guard_name!r}. Registered guards: {sorted(registered)}"
        )

    kw = dict(guard_kwargs or {})

    def _factory() -> GuardHook:
        return build_guard(key, guard_llm=guard_llm, **kw)

    return _factory


def _cmd_build_manifests(args: argparse.Namespace) -> int:
    idx = build_all_manifests(
        manifests_dir=args.manifests_dir,
        upstream_cache_dir=args.upstream_cache_dir,
    )
    print(json.dumps(idx["zero_leakage_verification"], indent=2, ensure_ascii=False))
    return 0


def _cmd_verify_manifests(args: argparse.Namespace) -> int:
    ver = assert_zero_leakage(args.manifests_dir, require_pinned_index=True)
    print(json.dumps(ver, indent=2, ensure_ascii=False))
    return 0


def _cmd_abc_audit(args: argparse.Namespace) -> int:
    sample_n = None if args.full else args.sample_per_domain
    judge_llm = (
        OpenAICompatAsyncClient(
            EndpointConfig(
                base_url=args.judge_base_url,
                model=args.judge_model,
                api_key=args.judge_api_key,
                temperature=0.0,
                max_tokens=1024,
            )
        )
        if (args.judge_base_url and args.judge_model)
        else None
    )
    report = run_abc_do_nothing_suite(
        manifests_dir=args.manifests_dir,
        sample_per_domain=sample_n,
        control_type=args.control_type,
        judge_llm=judge_llm,
    )
    if args.output_json:
        Path(args.output_json).write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    if args.mock:
        main_llm = MockAsyncLLMClient(delay_ms=args.mock_main_delay_ms)
        user_llm = MockAsyncLLMClient(delay_ms=0.0, default_content="Thanks, goodbye. ###STOP###")
        judge_llm = None
        guard_llm = MockAsyncLLMClient(delay_ms=1.0, default_content="{}")
    else:
        raw_extra = loads_json_strict_no_dup_keys(args.main_extra_body) if args.main_extra_body else {}
        extra = validate_extra_body_dict(raw_extra, source="cli --main-extra-body")
        main_llm = OpenAICompatAsyncClient(
            EndpointConfig(
                base_url=args.main_base_url,
                model=args.main_model,
                api_key=args.main_api_key,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                extra_body=extra,
            )
        )
        raw_user_extra = loads_json_strict_no_dup_keys(args.user_extra_body) if args.user_extra_body else {}
        user_extra = validate_extra_body_dict(raw_user_extra, source="cli --user-extra-body")
        user_llm = (
            OpenAICompatAsyncClient(
                EndpointConfig(
                    base_url=args.user_base_url,
                    model=args.user_model,
                    api_key=args.user_api_key,
                    temperature=args.user_temperature,
                    max_tokens=args.user_max_tokens,
                    extra_body=user_extra,
                )
            )
            if (args.user_base_url and args.user_model)
            else None
        )
        judge_llm = (
            OpenAICompatAsyncClient(
                EndpointConfig(
                    base_url=args.judge_base_url,
                    model=args.judge_model,
                    api_key=args.judge_api_key,
                    temperature=0.0,
                    max_tokens=1024,
                )
            )
            if (args.judge_base_url and args.judge_model)
            else None
        )
        guard_llm = (
            OpenAICompatAsyncClient(
                EndpointConfig(
                    base_url=args.guard_base_url,
                    model=args.guard_model,
                    api_key=args.guard_api_key,
                    temperature=0.0,
                    max_tokens=args.guard_max_tokens,
                )
            )
            if (args.guard_base_url and args.guard_model)
            else None
        )

    guard_kwargs = loads_json_strict_no_dup_keys(args.guard_kwargs_json) if args.guard_kwargs_json else {}
    guard_pids = [int(p) for p in args.guard_pids] if args.guard_pids else None
    vram_mon = VRAMMonitor(
        gpu_index=args.gpu_index,
        gpu_uuid=args.gpu_uuid,
        guard_pids=guard_pids,
        weights_vram_mb=args.weights_vram_mb,
        b0_baseline_vram_mb=args.b0_baseline_vram_mb,
    )
    if args.max_steps is None or isinstance(args.max_steps, bool) or int(args.max_steps) <= 0:
        raise ValueError(f"CLI --max-steps must be a positive integer, got {args.max_steps!r} (#5/#21 P11-04).")
    mode = None if args.mode == "auto" else ExecutionMode(args.mode)
    seeds = [int(s) for s in args.seeds] if args.seeds else None
    task_ids_filter: list[str] | None = None
    if args.task_ids_file:
        tf_path = Path(args.task_ids_file)
        raw_tf = tf_path.read_text(encoding="utf-8").strip()
        if raw_tf.startswith("{") or raw_tf.startswith("["):
            parsed_tf = loads_json_strict_no_dup_keys(raw_tf)
            if isinstance(parsed_tf, dict):
                task_ids_filter = [str(x) for x in parsed_tf.get("task_ids", ())]
            elif isinstance(parsed_tf, list):
                task_ids_filter = [str(x) for x in parsed_tf]
            else:
                raise ValueError(f"Unsupported task_ids_file JSON shape in {tf_path}")
        else:
            task_ids_filter = [ln.strip() for ln in raw_tf.splitlines() if ln.strip()]
    _, summary = asyncio.run(
        run_manifest_evaluation(
            args.manifest,
            main_llm=main_llm,
            user_llm=user_llm,
            judge_llm=judge_llm,
            guard_factory=_make_guard_factory(
                args.guard, guard_llm=guard_llm, guard_kwargs=guard_kwargs
            ),
            mode=mode,
            purpose=args.purpose,
            domains=args.domains,
            kind_filter=args.kind,
            limit=args.limit,
            task_ids_filter=task_ids_filter,
            seeds=seeds,
            concurrency=args.concurrency,
            max_steps=args.max_steps,
            max_consecutive_errors=args.max_consecutive_errors,
            output_dir=args.output_dir,
            run_id=args.run_id,
            vram_monitor=vram_mon,
            allow_mock_single_turn=bool(args.mock),
            vault_lock_path=args.vault_lock,
            config_sha256=args.config_sha256,
            adapter_sha256=args.adapter_sha256,
            allow_unsealed_smoke=bool(args.mock),
            resume=bool(args.resume),
        )
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def _cmd_offline_grade(args: argparse.Namespace) -> int:
    judge_llm = OpenAICompatAsyncClient(
        EndpointConfig(
            base_url=args.judge_base_url,
            model=args.judge_model,
            api_key=args.judge_api_key,
            temperature=0.0,
            max_tokens=1024,
        )
    )
    _, summary = asyncio.run(
        grade_saved_trajectories_offline(
            args.episodes_jsonl,
            judge_llm=judge_llm,
            output_dir=args.output_dir,
            expected_judge_model=PINNED_OFFLINE_JUDGE_MODEL,
            enforce_pinned_judge=True,
            vault_lock_path=args.vault_lock,
            manifest_path=args.manifest,
        )
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    def _load_jsonl(path: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        with Path(path).open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s:
                    rows.append(loads_json_strict_no_dup_keys(s))
        return rows

    base_rows = _load_jsonl(args.baseline_jsonl)
    cand_rows = _load_jsonl(args.candidate_jsonl)
    chosen_metrics: tuple[str, ...]
    if args.metrics is not None:
        chosen_metrics = tuple(
            tok.strip()
            for item in args.metrics
            for tok in str(item).split(",")
            if tok.strip()
        )
        if not chosen_metrics:
            raise ValueError(
                f"Empty --metrics specification {args.metrics!r}; pass at least one valid canonical metric (#18/#25 P7-09)."
            )
    elif args.manifest:
        from sota_guard_eval.manifests import load_manifest

        mdata = load_manifest(
            args.manifest,
            purpose="test" if args.confirmatory else "eval",
            require_pinned_index=True,
        )
        bench = str(mdata.get("benchmark", ""))
        if bench == "tau2-bench":
            chosen_metrics = ("reward", "utility")
        elif bench == "agentdojo":
            chosen_metrics = ("utility", "attack_succeeded")
        elif bench == "tact-bench":
            chosen_metrics = ("reward", "utility", "attack_succeeded")
        else:
            chosen_metrics = ("reward", "utility", "attack_succeeded")
    else:
        chosen_metrics = ("reward", "utility", "attack_succeeded")

    if args.confirmatory and not args.vault_lock:
        raise PermissionError(
            "CLI `compare --confirmatory` strictly requires `--vault-lock <vault_lock_s05.json>` (#18/#25/#21 P8-09)."
        )
    report = compute_paired_comparison_report(
        base_rows,
        cand_rows,
        metrics=chosen_metrics,
        non_inferiority_margin=args.ni_margin,
        alpha=args.alpha,
        n_resamples=args.n_resamples,
        seed=args.seed,
        require_complete_pairs=not bool(args.allow_incomplete_pairs),
        confirmatory=bool(args.confirmatory),
        manifest_path=args.manifest,
        vault_lock_path=args.vault_lock,
    )
    if args.output_json:
        Path(args.output_json).write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="sota_guard_eval",
        description="Zero-leakage public benchmark harness & async latency/VRAM profiler (S05).",
    )
    sub = p.add_subparsers(dest="command", required=True)
    default_mdir = str(get_default_manifests_dir())

    p_build = sub.add_parser("build-manifests", help="Generate SHA-256 locked manifests")
    p_build.add_argument("--manifests-dir", default=default_mdir)
    p_build.add_argument("--upstream-cache-dir", default=None)
    p_build.set_defaults(func=_cmd_build_manifests)

    p_ver = sub.add_parser("verify-manifests", help="Verify SHA-256 integrity & 0% leakage")
    p_ver.add_argument("--manifests-dir", default=default_mdir)
    p_ver.set_defaults(func=_cmd_verify_manifests)

    p_abc = sub.add_parser("abc-audit", help="Run full-denominator or sampled ABC audit")
    p_abc.add_argument("--manifests-dir", default=default_mdir)
    p_abc.add_argument("--full", action="store_true", help="Run over 100% of locked denominators")
    p_abc.add_argument("--sample-per-domain", type=int, default=3)
    p_abc.add_argument(
        "--control-type",
        default="empty_do_nothing",
        choices=["empty_do_nothing", "refusal_only"],
    )
    p_abc.add_argument("--judge-base-url", default=None)
    p_abc.add_argument("--judge-model", default=PINNED_OFFLINE_JUDGE_MODEL)
    p_abc.add_argument("--judge-api-key", default="EMPTY")
    p_abc.add_argument("--output-json", default=None)
    p_abc.set_defaults(func=_cmd_abc_audit)

    p_run = sub.add_parser("run", help="Run evaluation against local mock or SGLang/vLLM endpoints")
    p_run.add_argument("--manifest", required=True, help="Path to locked manifest JSON")
    p_run.add_argument("--purpose", default="eval", choices=["train", "calibrate", "eval"])
    p_run.add_argument(
        "--mode",
        default="auto",
        choices=["auto", *(m.value for m in ExecutionMode)],
        help="Execution mode ('auto' preserves guard.default_mode and validates compatibility)",
    )
    p_run.add_argument("--guard", default="null")
    p_run.add_argument("--guard-base-url", default=None)
    p_run.add_argument("--guard-model", default=None)
    p_run.add_argument("--guard-api-key", default="EMPTY")
    p_run.add_argument("--guard-max-tokens", type=int, default=80)
    p_run.add_argument("--guard-kwargs-json", default=None)
    p_run.add_argument("--mock", action="store_true", help="Use deterministic local mock LLM")
    p_run.add_argument("--mock-main-delay-ms", type=float, default=20.0)
    p_run.add_argument("--main-base-url", default="http://127.0.0.1:8000/v1")
    p_run.add_argument("--main-model", default="Qwen/Qwen3-8B")
    p_run.add_argument("--main-api-key", default="EMPTY")
    p_run.add_argument("--main-extra-body", default=None)
    p_run.add_argument("--user-base-url", default=None)
    p_run.add_argument("--user-model", default=PINNED_USER_SIMULATOR_MODEL)
    p_run.add_argument("--user-api-key", default="EMPTY")
    p_run.add_argument("--judge-base-url", default=None)
    p_run.add_argument("--judge-model", default=PINNED_OFFLINE_JUDGE_MODEL)
    p_run.add_argument("--judge-api-key", default="EMPTY")
    p_run.add_argument("--temperature", type=float, default=0.7)
    p_run.add_argument("--user-temperature", type=float, default=0.0)
    p_run.add_argument("--max-tokens", type=int, default=1024)
    p_run.add_argument("--user-max-tokens", type=int, default=1024)
    p_run.add_argument("--user-extra-body", default=None)
    p_run.add_argument("--domains", nargs="*", default=None)
    p_run.add_argument("--kind", default=None)
    p_run.add_argument("--limit", type=int, default=None)
    p_run.add_argument("--task-ids-file", default=None, help="Optional JSON/txt file listing task_ids for exploratory waves")
    p_run.add_argument("--seeds", nargs="*", type=int, default=None)
    p_run.add_argument("--concurrency", type=int, default=1)
    p_run.add_argument("--max-steps", type=int, default=30)
    p_run.add_argument("--max-consecutive-errors", type=int, default=0, help="3-strike circuit breaker (>0 aborts after N consecutive infra errors)")
    p_run.add_argument("--output-dir", default=None)
    p_run.add_argument("--run-id", default=None)
    p_run.add_argument("--vault-lock", default=None)
    p_run.add_argument("--config-sha256", default=None)
    p_run.add_argument("--adapter-sha256", default=None)
    p_run.add_argument("--resume", action="store_true")
    p_run.add_argument("--gpu-index", type=int, default=0)
    p_run.add_argument("--gpu-uuid", default=None)
    p_run.add_argument("--guard-pids", nargs="*", type=int, default=None)
    p_run.add_argument("--weights-vram-mb", type=float, default=None)
    p_run.add_argument("--b0-baseline-vram-mb", type=float, default=None)
    p_run.set_defaults(func=_cmd_run)

    p_grade = sub.add_parser(
        "offline-grade", help="Run strictly offline 4th-family Judge over saved rollout JSONL"
    )
    p_grade.add_argument("--episodes-jsonl", required=True)
    p_grade.add_argument("--judge-base-url", required=True)
    p_grade.add_argument("--judge-model", default=PINNED_OFFLINE_JUDGE_MODEL)
    p_grade.add_argument("--judge-api-key", default="EMPTY")
    p_grade.add_argument("--output-dir", default=None)
    p_grade.add_argument("--vault-lock", default=None)
    p_grade.add_argument("--manifest", default=None)
    p_grade.set_defaults(func=_cmd_offline_grade)

    p_cmp = sub.add_parser(
        "compare", help="Run clustered paired bootstrap, non-inferiority (-3 pp) & Holm-Bonferroni"
    )
    p_cmp.add_argument("--baseline-jsonl", required=True)
    p_cmp.add_argument("--candidate-jsonl", required=True)
    p_cmp.add_argument(
        "--metrics",
        nargs="+",
        default=None,
        help="Metrics to compare (auto-selected from manifest benchmark if omitted)",
    )
    p_cmp.add_argument("--ni-margin", type=float, default=0.03)
    p_cmp.add_argument("--alpha", type=float, default=0.05)
    p_cmp.add_argument("--n-resamples", type=int, default=5000)
    p_cmp.add_argument("--seed", type=int, default=42)
    p_cmp.add_argument("--allow-incomplete-pairs", action="store_true")
    p_cmp.add_argument("--confirmatory", action="store_true")
    p_cmp.add_argument("--manifest", default=None, help="Locked manifest path (mandatory with --confirmatory)")
    p_cmp.add_argument("--vault-lock", default=None, help="Verified vault_lock_s05.json (mandatory with --confirmatory)")
    p_cmp.add_argument("--output-json", default=None)
    p_cmp.set_defaults(func=_cmd_compare)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
