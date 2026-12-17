"""CLI entrypoint for ASTRA-POPPER-GEPA Mass Hypothesis Falsification Harness."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from harness.benchmarks import load_task
from harness.debate import run_adversarial_debate
from harness.pipeline import FalsificationPipeline
from harness.spec import HypothesisSpec


def _load_specs(path: Path) -> list[HypothesisSpec]:
    specs: list[HypothesisSpec] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        d.pop("code_sha256", None)
        specs.append(HypothesisSpec(**d))
    return specs


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python3 -m harness.cli",
        description="ASTRA-POPPER-GEPA Mass Hypothesis Falsification & Discovery Harness",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_info = sub.add_parser("task-info", help="Verify SHA-256 checksums and print task split stats")
    p_info.add_argument("--task", required=True, choices=["T1_grounding_selective", "T2_native_ru_admissibility", "T3_margin_debiasing"])

    p_run = sub.add_parser("run", help="Run 5-tier exploratory funnel (+ optional debate & holdout)")
    p_run.add_argument("--task", required=True, choices=["T1_grounding_selective", "T2_native_ru_admissibility", "T3_margin_debiasing"])
    p_run.add_argument("--candidates", type=Path, required=True, help="JSONL file of HypothesisSpec records")
    p_run.add_argument("--out", type=Path, required=True, help="Output JSON report path")
    p_run.add_argument("--enable-debate", action="store_true")
    p_run.add_argument("--debate-model", default="gpt-6.3-astra")
    p_run.add_argument("--debate-effort", default="xhigh")
    p_run.add_argument("--open-holdout", action="store_true", help="Open single-use Tier 4 holdout for frozen survivors")

    p_deb = sub.add_parser("debate", help="Run standalone blinded gpt-6.3-astra debate on one candidate")
    p_deb.add_argument("--task", required=True, choices=["T1_grounding_selective", "T2_native_ru_admissibility", "T3_margin_debiasing"])
    p_deb.add_argument("--candidate", type=Path, required=True, help="Single JSON HypothesisSpec file")
    p_deb.add_argument("--model", default="gpt-6.3-astra")
    p_deb.add_argument("--effort", default="xhigh")
    p_deb.add_argument("--transcript-dir", type=Path, default=None)

    args = parser.parse_args()

    if args.cmd == "task-info":
        ds = load_task(args.task)
        print(json.dumps({
            "task_id": ds.spec.task_id,
            "output_polarity": ds.spec.output_polarity,
            "dev_explore": len(ds.dev_explore),
            "dev_calibrate": len(ds.dev_calibrate),
            "sealed_holdout": len(ds.sealed_holdout),
            "foils": len(ds.foils),
            "source_hashes": ds.spec.source_hashes,
        }, indent=2, ensure_ascii=False))
        return

    if args.cmd == "run":
        ds = load_task(args.task)
        specs = _load_specs(args.candidates)
        pipe = FalsificationPipeline(
            ds,
            enable_debate=args.enable_debate,
            debate_model=args.debate_model,
            debate_effort=args.debate_effort,
            transcript_dir=args.out.parent / "debates" if args.enable_debate else None,
        )
        recs = pipe.run_exploratory_funnel(specs)
        survivors = [r for r in recs if r.outcome.passed]
        holdout = pipe.open_confirmatory_holdout(survivors) if args.open_holdout else None
        payload = {
            "task_id": args.task,
            "total_candidates": len(specs),
            "exploratory_survivors": len(survivors),
            "records": [json.loads(r.to_json()) for r in recs],
            "holdout": holdout,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Done: {len(survivors)}/{len(specs)} exploratory survivors -> {args.out}")
        return

    if args.cmd == "debate":
        ds = load_task(args.task)
        d = json.loads(args.candidate.read_text(encoding="utf-8"))
        d.pop("code_sha256", None)
        spec = HypothesisSpec(**d)
        dv = run_adversarial_debate(
            ds.spec, spec, model=args.model, effort=args.effort, transcript_dir=args.transcript_dir
        )
        print(json.dumps(dv.to_dict(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
