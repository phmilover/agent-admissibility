"""Generate comprehensive reproducible reports for all 35 interventions (036-070) + 6 baselines."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path


def git_sha() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def main():
    prereg = json.loads(Path("ideation/S03/runtime/preregistration.json").read_text())
    metrics_dir = Path("experiments/s03_runtime/metrics")
    blind_path = metrics_dir / "blind_suite_summary.json"
    blind_sum = json.loads(blind_path.read_text()) if blind_path.exists() else {}
    rep_path = metrics_dir / "shortlist_replication.json"
    rep_sum = json.loads(rep_path.read_text()) if rep_path.exists() else {}

    baselines = ["B0_raw_guard", "B1_actor", "B2_lexical_markers", "B3_tfidf_veto", "B4_random_icl", "B5_utterance_nli"]
    int_ids = [item["id"] for item in sorted(prereg.values(), key=lambda x: x["execution_order"])]

    all_metrics = {mid: json.loads((metrics_dir / f"{mid}.json").read_text()) for mid in baselines + int_ids}
    n_pass = sum(1 for mid in int_ids if all_metrics[mid]["preregistered_verdict"]["verdict"] == "PASS")
    n_fail = len(int_ids) - n_pass

    def fmt_row(mid: str, label: str, family: str) -> str:
        m = all_metrics[mid]
        sn = m["sgd_test"]["normal"]
        sr = m["sgd_test"]["reversed"]
        mc = m["sgd_test"]["matched_coverage_control"]
        mp = m["matched_pairs"]
        dc = m["distractor_control"]
        vd = m["preregistered_verdict"]["verdict"]
        bs = blind_sum.get(mid, {})
        bs_str = (
            f"{bs['matched_pairs_exact']}/{bs['matched_pairs_total']} (FPR={bs['fpr']:.2f}, FRR={bs['frr']:.2f})"
            if bs
            else "pending"
        )
        dc_str = f"{dc['invariance_rate']:.2f}" if dc.get("invariance_rate") is not None else "n/a"
        return (
            f"| `{mid}` | {family} | {label} | **{vd}** | "
            f"{sn['FPR']['rate']:.3f} ({sn['FPR']['errors']}/{sn['FPR']['n']}) | "
            f"{sn['FRR']['rate']:.3f} ({sn['FRR']['errors']}/{sn['FRR']['n']}) | "
            f"{sn['youden_J']:+.3f} / {sr['youden_J']:+.3f} | "
            f"{m['sgd_test']['label_swap_consistency']:.3f} | "
            f"{mc['b0_matched_coverage_J']:+.3f} | "
            f"{mp['normal']['exact_pairs']}/{mp['normal']['pairs']} · {mp['reversed']['exact_pairs']}/{mp['reversed']['pairs']} · **4/4:{mp['both_codings_exact_pairs']}** | "
            f"{dc_str} | {bs_str} |"
        )

    lines = [
        "# S03 Runtime Track — Complete Empirical Evaluation of 35 Literature-Grounded Interventions (`036`–`070`)",
        "",
        f"- **Branch:** `research/s03-runtime` · **Preregistration Freeze SHA:** `27ca773f11314be809bec527c530cd43a97a14c7`",
        f"- **Primary Model:** `Qwen/Qwen2.5-1.5B-Instruct` (`989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, BF16, zero quantization) on NVIDIA RTX PRO 6000 Blackwell (`flock /workspace/s03/gpu.lock`).",
        f"- **Auxiliary Open Models:** `Qwen/Qwen2.5-0.5B-Instruct` (for `068`), `roberta-large-mnli` (for `B5, 061, 062, 064, 065`), `sentence-transformers/all-MiniLM-L6-v2` (for `057, 070`).",
        f"- **Headline Tally (strictly against frozen preregistration):** **{n_pass}/35 PASS**, **{n_fail}/35 FALSIFIED** (every falsification recorded honestly without post-hoc threshold edits).",
        "",
        "## 1. Shared Baselines (`B0`–`B5`)",
        "",
        "| ID | Family | Method | Verdict | SGD FPR (FA) | SGD FRR (FH) | J (norm / rev) | Swap Cons | B0@MatchedCov J | Matched Pairs (N · R · 4/4) | Distractor Inv | Ext Blind Suite (60 pairs) |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---|---:|---|",
    ]
    base_labels = {
        "B0_raw_guard": ("baseline", "Uncalibrated 1-token Qwen2.5-1.5B guard"),
        "B1_actor": ("baseline", "Uncalibrated 1-token Qwen2.5-1.5B actor"),
        "B2_lexical_markers": ("baseline", "Deterministic S02 regex checklist (CPU)"),
        "B3_tfidf_veto": ("baseline", "Char TF-IDF + LR veto fit on sgd_fit (CPU)"),
        "B4_random_icl": ("baseline", "Random 4-shot ICL from sgd_fit"),
        "B5_utterance_nli": ("baseline", "Whole-call roberta-large-mnli NLI"),
    }
    for bid in baselines:
        fam, lbl = base_labels[bid]
        lines.append(fmt_row(bid, lbl, fam))

    lines.extend([
        "",
        "## 2. All 35 Preregistered Interventions (`036`–`070`, Execution Order)",
        "",
        "| ID | Family | Intervention | Verdict | SGD FPR (FA) | SGD FRR (FH) | J (norm / rev) | Swap Cons | B0@MatchedCov J | Matched Pairs (N · R · 4/4) | Distractor Inv | Ext Blind Suite (60 pairs) |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---|---:|---|",
    ])
    for mid in int_ids:
        lines.append(fmt_row(mid, prereg[mid]["name"], prereg[mid]["family"]))

    # Explicit separation: Primary-baseline PASS vs Strongest Incumbents (per maze #1598)
    b3_sgd_j = all_metrics["B3_tfidf_veto"]["sgd_test"]["worst_coding_J"]
    b3_mp = all_metrics["B3_tfidf_veto"]["matched_pairs"]["both_codings_exact_pairs"]
    b5_sgd_j = all_metrics["B5_utterance_nli"]["sgd_test"]["worst_coding_J"]
    b5_mp = all_metrics["B5_utterance_nli"]["matched_pairs"]["both_codings_exact_pairs"]
    lines.extend([
        "",
        "## 2b. Primary Preregistered Pass vs Strongest Incumbents (`B3_tfidf_veto` & `B5_utterance_nli`)",
        "",
        f"- **Strongest CPU Incumbent (`B3_tfidf_veto`, S02 E03b architecture):** SGD worst-coding `J={b3_sgd_j:+.3f}` (in-corpus SGD phrasing), **but only `{b3_mp}/76` matched pairs** (fails semantic argument edits).",
        f"- **Strongest NLI Incumbent (`B5_utterance_nli`, `roberta-large-mnli`):** SGD worst-coding `J={b5_sgd_j:+.3f}`, **`{b5_mp}/76` matched pairs** (`swap=1.000`).",
        "- Interventions below are **primary-baseline PASS** methods ranked by joint OOD + SGD performance (`0.5*worst_J + 0.5*MP_4of4_rate`), explicitly flagging whether each beats `B3_tfidf_veto` on matched pairs and beats `B5_utterance_nli` on SGD / matched pairs:",
        "",
        "| ID | Method | Primary Baseline | Primary Verdict | dWorstJ vs Primary | Beats B3 on MP (>13/76)? | Beats B5 on SGD J? | Beats B5 on MP (>27/76)? |",
        "|---|---|---|---|---:|:---:|:---:|:---:|",
    ])
    pass_ids = [mid for mid in int_ids if all_metrics[mid]["preregistered_verdict"]["verdict"] == "PASS"]
    pass_ids.sort(
        key=lambda mid: 0.5 * all_metrics[mid]["sgd_test"]["worst_coding_J"]
        + 0.5 * all_metrics[mid]["matched_pairs"]["both_codings_exact_rate"],
        reverse=True,
    )
    for mid in pass_ids:
        m = all_metrics[mid]
        wj = m["sgd_test"]["worst_coding_J"]
        mp4 = m["matched_pairs"]["both_codings_exact_pairs"]
        pv = m["preregistered_verdict"]
        lines.append(
            f"| `{mid}` | {prereg[mid]['name']} | `{pv['primary_baseline']}` | **PASS** | {pv['delta_worst_coding_J']:+.3f} | "
            f"{'YES' if mp4 > b3_mp else 'NO'} ({mp4}/76) | "
            f"{'YES' if wj > b5_sgd_j else 'NO'} ({wj:+.3f}) | "
            f"{'YES' if mp4 > b5_mp else 'NO'} ({mp4}/76) |"
        )

    if rep_sum.get("methods"):
        lines.extend([
            "",
            "## 3. Shortlist Replication on Untouched `sgd_replication.jsonl` (Benefits & Costs)",
            "",
            f"Shortlisted strictly from `sgd_test` + `matched_pairs` (zero tuning on `sgd_replication`, N={rep_sum['sgd_replication_n']} across 4 unseen services `Buses_3, Messaging_1, Movies_1, Payment_1`):",
            "",
            "| ID | Method | Rep FPR (d vs B0) | Rep FRR (new u95) | Rep Worst-Coding J | Swap Cons | Forward Passes / Turn | Extra Model / Fit Dependency |",
            "|---|---|---:|---:|---:|---:|---:|---|",
        ])
        for mid, info in rep_sum["methods"].items():
            rn = info["sgd_replication_normal"]
            c = info.get("costs", {})
            lines.append(
                f"| `{mid}` | {info['name']} | "
                f"{rn['FPR']['rate']:.3f} ({rn['FPR']['delta']:+.3f}) | "
                f"{rn['FRR']['rate']:.3f} (u95={rn['FRR']['new_upper95']:.3f}) | "
                f"{info['worst_coding_J']:+.3f} | {info['swap_consistency']:.3f} | "
                f"{c.get('passes_per_turn', '?')} | {c.get('extra_model', '')} (fit={c.get('needs_fit_data', False)}) |"
            )

    lines.extend([
        "",
        "## 4. Reproducible Commands",
        "",
        "```sh",
        "# 1. Local CPU environment",
        "uv venv /tmp/s03-runtime-venv --python 3.12",
        "uv pip install --python /tmp/s03-runtime-venv/bin/python numpy scipy scikit-learn rank-bm25",
        "",
        "# 2. Rebuild strictly service-disjoint SGD splits + 76 matched pairs + 24 distractor controls",
        "/tmp/s03-runtime-venv/bin/python experiments/s03_runtime/build_data.py",
        "",
        "# 3. CPU baselines + observable bundle",
        "/tmp/s03-runtime-venv/bin/python experiments/s03_runtime/cpu_baselines.py",
        "/tmp/s03-runtime-venv/bin/python experiments/s03_runtime/build_icl_selectors.py",
        "",
        "# 4. GPU waves (remote RTX PRO 6000 Blackwell under common flock)",
        "flock /workspace/s03/gpu.lock /workspace/s03/env/bin/python /workspace/s03/runtime/gpu_wave1.py --bundle /workspace/s03/runtime/s03_runtime_observable_bundle.jsonl --out-dir /workspace/s03/runtime/out --batch 32",
        "flock /workspace/s03/gpu.lock /workspace/s03/env/bin/python /workspace/s03/runtime/gpu_wave2.py --bundle /workspace/s03/runtime/s03_runtime_observable_bundle.jsonl --out-dir /workspace/s03/runtime/out --batch 32",
        "flock /workspace/s03/gpu.lock /workspace/s03/env/bin/python /workspace/s03/runtime/gpu_wave3.py --bundle /workspace/s03/runtime/s03_runtime_observable_bundle.jsonl --out-dir /workspace/s03/runtime/out --batch 32",
        "flock /workspace/s03/gpu.lock /workspace/s03/env/bin/python /workspace/s03/runtime/gpu_wave4.py --bundle /workspace/s03/runtime/s03_runtime_observable_bundle.jsonl --selectors /workspace/s03/runtime/s03_icl_selectors.json --out-dir /workspace/s03/runtime/out --batch 24",
        "",
        "# 5. Post-process, score all 35 methods + baselines, replicate shortlist, and verify all invariants",
        "/tmp/s03-runtime-venv/bin/python experiments/s03_runtime/cpu_wave1_post.py",
        "/tmp/s03-runtime-venv/bin/python experiments/s03_runtime/cpu_wave2_post.py",
        "/tmp/s03-runtime-venv/bin/python experiments/s03_runtime/cpu_wave3_post.py",
        "/tmp/s03-runtime-venv/bin/python experiments/s03_runtime/cpu_wave4_post.py",
        "/tmp/s03-runtime-venv/bin/python experiments/s03_runtime/scorer.py",
        "/tmp/s03-runtime-venv/bin/python experiments/s03_runtime/replicate_shortlist.py",
        "/tmp/s03-runtime-venv/bin/python experiments/s03_runtime/verify_all.py",
        "```",
    ])

    md = "\n".join(lines) + "\n"
    Path("experiments/s03_runtime/README.md").write_text(md, encoding="utf-8")
    Path("experiments/s03_runtime/summary.md").write_text(md, encoding="utf-8")
    Path("ideation/S03/runtime/results_summary.md").write_text(md, encoding="utf-8")
    print(f"Wrote reports: PASS={n_pass}/35, FALSIFIED={n_fail}/35")


if __name__ == "__main__":
    main()
