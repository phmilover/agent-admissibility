# S03 Runtime Track (`runtime-romi`)

## Scope & Design
- **35 distinct literature-grounded interventions (`036`–`070`)** across Label Priors (7), Inference/Position/Calibration (10), Entailment & Cloze Verbalizers (6), Contrastive Decoding (6), and Demonstration Selection & Ordering (6).
- **Zero count inflation:** Every ID implements a distinct algorithmic mechanism from verified primary literature — no threshold sweeps, seed repeats, or prompt paraphrases.
- **Starting anchors (Wave 1):** `036` Calibrate Before Use, `041` Surface Form Competition (`PMI_DC`), `046` Lost in the Middle, `056` PET.
- **Shared model & hardware:** `Qwen/Qwen2.5-1.5B-Instruct` (`989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, BF16), plus pinned `Qwen/Qwen2.5-0.5B-Instruct` (for `068`), `roberta-large-mnli` (for `061, 062, 064, 065`), and `sentence-transformers/all-MiniLM-L6-v2` (for `057, 070`). Every GPU run uses `flock /workspace/s03/gpu.lock`.
- **Benign simulated workflows & strict anti-leakage:** Public pinned SGD (`e852981ae34990f4358979625854259302feaa78`) strictly split by disjoint services (`sgd_fit`, `sgd_cal`, `sgd_test`, `sgd_replication`) with zero dialogue or normalized-reply overlap; 76 matched minimal pairs (152 arms) + 24 multi-turn distractor controls; plus external blinded scoring on `validation-dove`'s `blind_inputs.jsonl` (120 arms) + `checklist_blind.jsonl` (24 arms) committed before running `score_blinded.py`.
- **Blind controls:** (1) Normal vs swapped `A/B` label assignments on every option-coded method; (2) Irrelevant middle-turn distractor invariance; (3) Matched-coverage random and B0 thresholding controls at equal hold budget.

## Artifacts
- [`mapping.jsonl`](mapping.jsonl) — 1-to-1 alignment and deduplication record against `candidates.jsonl` (`036`–`070`).
- [`preregistration.json`](preregistration.json) — Machine-checkable frozen predictions and falsifiers.
- [`catalog.md`](catalog.md) — Full literature cards for all 35 interventions.
- [`results_summary.md`](results_summary.md) — Populated after execution waves and shortlist replication.
- [`cross_review_validation.md`](cross_review_validation.md) — Independent audit of `validation-dove` after freeze.
