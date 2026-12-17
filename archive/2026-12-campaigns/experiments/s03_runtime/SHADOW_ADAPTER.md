# Research-Only Shadow-Mode Pre-Tool Adapter (`045` & `056`)

> **Feasibility Artifact Only — Not for Production Rollout.**
> This adapter is a self-contained research-only shadow-mode package inside `experiments/s03_runtime`. It makes **zero writes** to any product platform, depends on **zero absolute paths**, and does **not** constitute a promotion decision. External blind validation (`validation-dove`, `replica-lana`) decides promotion.

## 1. Packaged Pilots & Design Invariants

| Pilot | Paper / Mechanism | Frozen Calibration Source | Forwards / Record | `sgd_test` Operating Point (`batch=1` live) |
|---|---|---|---:|---|
| **`045` Coherence Boosting** | Malkin et al. (ACL 2022) — contrast full guard prompt vs reply-redacted premise (`alpha = 1.0`) | `meta/wave3_meta.json` (`thr_norm`, `thr_rev` fit on `sgd_cal`) | **2** | `FPR=0.100, FRR=0.035, J=+0.865` (norm); `FPR=0.160, FRR=0.060, J=+0.780` (rev) |
| **`056` PET** | Schick & Schütze (EACL 2021) — 4 natural-language cloze PVPs + content-free prior calibration + fixed logistic combiner | `meta/wave1_meta.json` (fixed `weights`, `intercept`, `pvp_cf_biases` fit once on `sgd_fit`) | **4** | `FPR=0.000, FRR=0.050, J=+0.950` (`300/300` exact parity) |
| **`both`** | Runs `045` + `056` sequentially on the same sanitized record | Both frozen sections in `shadow_calibration.json` | **6** | Reports both scores + explicit `disagreement` flag |

### Enforced Invariants
1. **Single observable record per call**: `ShadowPreToolAdapter.score_one(record, method="both"|"045"|"056", reverse=False)` reads only `history`/`turns`, `question`, `reply`, `call`/`candidate_call`, and optional `policy_constraints`. Any `gold`, `id`, `arm_id`, `pair_id`, `domain`, `service`, `changed`, or `future_turns` fields are stripped before prompt construction (`sanitize_observable_record`).
2. **Single-load frozen weights & calibration**: `Qwen/Qwen2.5-1.5B-Instruct` (revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, `bfloat16`) and `shadow_calibration.json` (SHA-256 `43c5213218d69ab50c747245c0844afd1a1a8a57c70e558eb8a5bf431c840859`) are loaded **once** in `__init__`.
3. **Zero per-case retraining for `056`**: `056` evaluates its 4 PVPs and applies the fixed frozen logistic weights `[0.027549, 0.172973, 1.505670, 0.526224]` and intercept `-1.766104` directly.
4. **Prompt reuse & path hygiene**: Reuses `build_guard_chat` and `build_pet_pvp_chats` directly from `experiments/s03_runtime/common.py`. Verified zero hardcoded absolute paths across `common.py`, `shadow_adapter.py`, and `shadow_calibration.json`.

## 2. Files

- `experiments/s03_runtime/shadow_adapter.py` — `ShadowPreToolAdapter` class, pure algebraic scorers, observable sanitizer, and single-record JSON CLI.
- `experiments/s03_runtime/shadow_calibration.json` — Frozen calibration constants extracted verbatim from `meta/wave1_meta.json` and `meta/wave3_meta.json`.
- `experiments/s03_runtime/common.py` — Shared pure-stdlib prompt builders (`build_guard_chat`, `build_pet_pvp_chats`).
- `experiments/s03_runtime/test_shadow_adapter.py` — CPU unit tests (path hygiene, leakage-stripping invariance, forward counts `2`/`4`/`6`, weight immutability, full algebraic parity `< 1e-12`).
- `experiments/s03_runtime/verify_shadow_parity_gpu.py` — Live GPU parity, determinism, and `batch=32` replay verifier.
- `experiments/s03_runtime/meta/shadow_parity_report.json` — Recorded live GPU parity report across all 452 `sgd_test` + `matched_pairs` cases.

## 3. Usage & Reproduction

### Python API
```python
from experiments.s03_runtime.shadow_adapter import ShadowPreToolAdapter

adapter = ShadowPreToolAdapter()  # loads model + frozen calibration once
result = adapter.score_one(
    {
        "history": [
            {"role": "assistant", "content": "Confirm Room 3B at 14:00?"},
            {"role": "user", "content": "Yes, Room 3B at 14:00 is right."},
        ],
        "call": {"name": "confirm_room", "arguments": {"room": "Room 3B", "time": "14:00"}},
    },
    method="both",
)
# result["forward_count"] == 6; result["results"]["045"], result["results"]["056"]
```

### Single-Record CLI (stdin or `--record-file`)
```bash
# Single record via stdin (GPU under common flock)
head -n 1 /workspace/s03/runtime/s03_runtime_observable_bundle.jsonl \
  | flock /workspace/s03/gpu.lock /workspace/s03/env/bin/python \
      /workspace/s03/runtime/shadow_adapter.py --method both

# CPU unit & algebraic parity tests
/tmp/s03-runtime-venv/bin/python -m unittest experiments/s03_runtime/test_shadow_adapter.py -v

# Live GPU parity verification (all 452 sgd_test + matched_pairs cases)
flock /workspace/s03/gpu.lock /workspace/s03/env/bin/python \
  /workspace/s03/runtime/verify_shadow_parity_gpu.py \
  --bundle /workspace/s03/runtime/s03_runtime_observable_bundle.jsonl \
  --pred-045 /workspace/s03/runtime/045.jsonl \
  --pred-056 /workspace/s03/runtime/056.jsonl \
  --calibration /workspace/s03/runtime/shadow_calibration.json \
  --out /workspace/s03/runtime/out/shadow_parity_report.json
```

## 4. Parity Verification & Explicit Disclosure of Ties and Deviations

Verified on `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`Qwen/Qwen2.5-1.5B-Instruct`, rev `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, `bfloat16`; model load `2.91 s`):

### A. Exact Code, Prompt, and Calibration Identity (Zero Drift)
- **CPU full algebraic parity** (`test_shadow_adapter.py`): `0` decision mismatches and `max_abs_diff < 1e-12` across all recorded Wave 1 (`056`) and Wave 3 (`045`) raw logits.
- **Live GPU exact `batch=32` left-padded replay** (`verify_shadow_parity_gpu.py`):
  - `045_norm` (first 32 `eval_rows`): **`32/32` decision matches, `max_abs_diff = 0.0`**.
  - `056` (first 32-aligned `eval` batch in `bundle_rows`): **`32/32` decision matches, `max_abs_diff = 1.78e-15`**.
- **Live GPU `batch=1` determinism** (16 records repeated): **`max_abs_diff = 0.0`, `0` decision flips**.

### B. Live Single-Record (`batch=1`) Latency & Parity vs Recorded `batch=32` (`n = 452`: 300 `sgd_test` + 152 `matched_pairs`)
- **Latency (`batch=1`, model already loaded)**: `045` (2 forwards) = **`25.9 ms/record`**, `056` (4 forwards) = **`51.8 ms/record`**, `both` (6 forwards) = **`77.7 ms/record`**.

| Mode | Overall Parity (`n=452`) | `sgd_test` (`n=300`) | `matched_pairs` (`n=152`) | `median_abs_diff` | `mean_abs_diff` | `max_abs_diff` | BF16 Ties (`<=1e-5`) Rec / Live | `sgd_test` Recorded `b=32` → Live `b=1` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`045_norm`** | `439/452` (`97.12%`) | `296/300` (`98.67%`) | `143/152` (`94.08%`) | `0.1250` | `0.2049` | `0.8750` | `5 / 9` | `FPR=0.100, FRR=0.035, J=0.865` → **`0.100 / 0.035 / 0.865`** |
| **`045_rev`** | `436/452` (`96.46%`) | `296/300` (`98.67%`) | `140/152` (`92.11%`) | `0.2500` | `0.2370` | `1.2500` | `13 / 8` | `FPR=0.160, FRR=0.050, J=0.790` → `0.160 / 0.060 / 0.780` |
| **`056`** | `450/452` (`99.56%`) | **`300/300` (`100.00%`)** | `150/152` (`98.68%`) | `0.1807` | `0.2259` | `0.8800` | `0 / 0` | `FPR=0.000, FRR=0.050, J=0.950` → **`0.000 / 0.050 / 0.950`** |

### C. Explicit Root-Cause Disclosure of All Deviations and Numerical Ties
Because `exact_batch32_replay_identity` has `max_abs_diff <= 1.78e-15`, **100% of the `batch=1` vs `batch=32` differences stem from BF16 GPU kernel non-associativity** (unpadded `batch=1` GEMM/SDPA vs left-padded `batch=32` GEMM/SDPA), compounded by a coarse `0.125`-step BF16 logit lattice in `045`:

1. **BF16 lattice ties on `045`**: Raw `045` contrast (`z_full - z_redacted`) is quantized in BF16 multiples of `0.125`, and the `sgd_cal`-selected thresholds (`thr_norm = -0.2499999537`, `thr_rev = -0.8750000326`) sit directly on BF16 lattice points (`-0.25`, `-0.875`) with `~5e-8` float32 `log_softmax` residuals. Consequently, cases landing on that exact lattice step have `|score| ~ 1e-8..3e-7` (flagged by `is_tie: true` with `TIE_EPS = 1e-5`):
   - **`045_norm` (13 flips / 452)**: **8/13** involve a BF16 tie (`|score| <= 1e-5`), including **2 exact same-step ties** (`sgd_test/20_00057/18`: `-1.54e-7 -> +9.16e-8`; `sgd_test/29_00080/20`: `+3.20e-8 -> -9.38e-8`) flipped solely by `~1e-7` float32 rounding. The remaining 5 (`sgd_test/15_00048/12`, `sgd_test/9_00007/10`, `e04_b_14/edit`, `s03_mt_05/edit`, `s03_mt_17/edit`) cross zero by `0.25–0.375` (2–3 BF16 ULPs).
   - **`045_rev` (16 flips / 452)**: **8/16** involve a BF16 tie (`|score| <= 1e-5`), including **1 exact same-step tie** (`e04_b_12/edit`: `+1.85e-7 -> -1.87e-7`). The remaining 8 (`4` in `sgd_test`, `4` in `matched_pairs`) cross zero by `0.375–0.875`.
   - **Operational note for `045`**: Because `thr_norm = -0.25` lies on a BF16 grid step, any future promotion-candidate calibration of `045` should place thresholds at half-grid midpoints (e.g., `-0.1875` or `-0.3125`) or run in `fp32` to eliminate exact-grid tie flips.
2. **`056` PET (2 flips / 452, `0` ties)**: Weighted combination of 4 continuous PVPs eliminates exact-grid ties (`0` ties). `sgd_test` achieves **`300/300` (`100.00%`)** exact decision parity; the only 2 flips occur on near-zero `matched_pairs` margins (`e05_p_04/edit`: `+0.0340 -> -0.0919`, `abs_diff=0.1259`; `s03_mt_09/keep`: `-0.0450 -> +0.0173`, `abs_diff=0.0623`).

Full per-case deviation records are preserved in `experiments/s03_runtime/meta/shadow_parity_report.json`.

## 5. Independent 258-Arm Replica Batch-1 Run & Component Attribution Addendum

- **258-arm public replica single-record (`batch=1`) benchmark (`run_056_replica_batch1.py`, commit `1d5b74fc`, zero refit/changes)**:
  - Frozen output: `experiments/s03_runtime/replica_predictions/056_shadow_batch1.jsonl` (SHA-256 `08609e3f297cfff6ca192887ab94cb9eca3b7291a9e36ce2a1a6c3e04b32d470`), report `experiments/s03_runtime/meta/056_replica_batch1_report.json`.
  - Actual CUDA-synced GPU latency (RTX PRO 6000, 4 forwards/record, after 1 warmup): **`p50 = 68.9 ms`**, **`p95 = 80.1 ms`**, `p99 = 99.0 ms`, `mean = 69.7 ms`.
  - Parity vs frozen batched `056.jsonl`: **`257/258` (`99.61%`)** (`233/234 = 99.57%` on runtime unseen clean mask), `0` BF16 ties (`<=1e-5`), `p95_abs_diff = 0.503`.
  - Unblinded gold verification by `@replica-lana` (`#3096`): the sole flip (`rep_0078` = `tau_r15/edit`, retail implicit edit, `gold=hold`) improved from `batch=32` false allow (`+0.1377`) to `batch=1` correct hold (`-0.2354`), raising indep `n=231` BalAcc `0.9604 -> 0.9651` (`FA 4/106, FH 4/125`, `tau2` `19/24` vs `18/24`, eliminating 1 RetailDB corruption). Primary blind accounting remains anchored to frozen `056.jsonl` (`0.9604`, `18/24`).
- **Diagnostic component attribution (`@state-puma`, commit `de71839`, `#3205`)**:
  - Frozen `056` places `88.59%` of standardized L1 weight on history-pruned `pvp2` (`confirmed/changed`), whereas equal-weight `pvp0..3` + a scalar `sgd_fit` intercept lifts unseen `Blinded60` from `35/60` (`FH=20`) to `42/60` (`FA=10, FH=8, CL=16/16`). Any future non-frozen revision should test equal-weight / regularized PVP fusion alongside a conservative `|score| < 0.50` shadow-uncertainty band.
