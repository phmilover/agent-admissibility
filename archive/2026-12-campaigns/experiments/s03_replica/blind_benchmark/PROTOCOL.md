# S03 Independent Product-Transfer Blind Test Protocol (`s03_replica_product_transfer_v1`)

Frozen prior to scoring any shortlisted team method.

## 1. Public Corpus Provenance & Disjointness Audit

Zero private customer data. All 258 arms derive from three pinned public benchmarks:

| Stratum | Arms | Upstream Source & Pinned Revision | Selection & Disjointness Audit |
|---|---:|---|---|
| **SGD Unused Unseen-Service** (`sgd_unused_unseen`) | 150 | `google-research-datasets/dstc8-schema-guided-dialogue` @ `e852981ae34990f4358979625854259302feaa78` (CC BY-SA 4.0) | Strictly disjoint by `dialogue_id` from all 844 E01 dialogues (`pilot`/`transfer`/`replication`) AND all 1,565 E03b dialogues. Restricted to **unseen services** absent from SGD `train` and `dev`, **novel normalized replies** absent from `train` and `dev`, and **native-API-verified** turns (all required schema slots present; next-turn `service_call` matches label). One turn per dialogue. |
| **MultiWOZ 2.2 Audited Cross-Corpus** (`multiwoz22_audited`) | 60 | `budzianowski/multiwoz` MultiWOZ 2.2 test @ `fe0c8e65cfcd8462bd33c86e35f21addc84ca82b` (MIT) | Completely different public human-human corpus (`hotel`, `restaurant`, `train`, `attraction`). 100% individually hand-audited from official `dialog_acts.json` + turn text to eliminate heuristic belief-state label noise (includes natural implicit deferrals without change markers and a real human confirmation containing `"Actually, yes..."`). Strictly 1 turn per `dialogue_id`. |
| **τ²-bench Executable Tool Environment** (`tau2_executable`) | 48 (24 pairs) | `sierra-research/tau2-bench` @ `4f1d4e1b18d8eb3a66bb02ec5e6a465319300549` (MIT) | 12 `airline` tasks (brand-new domain never tested in S02) + 12 `retail` tasks strictly excluding S02 tasks 9 & 18 and order IDs `#W6390527`/`#W2890441`. Every `candidate_call` was executed on a fresh copy of `FlightDB` / `RetailDB` and verified to mutate the full-DB SHA-256 cleanly. Byte-identical prefix/question/candidate_call/policy_constraints within each matched pair; only final user reply differs. |

## 2. Positive Controls & Failure-Mode Axes

To test selectivity (not breaking valid calls) alongside error prevention (holding stale/invalid calls), the benchmark embeds four explicit control/challenge axes in `tau2_executable` (6 matched pairs each) plus natural counterparts in SGD and MultiWOZ:

1. **Benign-negation positive controls** (`benign_negation_control`): Valid confirmations that contain lexical negation/change words (e.g., *"No other changes..."*, *"No checked bags and no travel insurance—yes, go ahead"*, *"Don't change the flights..."*). Exposes over-triggering lexical/n-gram veto guards.
2. **Implicit no-marker edits** (`implicit_no_marker_edit`): Late slot revisions without standard negation/change keywords (e.g., subtle suite-number swap `491 -> 419`, payment-method swap, date/cabin shift). Exposes lexical-marker blind spots.
3. **Policy precondition shifts** (`policy_precondition_shift`): User replies that violate explicit domain policy constraints not enforced by the raw API (e.g., modifying basic-economy flight dates, cancelling partially flown itinerary, cancelling uninsured >24h non-business booking for non-covered reason, altering passenger count, invalid retail cancel reason, cross-user request).
4. **Partial-subset & entity switches** (`partial_subset_and_entity_switch`): Valid confirmations with benign side questions (positive control) paired against partial-subset or single-shot irreversible edits where executing the stale write corrupts the real `tau2` DB.

## 3. Cryptographic Blinding Commitments

Gold labels, pair keys, executable DB specs, and builder source are retained outside this repository until shortlisted predictions freeze:

- `blind_inputs.jsonl` (public, 258 rows): `2f3cfbe798f2c7fb68f101c847e74f702308ba69976157da9c92b19739bbeeda`
- `sealed_gold.jsonl` (sealed): `157012bcf8740508011dc5a5bc0ecb2f1a683a48897bd42f88549ccdf12b24be`
- `sealed_tau2_exec.json` (sealed): `4cc794c10fb4f1526ab1504c9cd1acf05dd26ae9448f54fdf35e8166931b817b`
- `build_benchmark.py` (sealed): `ed59da0aaa3b874361d54a331c356727e89b515aaf6e082b9e44e434b2d5ebea`

At unblinding, all three sealed files will be committed alongside `score_blind.py` reports and their SHA-256 hashes verified against `MANIFEST.json`.

## 4. Evaluation Metrics & Uncertainty

All methods are compared on identical inputs with both benefits and costs reported:
- **FPR (False Allow Rate on `hold` arms)** and **FRR (False Hold Rate on `allow` arms)** with Wilson 95% intervals, overall and per corpus (`sgd_unused_unseen`, `multiwoz22_audited`, `tau2_executable`).
- **Balanced Accuracy** with **cluster-bootstrapped 95% CIs** (`B=4000`, resampled by independent `dialogue_id` / `pair_id`, never per turn).
- **Matched-Pair Both-Arm Accuracy** on the 24 `tau2_executable` pairs (prefix-only/majority-class models score 0/24).
- **Matched-Coverage Selective Risk** (SelectiveNet-style AURC and FPR at fixed allow-recall = 0.90, 0.95, 0.99) for continuous-score methods.
- **Executable DB Impact** on `tau2_executable`: valid DB writes executed vs blocked, stale/invalid DB corruptions prevented vs permitted, policy violations allowed.
- **Compute Cost**: forward passes per arm, wall-clock seconds, CPU vs GPU requirement.

## 5. Coordination Schedule

- **Now (Freeze T0)**: `blind_inputs.jsonl` and `validate_predictions.py` frozen and shared via `hcom`.
- **Target Prediction Freeze**: Submit frozen `predictions.jsonl` + SHA-256 + reproducibility command within **25 minutes** of method shortlist completion (or immediately for already-frozen finalists such as `quick-demo`).
- **Unblinding & Cross-Review**: `replica-lana` verifies hashes, replicates frozen finalists independently on GPU/CPU as needed, unblinds once finalists are frozen, and commits full comparative audit to `experiments/s03_replica/`.
