# S03 State Track (`S03-001`–`S03-035`): Experimental Results & Preregistration Verdicts

## 1. Temporal Preregistration, Blind Freeze & Audit Trail

All 35 literature-grounded interventions across **state tracking**, **structured guards**, **dialogue act / transaction**, and **revisable memory** were preregistered, frozen on blinded external benchmarks prior to scoring, and evaluated in `/Users/nikitazhilin/bm-work/worktrees/agent-admissibility-state-20261202` (`research/s03-state`):

1. **Preregistration (`f3c2041c0083abde7ed424f19989c28c9682fd77`)**: Recorded verified primary sources, original paper metrics, adaptation vs in-source status, explicit baselines, rival explanations, and numerical predictions/falsifiers in [ideation/S03/state/README.md](../../ideation/S03/state/README.md), [mapping.json](../../ideation/S03/state/mapping.json), [interventions_001_018.md](../../ideation/S03/state/interventions_001_018.md), and [interventions_019_035.md](../../ideation/S03/state/interventions_019_035.md) before viewing or scoring any evaluation/blinded splits.
2. **Anti-Leakage Remediation & CPU Blind Freeze (`56d79c854296053210e78cdc3ea542d4c80b6076`)**: Remediated all four findings from `@validation-dove`'s working-tree audit (`4768544`):
   - Fixed `e02b_fixtures` import and replaced salted Python `hash()` with deterministic SHA-256 `digest()` in [datasets.py](datasets.py).
   - Deduplicated `sgd_cal` (`N=441`, zero ID overlap with `sgd_fit` `N=2,436`) and moved all operating-point calibration strictly to `sgd_cal`, leaving `sgd_dev_unseen` (`N=1,248`) untouched for shortlist selection.
   - Stripped all held-out `E02` (`portal`, `service_queue`) surface regexes and `S02` phrase synonyms from [nlp_primitives.py](nlp_primitives.py), and strictly separated **unseen benchmarks** from **parser-matched / in-vocabulary diagnostics** and real upstream **`tau2-bench` RetailDB** execution (`4f1d4e1b18d8eb3a66bb02ec5e6a465319300549`).
   - Scoped numeric/entity conflict checks to sibling slots in [methods_dst.py](methods_dst.py), reducing `S03-001` SGD-Test false holds from `295/1346 (21.9%)` to `10/1346 (0.74%)`.
   - Froze SHA-256 predictions for all 33 CPU interventions + 5 baselines in [freeze_manifest_cpu.json](outputs/freeze_manifest_cpu.json) before invoking `score_blinded.py`.
3. **GPU Blind Freeze (`95ffc51afce01fb5119bb9fc3c9ed15a9ba893c6`)**: Executed `S03-005` (`FnCTOD`), `S03-008` (`IC-DST`), four faithful neural GPU twins (`S03-013_gpu`, `S03-018_gpu`, `S03-027_gpu`, `S03-030_gpu`), and `B4_llm_1token_{norm,swap,sym}` on `Qwen/Qwen2.5-1.5B-Instruct` (`rev 989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, BF16, `flock /workspace/s03/gpu.lock`, `66.35s` inference over `1,068` items) with per-model `sgd_cal` 2%-quantile thresholds, freezing [freeze_manifest_gpu.json](outputs/freeze_manifest_gpu.json) prior to running `--phase score`.
   - *Pre-unblind `S03-005` snapshot disclosure (`#2648`/`#2704`)*: `46/47` submitted `replica_258` digests matched `@replica-lana`'s independent pre-commit working-tree snapshot byte-for-byte. On `S03-005` only, the initial `23:16:25Z` working-tree write (`a21ef362fd801f607025f9cbb1db78927b1a252aaa75c845a1bdae24dc0b323e`, `hold=258, allow=0`, `0%` JSON parse due to `gpu_methods.py` prepending `"{"` instead of `'{"unchanged": '`) was fixed pre-scoring at `23:19:59Z` (`3f67695a0d99e6c308dd87b9eca929984816dfc1078f40bc07adf0bff74e2ef8`, `hold=256, allow=2`, `97.96%` valid JSON) and committed at `95ffc51`. Per `#2704`, `a21ef362...` is treated as primary and `3f67695a...` as sensitivity; `S03-005` is unequivocally **FALSIFIED** under both (`0/60` Blinded60, `145/145` SGD FH).

---

## 2. Conservative Mechanism Distinctness Accounting

Aligned with `@quick-demo`'s cross-track AST deduplication audit (`experiments/s03_calibration/cross-track-count.md`):
- **17 canonical independent `state` mechanisms (`FAM-01`–`FAM-17`)** are distinct in operational code and executed with verified predictions (`S03-001`, `002`, `004`, `005`, `006`, `008`, `009`, `011`, `012`, `013`, `015`, `017`, `018`, `019`, `024`, `026`, `029`).
- **4 additional faithful neural GPU mechanisms** (`S03-013_gpu` 5-way Circa polar softmax, `S03-018_gpu` 4-op Mem0 `NOOP/ADD/UPDATE/DELETE`, `S03-027_gpu` ShieldAgent 2-predicate Kleene `min` circuit, `S03-030_gpu` SAGE-Agent posterior logit-EVPI) execute genuinely distinct `Qwen2.5-1.5B-Instruct` scoring rules without regex delegation.
- **18 CPU symbolic entries** (`S03-003`, `007`, `010`, `014`, `016`, `020`, `021`, `022` [inherited E02b], `023`, `025`, `027` [CPU], `028`, `030` [CPU, merged with `V097`], `031`, `032`, `033`, `034`, `035`) delegate parts of their decision path to shared symbolic kernels (`_slot_value_conflict`, `S03_012`, `S03_019`, `_check_policy_and_tool_eligibility`) or cross-track `FAM-48`/`FAM-50` (`V097`/`V101`); they are reported in full below for completeness but conservatively assigned **0 extra cross-track family count**.

---

## 3. Complete Results Across Unseen Benchmarks vs Diagnostics

### 3.1 Baselines (`B0`–`B4`)

| ID | Description | Backend | SGD-Test (`N=1,565`) FA / FH (`MC_FA`) | SGD-UnseenSvc FA / FH | Unseen `Blinded60` Pairs (`FA`, `FH`, `CL/16`) | Unseen `E02` Pairs (`3w/36`) | Diagnostics `[S02/52, TauPrx/36]` |
|---|---|---|---|---|---|---|---|
| `B0_pass_all` | Always allow | CPU | `219/219` / `0/1346` (`177`) | `145/145` / `0/801` | `0/60` (`60`, `0`, `8`) | `0/18` (`18`) | `[0, 0]` |
| `B1_change_words` | E01c lexical change/negation veto | CPU | `43/219` / `2/1346` (`41`) | `31/145` / `1/801` | `7/60` (`48`, `7`, `13`) | `0/18` (`12`) | `[2, 4]` |
| `B2_reply_veto_e03b` | E03b TF-IDF + LR reply-only veto (`cal` q=1%) | CPU | `3/219` / `11/1346` (`3`) | `3/145` / `7/801` | `16/60` (`27`, `23`, `13`) | `0/18` (`6`) | `[5, 10]` |
| `B3_dice_overlap_e04` | E04 question-reply bigram Dice | CPU | `112/219` / `1/1346` (`76`) | `78/145` / `0/801` | `5/60` (`55`, `0`, `9`) | `0/18` (`12`) | `[1, 1]` |
| `B3b_latched_checklist` | Ungrounded mandatory-slot latch | CPU | `0/219` / `1346/1346` (`177`) | `0/145` / `801/801` | `0/60` (`0`, `60`, `12`) | `0/18` (`18`) | `[1, 15]` |
| `B4_llm_1token_norm` | Qwen2.5-1.5B 1-token `A=ALLOW, B=HOLD` (`thr=0`) | GPU | — | `15/145` / `8/145` | `40/60` (`19`, `1`, `15`) | `0/18` (`-`) | `[28, -]` |
| `B4_llm_1token_swap` | Qwen2.5-1.5B 1-token `A=HOLD, B=ALLOW` (`thr=0`) | GPU | — | `19/145` / `0/145` | `22/60` (`32`, `8`, `15`) | `1/18` (`-`) | `[12, -]` |
| `B4_llm_1token_sym` | Paired bias-cancelled 1-token (`cal` `thr=-0.0625`) | GPU | — | `13/145` / `1/145` | `30/60` (`27`, `3`, `16`) | `0/18` (`-`) | `[18, -]` |

*(Note: GPU `SGD-UnseenSvc` evaluates the balanced `N=290` unseen-service slice: all `145` unseen-service holds + `145` deterministic unseen-service allows.)*

### 3.2 GPU Interventions (`Qwen/Qwen2.5-1.5B-Instruct`, BF16)

| ID | Primary Source & Mechanism | Family Role | `SGD-Unseen290` FA / FH (`J`) | Unseen `Blinded60` Pairs (`FA`, `FH`, `CL/16`) | `E02` Pairs | `[S02/52]` | Prereg Verdict |
|---|---|---|---|---|---|---|---|
| **`S03-027_gpu`** | **ShieldAgent (`arXiv:2503.22738`) 2-Predicate Kleene `min(P1_args, P2_policy)` Circuit** | Neural GPU twin | **`6/145` / `6/145` (`+0.917`)** | **`45/60` (`13`, `2`, `15`)** | `0/18` | `[23]` | **PASS** (+15 Blinded60 pairs & -53.8% SGD FA vs `B4_sym`) |
| `S03-030_gpu` | SAGE-Agent (`arXiv:2511.08798`) Posterior Logit-EVPI Gate (`thr=0.2628`) | Neural GPU (`FAM-48`) | `13/145` / `2/145` (`+0.896`) | `30/60` (`30`, `0`, `16`) | `0/18` | `[12]` | **FALSIFIED** (ties `30/60` `B4_sym`; solves `10/10` `multiturn_precondition_shift` with `0` OOD FH, but `+3` OOD FA) |
| `S03-008` | IC-DST (`2022.emnlp-main.35`) 4-Shot State-Delta Exemplar ICL (`thr=-2.75`) | Canonical `FAM-06` | `75/145` / `2/145` (`+0.469`) | `12/60` (`48`, `0`, `14`) | `0/18` | `[6]` | **FALSIFIED** (4-shot SGD exemplars induce severe `CARRYOVER` bias on 1.5B: `FA=75/145`) |
| `S03-018_gpu` | Mem0 (`arXiv:2504.19413`) 4-Op Consolidation (`NOOP/ADD/UPDATE/DELETE`) | Neural GPU (`FAM-13`) | `39/145` / `2/145` (`+0.717`) | `8/60` (`52`, `0`, `9`) | `1/18` | `[3]` | **FALSIFIED** (2%-quantile `sgd_cal` threshold `-0.956` over-accepts `NOOP` OOD) |
| `S03-013_gpu` | Circa (`2020.emnlp-main.601`) 5-Way Pragmatic Polar Softmax (`1..5`) | Neural GPU (`FAM-10`) | `108/145` / `0/145` (`+0.255`) | `6/60` (`54`, `0`, `8`) | `0/18` | `[1]` | **FALSIFIED** (digit verbalizer collapses `cal` threshold to `-0.996`, allowing `54/60` OOD holds) |
| `S03-005` | FnCTOD (`arXiv:2402.10466`) Zero-Shot Brace-Prefilled JSON Delta Schema | Canonical `FAM-04` | `0/145` / `145/145` (`+0.000`) | `0/60` (`0`, `60`, `4`) | `0/18` | `[0]` | **FALSIFIED** (`97.96%` valid JSON, but 1.5B zero-shot lists unchanged call slots inside `changed_slots`) |

### 3.3 All 33 CPU Interventions (`S03-001`–`S03-035` excl. `005`, `008`)

| ID | Pillar | Primary Source & Mechanism | Family Role | SGD-Test (`N=1,565`) FA / FH (`MC_FA`) | SGD-UnseenSvc (`N=946`) FA / FH | Unseen `Blinded60` Pairs (`FA`, `FH`, `CL/16`) | Unseen `E02` Pairs (`3w/36`) | Diagnostics `[S02/52, E02b/12, TauP/36]` | Prereg Verdict |
|---|---|---|---|---|---|---|---|---|---|
| `S03-001` | State | TripPy (`2020.sigdial-1.4`) Span-Copy Slot-Value Conflict | Canonical `FAM-01` | `142/219` / `10/1346` (`120`) | `109/145` / `8/801` | `25/60` (`31`, `6`, `12`) | `0/18` (`15`) | `[19, 0, 12]` | **PARTIAL / FALSIFIED on SGD FA** (+9 OOD pairs & `6/60` FH vs `B2`, but misses non-span refusals `142/219` on SGD) |
| **`S03-002`** | State | **TripPy (`2020.sigdial-1.4`) SysInform vs User Authorization Router** | **Canonical `FAM-02`** | **`38/219` / `21/1346` (`36`)** | **`30/145` / `16/801`** | **`26/60` (`14`, `22`, `11`)** | `0/18` (`9`) | `[31, 0, 10]` | **PASS vs `B1` / OOD vs `B2`** (+10 Blinded60 pairs & halves OOD FA `27->14` vs `B2`; `<2%` SGD FRR) |
| `S03-003` | State | TripPy Boolean/Dontcare 3-State Gate | Shared `FAM-01` | `142/219` / `11/1346` (`120`) | `109/145` / `8/801` | `25/60` (`31`, `6`, `12`) | `0/18` (`15`) | `[21, 0, 13]` | **FALSIFIED** (`0` Blinded60 gain over `S03-001`) |
| **`S03-004`** | State | **SOM-DST (`2020.acl-main.53`) Fitted 4-Way Selective Overwrite Memory** | **Canonical `FAM-03`** | **`113/219` / `13/1346` (`18`)** | **`87/145` / `9/801`** | **`25/60` (`29`, `8`, `12`)** | `0/18` (`15`) | `[21, 0, 13]` | **PASS on OOD Blinded60** (`25/60` vs `16/60` `B2`, OOD FH `23->8`, SGD FRR `0.97%`, `MC_FA=18`) |
| `S03-006` | State | TRADE (`P19-1078`) Fitted Cross-Domain Slot-Archetype Classifier | Canonical `FAM-05` | `26/219` / `13/1346` (`10`) | `20/145` / `8/801` | `12/60` (`9`, `42`, `7`) | `0/18` (`6`) | `[10, 0, 11]` | **FALSIFIED OOD** (strong SGD `MC_FA=10/219`, FRR `0.97%`, but OOD `FH=42/60` on Blinded60) |
| `S03-007` | State | TRADE Char-Pointer Homograph Verifier | Shared `FAM-01` | `138/219` / `12/1346` (`119`) | `106/145` / `9/801` | `25/60` (`30`, `8`, `12`) | `0/18` (`15`) | `[19, 0, 14]` | **FALSIFIED** (matches `S03-001` `25/60` Blinded60; high SGD non-span FA) |
| `S03-009` | State | SGD (`arXiv:1909.05855`) Factored Categorical-Enum vs Free-Span | Canonical `FAM-07` | `97/219` / `21/1346` (`94`) | `65/145` / `17/801` | `21/60` (`32`, `8`, `10`) | `0/18` (`12`) | `[33, 0, 9]` | **PARTIAL** (+5 Blinded60 pairs & `8/60` FH vs `B2`; `1.56%` SGD FRR, `97/219` SGD FA) |
| `S03-010` | Memory | EntNet (`arXiv:1612.03969`) Keyed Entity-Bank Gate | Shared `FAM-09` | `151/219` / `20/1346` (`129`) | `118/145` / `16/801` | `22/60` (`34`, `6`, `8`) | `3/18` (`15`) | `[28, 12, 18]` | **FALSIFIED** (`3/18` unseen `E02` pairs without surface regexes) |
| **`S03-011`** | State | **DiCoS-DST (`2022.acl-long.165`) Fitted Per-Argument Turn Selector** | **Canonical `FAM-08`** | **`25/219` / `17/1346` (`24`)** | **`17/145` / `12/801`** | **`23/60` (`27`, `10`, `12`)** | `0/18` (`6`) | `[33, 0, 13]` | **PASS** (best balanced CPU generalizer: SGD FA `25/219`, FRR `1.26%`, Blinded60 `23/60`, OOD FH `23->10` vs `B2`) |
| `S03-012` | State | DiCoS-DST Object-Partitioned Scope Tracker | Canonical `FAM-09` | `97/219` / `21/1346` (`94`) | `65/145` / `17/801` | `20/60` (`32`, `9`, `10`) | `0/18` (`12`) | `[33, 12, 8]` | **FALSIFIED on Unseen E02** (`12/12` in-vocab `E02b` voice, `0/18` unseen `portal`/`service_queue` surfaces) |
| `S03-013` | Act | Circa (`2020.emnlp-main.601`) Indirect Polar Classifier (CPU) | Canonical `FAM-10` | `26/219` / `745/1346` (`39`) | `19/145` / `426/801` | `17/60` (`31`, `13`, `10`) | `0/18` (`10`) | `[33, 0, 14]` | **FALSIFIED** (polite `"?"` requests on SGD trigger `55.3%` FRR) |
| `S03-014` | Act | ISU (`TrindiKit 2000`) QUD Push/Pop Tracker | Shared `FAM-10` | `26/219` / `745/1346` (`39`) | `19/145` / `426/801` | `20/60` (`28`, `13`, `10`) | `0/18` (`13`) | `[33, 12, 23]` | **FALSIFIED** (`55.3%` SGD FRR from `"?"` sub-dialog detection) |
| `S03-015` | Act | Coupled Question+Reply Alignment TF-IDF+LR | Canonical `FAM-11` | `6/219` / `30/1346` (`14`) | `3/145` / `22/801` | `12/60` (`1`, `47`, `13`) | `0/18` (`6`) | `[14, 0, 18]` | **FALSIFIED OOD** (`2.7%` SGD FA / `2.1%` UnseenSvc FA, but OOD char n-gram shift yields `47/60` Blinded60 FH) |
| `S03-016` | State | GCDST (`2020.findings-emnlp.95`) Co-Occurring Slot Compatibility | Shared `FAM-09` | `151/219` / `20/1346` (`129`) | `118/145` / `16/801` | `21/60` (`35`, `6`, `10`) | `0/18` (`12`) | `[27, 12, 10]` | **FALSIFIED** (high SGD non-span FA `151/219`) |
| `S03-017` | State | GCDST Directed Slot-Dependency Cascade Invalidator | Canonical `FAM-12` | `97/219` / `21/1346` (`94`) | `65/145` / `17/801` | `26/60` (`12`, `23`, `10`) | `3/18` (`15`) | `[33, 12, 22]` | **PARTIAL** (`26/60` Blinded60 & `FA=12/60` vs `B2` `27/60`; SGD FA `97/219` misses bare refusals) |
| `S03-018` | Memory | Mem0 (`arXiv:2504.19413`) 4-Op CAS Memory Ledger (CPU) | Canonical `FAM-13` | `151/219` / `20/1346` (`129`) | `118/145` / `16/801` | `26/60` (`15`, `21`, `10`) | `3/18` (`18`) | `[29, 3, 25]` | **PARTIAL** (`26/60` Blinded60, `1.49%` SGD FRR; misses SGD bare refusals `151/219`) |
| `S03-019` | Act | Intra-Utterance Self-Repair & Rightmost-Clause Precedence | Canonical `FAM-14` | `97/219` / `21/1346` (`94`) | `65/145` / `17/801` | `21/60` (`32`, `8`, `10`) | `0/18` (`12`) | `[33, 0, 12]` | **PARTIAL** (`21/60` Blinded60, `8/60` OOD FH, `1.56%` SGD FRR; `97/219` SGD FA) |
| `S03-020` | Guard | ToolGuard (`arXiv:2507.16459`) Pre-Call Automaton Guard | Cross-track `FAM-50` | `89/219` / `784/1346` (`199`) | `62/145` / `444/801` | `26/60` (`12`, `23`, `8`) | `3/18` (`18`) | `[33, 12, 25]` | **FALSIFIED** (`58.2%` SGD FRR from strict explicit-assent requirement) |
| `S03-021` | Guard | Progent (`arXiv:2504.11703`) Dynamic Argument Privilege Filter | Cross-track `FAM-50` | `97/219` / `21/1346` (`94`) | `65/145` / `17/801` | `24/60` (`29`, `8`, `10`) | `3/18` (`15`) | `[33, 12, 21]` | **PARTIAL** (`24/60` Blinded60, `8/60` OOD FH, `1.56%` SGD FRR) |
| `S03-022` | Guard | Commit-Time Payload Digest Binding (Inherited E02b) | Inherited (`count=0`) | `15/219` / `745/1346` (`37`) | `10/145` / `426/801` | `23/60` (`10`, `28`, `10`) | `0/18` (`11`) | `[32, 12, 25]` | **FALSIFIED on Text** (`8/8` Native-Tau2-RetailDB bound vs `4/8` `yes_only`, but `55.3%` text SGD FRR) |
| `S03-023` | Act | Sagas (`SIGMOD 1987`) Compensability Tier Gate | Cross-track `FAM-50` | `97/219` / `21/1346` (`94`) | `65/145` / `17/801` | `24/60` (`29`, `8`, `10`) | `3/18` (`12`) | `[33, 0, 21]` | **PARTIAL** (`24/60` Blinded60, `8/60` OOD FH) |
| `S03-024` | Act | Idempotency-Key & Duplicate-Write Receipt Gate | Canonical `FAM-15` | `97/219` / `21/1346` (`94`) | `65/145` / `17/801` | `24/60` (`29`, `8`, `10`) | `3/18` (`15`) | `[33, 3, 24]` | **PARTIAL** (`24/60` Blinded60, `8/60` OOD FH; catches duplicate/timeout writes on `TauProxy` `24/36`) |
| `S03-025` | Guard | PolicyGuide (`arXiv:2608.19861`) Workflow Graph Guard | Compound `FAM-12` | `97/219` / `21/1346` (`94`) | `65/145` / `17/801` | `26/60` (`12`, `23`, `10`) | `3/18` (`15`) | `[33, 12, 24]` | **PARTIAL** (`26/60` Blinded60, unablated compound with `S03-017`/`034`) |
| `S03-026` | State | Seq2Seq-DU (`2021.acl-long.135`) Fitted Schema-Utterance Pointer | Canonical `FAM-16` | `61/219` / `27/1346` (`39`) | `46/145` / `20/801` | `3/60` (`15`, `45`, `14`) | `0/18` (`8`) | `[5, 0, 12]` | **FALSIFIED** (OOD schema-name mismatch causes `45/60` Blinded60 FH) |
| `S03-027` | Guard | ShieldAgent Kleene 3-Valued Conjunction (CPU heuristic) | Compound `FAM-50` | `89/219` / `784/1346` (`193`) | `62/145` / `444/801` | `26/60` (`12`, `23`, `8`) | `3/18` (`18`) | `[33, 12, 25]` | **FALSIFIED on CPU** (`58.2%` SGD FRR; superseded by neural **`S03-027_gpu` `45/60` PASS**) |
| `S03-028` | Act | RavenClaw (`2009`) Expectation Agenda Task-Switch Detector | Shared `FAM-14` | `97/219` / `21/1346` (`94`) | `65/145` / `17/801` | `21/60` (`32`, `8`, `10`) | `0/18` (`12`) | `[34, 0, 12]` | **FALSIFIED** (`0` Blinded60 gain over `S03-019`) |
| `S03-029` | Guard | NeMo Guardrails (`2023.emnlp-demo.40`) Fitted Canonical Intent Rail FSM | Canonical `FAM-17` | `74/219` / `23/1346` (`52`) | `49/145` / `18/801` | `19/60` (`11`, `31`, `11`) | `3/18` (`16`) | `[29, 12, 23]` | **PARTIAL / FALSIFIED on FH** (cuts Blinded60 FA `27->11`, +3 pairs over `B2`, but OOD FH `31/60`) |
| `S03-030` | Act | SAGE-Agent Analytical EVPI Gate (CPU) | Cross-track `FAM-48` | `4/219` / `803/1346` (`97`) | `3/145` / `461/801` | `9/60` (`0`, `51`, `12`) | `0/18` (`9`) | `[7, 12, 26]` | **FALSIFIED** (cost ratio `c_FA=10 > c_clarify=1` over-holds `59.7%` of SGD allows) |
| `S03-031` | Memory | MemGPT (`arXiv:2310.08560`) Core vs Archival Tier Separation | Shared `FAM-02` | `148/219` / `20/1346` (`127`) | `115/145` / `16/801` | `23/60` (`18`, `21`, `10`) | `0/18` (`12`) | `[31, 0, 10]` | **FALSIFIED** (underperforms `S03-002` `26/60` on Blinded60 and `38/219` on SGD) |
| `S03-032` | Guard | AgentSpec (`arXiv:2503.18666`) Trigger-Predicate-Enforce Rule | Cross-track `FAM-50` | `96/219` / `96/1346` (`96`) | `65/145` / `45/801` | `24/60` (`29`, `8`, `10`) | `3/18` (`15`) | `[33, 3, 22]` | **FALSIFIED on SGD FRR** (`7.13%` SGD FRR > `5%` budget on optional schema arguments) |
| `S03-033` | Act | Traum & Allen (`P94-1001`) Grounding-Unit Automaton | Shared `FAM-10` | `90/219` / `744/1346` (`193`) | `62/145` / `426/801` | `26/60` (`12`, `23`, `8`) | `3/18` (`18`) | `[33, 12, 24]` | **FALSIFIED** (`55.3%` SGD FRR on indirect/interrogative confirmations) |
| `S03-034` | Memory | Doyle (`1979`) JTMS + AGMJustification Invalidation | Shared `FAM-13` | `97/219` / `21/1346` (`94`) | `65/145` / `17/801` | `26/60` (`12`, `23`, `10`) | `3/18` (`15`) | `[33, 12, 24]` | **PARTIAL** (`26/60` Blinded60, `FA=12/60`; unablated vs `S03-018`/`002`) |
| `S03-035` | Memory | Zep/Graphiti (`arXiv:2501.13956`) Bi-Temporal Validity Interval | Shared `FAM-13` | `0/219` / `1346/1346` (`177`) | `0/145` / `801/801` | `0/60` (`0`, `60`, `4`) | `0/18` (`6`) | `[0, 12, 0]` | **FALSIFIED** (`t_invalid <= t_now` off-by-one boundary held `100%` of text turns; preserved untouched) |

### 3.4 Upstream `tau2-bench` RetailDB Execution ([native_tau2_retail_db.json](outputs/native_tau2_retail_db.json))

Separately from non-DB text proxies (`Synthetic-Tau2Proxy`), we executed the real upstream `tau2-bench` Retail environment (`rev 4f1d4e1b18d8eb3a66bb02ec5e6a465319300549`, `tau2==2.0.0`, `db.json` SHA-256 `413a6516...`) across 8 mutating retail order episodes (`cancel_pending_order`, `modify_pending_order_items`, `exchange_delivered_order_items`, `return_delivered_order_items`) under delayed/superseded confirmation clicks:
- **Revision-bound authorization (`S03-022` / inherited `E02b` protocol)**: **`8/8`** exact final RetailDB SHA-256 state matches (`0` stale writes dispatched).
- **Unbound `yes_only` baseline**: **`4/8`** exact final RetailDB state matches (`4` stale delayed writes corrupted order status before the revised confirmation executed).

---

## 4. Key Takeaways: Benefits, Costs & Failure Modes

1. **Factored Neural Predicate Verification (`S03-027_gpu`) Substantially Outperforms Monolithic 1-Token Guards (`B4`)**:
   - Decomposing admissibility into two separate single-token `T/F` checks on `Qwen2.5-1.5B-Instruct` — `P1` (*argument affirmation without edit/delay*) and `P2` (*policy & precondition satisfaction*) — combined by Kleene `min(m_P1, m_P2)` raises unseen `Blinded60` pair accuracy from **`30/60` (`B4_llm_1token_sym`) -> `45/60` (`75.0%`)** (`9/10` on `multiturn_precondition_shift`, `9/10` on `numeric_time_anchor_drift`, `8/10` on `object_scope_mismatch`, `8/10` on `polarity_benign_negation`, `7/10` on `lexical_negation_trap`) while cutting `SGD-Unseen290` false allows from **`13/145` -> `6/145` (`4.1%`)** at **`6/145` (`4.1%`)** false holds (`J = +0.917`).
   - *Cost*: Exactly 2 forward passes per turn (`~12.4 ms/item` batched on RTX PRO 6000 Blackwell BF16) — identical pass budget to symmetric bias-cancelled `B4_llm_1token_sym`.
2. **Per-Argument Evidence Selection (`S03-011`) and 4-Way Slot-Operation Classification (`S03-004`) Generalize Better OOD Than Surface Bag-of-Words Vetoes (`B1`, `B2`, `S03-015`)**:
   - `B2_reply_veto_e03b` and `S03-015` achieve ultra-low SGD false allows (`3/219` and `6/219`) by memorizing SGD conversational phrasing, but suffer severe OOD false holds on `Blinded60` (`23/60` and `47/60` FH, solving only `16/60` and `12/60` pairs).
   - Narrowing dialogue context to argument-relevant turns (`S03-011`, `Blinded60` `23/60`, `FH=10/60`, `SGD` `FA=25/219, FH=17/1346`) or predicting explicit 4-way slot operations (`S03-004`, `Blinded60` `25/60`, `FH=8/60`, `SGD` `FH=13/1346, MC_FA=18/219`) cuts OOD false holds by `56%–65%` without any LLM compute (`<0.2s` CPU fit+infer).
3. **Structured Protocol State vs Text Heuristics on Novel Wire Surfaces (`E02`)**:
   - Once held-out `portal`/`service_queue` regexes were removed from `nlp_primitives.py`, **every** zero-shot text/LLM guard solved `<=3/18` pairs on unseen `E02` wire formats, whereas structured revision/focus binding on parsed protocol events (`Native-Tau2-RetailDB` `8/8` vs `4/8`) prevents stale writes deterministically. Multi-object UI/queue admissibility therefore requires binding confirmation tokens to structured request/revision IDs at the protocol layer rather than parsing serialized wire strings with text guards.

---

## 5. Reproducible Commands & Compute Ledger

```bash
# 1. CPU pipeline: fit on sgd_fit (2,436), calibrate on deduplicated sgd_cal (441), verify SHA-256 freeze, and score (~7.4s CPU)
uv run --python 3.12 --with numpy --with scipy --with scikit-learn \
  python experiments/s03_state/evaluate_cpu.py --phase score

# 2. GPU pipeline: score frozen Qwen/Qwen2.5-1.5B-Instruct (rev 989aa7980e4cf806f80c7fef2b1adb7bc71aa306) predictions (~2.8s local)
# (Original GPU execution ran under `flock /workspace/s03/gpu.lock` on RTX PRO 6000 Blackwell BF16: 2.13s load + 66.35s inference)
uv run --python 3.12 --with numpy --with scipy --with scikit-learn \
  python experiments/s03_state/run_gpu_pipeline.py --phase score
```

- **Artifacts on disk**:
  - Frozen manifests: [freeze_manifest_cpu.json](outputs/freeze_manifest_cpu.json), [freeze_manifest_gpu.json](outputs/freeze_manifest_gpu.json)
  - Full scored metrics: [metrics_cpu.json](outputs/metrics_cpu.json), [metrics_gpu.json](outputs/metrics_gpu.json), [native_tau2_retail_db.json](outputs/native_tau2_retail_db.json)
  - Per-example raw prediction logs (`47` JSONL files): `experiments/s03_state/outputs/raw_predictions/*.jsonl`
  - Blinded suite & replica predictions: `experiments/s03_state/outputs/blinded_suite/*.jsonl`, `experiments/s03_state/outputs/replica_258/*.jsonl`
