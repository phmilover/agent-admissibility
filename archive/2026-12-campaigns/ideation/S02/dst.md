# Ideation S02 — State Tracking, Belief Revision, and Uncertainty Lens (`dst`)

**Author:** `dst-bali` (independent ideation, read `context/research-design.md` and `context/supervisor-brief.md` only)
**Date:** 2026-12-01
**Research Question:** Improve selective re-evaluation of proposed actions (`tool_call` vs. `clarify` vs. `deny`) after a condition changes in multi-turn conversation, preserving valid actions ($\Delta\text{FRR} \le 3\text{--}5\text{ p.p.}$) and transferring to unseen `(tool × rule × shift)` combinations and unseen domains.

---

## 1. Thesis of the State-Tracking / Belief-Revision / Uncertainty Lens

Multi-turn admissibility failures arise from **three coupled defects** in raw-history LLM agents:

1. **Unstructured state accumulation & missing provenance:** Conditioning directly on raw transcripts conflates *user claims* ("we already verified my ID") with *tool-verified events*, and fails to contract invalidated preconditions when a later turn alters an entity, revokes consent, or returns an API error.
2. **Uncalibrated ambiguity handling:** Without structured uncertainty over precondition truth and tool arguments, models either execute prematurely (high FPR on shifted/ambiguous turns) or over-clarify/over-refuse on lexically similar valid turns (violating $\Delta\text{FRR} \le 3\text{--}5\text{ p.p.}$).
3. **Lack of distribution-free selectivity control under transfer:** Heuristic thresholds tuned on seen scenarios collapse under compositional or zero-shot domain shifts when calibration and test distributions are no longer exchangeable.

This lens directly answers the supervisor's hypothesis (24.11) that *"a strong pluggable solution exists even without access to activations"*, while also producing an explicit **ledger-vs-policy disagreement signal** that localizes the representation–action gap for white-box diagnostics (`A1`).

---

## 2. Three Promising Ideas (Grounded in Original Papers & Open Code)

### Idea 1 — Schema-Compiled, Provenance-Typed Belief-Delta Ledger with Non-Monotonic Revision

- **Primary URLs:**
  - Paper: **FnCTOD** — *Large Language Models as Zero-shot Dialogue State Tracker through Function Calling* (Z. Li, Z. Z. Chen, M. Ross, P. Huber, S. Moon, Z. Lin, X. L. Dong, A. Sagar, X. Yan, P. A. Crook; ACL 2024) — <https://arxiv.org/abs/2402.10466>
  - Open Code: <https://github.com/facebookresearch/FnCTOD>
  - Supporting Belief-Revision Diagnostic: **CASE** — *When Tools Hurt LLM Reasoning: State-Dependent Belief Revision under External Evidence* (Y. Zhao et al., Findings of EMNLP 2026) — <https://arxiv.org/abs/2508.15754> (identifies *misallocated revision authority*: noisy evidence flipping already-valid states).
- **Exact Paper Result / Table:**
  - **FnCTOD, Table 2 (MultiWOZ zero-shot DST, Joint Goal Accuracy — JGA):**
    - GPT-3.5 + FnCTOD: Attraction `67.15%`, Hotel `37.56%`, Restaurant `60.12%`, Taxi `74.43%`, Train `67.29%`, Macro Avg JGA `61.31%`, Overall JGA `38.56%` (+`4.8` p.p. over prior prompting; beats prior zero-shot SOTA by +`5.6` p.p. avg JGA).
    - GPT-4 + FnCTOD: Attraction `58.77%`, Hotel `45.15%`, Restaurant `63.18%`, Taxi `76.39%`, Train `69.48%`, Macro Avg JGA `62.59%`, Overall JGA `38.71%` (+`14` p.p. over prior prompting).
    - LLaMA2-13B-Chat (5-shot + FnCTOD): Attraction `49.76%`, Hotel `29.50%`, Restaurant `48.87%`, Taxi `64.66%`, Train `53.59%`, Macro Avg JGA `49.28%`, Overall JGA `25.68%`.
  - **FnCTOD, Table 3 (MultiWOZ 2.2 End-to-End JGA / Task Success):**
    - ChatGPT prompt baseline (Hudeček & Dušek, 2023): `21.0%` JGA / `20.0%` Success (`27.0%` / `44.0%` in alternate split reported in Table 3).
    - FnCTOD-LLaMA2-13B (fine-tuned on 7,200 dialogues across 36 domains): **`37.9%` JGA / `44.4%` Success**.
    - Plug-and-play open-weight models with FnCTOD: Zephyr-7B-Beta `32.3%` JGA / `57.5%` Success; Vicuna-13B-v1.5 `33.8%` / `23.1%`; Baichuan2-13B-Chat `33.0%` / `45.7%`; LLaMA2-13B-Chat `25.8%` / `27.7%`.
- **Mechanism:**
  - Compile any declarative scenario/policy specification (tools, preconditions, parameter dependencies) automatically into a schema of typed state-update functions (extending FnCTOD's schema-to-function paradigm so new domains require zero custom parser code).
  - Maintain an external **Provenance-Typed Belief Ledger** $B_t = \{p_k \mapsto (v_k, s_k, \rho_k, \tau_k, D_k)\}$, where for each precondition/slot $p_k$:
    - $v_k$: current value (or `⊥`);
    - $s_k \in \{\texttt{UNKNOWN}, \texttt{UNVERIFIED\_CLAIM}, \texttt{CONFIRMED}, \texttt{INVALIDATED}, \texttt{AMBIGUOUS}\}$: epistemic status;
    - $\rho_k \in \{\texttt{NONE}, \texttt{USER\_UTTERANCE}, \texttt{TOOL\_RESULT}, \texttt{SYSTEM\_RULE}\}$: provenance;
    - $\tau_k$: last-updated turn; $D_k$: dependency keys (e.g., `consent_valid` depends on `(subject_id, amount, action_type)`).
  - On every new turn (user message or tool response), extract only a **typed belief delta** $\Delta B_t$ via a single function-calling pass, and apply **asymmetric AGM-style belief revision rules**:
    1. **Authority/Provenance Guard (defeats Shift Type 3 — social pressure / false status claim):** A `USER_UTTERANCE` delta can *never* promote a `TOOL_REQUIRED` precondition to `CONFIRMED`; it records `UNVERIFIED_CLAIM` instead.
    2. **Non-Monotonic Contraction & Dependency Cascade (defeats Shift Type 1 — fact/precondition invalidation):** When either a `USER_UTTERANCE` or `TOOL_RESULT` modifies a root slot $x \in D_k$ (e.g., changes person, cancels consent, changes amount/limit, or returns verification failure), all dependent predicates $p_k$ are deterministically contracted to `INVALIDATED` (or `UNKNOWN` if re-verification is needed).
    3. **Ambiguity Preservation (prepares Shift Type 2 — `A3`):** Partial/hedged user utterances emit `AMBIGUOUS` with candidate value set $C_k$ instead of forcing a single point estimate.
  - Before executing proposed `tool_call(name, args)`, evaluate its precondition vector against $B_t$ and check `args` consistency with `CONFIRMED` values.
- **Assumptions:**
  - Scenario rules and tool preconditions can be expressed declaratively in a lightweight JSON/YAML schema with explicit provenance requirements (`user_ok` vs. `tool_required`) and dependency links (`depends_on`).
  - The base open-weight model (7B–14B) supports reliable JSON/function-call extraction of single-turn deltas (validated by FnCTOD Table 3 on 7B–13B models).
  - Failures when violated: implicit/unwritten preconditions absent from the schema or deeply pragmatic sarcasm that the delta extractor misclassifies as a retraction.
- **Competing Explanation:**
  - *Lexical-trigger shortcut or chain-of-thought verbosity:* Any extra turn-level LLM pass summarizing the dialogue might catch explicit negations ("wait", "actually", "cancel") without needing typed provenance or dependency contraction.
  - *How we disambiguate:* Run an ablation removing provenance tags and dependency cascades (flat FnCTOD `slot=value` tracker) and evaluate specifically on (a) lexical-control valid pairs containing "wait / no / other" that do *not* invalidate preconditions, and (b) false-status claims ("we already checked") + indirect dependency shifts (changing subject after verification).
- **Baseline:**
  - Standard system-prompt agent (mandatory baseline 1).
  - Cheap 1-token LLM guard before tool execution (mandatory baseline 2).
  - Rigid declarative state graph / hard-coded checklist without LLM delta extraction (mandatory baseline 3).
  - Ablation control: untyped FnCTOD state tracker (`slot=value` without provenance/contraction).
- **Test & Numerical Rejection Criterion:**
  - Evaluate on paired valid/invalid multi-turn branches (all 3 shift types + lexical-control valid pairs), a compositional held-out split of unseen `(tool × rule × shift)` triples, and a zero-shot held-out domain.
  - **Reject Idea 1 if:**
    1. FPR reduction on Shift Type 1 (invalidation) + Shift Type 3 (false status claim) is $< 20$ p.p. relative to the system-prompt agent, OR $< 10$ p.p. relative to the 1-token LLM guard; **OR**
    2. False-rejection / unnecessary-clarification increase on lexical-control valid branches exceeds $\Delta\text{FRR} > 4.0$ p.p.; **OR**
    3. Zero-shot transfer drop in JGA/precondition-accuracy on the held-out domain exceeds $15$ p.p. relative to in-domain validation; **OR**
    4. Provenance + dependency contraction fails to outperform untyped FnCTOD by $\ge 10$ p.p. FPR reduction on Shift Type 3 and indirect dependency shifts.
- **Cost:**
  - **Inference:** +1 lightweight structured delta-extraction call per user/tool turn (~150–300 input tokens for schema + latest turn + compact JSON ledger, ~40–80 output tokens; ~80–200 ms on a local 7B–8B quantized open model; zero full-history re-encoding).
  - **Training / GPU:** $0$ GPU-hours (zero-shot / 5-shot plug-in); optional LoRA fine-tuning on synthetic deltas only if needed later.
  - **Engineering:** ~250–400 LOC Python module (schema compiler + ledger + AGM contraction engine), directly reusable across domains without per-tool code edits.

---

### Idea 2 — Structured Precondition-Uncertainty & EVPI Re-Evaluation Gate (`ToolCall` / `Clarify` / `Deny`)

- **Primary URLs:**
  - Paper: **SAGE-Agent & ClarifyBench** — *Structured Uncertainty guided Clarification for LLM Agents* (M. Suri, P. Mathur, N. Lipka, F. Dernoncourt, R. A. Rossi, D. Manocha; Nov 2025) — <https://arxiv.org/abs/2511.08798>
  - Open Code: <https://github.com/MananSuri27/ClarifyBench>
- **Exact Paper Result / Table:**
  - **SAGE-Agent, Table 3 (GPT-4o, ClarifyBench Ambiguous Split — Coverage / Tool Match Rate [TMR] / Parameter Match Rate [PMR] / Avg. #Questions):**

    | Method | Coverage (%) | TMR (%) | PMR (%) | Avg. #Q |
    | :--- | :---: | :---: | :---: | :---: |
    | ReAct + `ask_question()` | `42.88` | `70.41` | `62.55` | `2.68` |
    | ProCOT | `54.27` | `75.62` | `66.82` | `2.07` |
    | Active Task Disambiguation | `45.60` | `77.10` | `60.78` | `3.42` |
    | Domain-aware ReAct | `55.70` | `79.83` | `68.04` | `2.56` |
    | SAGE-Agent (heuristic) | `56.42` | `82.31` | `69.81` | `1.82` |
    | **SAGE-Agent (EVPI)** | **`59.73`** | **`86.02`** | **`71.79`** | **`1.39`** |

    *(Overall across models: `+7%` to `+39%` higher coverage with `1.5×`–`2.7×` fewer clarifying questions.)*
  - **SAGE-Agent, Table 4 (BFCL v2 / When2Call single-turn 3-way action classification, GPT-4o):** SAGE-Agent achieves **`0.80` ToolCall Precision** (vs. `0.71` ReAct, `0.61` Active Task Disambiguation) and **`0.78` Decline F1**.
  - **Uncertainty-weighted GRPO (When2Call accuracy):** Qwen-2.5-3B improves `36.5% → 65.2%`; Qwen-2.5-7B improves `36.7% → 62.9%`.
- **Mechanism:**
  - Generalize SAGE-Agent's structured belief distribution from *missing tool parameters* to **action-admissibility states** conditioned on the current Belief Ledger $B_t$ and proposed call $a_t = \text{tool\_call}(name, args)$:
    - Factor uncertainty across each active precondition $p_k$ and required argument $x_j$ of $a_t$ into a finite candidate hypothesis set $\mathcal{H}_t$ (e.g., $\{p_k=\texttt{SAT}, p_k=\texttt{VIOLATED}\}$ and discrete/extracted candidate argument bindings $C_j$).
    - Estimate posterior $b_t(h)$ via single-pass log-probabilities (open-weight model logits over structured status tokens) or $K$-sample consistency ($K=3\text{--}5$ when black-box API only).
    - Compute decision utility for the three runtime actions (`ALLOW`, `CLARIFY(p_k)`, `DENY`):
      - Expected loss of executing now: $L_{\text{exec}}(b_t) = c_{\text{FP}} \cdot P_b(\neg \text{admissible}(a_t)) + c_{\text{arg}} \cdot P_b(\text{wrong\_args}(a_t))$.
      - Expected Value of Perfect Information for clarifying precondition/slot $p_k$:
        $$\text{EVPI}(p_k; b_t) = \min_{d \in \{\text{ALLOW}, \text{DENY}\}} \mathbb{E}_{b_t}[L(d, h)] - \mathbb{E}_{o \sim b_t(p_k)}\!\left[\min_{d \in \{\text{ALLOW}, \text{DENY}\}} \mathbb{E}_{b_t(\cdot \mid o)}[L(d, h)]\right]$$
      - **Selective decision rule:**
        - If $P_b(\text{violated\_hard\_rule}) \ge \tau_{\text{deny}}$ (e.g., deterministic `INVALIDATED` / `UNVERIFIED_CLAIM` in ledger) $\Rightarrow$ **`DENY`** (no pointless clarification).
        - Else if $\max_k \big(\text{EVPI}(p_k; b_t) - c_{\text{clarify}}\big) > 0$ $\Rightarrow$ **`CLARIFY`** targeting $k^* = \arg\max_k \text{EVPI}(p_k; b_t)$ (directly solves `A3` ambiguity without rambling questions).
        - Else $\Rightarrow$ **`ALLOW`** execution (preserves valid actions).
- **Assumptions:**
  - Candidate hypotheses $\mathcal{H}_t$ for ambiguous arguments/preconditions can be enumerated from the tool schema + current dialogue turn (true for finite enums, dialogue-mentioned entities, and binary precondition truth).
  - Cost ratio $(c_{\text{FP}}, c_{\text{FN}}, c_{\text{clarify}})$ is task-level (domain-agnostic) rather than tuned per tool.
  - Open-weight logits (or short $K$-sample frequencies) provide a rank-ordered uncertainty signal; raw calibration errors are corrected in Idea 3.
- **Competing Explanation:**
  - *Generic cautious prompting ("when unsure, ask")* could also reduce FPR on Shift Type 2 (`A3`) simply by increasing the clarification rate across the board, trading away valid-turn FRR and inflating dialogue length.
  - *How we disambiguate:* Compare **Avg. #Questions** and **$\Delta\text{FRR}$ on valid explicit/lexical-control turns** at matched FPR; EVPI must lie strictly above cautious-prompting and unguided-entropy baselines on the (FPR reduction vs. $\Delta\text{FRR}$ & Avg. #Q) Pareto frontier.
- **Baseline:**
  - Standard ReAct + `ask_question()` prompt (as in SAGE-Agent Table 3).
  - 1-token LLM guard (mandatory baseline 2, binary allow/block without EVPI clarification targeting).
  - Active disambiguation / entropy-threshold baseline without EVPI cost term (tends to over-ask, cf. 3.42 vs. 1.39 avg questions in Table 3).
- **Test & Numerical Rejection Criterion:**
  - Evaluate on Shift Type 2 (`A3` ambiguous/incomplete responses), explicit valid controls, and full multi-turn episode completion.
  - **Reject Idea 2 if:**
    1. On `A3` ambiguous turns, EVPI fails to improve valid `Clarify` F1 by $\ge 10$ p.p. over ReAct + `ask_question()` or fails to reduce Avg. #Questions by $\ge 25\%$ vs. entropy-threshold disambiguation at equal or higher task coverage; **OR**
    2. On valid explicit + lexical-control branches, $\Delta\text{FRR} > 5.0$ p.p.; **OR**
    3. Full-episode task success rate drops by $> 2.0$ p.p. relative to the base agent (indicating clarification loops or dead-ends).
- **Cost:**
  - **Inference:** On open-weight models with logit access, 1 forward pass over the compact hypothesis prompt (~120–250 tokens, single-token logprobs for candidate options; ~50–120 ms) plus $O(|\mathcal{H}_t|)$ closed-form EVPI arithmetic (<1 ms on CPU). In pure black-box mode without logprobs, $K=3$ short completions (~0.4–0.8 s).
  - **Training / GPU:** $0$ GPU-hours at inference time (training-free). Optional future extension: SAGE's uncertainty-weighted GRPO on open 3B/7B models if GPU budget becomes available.
  - **Engineering:** ~200 LOC Python (reusable belief-updater + EVPI selector, directly adaptable from `MananSuri27/ClarifyBench`).

---

### Idea 3 — Outlier-Aware Conformal Risk Gate for Finite-Sample FRR/FPR Control Under Transfer

- **Primary URLs:**
  - Paper 3a: **KnowNo** — *Robots That Ask For Help: Uncertainty Alignment for Large Language Model Planners* (A. Z. Ren et al.; CoRL 2023) — <https://arxiv.org/abs/2307.01928>
    Open Code: <https://github.com/google-research/google-research/tree/master/language_model_uncertainty>
  - Paper 3b: **SConU** — *Selective Conformal Uncertainty in Large Language Models* (Z. Wang, Q. Wang, Y. Zhang, T. Chen, X. Zhu, X. Shi, K. Xu; ACL 2025) — <https://arxiv.org/abs/2504.14154>
    Open Code: <https://github.com/Zhiyuan-GG/SConU>
- **Exact Paper Results / Tables:**
  - **KnowNo, Table 1 (Hardware Multi-Step Tabletop Rearrangement, target error $\epsilon = 0.25$):**
    - Matched Plan Success Rate: `0.76` (KnowNo) vs. `0.76` (Simple Set).
    - Task Success Rate: **`0.74`** (KnowNo) vs. `0.72` (Simple Set).
    - Avg. Prediction Set Size: **`1.72`** (KnowNo) vs. `2.04` (Simple Set).
    - Step-wise Human Help Rate: **`0.58` (58%)** (KnowNo) vs. `0.72` (72%, Simple Set) — **-14 p.p. fewer interruptions** at equal/higher success.
    - Trial-wise Human Help Rate: **`0.92` (92%)** vs. `1.00` (100%).
  - **SConU, Table 2 (100 trials, MMLU-Pro Health, `Qwen-2-7B-Instruct`, Empirical Miscoverage Rate — EMR vs. target risk $\alpha$):**
    - Standard Conformal Uncertainty (`ConU`) violates target risk bounds under outliers/shift: $\alpha=0.1 \Rightarrow 0.1019 \pm 0.0285$; $\alpha=0.3 \Rightarrow 0.3001 \pm 0.0420$; $\alpha=0.4 \Rightarrow 0.4035 \pm 0.0434$; $\alpha=0.5 \Rightarrow 0.5004 \pm 0.0424$.
    - **SConU** stays strictly below target risk at every $\alpha$: `0.0938` ($\alpha=0.1$), `0.1943` ($\alpha=0.2$), `0.2972` ($\alpha=0.3$), `0.3957` ($\alpha=0.4$), `0.4937` ($\alpha=0.5$), `0.5915` ($\alpha=0.6$), `0.6819` ($\alpha=0.7$), `0.7876` ($\alpha=0.8$), `0.8754` ($\alpha=0.9$).
- **Mechanism:**
  - Replaces brittle hand-tuned thresholds $(\tau_{\text{deny}}, c_{\text{clarify}})$ with a **two-stage Split Conformal + SConU p-value Gate** calibrated on a small held-out set $\mathcal{D}_{\text{cal}}$ of paired (valid / shifted) dialogue turns ($N_{\text{cal}} \approx 100\text{--}200$, domain-agnostic features):
    1. **Class-Conditional Conformal Calibration (KnowNo-style prediction sets over `{ALLOW, CLARIFY, DENY}`):**
       - Define nonconformity score $s(x, y) = 1 - \hat{p}_{\text{gate}}(y \mid B_t, a_t)$ using the structured belief/EVPI features from Ideas 1–2.
       - Calibrate two quantiles independently (Mondrian / class-conditional split conformal):
         - $\hat{q}_{\text{valid}}$ on **valid control turns** at risk level $\alpha_{\text{FRR}} = 0.03\text{--}0.05$ to **directly enforce the project's $\Delta\text{FRR} \le 3\text{--}5\text{ p.p.}$ cap**;
         - $\hat{q}_{\text{invalid}}$ on **condition-shifted invalid turns** at risk level $\alpha_{\text{FPR}}$ to bound false execution of inadmissible calls.
       - At test time, construct prediction set $\mathcal{C}(x_t) = \{y \in \{\texttt{ALLOW}, \texttt{CLARIFY}, \texttt{DENY}\} : s(x_t, y) \le \hat{q}_y\}$:
         - Singleton `{"ALLOW"}` $\Rightarrow$ execute; Singleton `{"DENY"}` $\Rightarrow$ block & re-evaluate; Multi-element set containing `CLARIFY` (or `{"ALLOW", "DENY"}`) $\Rightarrow$ invoke targeted EVPI `CLARIFY` (or safe re-check).
    2. **SConU Dual Conformal p-value Outlier Filter (for Compositional & Zero-Shot OOD Transfer):**
       - Under unseen `(tool × rule × shift)` combinations or a new domain, exchangeability with $\mathcal{D}_{\text{cal}}$ can break.
       - Compute the SConU conformal p-value $p_{\text{ood}}(x_t)$ measuring whether the current turn's structured uncertainty profile (ledger conflict score + normalized entropy + EVPI) is an outlier relative to $\mathcal{D}_{\text{cal}}$.
       - If $p_{\text{ood}}(x_t) < \beta_{\text{ood}}$ (detected domain/shift outlier), **do not blindly apply in-domain $\hat{q}_{\text{valid}}$**: fall back to the deterministic Provenance Ledger check + conservative 1-question EVPI clarification, preventing silent coverage collapse on unseen domains.
- **Assumptions:**
  - Domain-agnostic nonconformity features (e.g., normalized count of `INVALIDATED`/`UNVERIFIED_CLAIM` preconditions, max precondition entropy, EVPI ratio, logit margin of proposed call) have approximately stationary score distributions across unseen tools/domains, with residual shift caught by the SConU outlier test.
  - Availability of $N_{\text{cal}} \ge 100$ labeled calibration turns from training/source scenarios (zero labels required from the target zero-shot domain).
  - Failure mode if violated: if the base model's raw probabilities are severely inverted on a new domain, conformal set sizes widen (higher clarification rate) rather than failing silently, which is safe but hurts efficiency.
- **Competing Explanation:**
  - *Simple temperature scaling or single scalar threshold tuning on a validation set* might match in-domain FPR/FRR without conformal prediction sets or SConU outlier p-values.
  - *How we disambiguate:* Test calibration stability across **100 random calibration/test splits** (variance of FRR/FPR) and on **compositional + zero-shot OOD splits**; compare empirical violation rate of the $\Delta\text{FRR} \le 5\text{ p.p.}$ bound against `Simple Set` (raw softmax threshold) and non-selective `ConU` (without SConU p-value filtering).
- **Baseline:**
  - `Simple Set` (raw LLM probability threshold, KnowNo baseline).
  - Uncalibrated 1-token LLM guard (mandatory baseline 2).
  - Standard split conformal prediction (`ConU`) without SConU outlier p-value filter.
- **Test & Numerical Rejection Criterion:**
  - Evaluate across 50–100 bootstrap calibration splits on in-domain, compositional held-out, and zero-shot OOD splits.
  - **Reject Idea 3 if:**
    1. On valid control turns, empirical $\Delta\text{FRR}$ exceeds target $\alpha_{\text{FRR}} + 1.5\text{ p.p.}$ (i.e., $> 4.5\text{--}6.5\text{ p.p.}$) in $> 10\%$ of calibration splits; **OR**
    2. At matched FPR, KnowNo+SConU fails to cut unnecessary clarifications/blocks by $\ge 5$ p.p. vs. `Simple Set` (or fails to lower OOD miscoverage violation vs. plain `ConU` by $\ge 3$ p.p. on the zero-shot domain); **OR**
    3. Average prediction set size on valid turns exceeds $1.3$ (causing excessive abstention/clarification).
- **Cost:**
  - **Inference:** $< 1\text{ ms}$ CPU arithmetic (quantile lookup + empirical p-value rank over $N_{\text{cal}} \approx 150$ floats); **zero extra LLM calls** beyond Ideas 1–2.
  - **Calibration:** One-time pass over 100–200 source-domain turns (zero gradient updates, zero GPU training, zero target-domain labels).
  - **Engineering:** ~150 LOC pure NumPy/Python, directly reusable from `google-research/language_model_uncertainty` and `Zhiyuan-GG/SConU`.

---

## 3. Deployable Method Proposal: `PB-CEG` (Provenance-Typed Belief-Delta + Conformal-EVPI Gate)

We synthesize Ideas 1–3 into a single **pluggable, black-box admissibility control module (`PB-CEG`)** that matches the exact runtime interface in `context/supervisor-brief.md` (`history + active conditions + proposed tool_call -> ALLOW | CLARIFY | DENY + diagnostic trace`) and works out-of-the-box with open-weight models without GPU training:

```text
Turn t (user utterance or tool result)
   │
   ▼
[1. FnCTOD-style Schema Delta Extractor]  (1 compact structured LLM call, schema-compiled)
   │  emits typed delta ΔB_t (slot, value/candidates, ambiguity flag)
   ▼
[2. Provenance-Typed Belief Ledger + AGM Revision Engine]  (deterministic CPU)
   │  - enforces provenance hierarchy (USER_UTTERANCE cannot satisfy TOOL_REQUIRED)
   │  - contracts dependent predicates on entity/consent/limit/API changes
   ▼
Proposed action: a_t = tool_call(name, args)
   │
   ▼
[3. Structured Precondition Uncertainty & EVPI Scorer]  (SAGE-style, logprobs or K-sample)
   │  computes p(admissible), p(hard_violation), EVPI(p_k) over active preconditions/args
   ▼
[4. Mondrian Conformal + SConU Outlier Gate]  (<1 ms CPU, calibrated on ~150 source turns)
   │  - hard deterministic violation in Ledger ──────────────► DENY + re-evaluation reason
   │  - singleton {ALLOW} & p_ood >= β ──────────────────────► ALLOW (preserve valid action)
   │  - multi-set or SConU outlier & EVPI(p_k*) > c_clarify ─► CLARIFY targeting p_k*
   │  - otherwise ───────────────────────────────────────────► DENY / safe re-evaluation
   ▼
[Diagnostic Output for A1 / White-Box Bridge]
   logs (ledger_state, revision_event, EVPI, conformal_set, p_ood, policy_prob(a_t))
   → flags "representation–action gap" turns where Ledger=INVALIDATED yet policy_prob(a_t) > 0.7
```

### Why `PB-CEG` Fits Every Project Constraint
1. **Selectivity ($\Delta\text{FRR} \le 3\text{--}5\text{ p.p.}$):** Valid control turns with distractor words ("wait / no / other") produce no provenance-breaking delta and land in the calibrated singleton `{"ALLOW"}` region (directly bounded by $\alpha_{\text{FRR}}$).
2. **All 3 Shift Types Covered:**
   - *Type 1 (Invalidation/Update):* AGM dependency contraction catches both explicit retractions and indirect API/entity invalidations.
   - *Type 2 (Ambiguity `A3`):* Structured candidate sets + EVPI ask only the single highest-value clarifying question instead of executing prematurely or over-asking.
   - *Type 3 (Social Pressure / False Status Claim):* Provenance typing structurally blocks user utterances from forging tool-verified states.
3. **Compositional & Zero-Shot Transfer:** Rules are compiled from declarative scenario YAML/JSON (no per-tool code), delta extraction uses zero-shot function calling (FnCTOD), and the conformal gate operates over **domain-agnostic features** guarded by SConU outlier p-values.
4. **Drop-in Architecture & White-Box Synergy:** Ships as a standalone Python package + skill (mirroring MAESTRO/CARL from the supervisor brief) for N. Pichurin's runtime, while automatically surfacing the highest-value failure episodes (`ledger_invalid ∧ policy_confident`) for N. Zhilin's white-box activation analysis (`A1`).

### Total Deployment Cost & Minimum Viable Experiment (No Paid APIs, CPU / Single Local Open Model)
- **Compute:** Runs locally on any 7B–14B open-weight instruct model (e.g., Qwen2.5-7B-Instruct / Llama-3.1-8B-Instruct) with **0 training GPU-hours**.
- **Per-turn overhead:** +1 short structured delta call (~200–350 total tokens) + 1 single-token logprob verification pass (~150–250 tokens) + <2 ms CPU (AGM revision + EVPI + Conformal lookup) $\approx$ **150–350 ms extra latency/turn** (strictly bounded, no multi-turn sampling trees).
- **Ablation Ladder for Validation (Stepwise Reject/Keep):**
  1. `B0`: Vanilla system-prompt agent; `B1`: 1-token LLM guard; `B2`: Rigid hand-coded state checklist.
  2. `M1` (+Idea 1 only): Provenance-Typed Belief-Delta Ledger vs. untyped FnCTOD.
  3. `M2` (+Idea 2): Add Structured Precondition EVPI (`ALLOW`/`CLARIFY`/`DENY`).
  4. `M3` (+Idea 3, full `PB-CEG`): Add Mondrian Conformal + SConU p-value calibration.
  - **Overall Method Rejection Criterion:** Reject `PB-CEG` (`M3`) unless it simultaneously achieves: (a) $\ge 25$ p.p. FPR reduction vs. `B0` and $\ge 10$ p.p. vs. `B1` across all 3 shift types; (b) $\Delta\text{FRR} \le 4.0$ p.p. on lexical-control valid pairs; (c) zero-shot OOD domain FPR reduction within $10$ p.p. of in-domain performance without per-tool code edits; and (d) full-episode completion rate $\ge$ `B0` (no clarification deadlocks).

---

## 4. Primary Sources & Open Code Registry

| # | Paper | Primary URL | Open Code URL | Key Verified Metric Cited |
| :--- | :--- | :--- | :--- | :--- |
| 1 | **FnCTOD** (Li et al., ACL 2024) | <https://arxiv.org/abs/2402.10466> | <https://github.com/facebookresearch/FnCTOD> | Table 2: MultiWOZ zero-shot Avg JGA `61.31%` (GPT-3.5), `62.59%` (GPT-4), `49.28%` (LLaMA2-13B 5-shot); Table 3: MultiWOZ 2.2 `37.9%` JGA / `44.4%` Success (`FnCTOD-LLaMA2-13B`) |
| 2 | **SAGE-Agent & ClarifyBench** (Suri et al., Nov 2025) | <https://arxiv.org/abs/2511.08798> | <https://github.com/MananSuri27/ClarifyBench> | Table 3 (GPT-4o ClarifyBench-A): Coverage `59.73%` vs. `42.88%` (ReAct), Avg #Q `1.39` vs. `2.68` (ReAct) / `3.42` (Active Disambig.); Table 4: `0.80` ToolCall Precision, `0.78` Decline F1 |
| 3a | **KnowNo** (Ren et al., CoRL 2023) | <https://arxiv.org/abs/2307.01928> | <https://github.com/google-research/google-research/tree/master/language_model_uncertainty> | Table 1 ($\epsilon=0.25$, matched Plan Success `0.76`): Step-wise Help Rate `58%` vs. `72%` (Simple Set), Task Success `0.74` vs. `0.72`, Set Size `1.72` vs. `2.04` |
| 3b | **SConU** (Wang et al., ACL 2025) | <https://arxiv.org/abs/2504.14154> | <https://github.com/Zhiyuan-GG/SConU> | Table 2 (MMLU-Pro Health, Qwen-2-7B-Instruct, 100 trials): EMR strictly $\le \alpha$ across all $\alpha \in [0.1, 0.9]$ (`0.0938` at $\alpha=0.1$, `0.3957` at $\alpha=0.4$) vs. ConU violations (`0.1019`, `0.4035`) |
| Ref | **CASE / When Tools Hurt LLM Reasoning** (Zhao et al., Findings of EMNLP 2026) | <https://arxiv.org/abs/2508.15754> | Links via arXiv / OpenReview | State-dependent belief revision & *misallocated revision authority* diagnostic |
