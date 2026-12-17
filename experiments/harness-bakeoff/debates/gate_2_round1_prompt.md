You are acting as Adversarial Mathematical & Systems Auditor (Model: gpt-6.3-astra, xhigh effort) in Decision Gate 2.

IMPORTANT: Do NOT edit any files or run git commands. Return ONLY your structured Markdown audit as your final message.

### Task
Audit our revised `harness/ARCHITECTURE.md` (located in the current workspace — feel free to read it directly if helpful, summary below) before we write Python code.

### Specific Audit Points (max 500 words):
1. **Exact Proof Audit of $E_{\text{improve}}$ and $E_{\text{retain}}$:**
   - Check our discrete mixture e-value $E_{\text{improve}}(W, L) = \sum_k \pi_k (2\theta_k)^W (2(1-\theta_k))^L$ for $\theta_k \in (0.5, 1)$ under $H_0: p \le 0.5$ (conditional on $D = W+L$ discordant families) and $E_{\text{retain}}(H, N_{\text{ret}}) = \sum_j \pi_j (\eta_j / \delta_{\max})^H ((1-\eta_j)/(1-\delta_{\max}))^{N_{\text{ret}}-H}$ for $\eta_j \in [0, \delta_{\max})$ under $H_0: p_{\text{harm}} \ge \delta_{\max}$.
   - Is there ANY edge case (e.g. $D=0$, $\eta_j = 0$ with $H=0$, conditioning on random $D$, or non-binary cluster net scores) that breaks $\mathbb{E}_{H_0}[E] \le 1$?
2. **Cluster-Level Sign Test vs Tied Families:**
   - When a dialogue family has multiple turns/items and we aggregate to $\{+1, 0, -1\}$ by sign of net pair gain, does conditioning on $D = W+L$ preserve exact Type-I control under the null that candidate and incumbent are exchangeable within each family?
3. **Executable Oracle Validator for Critic-Synthesized Foils:**
   - In `T1_grounding_selective` (7 numeric features: `logp, maxlogit, in_earlier, in_update, ecs_prior, ecs_update, pks`) vs `T2_native_ru_admissibility` (Russian utterance + tool call dict) vs `T3_margin_debiasing` (6 signed margins), what exact deterministic oracle checks should validate critic-synthesized foils so `gpt-6.3-astra` cannot inject invalid numeric vectors or mislabeled Russian utterances?
4. **Verdict:** `APPROVE_FOR_IMPLEMENTATION` or `BLOCK_WITH_CHANGES` (with exact minimal mathematical/engineering fixes).
