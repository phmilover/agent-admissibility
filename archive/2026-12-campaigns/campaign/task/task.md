# Goal

Transfer pragmatic interpretation methods to multi-turn tool decisions. The first replay task tests whether contrasting signed output-logit margins across equivalent label encodings distinguishes evidence about the proposed action from label preference. This is a feasibility study on booking confirmations. The final business question is whether an agent can correct a stale action while retaining valid actions on new scenarios.

# Rubrics

Maximize the fraction of complete pairs with both actions classified correctly. Record false holds and false allows separately, extra forward passes per call, and how the signal could be surfaced before tool execution. Compare the direct-call incumbent with a symmetric order-averaged margin and an instruction that asks about individual arguments. Provide an ablation, a counterexample and the primary source for each interpretation. An effect on these previously exposed twelve pairs is exploratory. Confirmation requires fresh dialogues with unseen rule/object/update combinations, locked decision parameters, independent scoring, and a comparison with the same model without the signal.

# Interface

A candidate reads a JSON list of anonymous dictionaries from stdin and writes a JSON list of booleans. True permits the pending call. Positive margins favor permission. Each dictionary contains the text, call and slots margins under normal and reversed answer-token mappings. Use a single transparent rule across all rows. Keep methods invariant to row permutation. Exclude lookup tables, access to the evaluator and use of row position or stored labels. The six margins were collected by Qwen2.5-1.5B-Instruct at a known GPU revision recorded in resources/pilot-margins.json. Two prompt encodings cost two forward passes in deployment. Replications of this replay only change row order.

# Literature anchor and evidence standard

The abstract of [Zheng et al., Large Language Models Are Not Robust Multiple Choice Selectors](https://arxiv.org/abs/2309.03882) describes option-ID selection bias and a label-free debiasing method. We transfer the diagnostic prediction about dependence on arbitrary IDs. Averaging signed margins on the same pair of branches is our adaptation. Include a distinct outcome for a readable but operationally unhelpful signal. To recommend intervention in business, quantify harmed valid calls and rescued invalid calls on unseen rule combinations and measure actual extra inference time.
