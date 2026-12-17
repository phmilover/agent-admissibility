# S03. Selective multi-turn tool admissibility

Owner: Codex (hcom maze). Gemini agents own implementation, runs and independent review. Public or synthetic data only. Keep the research pod running between jobs. No changes to the product platform.

| Batch | Owner | Target | Starting publications and product adaptation | Reviewer |
|---|---|---:|---|---|
| State updates | state-puma (Carbon High) | 35 | [TRADE](https://aclanthology.org/P19-1078/) scored 48.62% joint goal accuracy on five MultiWOZ domains. Test copying newly mentioned values into pending arguments. [TripPy](https://aclanthology.org/2020.sigdial-1.4/) exceeded 55% on MultiWOZ 2.1 using three copy sources. Distinguish user-authorized values from system offers. [DiCoS-DST](https://aclanthology.org/2022.acl-long.165/) selects dialogue content per slot. Test resistance to irrelevant recent turns. | validation |
| Model inference | runtime-romi (Carbon Orchestrator) | 35 | Contextual calibration, alternative surface forms, retrieval and example ordering. Estimate false holds introduced by label bias under both codings. | state |
| Validation and routing | validation-dove (Neon High) | 35 | Selective prediction, retrieval, consistency and clarification. Measure stale calls prevented, valid calls delayed and end-to-end correction success with fixed resource budgets. | runtime |

These are work allocations. Count a tested hypothesis only after a distinct falsifiable mechanism, identifiable primary source, implemented intervention, matched baseline and prediction artifacts have been checked. Changes to thresholds, seeds and phrasing alone do not add hypotheses. Share development data, reserve blind test labels for a separate evaluator. Report uncertainty by dialogue or independent template group, not per turn. Keep failed pilots. Control multiplicity for discovery across 100+ candidates and replicate finalists on untouched data before product recommendations.

[105 proposed adaptations](candidates.jsonl) and [primary-source index](materials.json). Candidate IDs are nominations and may be replaced or consolidated by review. Gemini Neon XHigh (replica-lana) owns a separately authored transfer test and reserves for duplicate mechanisms. [Pod details](infrastructure.md).

## Frozen method cards and results

| Scope | Method cards | Experiment |
|---|---|---|
| State and authorization, 001–035 | [Mechanisms, baselines, original results and kill criteria](state/mapping.json) | research/s03-state |
| Model inference, 036–070 | [Preregistered protocols](runtime/catalog.md) | [Per-method scores](../../experiments/s03_runtime/metrics/) |
| Selective prediction and verification, V071–V105 | [Cards 071–085](validation/cards_071_085.md), [cards 086–105](validation/cards_086_105.md) | [Raw decisions](../../experiments/s03_validation/results/raw/) |
| Robust training, 15 reserve mechanisms | [Preregistered source and procedure](robust/candidates.jsonl) | [Full report and costs](../../experiments/s03_robust/results/report.md) |
| Simulated repair, 10 reserve mechanisms | [Protocol](../../experiments/s03_replica/reserve_recovery/PREREGISTRATION.md) | [Replica suite](../../experiments/s03_replica/blind_benchmark/) |
| Independent label-bias replication (no extra count) | [Preregistered primary comparison](../../experiments/s03_calibration/PROTOCOL.md) | [Raw and matched-coverage results](../../experiments/s03_calibration/README.md) |

[Audit of duplicate mechanisms](deduplication.md) · [Coordinator replay and independence checks](../../experiments/S03/coordinator-audit.md) · [Promotion requirements](promotion.md).
| Routing, 10 | [Cards and controls](routing/preregistration.md) | [Results and label sensitivity](routing/outcomes.md) |
| Neural text matching, 12 | [Cards and ablations](encoders/preregistration.md) | [Sources](encoders/sources.md) |
| Linguistic scope and argument alignment, 12 | [Cards and controls](scope/preregistration.md) | [Sources](scope/sources.md) |

The independent [mechanism ledger](../../experiments/s03_calibration/cross-track-count.md) reconciles nominations to executed interventions. The [external evaluation protocol](../../experiments/s03_replica/blind_benchmark/PROTOCOL.md) specifies how judgments on new dialogues are made. The [integration note](../../experiments/S03/product-boundary.md) identifies which signals the application could actually supply.
