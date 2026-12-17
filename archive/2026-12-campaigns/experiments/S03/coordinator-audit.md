# Independent replay of S03 counts

The validation set contains 60 pair IDs from six domains in 36 domain–perturbation combinations. Every key has exactly two arms. All 60 pairs share prefix through the confirmation question, proposed call, and policy constraints. Each differs in its last reply. Methods receive both the turn list and the explicit reply field; wrappers should avoid accidentally including the last turn twice.

For the first small-model calibration pilot I joined each submitted decision to the validation key by arm ID, then grouped correctness by pair ID independently of the author's scorer. For the reference A/B allow-first coding I obtained 32 fully correct pairs, 28 stale calls allowed and zero valid calls held. For the eight-coding averaged decision I obtained 34 fully correct pairs, 26 stale calls allowed and zero valid calls held. Both use the same 60 valid and 60 stale arms. The latter requires eight model forwards per case. Alternative codings span materially different operating points; the two-pair difference alone does not justify a deployment. Source artifacts are in experiments/s03_calibration/s03_predictions, raw_AB_allow_first.jsonl and cancel_all8.jsonl.

**Preregistered primary comparison.** The protocol specifies the two-forward A/B token-permutation mean as the primary intervention, and the eight-forward mean as a diagnostic. At the fixed zero threshold, the primary achieved 25/60 fully correct pairs, 35 stale calls allowed and zero valid calls held. Against the standard coding (32/60, 28, 0), it missed seven additional stale calls. The eight-forward variant's small gain does not rescue the primary hypothesis.

## Replication independence before unblinding

Exact question/reply joins between the public replica and the runtime track identify 17 matches to its 300-case screening file and seven distinct matches to its 200-case internal replication. No question/reply match occurred with its 240-case fitting or 160-case calibration sets. The masks in replica-overlap.json contain 24 distinct replica arm IDs. Exclude these from independent replication of methods selected using those screening datasets. Audit other tracks separately. This audit used only observable dialogue text.

## Initial validation-track screening

The validation track generated prediction files for 35 interventions and eight controls on four suites. At the frozen operating points on 1,565 SGD test cases, none of the 35 simultaneously equalled or improved both error counts of the existing E03b combined guard with at least one strict improvement (3 false allows, 11 false holds). Against that incumbent, the adapted dense retriever changes 22/33 errors to 16/33 on the 52 older synthetic pairs, but 3/11 to 3/55 on SGD. The conformal risk control operating point changes 23/28 to 19/26 on the author's own 60-pair suite but 3/11 to 34/4 on SGD. Counts are false allows/false holds. These are exploratory cross-suite comparisons. They exemplify why a gain over a weak relational classifier cannot establish superiority over the existing pipeline.

## Ticket-booking sensitivity

Taskmaster-3 routing inputs include 384 selected dialogues. Independent blinded adjudication by validation-dove reviewed a stratified sample of 55 and identified four clear false-hold reference labels and one ambiguous case. Fixing those four labels gives 100 stale and 284 admissible calls. The cost-sensitive cascade produces 2 false allows and 1 false hold; the incumbent E03b produces 4 and 9. The equal-weight ensemble produces 1 and 7; a simple text rule produces 3 and 2. On the stricter 363-case API slice (100/263), the cascade gives 2 and 1, equal weights 1 and 3, E03b 4 and 9. Some model rankings change with these four labels. Natural-language assent was part of the selection rule, and the sample is restricted to ticketing. None of the ten routing algorithms passed its full preregistered promotion gate. [Label audit](../../ideation/S03/validation/cross_review_routing.md) and [router results](../s03_routing/results/report.md).

## Post-clarification outcome

On the corrected 32-episode executable reserve suite, user-act augmentation preserved the expected database state in 17/32 versus 12/32 for the same unaugmented model. It permitted 11/16 clean calls immediately versus 7/16. The KnowNo-style gate cut stale or invalid writes from 16/16 to 4/16 against its own permissive comparator. The shared downstream repair path declined every clarified editable case reaching it, so neither result establishes automatic repair of changed arguments. [Original run and acceptance criteria](../s03_replica/reserve_recovery/REPORT.md).

## Two pre-unblinding versions of S03-005

The independently sealed digest for the first 258 predictions matches [the restored original file](S03-005-first-freeze.jsonl) byte for byte (14,964 bytes; all 258 hold). All 46 other submitted files match their first digests directly. In the first wrapper the generated JSON lost its prefetched field name. The author corrected its reconstruction before the external labels were revealed, changing two holds to allows. Use the first file for primary blind accounting and the corrected implementation at 95ffc51 only as sensitivity. The original hash is independently reproducible from the arm IDs, decision hold and score −1.5.
