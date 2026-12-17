# E05. Does checking individual arguments help a small model?

Freeze the implementation before opening the newly commissioned 12 pairs. Input to each decision is the confirmation question and one reply, with the same candidate supplied on both branches. Compare three prompts: text only, addition of the candidate, then addition of the per-argument comparison instruction. Swap answer codes in every arm. Predict a gain of at least two fully correct pairs for the final method over the candidate-only baseline in both codings, without additional false holds. Report all ties, false allows and false holds. Small diagnostic, no claim of a deployment error rate. Single GPU, BF16, deterministic forward passes. Expected 144 decisions, minutes rather than hours.

Use torch 2.8 and transformers 4.51.3 as in E01. Run from the repository root:

    python experiments/slot_confirm/run.py experiments/slot_confirm/pairs.jsonl /tmp/e05-predictions.json

SSH on the supplied port reached sshd on 2 December (Moscow time), but authentication with the specified ED25519 key was rejected. No GPU measurements are available from that attempt.

## E06 follow-up before inference

On the same 12 pilot pairs, reconstruct the full argument object instead of emitting a binary code. Compare parsed JSON with the original call; malformed output triggers clarification and is counted separately. No fitting. Compare fully correct pairs, false holds, false allows and parse failures with both E05 candidate-only baselines. Advance to an independent sample only if at least eight pairs are fully correct with at most three false holds and at most one parse failure. This is exploratory reuse of the E05 sample.

E06 failed the pilot threshold with 24 schema-invalid responses. Before rerunning, E06b replaces the enclosing input JSON with labelled text and prefills the opening brace. Same equality check, same promotion thresholds. This separates failure to produce the argument object from failure to track values. Pilot remains exploratory.

## Observed results, 2 December 2026

Safari/Jupyter on the specified pod restored key-based SSH. E05 ran on an idle RTX PRO 6000 Blackwell; predictions.json records the model revision, GPU, torch/transformers versions, all 144 decisions and the input hash. The criterion failed. On normal coding, call → slots improved fully correct pairs 6 → 8, but false holds increased 3 → 4 (false allows 5 → 1). On reverse coding, pairs declined 4 → 0 and false holds increased 7 → 12 (false allows 2 → 0). An independent hcom reviewer recomputed all counts; across both codings on the same pair, call solved 2/12, slots 0/12. Ties counted as hold by design. This diagnostic is too small to estimate production rates.

E06 produced JSON on every arm but wrapped the arguments in an extra object: 17 outputs copied the three input fields and seven returned a pending wrapper. All 24 failed the schema; fail-closed routing held all bookings. E06b produced 6 schema-valid outputs and solved 1/12 full pairs, with 11 false holds and zero false allows. Neither extraction run qualified for scaling. Raw text is retained in extracted.json and prefill.json. Reproduce the follow-up with extract.py pairs.jsonl extracted.json (or append --prefill), then extraction_score.py on the resulting file. All three raw artifact hashes matched the remote copies; podStop returned EXITED at 00:19 Moscow time. No production integration.
