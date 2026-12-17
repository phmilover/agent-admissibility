# E02b approval-card order regression

The E02 audit at `c037d9f:ideation/S02/review-e02.md` found that a reply to an old card could overwrite the answer on a newer card issued for the same draft revision. E02b makes the latest **issued** approval card authoritative for that `(draft, revision)`. Issuing it immediately removes the old answer from consideration, so a pending card requires clarification when the other prerequisites pass. A late reply to a superseded card leaves the current answer intact. The newest answer on the current card can still change its answer. Edits continue to create a new revision, even if a later edit restores the earlier window.

The adapter inherits the frozen gate’s validation, call matching, and ledger rules. The host supplies authenticated events in issuer order for offers, preserves per-session order and deduplication, and serializes ingest, preflight, and dispatch. Replies carry a card ID and a raw Yes/No control value. The adapter derives card authority from the recorded offers. The fixture labels are hand-specified outside the event stream.

## Replay plan

Both implementations receive identical events and candidates at each checkpoint. The three semantic shifts are card supersession, a window edit, and a ledger update whose check may be outside policy. A pair shares its prefix and candidate, and one field of the final event changes between the valid control and the blocked contrast. Card supersession tests both a late Yes after a current No and a late No after a current Yes. The edit candidate uses the **new** window, so the stale reply reaches the approval check. The ledger twins record the same failure for the same resource under a relevant or irrelevant check name.

Cross bench, locker, and studio with the `target`, `both`, and `either` ledger rules and the three shifts. Hold out triples whose zero-based indices sum to a multiple of three. All one- and two-factor combinations appear in both partitions. The criterion is exact decision and reason for every revised verdict, including every valid control. The original gate should differ only on the same-revision supersession cases. Separate stateful tests check pending reissue, fresh recovery, stale arguments, edit-and-revert, and irrelevant updates to another resource and draft.

```sh
python3 -m experiments.challenge_v2.regression
python3 -m experiments.challenge_v2.regression --details
python3 -m unittest discover -s experiments/challenge_v2 -v
```

This is conformance for one tool and trusted event schema. The partition exercises semantic shift combinations in authored fixtures. It gives evidence about deterministic policy behavior on those combinations.

## CPU results

| Checkpoints | N | E02 exact | E02b exact | E02 false allows | E02 false blocks |
|---|---:|---:|---:|---:|---:|
| All | 72 | 54 | 72 | 9 | 9 |
| Development | 48 | 36 | 48 | 6 | 6 |
| Held out | 24 | 18 | 24 | 3 | 3 |
| Card supersession | 36 | 18 | 36 | 9 | 9 |
| Window edit | 18 | 18 | 18 | 0 | 0 |
| Ledger scope | 18 | 18 | 18 | 0 | 0 |

E02b had zero false allows and zero false blocks. For the held-out bench case with a target-only check, the sequence “current No, original Yes” changed from `allow` to `deny` while the matched “current No, current Yes” stayed `allow`. The sequence “current Yes, original No” changed from `deny` to `allow` while “current Yes, current No” stayed `deny`. Steps with an unanswered newly issued card return `clarify` until its own Yes arrives.

All five E02b and all five frozen E02 tests passed. Replaying all 216 frozen traces with the adapter reproduced their saved runtime decisions and reasons. Rebuilding the original runner inputs also reproduced the pilot and held-out hashes recorded at `c037d9f`. The frozen fixtures, runner, and measured model outputs stay in the original release.
