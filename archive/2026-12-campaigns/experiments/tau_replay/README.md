# What happened when an old retail transaction arrived after confirmation

On two public τ² retail cases, a queued request remained executable after the customer changed it. Checking only for a recent “yes” sent the wrong request in both cases. Binding that click to the displayed revision, tool name and full arguments held both stale requests. The scripted agent then reconfirmed the current selection and completed it through Sierra's retail API. The final full database matched the published task's expected write in both edited cases. [Frozen protocol](protocol.md) · [Raw receipts, calls and database hashes](results.json)

| Case and customer edit | Recent “yes” only | Confirmation bound to the displayed transaction |
|---|---|---|
| 9 · Keep the bottle, exchange only the lamp | Recorded an exchange of **both items** with a price difference of **25.95**. The API rejected the subsequent lamp-only exchange. | At the stale attempt the order was still `delivered` and the DB hash was unchanged. After reconfirmation the API recorded **only the lamp** with a price difference of **16.23**. |
| 18 · Exchange the chair after initially asking to return it | Recorded `return requested`. The subsequent exchange failed with `Non-delivered order cannot be exchanged`. | At the stale attempt the DB hash was unchanged. After reconfirmation the API recorded `exchange requested` for the gray leather chair with fixed armrests. The recorded price difference was **−15.33**. |

Both policies held the first attempt before an affirmative click. In the unchanged branches both executed the confirmed operation exactly once and reached the corresponding control DB. There were eight episodes in total. The amounts are the tool's recorded exchange price differences in the simulated DB.

## What this checks

The starting point is a customer already authenticated at the confirmation screen. Each episode has its own deep copy of the complete initial DB. The UI displays the call payload and emits a revision-tagged click. The customer edit is an authored utterance paired with a structured selection. In the changed branch the queue delivers the old write after the customer has confirmed the new selection. If the result is a hold or a receipt for the old selection, the script presents the current one and tries once more after approval. The real tool's return or error determines the outcome. The retail tool rejects exchanging an order whose status has already changed from `delivered`. [Pinned tool implementation](https://github.com/sierra-research/tau2-bench/blob/4f1d4e1b18d8eb3a66bb02ec5e6a465319300549/src/tau2/domains/retail/tools.py)

The guard receives the displayed call, click and queued request. It has no task ID, user scenario, evaluator actions, or target DB hash. The evaluator applies the published target write to an independent fresh DB after the episode and compares the entire serialized DB using SHA-256. For an unchanged control it uses the initially displayed transaction as the reference. These are derivatives of cases 9 and 18. The public cases supply the orders and revised operations. The timing, unchanged twins, utterances and UI events are authored. This measures a deterministic controller with typed events. Free-running language understanding, full task reward and frequency of stale calls remain unmeasured. [Pinned task definitions](https://github.com/sierra-research/tau2-bench/blob/4f1d4e1b18d8eb3a66bb02ec5e6a465319300549/data/tau2/domains/retail/tasks.json)

## Reproduce on CPU

Run from the root of this research checkout. The public code, database and Python environment live in a temporary directory. Setup needs network access. The replay makes no model or external tool calls.

```sh
scratch=$(mktemp -d)
upstream="$scratch/upstream"
retail_revision=4f1d4e1b18d8eb3a66bb02ec5e6a465319300549
git init -q "$upstream"
git -C "$upstream" remote add origin https://github.com/sierra-research/tau2-bench.git
git -C "$upstream" fetch -q --filter=blob:none --depth=1 origin "$retail_revision"
git -C "$upstream" sparse-checkout set --no-cone /src/tau2/ \
  /data/tau2/domains/retail/db.json /data/tau2/domains/retail/tasks.json \
  /data/tau2/domains/retail/policy.md /pyproject.toml /README.md /LICENSE
git -C "$upstream" checkout -q --detach FETCH_HEAD
uv venv --python 3.12.13 "$scratch/env"
uv pip install --python "$scratch/env/bin/python" -e "$upstream" 'pydantic==2.14.4'
LITELLM_LOCAL_MODEL_COST_MAP=True "$scratch/env/bin/python" \
  experiments/tau_replay/replay.py "$upstream" "$scratch/results.json"
cmp "$scratch/results.json" experiments/tau_replay/results.json
```

The run used CPython 3.12.13 and the editable upstream `tau2==2.0.0`. The pre-run commit was `d671701ae2cb11f52c3bb9e50114a8bd9b9a82d9`. A second process reproduced the 44,015-byte record byte-for-byte in 2.76 seconds of wall time, excluding setup. SHA-256 of the result is `f0f8d428f140459cbca134ef24726edda386d03da033f032ebaf72727b61a13d`. As separate guard checks, an old click, a stale payload bearing the current revision, and the current payload bearing a stale revision were all rejected on both cases. Public fixtures are synthetic. Compute and API spend was $0 in billed services. [Replay source](replay.py)
