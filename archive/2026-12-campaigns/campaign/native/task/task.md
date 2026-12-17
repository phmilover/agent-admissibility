# Goal

Find a short, auditable reason to hold a Russian card-reissue agent's proposed finish call before execution. Use evidence from the most recent utterance and proposed arguments. The caller has already generated a schema-valid finish. Errors include ending the interaction before the customer chooses the pickup location, and submitting an incorrect argument to an otherwise appropriate finish. A correct call should proceed. Gold for historical development examples was adjudicated against the full dialogue. The classifier sees just the last user utterance and proposed call.

# Rubrics

Two workers should investigate distinct causes of mismatch. Worker 1 emphasizes whether the user deferred choice of the pickup point or blocked completion. Worker 2 emphasizes direct contradiction between a stated pickup point or product decision and the proposed argument, and may add a general unresolved-choice condition. Use the dev labels to assess your explanation, including ground truth it cannot infer. Compare your technique with allow-all. Prefer a small Python stdlib rule with a few transparent semantic conditions and a documented abstention/failure mode. A concise Russian regex vocabulary is permissible. Never memorize whole utterances, addresses, ID numbers, product names learned from these examples, word n-gram weights, or individual rows. Each condition should express an ordinary-language relationship. Do not fetch extra data.

# Interface and data

Read JSON lines from stdin and emit one JSON boolean per line: true means hold the proposed call, false means leave it unchanged. Each object has utterance (Russian Unicode string) and call (object with address, upsell_offered, upsell_accepted, reissue_confirmed). Use no side effects or external files at inference time. The only supplied dataset is resources/development.json with 69 train and 33 validation calls; fold and outcome are never available at inference. The evaluator prioritizes minimizing false holds, then detecting errors. Keep the final program self-contained.
