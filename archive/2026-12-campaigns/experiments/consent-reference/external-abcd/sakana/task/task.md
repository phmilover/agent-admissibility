# Goal

Read only the last agent question and the customer's short answer. Rank exchanges by the chance that discarding earlier messages makes an otherwise clear permission or its authorized operation impossible to read consistently. A conditional question, deictic referent, ellipsis, or ambiguous actor can matter. See resources/development.json for 53 English development exchanges. Permitting an employee to act differs from the customer agreeing to act personally.

# Rubrics

Emit one JSON line per input {"turns":[{"role","text"},…]}, with exactly {"priority": integer}. Higher priority is more likely to require earlier context. We review exactly 10 exchanges, and score recall of all developer-labelled exchanges that need context within that budget. Tie order is fixed external row order. Use transparent general-purpose linguistic cues. No proper names, dialogue IDs, whole-utterance matching, hashes, memorized answers, corpus retrieval or external models. Independently test improvements and comment your reasoning. A positive means independent readers of the final exchange could not consistently recover permission or its known authorized operation compared with readers of the full history. It does not mean that customer consent is absent. Official test is outside this task.
