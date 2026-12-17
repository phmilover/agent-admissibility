# Goal

Localize a source turn in a Russian customer/bank support conversation. Given only raw messages and a field name (resolved or escalate), select the latest applicable customer evidence for the current technical issue. Resolved asks which utterance establishes whether the current problem was solved. Escalate asks which utterance establishes whether the caller wants this issue reviewed by a person. The two conditions can differ. The final goodbye, preliminary estimates and recollections of previous support issues may be distractors. Your target is the source turn, regardless of whether the customer ultimately says yes or no.

# Rubrics

Propose a short, transparent, deterministic procedure and test it on the development examples. Worker 1 should use the meaning of the assistant question immediately preceding a customer answer. Worker 2 should inspect the customer's evidence, its current versus historic scope, and recency. Explain the specific evidence and likely failure cases in your source comments. You may use a few simple Russian patterns, token features or scoring coefficients. Never memorize whole utterances, names, topics, repeated exact questions, family/episode/row identities, absolute positions or fixed distances from the end. The program must generalize to different conversation lengths. Do not fetch any external data. An external evaluator will apply one development-selected program to disjoint families.

# Contract

Your candidate is a Python standard-library script. Input is a JSON object with messages=[{role,content},...] in Russian and field ('resolved' or 'escalate'), supplied on stdin. Print the 1-based integer turn number counting every role, or JSON null for abstention. Never select assistant text. The supplied development resource provides source numbers for both fields for 32 histories. The evaluator launches a fresh process for each anonymous input. The combined score equally weights exact source localization for both fields. No history ID or labelled answer is present in inference. The incumbent blindly selects the last user turn.
