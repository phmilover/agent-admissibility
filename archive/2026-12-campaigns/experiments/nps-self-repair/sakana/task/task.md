# Goal

Read the Russian NPS conversation. Return the final rating actually endorsed by the customer and the ordinal occurrence of the rating mention supporting it among the CUSTOMER'S rating mentions. For a single rating the occurrence is one. When the customer mentions a second number they may be correcting the previous judgement, or mentioning a hypothetical or rejected alternative while keeping the original. The statement of the reason may occur in another turn.

# Rubrics

For each stdin JSON line {"messages":[{"role","content"},...]}, output exactly {"rating": integer 0 through 10, "mention": integer 1 or 2}. Source occurrence counts only the customer's rating mentions over the visible conversation, not the employee's scale descriptions or absolute dialogue turns. Primary evaluation is joint exact correctness on 72 unique development dialogues. Two independent workers implement transparent rules and validate changes to the first-mention incumbent. Pay attention to repair markers, hypothetical or rejected alternatives, and scope. No whole-sentence lists, family or dialogue IDs, invariant digits/order combinations, absolute turn indexes, lookup tables, external services or retrieval. Development data are resources/development.json. Unseen families and two separate modes will be evaluated externally.
