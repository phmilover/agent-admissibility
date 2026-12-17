# Goal

Track two distinct quantities stated by a Russian-speaking customer. Income is the customer's income and amount is the requested sum. Both use the same currency. For each, return its current numeric value in rubles and the absolute one-based index of the customer's supporting turn. An explicit correction may change one field without replacing the other. The employee or a repeated quantity in an unrelated context is not itself a customer source.

# Rubrics

For each stdin JSON line {messages:[{role,content},...]}, output exactly {income:{value:int or null,turn:int or null},amount:{value:int or null,turn:int or null}}. Use the latest customer source establishing or explicitly confirming each active number. Preserve field roles through reversed mention order, swapped numeric assignments, separate corrections, and unrelated later turns. Primary evaluation is strict correctness of both values and both supporting turns together. Compare against assigning the first two reported money values by position. Implement a transparent deterministic program; no enumeration of example IDs, monetary values, complete phrasings, or fixed absolute turns. Development examples in resources/development.json include visible turns and both targets. Return no decisions about a person's financial status or suitability.
