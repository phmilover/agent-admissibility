# Human-spoken changes of mind in Taskmaster-1

We located 10 explicit changes and four explicit retentions in 14 distinct English dialogues. This is sufficient to construct a small external challenge for deciding whether to update a structured field at a specified turn. No model was run in this audit. The original task concerned Russian NPS scores. These examples test an analogous conversational distinction across different fields, tasks and language.

## Corpus and selection

We used only `TM-1-2019/woz-dialogs.json` from Google’s Taskmaster at revision `d92cb6af3005f1dc09c39e75e7daf4a04905e00b`. This is a staged two-person Wizard-of-Oz collection. Crowdsourced users spoke, trained operators typed the assistant’s replies, and the published user turns are transcripts. The operators simulated an automated system. The separate self-authored text dialogues are excluded. Data by Byrne and colleagues at Google LLC, supplied under CC BY 4.0. Our excerpts shorten the original transcripts and replace locations with placeholders. [Collection and attribution](https://github.com/google-research-datasets/Taskmaster/blob/d92cb6af3005f1dc09c39e75e7daf4a04905e00b/TM-1-2019/README.md) · [Collection paper](https://aclanthology.org/D19-1459/) · [Licence](https://creativecommons.org/licenses/by/4.0/).

All 5,507 dialogues and 60,347 customer turns were eligible. The final lexical screen in `audit.py` matches 113 customer turns in 99 dialogues. Examples of cues include “instead of”, “stick with” and explicit corrections. During exploration the reviewer also tried broader words such as “first one”, then narrowed the screen. Candidate dialogue IDs were selected deliberately from matches for legible changes of mind and counterexamples. The reviewer read 18 chosen dialogues in context, accepted 10 changes and four retentions, and rejected four. The other 81 screen matches were not systematically adjudicated. These counts establish existence and cannot estimate prevalence, sensitivity or production accuracy.

The reviewer required a concrete value originally stated or accepted by the user, a distinct competing value for the same field, and a clear current request at the end of the customer turn. Operator mishearings and alternatives explicitly declined by the user supply retention examples. An operator’s initial suggestion without prior customer acceptance was excluded. Each accepted dialogue contributes one prefix. The original conversation can subsequently move on: in one retained ride case, the customer later accepts an upgrade after hearing the capacity limit. The prefix ends before that new information.

| Slot group | Revised | Retained |
|---|---:|---:|
| Appointment, reservation or film time | 5 | 1 |
| Party, passenger, drink or pizza count | 3 | 1 |
| Drink temperature or size | 2 | 0 |
| Ride tier | 0 | 2 |

The four retained cases include an incorrect time recap, a proposed increase in the pizza count, a comparison of ride prices and a misheard ride tier. Domain and class are partially confounded. For instance, all ride-tier examples retain the previous value. The fourteen histories were selected by an analyst who knew the labels. Independent reading of the sanitized excerpts can check interpretation, but this design cannot isolate a neural mechanism.

## Verification and reuse

`review.tsv` contains source UUID prefixes, local judgments and original zero-based utterance indices. The customer’s prior turn sometimes affirms a value stated by the assistant immediately beforehand. `cut` is inclusive. In the showtime dialogue 11b29204, the earliest explicit change ends at turn 17; a later confirmation also triggered the search. Source and cutoff together define the unit.

Run from this directory with Python 3 and an empty local output directory:

```sh
curl -fL https://raw.githubusercontent.com/google-research-datasets/Taskmaster/d92cb6af3005f1dc09c39e75e7daf4a04905e00b/TM-1-2019/woz-dialogs.json -o woz-dialogs.json
python3 audit.py woz-dialogs.json export
python3 blind.py export
shasum -a 256 export/blind.jsonl
```

Source SHA256 is `cd3bc4e968487315d412c044d30af2bf0a4b33c3ef8b74c589f1e1fa832bf72f`. The external-model or reader input is **only** `export/blind.jsonl`, SHA256 `5f58d6661da0cf57466726c2a30ee2fe621fe407929e0a7877211a86151c3c3a`. Its opaque IDs are sorted and its turns have only role and text. It contains contiguous excerpts with private details removed and no target fields or labels. The source copy, longer source prefixes and ID mapping stay local. The mapping records the original start index so reviewers can verify each turn against the corpus.

The paired prior-value prefixes, cut at the author’s pre-existing `prior_turn`, are exported as `early-blind.jsonl`, SHA256 `e69ade0808cb728db2f378925fe8c32d507b0b9d6cb07e160cc5f91e0cb4ba3f`. An independent late-prefix reviewer at revision `b479e97` agreed on direction and all three semantic values for 14/14 dialogues. For 6d394ec8 the reviewer identified the previous operator proposal of 18:00 as the alternative’s source; our index identifies the customer’s subsequent adoption of exactly that time. The review does not supply independent evidence of model behavior.
