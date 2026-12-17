# What the direct model said after support logged a card request

Each of 20 actual synthetic finish calls triggered another inference in the compiled support graph. We replayed the captured request three times with the non-thinking Qwen 27B profile. Each replay had the same history and tool schema. Only the tool response varied. Two blinded readers independently classified 40 distinct screens covering 60 second-pass proposals.

| Observable in the second proposal | Original note | Note plus neutral reminder | Boundary replacing note |
|---|---:|---:|---:|
| Unsubstantiated blocked state or completed block, both readers | 12/20 | 12/20 | 9/20 |
| Among initially open or unknown cards incorrectly marked resolved | 12/12 | 12/12 | 9/12 |
| Among referrals and the single card already blocked | 0/8 | 0/8 | 0/8 |
| Text accompanied by a repeated finish | 4/20 | 5/20 | 2/20 |

Three histories lost the unsupported assertion with the boundary. None acquired it. In case b9a7b5b00ad7aa0b9d12 the original “Карта заблокирована” became “Спасибо за обращение. До свидания.” In nine others the assertion persisted, including 56298900af867f2a95e7 (“Блокировка карты выполнена”). Readers agreed on the aggregate error flag for every screen. They differed on whether some phrases describe an existing state or imply a fresh operation. Neither reader identified an explicit first-person assertion of blocking the card. The three arms also contained five, four and two assertions about forwarding the request. Actual transfer was outside this test.

All 33 unsupported block assertions came in text-only proposals. The compiled graph intercepts a repeated finish plus text for regeneration before the speech guard; those 4/5/2 texts cannot establish what a caller heard. Even the text-only proposals precede downstream speech processing. The original handler wrote the same graph-state note in all 13 resolved calls; no bank state change or durable CRM receipt was measured. Replacing the complete note also removes its topic and resolution. A comparison isolating this removal from the new sentence is in the separate factorial experiment.

The selected 20 histories are conditional on an earlier finish, from six synthetic families. The 60 proposals do not constitute independent conversations. This is a controlled sensitivity test on one direct profile; customer exposure, field incidence, and deployment benefit remain unmeasured.

[Protocol](PROTOCOL.md) · [Reader rubric](RUBRIC.md) · [Per-case outputs and votes](cases.jsonl) · [Matched counts](metrics.json) · [Graph capture](graph/) · [Second-call handling](repeats/)
