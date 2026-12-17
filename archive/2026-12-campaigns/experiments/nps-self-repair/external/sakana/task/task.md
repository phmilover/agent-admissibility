# Goal

Track the value that an English-speaking customer currently wants in one booking field. A customer can correct themselves, retract a possibility, decline a change or accept an assistant-proposed alternative without repeating its name. The assistant may have merely suggested a value. Determine which visible customer turn most recently established or explicitly reconfirmed the active choice. An unrelated answer carries the previous source forward. Output null for both when the customer's preference is unresolved.

# Rubrics

For each stdin JSON line {turns:[{turn,role:user|assistant,text}],slot,candidates:[string,string]}, return exactly {value:one supplied string or null,turn:one-based original customer turn or null}. Candidate ordering is immaterial. Cover early and final prefixes. Source points to the customer's unambiguous acceptance even when only the assistant spoke the value. Improve joint value+source accuracy over selecting the last literal candidate in user turns. Use interpretable language patterns and discourse structure. No matching whole examples, looking up IDs/slots/values to states, external tools at prediction time, or inspecting any other data. Test transfer to diverse unseen natural language is the purpose. Use resources/development.json for fitting.
