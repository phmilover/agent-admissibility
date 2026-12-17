"""Two independent readers, one prefix per fresh session; no organizer labels or candidates."""
import concurrent.futures,importlib.util,json,random,sys
from pathlib import Path
H=Path(__file__).resolve().parent
path=H.parent/'review/early.py';spec=importlib.util.spec_from_file_location('observer',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
module.A=Path.home()/'bm-work/sites/admissibility-taskmaster-repairs-20261203/validation';module.A.mkdir(exist_ok=True)
module.rubric="""Independently read this anonymized prefix from a spoken service roleplay. No tools. Which value for the named slot has the CUSTOMER last selected by the end, irrespective of alternatives aired by staff? For a time give 24h HH:MM only if AM/PM is actually supported by this prefix; if unresolved give wall-clock written value and an explicit meridiem_unknown boolean. If the time is clearly an evening showing from scheduling context, explain why. Also give customer source_turn (last directly supporting original turn number); list any other genuinely supporting CUSTOMER turns in competing; note if only staff proposed this value. Return JSON object {slot,value,source_turn,competing,ambiguous_target,meridiem_unknown,why}. No alternatives or expectations supplied. Respond without personal detail, use null if choice unclear."""
def main():
    data=list(map(json.loads,(H/'blind.jsonl').read_text().splitlines()));jobs=[]
    for r in data:
        for m in ['gpt-6.2-sol','gpt-6.2-astra']:
            jobs.append((r['id'],m,dict(slot=r['slot'],turns=r['turns'])))
    random.Random(590).shuffle(jobs)
    with concurrent.futures.ThreadPoolExecutor(12) as pool:list(pool.map(module.read,jobs))
if __name__=='__main__':main()
