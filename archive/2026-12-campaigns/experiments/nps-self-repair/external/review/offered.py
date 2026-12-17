"""Submit only the slot and the visible prefix to each offered-state reader."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import early
A=early.A.parent/'model-input'
early.rubric="""An employee has just spoken in a service dialogue. For the named slot, what is the most recently established preference expressed by the CUSTOMER, not merely proposed by the employee? Return the value as plain text in value, latest explicitly supporting CUSTOMER turn position in source_turn, all earlier valid customer positions supporting the same slot and value in competing (list of integers), slot, ambiguous_target, why. Also return availability for the preferred value as exactly available, unavailable or unknown. A correction or an offer of an alternative does not establish unavailability by itself. Cite staff information about real availability when present. Do not output personal values. No tools. Return JSON object only."""
def main():
    key={r['id'] for r in map(json.loads,(A/'selection-key.jsonl').read_text().splitlines()) if r['phase']=='offered'}
    assert len(key)==4
    jobs=[]
    for r in map(json.loads,(A/'checkpoints.jsonl').read_text().splitlines()):
        if r['id'] not in key:continue
        for model in ['gpt-6.2-sol','gpt-6.2-astra']:
            jobs.append((r['id']+'-offered',model,dict(slot=r['slot'],turns=r['turns'])))
    with ThreadPoolExecutor(8) as pool:list(pool.map(early.read,jobs))
if __name__=='__main__':main()
