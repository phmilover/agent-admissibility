"""Use identical full and isolated-early reader rubrics, adjudication and no tool events."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from hashlib import sha256
import json,random,sys,importlib.util
H=Path(__file__).parent
def run():
    data=H/'blind.jsonl'
    assert sha256(data.read_bytes()).hexdigest()=='18441777dcbbbf9a4d89188a1d2a1f4ab9dcdc00f6e7a31bcbc4d99d7ef477db'
    archive=Path(sys.argv[1]);full=list(map(json.loads,data.read_text().splitlines()))
    assert len(full)==28
    jobs=[]
    for kind in ['full','early']:
        path=H.parent/'natcs/followup'/('early/read.py' if kind=='early' else 'read.py')
        spec=importlib.util.spec_from_file_location(kind,path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        rows=[]
        for r in full:
            assert len(r['turns'])==3
            if kind=='early': rows.append(dict(id=r['id'],turns=r['turns'][:1]))
            else:rows.append(dict(**r,early_turn=r['turns'][0]['turn'],final_customer=r['turns'][-1]['turn']))
        out=archive/kind;out.mkdir(exist_ok=True,parents=True)
        for model,seed in [('gpt-6.2-sol',413),('gpt-6.2-astra',761)]:
            rr=rows.copy();random.Random(seed).shuffle(rr)
            jobs.extend((mod.run,(model,i//3,rr[i:i+3],out)) for i in range(0,len(rr),3))
    random.Random(570).shuffle(jobs)
    with ThreadPoolExecutor(12) as pool:list(pool.map(lambda j:j[0](j[1]),jobs))
if __name__=='__main__':run()
