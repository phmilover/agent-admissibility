"""Use the same bounded actor and raw-public recorder on the frozen 256 inputs."""
import argparse
import asyncio
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("date_graph_runner",HERE.parent/"model/run.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
archive = Path.home()/"bm-work/sites/admissibility-date-wording-20261203"
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("step", choices=("smoke","measure"))
    args=parser.parse_args()
    asyncio.run(runner.run(args.step=="smoke",archive,HERE/"manifest.json",256))
