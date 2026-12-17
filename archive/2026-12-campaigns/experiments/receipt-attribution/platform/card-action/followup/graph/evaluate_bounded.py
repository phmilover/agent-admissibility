"""Reuse the frozen direct evaluator in an isolated output directory."""
import importlib.util
import shutil
import sys
import tempfile
from pathlib import Path
HERE=Path(__file__).resolve().parent
def run(out):
    spec=importlib.util.spec_from_file_location('paired_eval',HERE.parent/'evaluate.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    with tempfile.TemporaryDirectory() as tmp:
        target=Path(tmp)/'bounded';target.mkdir()
        (target/'key.jsonl').symlink_to(HERE.parent/'key.jsonl')
        (target/'judgments.jsonl').symlink_to(HERE/'bounded-judgments.jsonl')
        (target.parent/'cases.jsonl').symlink_to(HERE.parent.parent/'cases.jsonl')
        module.H=target;module.main(out)
        for name in ('cases.jsonl','metrics.json'):
            shutil.copyfile(target/name,HERE/('bounded-'+name))
if __name__=='__main__':run(Path(sys.argv[1]))
