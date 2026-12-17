"""Run pre-specified output-margin controls against the same harness evaluator."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

task = Path(__file__).resolve().parents[1] / "task"
for prompt in ("text", "call", "slots"):
    for encoding in ("normal", "reversed", "average"):
        if encoding == "average":
            margin = f'x["{prompt}_normal"] + x["{prompt}_reversed"]'
        else:
            margin = f'x["{prompt}_{encoding}"]'
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            program = root / "program.py"
            program.write_text(f'import json, sys\nprint(json.dumps([({margin}) > 0 for x in json.load(sys.stdin)]))\n')
            subprocess.run([sys.executable, str(task / "evaluate.py"), "--program_path", str(program),
                            "--results_dir", str(root), "--num_replications", "2"], check=True)
            assert json.loads((root / "correct.json").read_text())["correct"]
            print(json.dumps({"prompt": prompt, "encoding": encoding,
                              **json.loads((root / "metrics.json").read_text())}))
