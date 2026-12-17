"""One fixed prompt substitution; all weights and other settings are frozen."""
import importlib.util
import os
from pathlib import Path
src=Path(os.environ.get("GROUNDING_INFER",Path(__file__).resolve().parents[1]/"context-grounding/infer.py"))
spec=importlib.util.spec_from_file_location("grounding",src)
grounding=importlib.util.module_from_spec(spec)
spec.loader.exec_module(grounding)
old="Use the latest correction."
assert grounding.SYSTEM.count(old)==1
grounding.SYSTEM=grounding.SYSTEM.replace(old,"Use the latest applicable information, including confirmations and corrections.")
grounding.main()
