"""Run the original direct reader and transport unchanged on the complementary cells."""
from importlib.util import spec_from_file_location,module_from_spec
from pathlib import Path
import sys
import tempfile
HERE=Path(__file__).resolve().parent
spec=spec_from_file_location("direct_followup",HERE.parent/"run.py")
direct=module_from_spec(spec);spec.loader.exec_module(direct)
direct.H=HERE
if __name__=="__main__":
    if sys.argv[1]=="--smoke":
        with tempfile.TemporaryDirectory() as work:
            result=direct.run(Path(work),lambda endpoint,req:{"choices":[{"message":{"content":"Проверка."},"finish_reason":"stop"}]})
            assert result["count"]==60
            print("60 offline predictions")
    else:
        print(direct.run(Path(sys.argv[1])))
