"""Export the real qualification prompt and prove which arguments reach the local note."""
import json
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "payment-commitment"))
from contract import REV, convert_to_openai_tool, resolve_node
from agent.engines import lead_qualify


def qualification_node():
    source = Path(lead_qualify.__file__).resolve()
    actual = subprocess.check_output(["git", "-C", str(source.parent), "rev-parse", "HEAD"], text=True).strip()
    if actual != REV:
        raise ValueError(f"Unexpected platform revision {actual}")
    return resolve_node("lead_qualify", prompt=lead_qualify.PROMPT, policy=lead_qualify.POLICY,
                        tools=[lead_qualify.finish])


def main():
    node = qualification_node()
    [tool] = node.tools
    result = dict(platform=REV, module_sha256=sha256(Path(lead_qualify.__file__).read_bytes()).hexdigest(),
                  system=node.prompt, tool=convert_to_openai_tool(tool))
    (HERE / "contract.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    examples = []
    for income, amount in [("120000", "90000"), ("90000","120000")]:
        args = dict(product="Учебный пример", purpose="покупка", income=income, amount=amount,
                    term="12 месяцев", next_step="звонок", qualified=False)
        update = tool.invoke(dict(type="tool_call", id="synthetic", name=tool.name, args=args)).update
        assert update["done"] and f"сумма {amount}" in update["result"] and f"доход {income}" in update["result"]
        examples.append(dict(args=args, note=update["result"], outcome=update["outcome"]))
    (HERE / "handler-examples.json").write_text(json.dumps(examples, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
