"""One synthetic tool invocation against the pinned local Bitmanager template."""
import json
import os
from pathlib import Path
import subprocess

PIN = "21e6de6be58c4aac9f5a2f6143f48958325c90df"
for name in ("GUARD_LLM_MODEL", "AGENT_LLM_MODEL", "GUARD_API_KEY", "LITELLM_MASTER_KEY", "OPENAI_API_KEY"):
    os.environ[name] = "offline"
os.environ.update(GUARD_BASE_URL="http://127.0.0.1:1", LITELLM_BASE_URL="http://127.0.0.1:1/v1",
                  LANGSMITH_TRACING="false", GUARDS_MODE="enforce")

from agent.content import resolve_node
from agent.engines import informer

source = Path(informer.__file__).resolve()
assert subprocess.check_output(["git", "-C", str(source.parent), "rev-parse", "HEAD"], text=True).strip() == PIN
node = resolve_node("informer", prompt=informer.PROMPT, policy=informer.POLICY, tools=[informer.finish])
assert node.prompt == informer.PROMPT
args = dict(delivered=True, reaction="Я ничего не расслышал", next_step="повторить уведомление")
cmd = node.tools[0].invoke(dict(type="tool_call", name="finish", id="synthetic", args=args))
record = dict(cmd.update)
record["messages"] = [dict(type=m.type, tool_call_id=m.tool_call_id, content=m.content) for m in record["messages"]]
assert record["done"] is True and record["outcome"] == "delivered" and args["reaction"] in record["result"]
print(json.dumps(dict(platform=PIN, args=args, update=record), ensure_ascii=False, indent=2))
