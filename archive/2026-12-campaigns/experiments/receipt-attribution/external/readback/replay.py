"""Read each archived cancellation result in a fresh retail state using the pinned getter."""
from collections import Counter
import inspect
import json
from pathlib import Path
from tau2.domains.retail.data_model import Order, RetailDB
from tau2.domains.retail.tools import RetailTools
from audit import ARCHIVE, HERE, SOURCES, sha256

assert sha256(Path(inspect.getsourcefile(RetailTools)).read_bytes()).hexdigest() == "7063727dfcaa428d2b78745ed025210312f080506c3d24a7059383945e50613f"
counts = {}
for label, (filename, expected) in SOURCES.items():
    raw = (ARCHIVE / filename).read_bytes()
    assert sha256(raw).hexdigest() == expected
    count = Counter()
    for sim in json.loads(raw)["simulations"]:
        requests = {}
        for msg in sim["messages"]:
            for call in msg.get("tool_calls") or []:
                if msg["role"] == "assistant" and call["name"] == "cancel_pending_order":
                    requests[call["id"]] = call["arguments"]["order_id"]
            if msg["role"] != "tool" or msg["id"] not in requests or msg["error"]:
                continue
            order_id = requests[msg["id"]]
            original = json.loads(msg["content"])
            order = Order.model_validate(original)
            assert order.status == "cancelled" and order.order_id == order_id
            tools = RetailTools(RetailDB(orders={order_id: order}, products={}, users={}))
            read = tools.get_order_details(order_id).model_dump(mode="json")
            count["pairs"] += 1
            count["identical_fields_and_values"] += read == original
            assert read == original
    counts[label] = count
(HERE / "replay-metrics.json").write_text(json.dumps(counts, indent=2) + "\n")
print(counts)
