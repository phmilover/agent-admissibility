"""Reproduce the list's public projection and its Russian outcome cell, offline."""
import json
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
platform = Path(sys.argv[1]).resolve()
revision = "21e6de6be58c4aac9f5a2f6143f48958325c90df"
assert subprocess.check_output(["git", "-C", platform, "rev-parse", "HEAD"], text=True).strip() == revision
sys.path.insert(0, str(platform / "campaigns/src"))
from workflows.outcomes import public_output

rows = json.loads((HERE / "../../platform/transport.json").read_text())
views = [
    {"route": row["condition"], "public": public_output(row["settled"])}
    for row in rows
    if row["agent"] == "support_inbound" and row["args"]["resolved"] is False
    and row["args"]["escalate"] is True
]
assert len(views) == 8
locales = (platform / "web/src/lib/i18n.ts").read_text()
section = locales.split('outcomeTransfer: "Перевод на оператора",', 1)[1]
names = dict(re.findall(r'(\w+): "([^"]+)"', section.split("outcomeNames: {", 1)[1].split("}", 1)[0]))
formatter = (platform / "web/src/lib/endCode.ts").as_uri()
js = """
import {readFileSync} from "node:fs";
const {formatter, views, names} = JSON.parse(readFileSync(0, "utf8"));
const {outcomeDisplay} = await import(formatter);
for (const v of views) v.cell = outcomeDisplay(v.public, "Перевод на оператора", names);
console.log(JSON.stringify(views));
"""
result = subprocess.run(["node", "--input-type=module", "-e", js], check=True, text=True,
                        input=json.dumps(dict(formatter=formatter, views=views, names=names)), capture_output=True)
(HERE / "rows.json").write_text(json.dumps(json.loads(result.stdout), ensure_ascii=False, indent=2) + "\n")
