import json
import sys
for line in sys.stdin:
    row=json.loads(line)
    output={"source":None}
    if row["mode"]=="direct":
        output["booked"]=False
    else:
        output["object"]="other"
    print(json.dumps(output))
