"""Incumbent: one direct tool-call verdict under the original label order."""
import json
import sys


def keep(margins):
    return margins["call_normal"] > 0


if __name__ == "__main__":
    print(json.dumps([keep(margins) for margins in json.load(sys.stdin)]))
