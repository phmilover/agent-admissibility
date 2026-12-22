"""Module entry point for `python -m sota_guard_eval`."""

from __future__ import annotations

import sys

from sota_guard_eval.cli import main

if __name__ == "__main__":
    sys.exit(main())
