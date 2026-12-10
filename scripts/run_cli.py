#!/usr/bin/env python3
"""Direct entry point for continuum-eval CLI without requiring editable pip install."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from continuum_eval.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
