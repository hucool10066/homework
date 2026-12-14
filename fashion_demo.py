#!/usr/bin/env python3
"""Entry point: python fashion_demo.py --input examples --output results"""

from __future__ import annotations

import sys
from pathlib import Path

# Keep the project importable when it is launched from another directory.
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.fashion_demo.pipeline import main

if __name__ == "__main__":
    raise SystemExit(main())
