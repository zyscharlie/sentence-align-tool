#!/usr/bin/env python3
"""Super-cool N-way Sentence Aligner for Corpus Cleaning — desktop entrypoint."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gui.app import run_app


def main():
    raise SystemExit(run_app(sys.argv))


if __name__ == "__main__":
    main()