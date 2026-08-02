#!/usr/bin/env python3
"""Entrypoint: GUI by default, or CLI via ``python main.py <subcommand>`` / ``cli.py``."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    # If first arg looks like a CLI subcommand, route to CLI; else GUI.
    cli_cmds = {"align", "inspect", "languages", "gui", "-h", "--help"}
    if len(sys.argv) > 1 and sys.argv[1] in cli_cmds:
        from cli import main as cli_main

        return int(cli_main(sys.argv[1:]))

    # bare flags that belong to CLI
    if len(sys.argv) > 1 and sys.argv[1].startswith("-") and sys.argv[1] not in {
        # keep future GUI flags here if any
    }:
        # e.g. python main.py --help → CLI help listing subcommands
        if sys.argv[1] in {"-h", "--help"}:
            from cli import main as cli_main

            return int(cli_main(sys.argv[1:]))

    from gui.app import run_app

    return int(run_app(sys.argv) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
