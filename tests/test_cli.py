"""CLI smoke tests (no model download)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cli import build_parser, main


def test_parser_align_llm_flags():
    p = build_parser()
    args = p.parse_args(
        [
            "align",
            "-i",
            "in.xlsx",
            "-o",
            "out.xlsx",
            "--src",
            "src",
            "--tgt",
            "tgt",
            "--extra",
            "gemini",
            "--extra",
            "gpt",
            "--llm",
            "--llm-api-key",
            "sk-test",
            "--json",
        ]
    )
    assert args.command == "align"
    assert args.llm is True
    assert args.llm_api_key == "sk-test"
    assert args.extra == ["gemini", "gpt"]


def test_languages_json():
    code = main(["languages"])
    assert code == 0


if __name__ == "__main__":
    test_parser_align_llm_flags()
    # capture languages stdout
    import io
    from contextlib import redirect_stdout

    buf = io.StringIO()
    with redirect_stdout(buf):
        assert main(["languages"]) == 0
    data = json.loads(buf.getvalue())
    assert data["count"] > 50
    print("test_cli: OK")
