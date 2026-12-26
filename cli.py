#!/usr/bin/env python3
"""Non-interactive CLI for humans and LLM agents.

Exit codes:
  0  success
  1  usage / runtime error
  2  completed with integrity failures (output still written)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip("'").strip('"')
        if k and k not in os.environ:
            os.environ[k] = v


def _emit(obj: Any, *, as_json: bool) -> None:
    if as_json:
        print(json.dumps(obj, ensure_ascii=False, indent=2))
    else:
        if isinstance(obj, dict):
            for k, v in obj.items():
                print(f"{k}: {v}")
        else:
            print(obj)


def cmd_inspect(args: argparse.Namespace) -> int:
    import pandas as pd

    path = Path(args.input)
    if not path.is_file():
        print(f"error: file not found: {path}", file=sys.stderr)
        return 1
    xl = pd.ExcelFile(path)
    sheets = []
    for name in xl.sheet_names:
        df = pd.read_excel(path, sheet_name=name, nrows=0)
        sheets.append(
            {
                "name": name,
                "columns": [str(c) for c in df.columns],
            }
        )
        if args.sample_rows and args.sample_rows > 0:
            sample = pd.read_excel(path, sheet_name=name, nrows=args.sample_rows)
            sheets[-1]["n_rows_sample"] = len(sample)
            # full sheet length (cheap with openpyxl data_only false via pandas)
            full = pd.read_excel(path, sheet_name=name)
            sheets[-1]["n_rows"] = len(full)
    payload = {"input": str(path.resolve()), "sheets": sheets}
    _emit(payload, as_json=True)  # always JSON — agent-friendly
    return 0


def cmd_languages(args: argparse.Namespace) -> int:
    from align.languages import EXPERIMENTAL_LANGS, LABSE_LANGS, LANG_NAMES, supported_languages

    langs = supported_languages()
    payload = {
        "count": len(langs),
        "languages": langs,
        "common_names": {k: LANG_NAMES[k] for k in langs if k in LANG_NAMES},
        "embedding_model": "sentence-transformers/LaBSE",
        "embedding_languages": sorted(LABSE_LANGS),
        "experimental_languages": sorted(EXPERIMENTAL_LANGS),
        "scope": "Language hints only. Automatic sentence splitting varies by script.",
    }
    _emit(payload, as_json=True)
    return 0


def _parse_sheets(raw: Optional[str], available: Sequence[str]) -> List[str]:
    if not raw or raw.strip() in {"*", "all"}:
        return list(available)
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    missing = [p for p in parts if p not in available]
    if missing:
        raise ValueError(
            f"unknown sheet(s) {missing}; available: {list(available)}"
        )
    return parts


def _build_config(args: argparse.Namespace):
    from align.pipeline import AlignConfig

    extras = list(args.extra or [])
    metas = list(args.meta or [])
    return AlignConfig(
        src_col=args.src,
        tgt_col=args.tgt,
        mt_cols=extras,
        meta_cols=metas,
        review_threshold=args.review_threshold,
        presegmented=args.presegmented,
        precision=args.precision,
        use_llm_refine=bool(args.llm),
        llm_api_key=args.llm_api_key,
        llm_model=args.llm_model,
        llm_base_url=args.llm_base_url,
        llm_max_rows=args.llm_max_rows,
    )


def cmd_align(args: argparse.Namespace) -> int:
    import pandas as pd

    from align.excel import write_sheet
    from align.pipeline import align_workbook

    path = Path(args.input)
    if not path.is_file():
        print(f"error: file not found: {path}", file=sys.stderr)
        return 1
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    xl = pd.ExcelFile(path)
    try:
        sheets = _parse_sheets(args.sheets, xl.sheet_names)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    # Validate columns exist on every selected sheet
    for s in sheets:
        cols = {str(c) for c in pd.read_excel(path, sheet_name=s, nrows=0).columns}
        for req in (args.src, args.tgt):
            if req not in cols:
                print(
                    f"error: sheet {s!r} missing required column {req!r}; "
                    f"columns={sorted(cols)}",
                    file=sys.stderr,
                )
                return 1
        for c in list(args.extra or []) + list(args.meta or []):
            if c and c not in cols:
                print(
                    f"error: sheet {s!r} missing column {c!r}; "
                    f"columns={sorted(cols)}",
                    file=sys.stderr,
                )
                return 1

    if args.llm:
        key = (
            args.llm_api_key
            or os.environ.get("SILICONFLOW_API_KEY")
            or os.environ.get("LLM_API_KEY")
        )
        if not key:
            print(
                "error: --llm requires --llm-api-key or "
                "SILICONFLOW_API_KEY / LLM_API_KEY",
                file=sys.stderr,
            )
            return 1

    config = _build_config(args)
    quiet = bool(args.quiet)

    def progress(msg: str, frac: float) -> None:
        if quiet:
            return
        print(f"[{frac * 100:5.1f}%] {msg}", file=sys.stderr, flush=True)

    if not quiet:
        print(
            f"aligning {path} sheets={sheets} "
            f"src={config.src_col} tgt={config.tgt_col} "
            f"extra={config.mt_cols} llm={config.use_llm_refine}",
            file=sys.stderr,
        )

    results, stats = align_workbook(
        str(path), sheets, config, progress=progress
    )

    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        for sheet, df in results.items():
            write_sheet(writer, df, sheet)

    summary = {
        "ok": True,
        "input": str(path.resolve()),
        "output": str(out.resolve()),
        "sheets": sheets,
        "mapping": {
            "src": config.src_col,
            "tgt": config.tgt_col,
            "extra": config.mt_cols,
            "meta": config.meta_cols,
        },
        "presegmented": config.presegmented,
        "precision": config.precision,
        "llm_refine": bool(config.use_llm_refine),
        "stats": stats,
    }
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    elif not quiet:
        print(f"wrote {out}")
        print(
            f"rows={stats.get('n_rows')} review_rate="
            f"{stats.get('review_rate', 0):.2%} "
            f"integrity_failures={stats.get('integrity_failures')}"
        )

    # Machine-readable summary file for agents
    if args.summary_json:
        Path(args.summary_json).write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    if stats.get("integrity_failures", 0) > 0:
        return 2
    return 0


def cmd_gui(args: argparse.Namespace) -> int:
    from gui.app import run_app

    argv = [sys.argv[0]]
    if args.input:
        argv.append(args.input)
    return int(run_app(argv) or 0)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="sentence-align",
        description=(
            "N-way sentence aligner CLI (human + LLM-agent friendly). "
            "BYOK LLM refine is opt-in."
        ),
    )
    p.add_argument(
        "--env-file",
        default=str(ROOT / ".env"),
        help="Optional .env path (default: ./.env). Never required.",
    )
    p.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Debug logging to stderr",
    )

    sub = p.add_subparsers(dest="command", required=True)

    # inspect
    pi = sub.add_parser(
        "inspect",
        help="List sheets/columns as JSON (for agents to map columns)",
    )
    pi.add_argument("-i", "--input", required=True, help="Input .xlsx")
    pi.add_argument(
        "--sample-rows",
        type=int,
        default=0,
        help="If >0, also report row counts (reads full sheets)",
    )
    pi.set_defaults(func=cmd_inspect)

    # languages
    pl = sub.add_parser("languages", help="List language hints and embedding coverage (JSON)")
    pl.set_defaults(func=cmd_languages)

    # align
    pa = sub.add_parser(
        "align",
        help="Align an Excel workbook and write output (non-interactive)",
    )
    pa.add_argument("-i", "--input", required=True, help="Input .xlsx")
    pa.add_argument("-o", "--output", required=True, help="Output .xlsx")
    pa.add_argument(
        "--sheets",
        default="*",
        help="Comma-separated sheet names, or * / all (default: all)",
    )
    pa.add_argument("--src", default="src", help="Source column (default: src)")
    pa.add_argument("--tgt", default="tgt", help="Spine/target column (default: tgt)")
    pa.add_argument(
        "--extra",
        action="append",
        default=[],
        help="Extra target column (repeatable), e.g. --extra gemini --extra gpt",
    )
    pa.add_argument(
        "--meta",
        action="append",
        default=[],
        help="Meta column to passthrough (repeatable), e.g. --meta domain",
    )
    pa.add_argument(
        "--review-threshold",
        type=float,
        default=0.30,
        help="Low-score review threshold (default: 0.30)",
    )
    pa.add_argument(
        "--presegmented", action="store_true",
        help="Each content line in every text cell is one sentence. Keep unmatched lines separate.",
    )
    pa.add_argument(
        "--precision", action="store_true",
        help="Run an additional local LaBSE search and flag uncertain links for review.",
    )
    # LLM BYOK
    pa.add_argument(
        "--llm",
        action="store_true",
        help="Enable LLM micro-refine (BYOK; off by default)",
    )
    pa.add_argument(
        "--llm-api-key",
        default=None,
        help="API key (or set SILICONFLOW_API_KEY / LLM_API_KEY)",
    )
    pa.add_argument(
        "--llm-base-url",
        default=None,
        help="OpenAI-compatible base URL (default: SiliconFlow)",
    )
    pa.add_argument(
        "--llm-model",
        default=None,
        help="Model id (default: deepseek-ai/DeepSeek-V3 or LLM_MODEL)",
    )
    pa.add_argument(
        "--llm-max-rows",
        type=int,
        default=40,
        help="Max review rows sent to LLM per document (default: 40)",
    )
    pa.add_argument(
        "--json",
        action="store_true",
        help="Print full result summary JSON to stdout",
    )
    pa.add_argument(
        "--summary-json",
        default=None,
        help="Also write summary JSON to this path",
    )
    pa.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress progress on stderr",
    )
    pa.set_defaults(func=cmd_align)

    # gui
    pg = sub.add_parser("gui", help="Launch the desktop GUI")
    pg.add_argument(
        "-i",
        "--input",
        default=None,
        help="Optional Excel to open after launch",
    )
    pg.set_defaults(func=cmd_gui)

    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv = list(argv if argv is not None else sys.argv[1:])
    parser = build_parser()
    args = parser.parse_args(argv)

    _load_dotenv(Path(args.env_file))

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )

    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 1
    except Exception as e:
        logging.exception("cli failed")
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
