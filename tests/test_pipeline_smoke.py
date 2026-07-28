"""Smoke test: align first N docs from GS and Gemini_clean.xlsx."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from align.pipeline import AlignConfig, align_dataframe
from align.dp import DPAligner

SAMPLE = Path.home() / "openclaw-data" / "datasets" / "GS and Gemini_clean.xlsx"
N_DOCS = 3


def run_sheet(sheet: str, n: int = N_DOCS):
    print(f"\n=== {sheet} (first {n} docs) ===")
    df = pd.read_excel(SAMPLE, sheet_name=sheet).head(n)
    config = AlignConfig(
        src_col="src",
        tgt_col="tgt",
        mt_cols=["gemini", "gpt"],
        meta_cols=["domain", "name"],
    )
    aligner = DPAligner(band_margin=12, skip_penalty=0.30, review_threshold=0.45)
    out, stats = align_dataframe(df, config, sheet=sheet, aligner=aligner)
    print("stats:", stats)
    print("sample rows:", min(3, len(out)))
    if len(out):
        cols = [c for c in ["src", "tgt", "gemini", "src_type", "needs_review", "integrity_ok"] if c in out.columns]
        print(out[cols].head(3).to_string())
    assert stats["integrity_failures"] == 0, stats
    # Soft target for smoke — full file may differ
    print(f"review_rate={stats['review_rate']:.1%}")
    return stats


def main():
    if not SAMPLE.exists():
        print("SKIP: sample not found at", SAMPLE)
        return
    run_sheet("en-to-do")
    run_sheet("zh-to-do")
    print("\ntest_pipeline_smoke: OK")


if __name__ == "__main__":
    main()
