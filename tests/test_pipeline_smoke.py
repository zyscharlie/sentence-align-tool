"""Optional local workbook check. Prints aggregate statistics only."""

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from align.pipeline import AlignConfig, align_dataframe


def sample(df):
    """Cover every domain, missing targets, incomplete MT and repeated punctuation."""
    ordinary = df["tgt"] != ""
    return sorted({*df.index[:3], *df.drop_duplicates("domain").index,
                   *df[ordinary].index[:2], *df[~ordinary].index[:2],
                   *df[df.gpt == ""].index[:1],
                   *df[df.src.str.contains(r"[!?]{2}", regex=True)].index[:2]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="Local workbook for the pipeline check")
    parser.add_argument("--precision", action="store_true", help="Run the local precision pass")
    parser.add_argument("--domains", action="store_true", help="Check one row per domain plus edge cases")
    args = parser.parse_args()
    if not args.path.exists():
        parser.error("Workbook not found")
    os.environ["ALIGN_LLM_REFINE"] = "0"
    for sheet in ("en-to-do", "zh-to-do"):
        df = pd.read_excel(args.path, sheet_name=sheet, keep_default_na=False, dtype=str)
        rows = df.iloc[sample(df)] if args.domains else df.head(3)
        out, stats = align_dataframe(rows, AlignConfig(precision=args.precision), sheet=sheet)
        print(sheet, stats)
        assert stats["integrity_failures"] == 0
        assert out["doc_id"].nunique() == len(rows)
        assert not ((out.score == 0) & ~out.needs_review).any()


if __name__ == "__main__":
    main()
