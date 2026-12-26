"""Model-free regressions for the alignment engine and workbook pipeline."""

import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from align.clean import split_paragraphs
from align.dp import DPAligner
from align.excel import write_sheet
from align.integrity import assert_order_preserved
from align.pipeline import (
    AlignConfig, _attach_mt_to_base, align_dataframe, align_document, align_workbook,
)
from align.segment import split_sentences


def vectors(texts, **kwargs):
    # Orthogonal vectors for unambiguous sentences and their concatenations.
    return np.array([[t.count(x) for x in "甲乙丙丁"] for t in texts], dtype=np.float32)


def event(text, indices):
    return {"other": text, "spine_idxs": indices, "score": 1.0 if indices else 0.0,
            "needs_review": not indices, "type": f"1:{len(indices)}"}


class TestAlignment(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {"ALIGN_LLM_REFINE": "0"})
        env.start()
        self.addCleanup(env.stop)
        model = patch("align.pipeline.embed_texts", side_effect=vectors)
        self.encode = model.start()
        self.addCleanup(model.stop)

    def test_long_split_both_directions(self):
        a, b = ["甲乙丙丁"], list("甲乙丙丁")
        for x, y in [(a, b), (b, a)]:
            links = DPAligner().align(x, y, src_vecs=vectors(x), tgt_vecs=vectors(y))
            self.assertEqual([l.align_type for l in links], [f"{len(x)}:{len(y)}"])

    def test_monotone_exact_cover(self):
        rng = np.random.default_rng(42)
        for limit in (1, 2, 5):
            for n, m in [(0, 0), (0, 4), (4, 0), (3, 14), (17, 2), (23, 24), (21, 21)]:
                a, b = rng.normal(size=(n, 6)), rng.normal(size=(m, 6))
                path = DPAligner(max_merge=limit, band_margin=1).align(
                    ["x"] * n, ["y"] * m, src_vecs=a, tgt_vecs=b
                )
                self.assertEqual([i for l in path for i in l.src_indices], list(range(n)))
                self.assertEqual([i for l in path for i in l.tgt_indices], list(range(m)))
                self.assertTrue(all(max(l.src_n, l.tgt_n) <= limit for l in path))

    def test_missing_target_retains_sentence_rows_and_flags(self):
        result = align_document("甲。乙。", "", {"mt": "甲。乙。", "empty": ""})
        self.assertTrue(result.integrity.ok)
        self.assertEqual([r["src"] for r in result.rows], ["甲。", "乙。"])
        self.assertTrue(all(r["missing_tgt"] and not r["tgt"] and r["needs_review"]
                            for r in result.rows))
        self.encode.assert_called_once()

    def test_threshold_and_zero_scores_survive_extra_columns(self):
        df = pd.DataFrame([{"src": "甲。", "tgt": "甲乙。", "other": "甲乙。"}])
        out, stats = align_dataframe(df, AlignConfig(review_threshold=.9, mt_cols=["other"]))
        self.assertEqual(stats["review_rows"], 1)
        self.assertEqual(out.src.tolist(), ["甲。"])
        result = align_document("甲。", "乙。", {"mt": "乙。"})
        self.assertEqual(result.rows[0]["score"], 0)
        self.assertTrue(result.rows[0]["needs_review"])

    def test_cross_paragraph_translation(self):
        result = align_document("甲。\n乙。", "甲。\n乙。", {"mt": "甲。乙。", "more": "甲。\n乙。"})
        self.assertTrue(result.integrity.ok)
        self.assertEqual([r["mt"] for r in result.rows], ["甲。", "乙。"])
        self.assertEqual([r["more"] for r in result.rows], ["甲。", "乙。"])

    def test_gaps_inside_and_after_merged_spans(self):
        base = [event("a", ()), event("b", (0, 1)), event("c", (2,))]
        extra = [event("1", (0,)), event("2", ()), event("3", (1,)),
                 event("4", (2,)), event("5", ())]
        out = _attach_mt_to_base(base, extra, "mt")
        self.assertEqual([r["mt"] for r in out], ["", "1 2 3", "4", "5"])
        self.assertTrue(out[1]["needs_review"])

    def test_unicode_content_and_punctuation(self):
        self.assertEqual(split_paragraphs("Привет\nمرحبا\nहिन्दी\n..."), ["Привет", "مرحبا", "हिन्दी"])
        self.assertEqual(split_sentences("Stop. A car arrived in 2020. Dr. Lee left."),
                         ["Stop.", "A car arrived in 2020.", "Dr. Lee left."])
        for text in ("甲?!乙。✨", "甲。 !!! 乙。", "甲。..."):
            self.assertTrue(assert_order_preserved(split_sentences(text), text))
        self.assertFalse(assert_order_preserved(["甲", "丙"], "甲乙丙"))

    def test_xlsx_round_trip(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "in.xlsx"
            frame = pd.DataFrame({"src": ["甲。"] * 4, "tgt": ["甲。"] * 4,
                                  "name": ["001", "NA", "NULL", "=1+1"]})
            with pd.ExcelWriter(path, engine="openpyxl") as writer:
                write_sheet(writer, frame, "test")
            sheets, stats = align_workbook(str(path), ["test"], AlignConfig())
            self.assertEqual(sheets["test"].name.tolist(), frame.name.tolist())
            self.assertEqual(stats["integrity_failures"], 0)

    def test_conflicting_header_fails_before_output(self):
        with self.assertRaises(ValueError):
            align_document("甲", "甲", {"doc_id": "甲"})


if __name__ == "__main__":
    unittest.main()
