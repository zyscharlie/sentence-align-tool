"""Model-free checks for bilingual boundary projection on raw input."""

import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from align.boundaries import project, recover
from align.pipeline import align_document


def embed(lines, **kwargs):
    rows = np.array([[s.count(t) for t in "甲乙丙丁戊己"] for s in lines], dtype=np.float32)
    return rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-9)


class BoundaryTests(unittest.TestCase):
    def setUp(self):
        self.units = list("甲乙丙丁戊己")
        self.raw = " ".join(self.units)

    def test_both_directions_and_preserved_cuts(self):
        for key, other in [("src", "tgt"), ("tgt", "src")]:
            columns = {key: ["甲 乙 丙", "丁 戊 己"], other: self.units, "mt": ["other"]}
            self.assertTrue(recover(columns, embed))
            self.assertEqual(columns[key], self.units)
            self.assertEqual(columns[other], self.units)
            self.assertEqual(columns["mt"], ["other"])

    def test_no_boundary_evidence(self):
        self.assertEqual(project(self.units, ["甲 " * 8], embed), ["甲 " * 8])
        for sparse in ([], ["甲乙丙丁戊己"], self.units, ["甲 " * 400]):
            self.assertEqual(project(self.units, sparse, self.fail), sparse)

    @patch.dict(os.environ, {"ALIGN_LLM_REFINE": "0"})
    @patch("align.pipeline.embed_texts", side_effect=embed)
    @patch("align.dp.embed_texts", side_effect=embed)
    def test_only_raw_precision_input_and_always_review(self, *_):
        dense = "。".join(self.units) + "。"
        doc = align_document(dense, self.raw, {}, precision=True)
        self.assertTrue(doc.integrity.ok)
        self.assertEqual([r["tgt"] for r in doc.rows], self.units)
        self.assertTrue(all(r["needs_review"] for r in doc.rows))
        with patch("align.boundaries.recover", side_effect=AssertionError):
            for options in ({}, dict(precision=True, presegmented=True)):
                self.assertTrue(align_document(dense, self.raw, {}, **options).integrity.ok)
            self.assertTrue(align_document(dense, "", {}, precision=True).integrity.ok)


if __name__ == "__main__":
    unittest.main()
