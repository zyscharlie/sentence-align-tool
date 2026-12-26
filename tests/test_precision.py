"""Validate path marginals against enumeration and test the opt-in workflow offline."""

from itertools import product
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from align.dp import DPAligner
from align.structured import Lattice
from align.precision import choose
from align.pipeline import align_dataframe
from cli import build_parser, _build_config


def embed(texts, **kwargs):
    return np.array([[t.count(k) for k in "甲乙丙丁戊己庚辛壬"] for t in texts], dtype=np.float32)


class TestPrecision(unittest.TestCase):
    def test_path_probabilities(self):
        # 1x1 grid. One direct edge competes with both orders of two gaps.
        graph = Lattice(1, 1, np.array([0, 0, 0, 1, 2]), np.array([3, 1, 2, 3, 3]), None, None)
        scores = np.log([5.0, 1.0, 1.0, 2.0, 3.0])
        z, p = graph.partition(scores)
        self.assertAlmostEqual(z, np.log(10.0))
        np.testing.assert_allclose(p, [0.5, 0.2, 0.3, 0.2, 0.3])
        self.assertEqual(graph.decode(scores), [0])
        path, posterior = choose(graph, scores)
        np.testing.assert_allclose(posterior, [0.5, 0.5, 0.5, 0.5, 0.5])
        self.assertEqual(len(path), 2)

    def test_small_grid_against_exhaustive_paths(self):
        starts, ends = [], []
        for i, j in product(range(3), repeat=2):
            for di, dj in ((1, 0), (0, 1), (1, 1), (1, 2), (2, 1), (2, 2)):
                if i + di <= 2 and j + dj <= 2:
                    starts.append(3 * i + j)
                    ends.append(3 * (i + di) + j + dj)
        graph = Lattice(2, 2, np.array(starts), np.array(ends), None, None)

        def paths(i):
            if i == 8:
                yield []
            for k, start in enumerate(starts):
                if start == i:
                    for rest in paths(ends[k]):
                        yield [k] + rest

        scores = np.random.default_rng(42).normal(size=len(starts))
        options = list(paths(0))
        masses = np.exp([scores[p].sum() for p in options])
        self.assertEqual(graph.decode(scores), options[np.argmax(masses)])
        total, prob = graph.partition(scores)
        self.assertAlmostEqual(total, float(np.log(masses.sum())))
        for k in range(len(scores)):
            self.assertAlmostEqual(
                prob[k], sum(v for p, v in zip(options, masses) if k in p) / masses.sum()
            )

    @patch.dict(os.environ, {"ALIGN_LLM_REFINE": "0"})
    @patch("align.pipeline.embed_texts", side_effect=embed)
    @patch("align.dp.embed_texts", side_effect=embed)
    def test_cli_line_mode_clean_and_missing(self, *_):
        parser = build_parser()
        args = ["align", "-i", "in.xlsx", "-o", "out.xlsx", "--presegmented"]
        self.assertFalse(_build_config(parser.parse_args(args)).precision)
        config = _build_config(parser.parse_args(args + ["--precision"]))
        self.assertTrue(config.precision)
        text = "\n".join("甲乙丙丁戊己")
        out, stats = align_dataframe(
            pd.DataFrame([dict(src=text, tgt=text), dict(src=text, tgt="")]), config
        )
        self.assertEqual(stats["integrity_failures"], 0)
        self.assertEqual(out.src.tolist(), list("甲乙丙丁戊己") * 2)
        self.assertTrue(out.loc[out.missing_tgt, "needs_review"].all())
        self.assertFalse(out.loc[~out.missing_tgt, "needs_review"].any())

    @patch("align.dp.embed_texts", side_effect=embed)
    def test_two_search_modes_and_gap_cover(self, *_):
        engine = DPAligner(precision=True)
        for joined in ("甲。乙。", "甲乙"):
            for left, right in [
                ([joined, "丙", "丁", "戊", "己"], list("甲乙丙丁己")),
                (list("甲乙丙丁己"), [joined, "丙", "丁", "戊", "己"]),
            ]:
                path = engine.align(left, right)
                self.assertEqual([i for p in path for i in p.src_indices], list(range(len(left))))
                self.assertEqual([j for p in path for j in p.tgt_indices], list(range(len(right))))
                self.assertTrue(all(e.needs_review for e in path if not e.src_n or not e.tgt_n))

    @patch("align.dp.embed_texts", side_effect=embed)
    def test_tiny_groups_are_reviewed(self, *_):
        d = DPAligner(precision=True)
        self.assertTrue(d.align(["甲"], ["甲"])[0].needs_review)
        self.assertFalse(DPAligner().align(["甲"], ["甲"])[0].needs_review)
        self.assertTrue(d.align([], ["乙"])[0].needs_review)
        with self.assertRaises(ValueError):
            DPAligner(precision=True, max_merge=1).align(["甲"], ["甲"])


if __name__ == "__main__":
    unittest.main()
