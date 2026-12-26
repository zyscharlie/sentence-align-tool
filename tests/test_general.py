"""Check counterfactual evidence independently of fitted coefficients."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from search_diagnostic import _graph, unavailable
from align.dp import DPAligner
from align.precision import WEIGHTS, evidence, adapt, choose
from align.structured import _transport, features, fragments


def encode(texts, **kwargs):
    rows = np.array([[s.count(t) for t in "甲乙丙丁戊己"] for s in texts], dtype=np.float32)
    return rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-9)


def lattice(a, b):
    x, y = encode(a), encode(b)
    seed = DPAligner().align(a, b, src_vecs=x, tgt_vecs=y)
    atoms, probes = evidence((a, b), (x, y), seed, encode)
    return features(
        (a, b), (x, y), [(e.src_n, e.tgt_n) for e in seed], 3, atoms=atoms, probes=probes
    )


class GeneralTests(unittest.TestCase):
    def test_extra_unit_must_contribute(self):
        def minimum_change(first):
            graph = lattice(list("甲乙丙丁戊己"), [first, *"丙丁戊己"])
            edge = np.flatnonzero((graph.start == 0) & (graph.end == 2 * (graph.m + 1) + 1)).item()
            # The first new feature after the original 67 is the smallest
            # cosine change when adding a constituent to the group.
            self.assertEqual(graph.features.shape[1], len(WEIGHTS))
            return graph.features[edge, 67]

        self.assertGreater(minimum_change("甲乙"), 0)
        self.assertLess(minimum_change("甲"), 0)

    def test_fragment_inside_unit_contributes(self):
        index = dict(zip("甲乙丙丁", encode(list("甲乙丙丁"))))
        a = fragments([list("甲乙丙"), ["丁"]], index)
        b = fragments([[t] for t in "甲乙丙丁"], index)
        f, r, mutual = _transport((a, b), 1)
        for summed in (f, r, mutual):
            cells = np.diff(np.diff(summed, axis=0), axis=1)
            self.assertGreater(cells[0, 1], 0.8)
            self.assertLess(cells[1, 1], 0.1)
            self.assertLess(summed[-1, -1], 4)

    def test_reference_diagnostic_counts_conflicts_and_free_gap_positions(self):
        graph = _graph(3, 3, [(1, 1)] * 3)
        conflict = {((0,), (1,)), ((1,), (0,)), ((2,), (2,))}
        self.assertEqual(unavailable(graph, conflict)["order_or_band"], 1)
        with_gaps = {((0,), ()), ((1,), (0,)), ((), (1,)), ((2,), (2,))}
        self.assertEqual(unavailable(graph, with_gaps)["order_or_band"], 0)

    def test_flat_inputs_still_have_finite_complete_path(self):
        graph = lattice(["甲"] * 6, ["己"] * 5)
        scores = adapt(graph, graph.features @ WEIGHTS)
        self.assertTrue(np.isfinite(scores).all())
        edges, prob = choose(graph, scores)
        self.assertTrue(np.isfinite(prob).all())
        for side, n in enumerate((6, 5)):
            self.assertEqual([i for e in edges for i in graph.link(e)[side]], list(range(n)))

    def test_transposition_keeps_evidence(self):
        a, b = list("甲乙丙丁戊己"), ["甲乙", "丙", "戊", "己"]
        f = lattice(a, b)
        r = lattice(b, a)

        def scores(g):
            return {
                g.link(i): s for i, s in enumerate(adapt(g, g.features @ WEIGHTS)) if all(g.link(i))
            }

        x, y = scores(f), scores(r)
        self.assertEqual(set(x), {(q, p) for p, q in y})
        np.testing.assert_allclose(list(x.values()), [y[q, p] for p, q in x], atol=1e-4)


if __name__ == "__main__":
    unittest.main()
