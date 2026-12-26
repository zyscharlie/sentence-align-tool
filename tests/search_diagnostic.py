"""Count reference links the frozen search space cannot contain simultaneously.

This is a post-evaluation diagnostic. It must never supply alignments or
features to an inference run. The benchmark scripts are independent.
"""

import argparse
from collections import Counter
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from align.structured import Lattice, _grid, STEPS
from align.dp import DPAligner
from align.embed import embed_texts
from align.pipeline import AlignConfig
import benchmark_gold
import benchmark_mac


def _graph(n, m, guide):
    grid = _grid(guide, n, m, 3)
    starts, ends = [], []
    for a, b in STEPS:
        if a > n or b > m:
            continue
        i, j = np.nonzero(grid[: n + 1 - a, : m + 1 - b] & grid[a:, b:])
        starts.append(i * (m + 1) + j)
        ends.append(starts[-1] + a * (m + 1) + b)
    return Lattice(n, m, np.concatenate(starts), np.concatenate(ends), None, None)


def unavailable(graph, reference):
    """Upper-bound recoverable hits using the same contiguous, ordered path rules."""
    width = graph.m + 1
    keys = set()
    empty = [set(), set()]
    illegal = 0
    for x, y in reference:
        if (len(x), len(y)) not in STEPS or any(
            side and side != tuple(range(side[0], side[0] + len(side))) for side in (x, y)
        ):
            illegal += 1
        elif not x:
            empty[1].add(y[0])
        elif not y:
            empty[0].add(x[0])
        else:
            start = x[0] * width + y[0]
            end = start + len(x) * width + len(y)
            keys.add(start * graph.states + end)
    s, t = graph.start, graph.end
    hit = np.isin(s * graph.states + t, list(keys))
    # A one-sided annotation leaves the opposite cut unspecified.
    for skipped, positions, step in ((empty[0], s // width, width), (empty[1], s % width, 1)):
        hit |= (t - s == step) & np.isin(positions, list(skipped))
    path = graph.decode(hit.astype(float))
    lost = len(reference) - int(hit[path].sum())
    return Counter(gold=len(reference), invalid_shape=illegal, order_or_band=lost - illegal)


def diagnose(docs, encode=embed_texts):
    engine = DPAligner(band_margin=AlignConfig.band_margin, skip_penalty=AlignConfig.skip_penalty)
    totals = Counter()
    for (a, b), reference in docs:
        n, m = len(a), len(b)
        vec = encode(a + b)
        path = engine.align(a, b, src_vecs=vec[:n], tgt_vecs=vec[n:])
        if min(n, m) < 4 or max(n, m) > 768:
            predicted = {(p.src_indices, p.tgt_indices) for p in path}
            totals.update(gold=len(reference), fallback=len(reference - predicted))
        else:
            graph = _graph(n, m, [(p.src_n, p.tgt_n) for p in path])
            totals.update(unavailable(graph, reference))
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--mac", action="store_true")
    parser.add_argument("--src", default="src")
    parser.add_argument("--tgt", default="tgt")
    args = parser.parse_args()
    docs = (
        benchmark_mac.documents(args.root, "test")
        if args.mac
        else (
            (texts, gold)
            for _, texts, gold in benchmark_gold.documents(args.root, args.src, args.tgt)
        )
    )
    print(dict(diagnose(docs)))
