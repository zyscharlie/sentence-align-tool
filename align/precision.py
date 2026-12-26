"""Optional local reranker. Coefficients and data splits are described in docs/general-alignment.md."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .dp import Alignment
from .segment import split_sentences
from .structured import features, fragments

WEIGHTS = np.array(
    [
        4.68345912,
        -1.31032357,
        -2.79586078,
        1.76157342,
        1.26448507,
        4.32888919,
        -3.18045745,
        -4.43272554,
        -3.13558958,
        -1.8705439,
        0.668409,
        -1.24539794,
        3.67177234,
        -0.54434348,
        -0.43945872,
        6.39242281,
        -5.48033761,
        0.46201271,
        -2.08584441,
        -0.84288009,
        -0.17919306,
        -0.25649447,
        1.00031073,
        8.0090952,
        3.9630499,
        -0.81852366,
        0.93726208,
        0.48447273,
        -1.10439807,
        -0.72463885,
        2.65650804,
        -2.14824555,
        -0.4719066,
        -0.53324357,
        -0.9186531,
        -0.95765313,
        0.45519809,
        -0.20417101,
        -2.34911969,
        -4.51167931,
        1.64179939,
        -0.38660073,
        -5.07626072,
        1.98056901,
        -2.15530868,
        -3.66678719,
        -0.32125324,
        -1.04705534,
        -2.01064658,
        -2.03927994,
        1.70858703,
        1.79764698,
        0.76296331,
        -0.37547942,
        0.53541481,
        0.87831124,
        -4.54443109,
        -0.39080706,
        0.64301335,
        -0.47227495,
        0.10353221,
        0.89077643,
        2.27357511,
        5.55148735,
        1.72450428,
        0.58468834,
        3.7828756,
        1.56481226,
        0.33777263,
        0.41464628,
        0.65776418,
        0.5812697,
        -0.19949764,
        1.06674107,
        1.11009541,
        1.26422022,
        2.13702553,
        0.66266136,
        -0.26372529,
        -0.88872481,
        -0.10721731,
        0.7606449,
        0.44291511,
        -1.12752693,
        -0.02868957,
        0.91422179,
        -1.23458885,
        -5.9775473,
        3.38033709,
    ]
)


def candidates(path, n, m):
    """Request adjacent extensions and contractions without looking at gold links."""
    spans = [set(), set()]
    pos = [0, 0]
    for link in path:
        for k, (size, limit) in enumerate(zip((link.src_n, link.tgt_n), (n, m))):
            lo = pos[k]
            hi = pos[k] = lo + size
            if size < 2 and link.src_n and link.tgt_n and link.score >= 0.50:
                continue
            for a, b in (
                (lo, hi),
                (lo + 1, hi),
                (lo, hi - 1),
                (lo - 1, hi),
                (lo, hi + 1),
                (lo - 1, lo + 1),
                (hi - 1, hi + 1),
            ):
                if 0 <= a and b <= limit and 2 <= b - a <= 9:
                    spans[k].add((a, b))
    return [sorted(x) for x in spans]


def evidence(texts, vectors, path, encode):
    """Reuse text embeddings for identical fragments and overlapping span tests."""
    look = {s: v for side, vs in zip(texts, vectors) for s, v in zip(side, vs)}
    parts = [[split_sentences(t) or [t] for t in side] for side in texts]
    merged = [
        " ".join(side[a:b])
        for side, spans in zip(texts, candidates(path, *map(len, texts)))
        for a, b in spans
    ]
    pieces = [p for group in parts for seq in group for p in seq]
    missing = list(dict.fromkeys(s for s in pieces + merged if s not in look))
    if missing:
        look.update(zip(missing, encode(missing, batch_size=32), strict=True))
    atoms = [fragments(group, look) for group in parts]
    vec = np.stack([look[t] for t in merged]) if merged else vectors[0][:0]
    return atoms, table(path, *vectors, vec)


def table(path, x, y, emb):
    """Map each probed start and width to a row in the augmented embedding table."""
    spans = candidates(path, len(x), len(y))
    tabs = []
    off = 0
    for v, widths in zip((x, y), spans):
        ids = np.full((len(v), 10), -1, dtype=int)
        ids[:, 1] = np.arange(len(v))
        for k, (a, b) in enumerate(widths):
            ids[a, b - a] = len(v) + k
        rows = np.vstack((v, emb[off : off + len(widths)]))
        rows = rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-9)
        tabs.append((rows, ids))
        off += len(widths)
    if off != len(emb):
        raise ValueError("Probe count mismatch")
    return tabs[0][0], tabs[1][0], tabs[0][1], tabs[1][1]


def choose(lattice, scores):
    """Maximize a ratio of expected counts using repeated additive searches."""
    _, p = lattice.partition(scores)
    expected = p.sum()
    # A gap can appear at different cuts. The scored event only identifies
    # its nonempty side. Sum across the mutually exclusive ways to skip it.
    delta = lattice.end - lattice.start
    width = lattice.m + 1
    for step, unit in ((1, lattice.start % width), (width, lattice.start // width)):
        g = delta == step
        p[g] = np.bincount(unit[g], weights=p[g])[unit[g]]
    ratio = 1.0
    for _ in range(8):
        path = lattice.decode(2.0 * p - ratio)
        new = 2.0 * p[path].sum() / (len(path) + expected)
        if abs(new - ratio) < 1e-7:
            break
        ratio = new
    return path, p


def adapt(lattice, scores):
    """Shrink posterior link frequencies towards a common weak prior.

    A run of well-supported omissions changes the odds of a borderline
    one. Estimate frequencies across all paths, including uncertain edges.
    """
    a, b = np.divmod(lattice.end - lattice.start, lattice.m + 1)
    # Omission, one-to-one, one-to-many in either direction, many-to-many.
    group = np.where(
        (a == 0) | (b == 0), 0, np.where((a == 1) & (b == 1), 1, np.where((a > 1) & (b > 1), 3, 2))
    )
    prior = np.array([0.09, 0.72, 0.18, 0.01])
    _, p = lattice.partition(scores)
    rate = (np.bincount(group, weights=p, minlength=4) + prior * 12) / (p.sum() + 12)
    return scores + 0.5 * np.log(rate / prior)[group]


def refine(texts, vectors, path, threshold, encode):
    """Keep a full ordered cover even when the second pass must abstain."""
    n, m = map(len, texts)
    # Bound memory used by the similarity matrix and all alternate paths.
    # Tiny inputs do not support stable within-document normalization.
    if min(n, m) < 4 or max(n, m) > 768:
        return [replace(edge, needs_review=True) for edge in path]
    atoms, probes = evidence(texts, vectors, path, encode)
    guide = [(e.src_n, e.tgt_n) for e in path]
    lattice = features(texts, vectors, guide, 3, atoms=atoms, probes=probes)
    indices, prob = choose(lattice, adapt(lattice, lattice.features @ WEIGHTS))
    result = []
    for e in indices:
        a, b = lattice.link(e)
        score, mass = float(lattice.cos[e]), float(prob[e])
        flag = not a or not b or score < threshold or mass < 0.99
        result.append(Alignment(a, b, f"{len(a)}:{len(b)}", score, flag))
    return result
