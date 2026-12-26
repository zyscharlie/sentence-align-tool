"""Optional local reranker. Coefficients and data splits are described in docs/precision.md."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .dp import Alignment
from .segment import split_sentences
from .structured import PRIOR, endpoints, features

PROSE = np.array(
    [
        1.9381606,
        -0.28708194,
        0.7913086,
        -0.75227755,
        2.53196097,
        -0.0161767,
        0.38891258,
        -1.9663616,
        -2.34886074,
        -2.45089979,
        -0.06134826,
        -0.92654265,
        0.20304569,
        -0.54402069,
        0.90741606,
        0.18826336,
        -2.70883541,
        -0.74481002,
        -0.3826754,
        -1.73775808,
        -0.23272757,
        -0.151687,
        -0.92805974,
        15.48709594,
        4.61524597,
        -1.97591455,
        -0.16417513,
        0.82153325,
        -1.03807016,
        -0.03570035,
        0.13804203,
        -0.46672598,
        -0.32651934,
        -0.34199486,
        0.00014967,
        -1.06971365,
        0.5238252,
        0.04275309,
        0.87338456,
        -1.14936454,
        1.84022159,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        -0.37287426,
        -0.07431713,
        3.29217002,
        -0.79343017,
        -0.80122406,
        0.64988161,
        0.04753386,
        0.63844641,
        3.94110661,
        6.48267321,
        0.93102454,
        2.11986602,
    ],
    dtype=np.float32,
)

COMPOUND = np.array(
    [
        3.58879081,
        1.30657691,
        -5.30595162,
        0.58165503,
        0.2531459,
        5.08012928,
        -8.53056894,
        -5.92681017,
        -0.61340621,
        1.44886052,
        -0.17641479,
        1.22053202,
        2.29073026,
        -0.60161144,
        0.48413953,
        -0.68285031,
        -6.97816475,
        -1.54676387,
        4.79679439,
        -0.5534646,
        -0.32356408,
        -0.11908119,
        0.50891924,
        -2.06447533,
        2.30905584,
        2.87569356,
        2.40335865,
        -1.75918759,
        0.65197683,
        0.84115074,
        3.2872451,
        -0.10902072,
        -0.41135236,
        -0.17788476,
        -0.99858269,
        -0.73009982,
        -0.34351196,
        -0.47173424,
        -0.38903241,
        -3.66051164,
        1.27291601,
        -1.74528116,
        -4.35081964,
        2.33471001,
        -1.84633127,
        -1.5109633,
        -5.25241705,
        -0.87734883,
        -2.33226702,
        -1.20210763,
        -0.10885634,
        1.56300784,
        -0.7593866,
        -1.93354998,
        -0.42076456,
        0.82800518,
        -2.78918819,
        0.4462576,
        -0.05607351,
        -0.84906392,
        0.04328016,
        0.84638732,
        0.7877602,
    ],
    dtype=np.float32,
)


def compound_lines(texts, path):
    """Repeated internal stops indicate that input units may contain several sentences."""
    grouped = sum(len(split_sentences(t)) > 1 for side in texts for t in side)
    gaps = sum(not link.src_n or not link.tgt_n for link in path)
    return grouped > 0 and (grouped >= 0.08 * sum(map(len, texts)) or gaps >= 0.10 * len(path))


def candidates(path, n, m):
    """Probe joined spans within one unit of uncertain or non-bijective links."""
    spans = [set(), set()]
    for link in path:
        if link.src_n == link.tgt_n == 1 and link.score >= 0.55:
            continue
        for k, (ids, limit) in enumerate(zip((link.src_indices, link.tgt_indices), (n, m))):
            if not ids:
                continue
            lo, hi = ids[0], ids[-1] + 1
            for start in range(max(0, lo - 1), hi):
                for stop in range(start + 2, min(limit, hi + 1) + 1):
                    if stop - start <= 3 or start <= lo + 1 and stop >= hi - 1:
                        spans[k].add((start, stop))
    return [sorted(x) for x in spans]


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
        tabs.append((np.vstack((v, emb[off : off + len(widths)])), ids))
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


def rescore(texts, vectors, path, parts, probes):
    lattice = features(
        texts, vectors, [(edge.src_n, edge.tgt_n) for edge in path], 3, atoms=parts, probes=probes
    )
    if probes is None:
        indices, prob = choose(lattice, lattice.features @ COMPOUND)
    else:
        # Shrink the literary model towards the first pass on documents
        # dominated by one-to-one matches. Avoid inventing omissions there.
        singles = sum(p.src_n == p.tgt_n == 1 for p in path) / len(path)
        mix = min(1.0, (1.0 - singles) * 2.5)
        delta = lattice.end - lattice.start
        gap = (delta == 1) | (delta == (lattice.m + 1))
        one = delta == (lattice.m + 2)
        prior = 17 * lattice.features[:, PRIOR] + one * 1.0 - gap * 0.8
        scores = mix * (lattice.features @ PROSE) + (1 - mix) * prior
        indices = lattice.decode(scores)
        _, prob = lattice.partition(scores)
    return [(lattice.link(e), float(lattice.cos[e]), float(prob[e])) for e in indices]


def refine(texts, vectors, path, threshold, encode):
    """Keep a full ordered cover even when the second pass must abstain."""
    n, m = map(len, texts)
    # Bound memory used by the similarity matrix and all alternate paths.
    # Tiny inputs do not support stable within-document normalization.
    if min(n, m) < 4 or max(n, m) > 768:
        return [replace(edge, needs_review=True) for edge in path]
    compound = compound_lines(texts, path)
    look = {s: v for side, vs in zip(texts, vectors) for s, v in zip(side, vs)}
    extra = []
    for side in texts:
        for s in side:
            bits = split_sentences(s) or [s]
            extra.extend((bits[0], bits[-1]))
    merged = []
    if not compound:
        for side, spans in zip(texts, candidates(path, n, m)):
            merged.extend(" ".join(side[a:b]) for a, b in spans)
    missing = list(dict.fromkeys(s for s in extra + merged if s not in look))
    if missing:
        look.update(zip(missing, encode(missing, batch_size=32), strict=True))
    parts = [endpoints(side, look) for side in texts]
    probes = None
    if not compound:
        vec = np.stack([look[t] for t in merged]) if merged else vectors[0][:0]
        probes = table(path, *vectors, vec)
    result = []
    for (a, b), score, mass in rescore(texts, vectors, path, parts, probes):
        flag = not a or not b or score < threshold or mass < 0.99
        result.append(Alignment(a, b, f"{len(a)}:{len(b)}", score, flag))
    return result
