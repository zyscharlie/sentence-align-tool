"""Second-pass semi-Markov alignment over complete paths of sentence groups."""

from __future__ import annotations

import re
import numpy as np
from .segment import split_sentences

# Column of the conservative path reward, also used as the training prior.
PRIOR = 23

# Include wide splits as well as short many-to-many groups.
STEPS = [(1, 0), (0, 1)] + [
    (a, b) for a in range(1, 10) for b in range(1, 10) if min(a, b) == 1 or a + b <= 8
]


def _prefix(values):
    return np.concatenate(([0.0], np.cumsum(values, dtype=float)))


def _sides(texts, vectors):
    x = np.asarray(vectors, dtype=np.float32)
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
    lens = np.asarray([max(1, len("".join(s.split()))) for s in texts])
    lengths = _prefix(lens)
    events = np.array(
        [
            [s.count(ch) for ch in "0123456789"]
            + [
                len(re.findall(r"[?？؟]", s)),
                len(re.findall(r"[!！]", s)),
                len(re.findall(r'["“”«»「」]', s)),
                max(1, len(split_sentences(s))),
                len(re.findall(r"[,，、،]", s)),
                len(re.findall(r"[;；:：]", s)),
                len(re.findall(r"[(（]", s)),
            ]
            for s in texts
        ]
    )
    counts = np.vstack([np.zeros(events.shape[1]), events.cumsum(0)])
    weight = (lens**0.7).astype(np.float32)
    sums = np.vstack(
        [np.zeros(x.shape[1], dtype=np.float32), np.cumsum(x * weight[:, None], axis=0)]
    )
    norms = np.zeros((len(texts) + 1, 10))
    for w in range(1, min(9, len(texts)) + 1):
        norms[:-w, w] = np.linalg.norm(sums[w:] - sums[:-w], axis=1)
    return x, lengths, counts, weight, norms


def _grid(path, n, m, radius):
    # Include every point within the requested distance of the coarse path.
    grid = np.zeros((n + 1, m + 1), dtype=bool)
    i = j = 0
    for di, dj in [(0, 0), *path]:
        i += di
        j += dj
        grid[max(0, i - radius) : i + radius + 1, max(0, j - radius) : j + radius + 1] = True
    if (i, j) != (n, m):
        raise ValueError("Coarse path does not cover both inputs")
    return grid


def _landmarks(texts):
    # Unique digit strings and shared names/identifiers can resolve a tie
    # even when the language pair has weak cross-lingual embeddings.
    def locations(lines):
        result = {}
        for idx, line in enumerate(lines):
            for tok in set(re.findall(r"\d+|[^\W\d_]{4,}", line.casefold())):
                result[tok] = idx if tok not in result else None
        return result

    x, y = map(locations, texts)
    mat = np.zeros((len(texts[0]) + 1, len(texts[1]) + 1, 2), dtype=np.int32)
    for tok in x.keys() & y.keys():
        if x[tok] is not None and y[tok] is not None:
            mat[x[tok] + 1, y[tok] + 1, int(tok.isdigit())] += 1
    return mat.cumsum(0).cumsum(1)


def fragments(parts, lookup):
    """Unit offsets and normalized vectors, including interior fragments."""
    cuts = np.cumsum([0] + [len(row) for row in parts])
    rows = np.stack([lookup[p] for row in parts for p in row])
    rows = rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-9)
    return rows, cuts


def _transport(atoms, peak):
    """Two directional soft assignments. A fragment may also remain untranslated."""
    (x, sx), (y, sy) = atoms
    if len(x) * len(y) > 2_400_000:
        return None
    sim = x @ y.T
    # Discount fragments similar to everything. The relative null logit
    # is fixed in units of the document's typical similarity margin.
    centered = sim - 0.5 * (sim.mean(1, keepdims=True) + sim.mean(0, keepdims=True))
    kernel = np.exp(np.clip((centered - 0.37 * peak) / max(0.04, 0.16 * peak), -40, 40))
    forward = kernel / (1 + kernel.sum(1, keepdims=True))
    reverse = kernel / (1 + kernel.sum(0, keepdims=True))

    def aggregate(values):
        groups = np.add.reduceat(np.add.reduceat(values, sx[:-1], axis=0), sy[:-1], axis=1)
        return np.pad(groups.cumsum(0, dtype=float).cumsum(1), ((1, 0), (1, 0)))

    return aggregate(forward), aggregate(reverse), aggregate(np.sqrt(forward * reverse))


def _coverage(flow, i, j, u, v, pa, pb):
    """Evidence retained inside this edge and evidence supporting a different partner."""
    if flow is None:
        return [np.zeros(len(i))] * 6

    def inside(s):
        return s[u, v] - s[u, j] - s[i, v] + s[i, j]

    f, r, shared = flow
    a, b, c = map(inside, flow)
    outside = f[u, -1] - f[i, -1] + r[-1, v] - r[-1, j] - a - b
    return [
        a + b,
        c,
        outside,
        np.minimum(a / pa, b / pb),
        2 * c / (pa + pb),
        np.abs(a / pa - b / pb),
    ]


def _direct(probes, i, j, a, b):
    """Exact joined cosines where both spans were encoded."""
    xx, yy, ax, ay = probes
    aa, bb = ax[i, a], ay[j, b]
    have = (aa >= 0) & (bb >= 0)
    result = np.zeros(len(i))
    ids = np.flatnonzero(have)
    for start in range(0, len(ids), 256):
        sel = ids[start : start + 256]
        result[sel] = np.einsum("ij,ij->i", xx[aa[sel]], yy[bb[sel]])
    return result, have


def _contribution(probes, pooled, nx, ny, i, j, a, b, cos, peak):
    """Compare a span with the same span minus either outer unit.

    Compare like with like. Use the pooled estimator for both spans
    whenever either of the two direct encodings is unavailable.
    """
    direct, have = _direct(probes, i, j, a, b)
    gain = np.where(have, direct - cos, 0.0)
    if a == b == 1:
        return gain, [np.zeros_like(gain)] * 5
    changes = []
    exact = []
    for di, dj, da, db in ((1, 0, 1, 0), (0, 0, 1, 0), (0, 1, 0, 1), (0, 0, 0, 1)):
        if a <= da or b <= db:
            continue
        left, right = i + di, j + dj
        p, q = a - da, b - db
        u, v = left + p, right + q
        dot = pooled[u, v] - pooled[u, right] - pooled[left, v] + pooled[left, right]
        trimmed = np.clip(dot / np.maximum(nx[left, p] * ny[right, q], 1e-8), -1, 1)
        test, available = _direct(probes, left, right, p, q)
        delta = np.where(have & available, direct - test, cos - trimmed)
        changes.append(delta)
        exact.append(np.where(have & available, delta, 0.0))
    weakest = np.min(changes, axis=0)
    return gain, [
        weakest,
        weakest / peak,
        np.mean(changes, axis=0) / peak,
        np.minimum(weakest, 0.0) / peak,
        np.mean(exact, axis=0) / peak,
    ]


def _calibrate(sim, lx, ly):
    """Estimate the scale and variability of translations from mutual neighbors.

    Length totals can be biased by unrelated insertions. Estimate the log
    ratio from reliable pairs and shrink towards the global ratio in short
    or poorly aligned documents. Use no externally supplied boundaries.
    """
    n, m = sim.shape
    i = np.arange(n)
    j = sim.argmax(1)
    keep = sim.argmax(0)[j] == i
    i, j = i[keep], j[keep]
    a, b = np.diff(lx), np.diff(ly)
    ratio = np.log(lx[-1] / ly[-1])
    samples = np.log(a[i] / b[j])
    center = np.median(samples)
    weight = len(i) / (len(i) + 5)
    ratio = weight * center + (1 - weight) * ratio
    spread = weight * 1.4826 * np.median(np.abs(samples - center)) + (1 - weight) * 0.3
    similarities = sim[i, j]
    level = np.median(similarities)
    scatter = max(0.08, 1.4826 * np.median(np.abs(similarities - level)))
    return ratio, np.clip(spread, 0.12, 0.7), level, scatter


def features(texts, vectors, guide, radius=4, *, probes=None, atoms=None):
    """Construct feature rows for candidate edges. Keep order in sync with the fitted weights."""
    (x, lx, ex, wx, nx), (y, ly, ey, wy, ny) = (_sides(t, v) for t, v in zip(texts, vectors))
    n, m = len(x), len(y)
    width = m + 1
    grid = _grid(guide, n, m, radius)
    sim = x @ y.T
    ratio, spread, level, scatter = _calibrate(sim, lx, ly)
    back = float(sim.mean())
    rx, ry = sim.max(1), sim.max(0)
    peak = max(0.16, float(np.median(np.r_[rx, ry])) - back)
    typical = np.clip((min(np.median(np.diff(lx)), np.median(np.diff(ly))) - 20) / 70, 0, 1)
    mat = np.pad(sim, 1, constant_values=back)
    pooled = np.pad((sim.astype(float) * wx[:, None] * wy).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    # Estimate the expected cosine of an unrelated group of the same
    # size. Pooling near-parallel embeddings can inflate the raw cosine.
    px, py = _prefix(wx), _prefix(wy)

    if atoms is not None:
        flow = _transport(atoms, peak)
        (xf, xs), (yf, ys) = atoms
        first = xf[xs[:-1]] @ yf[ys[:-1]].T
        last = xf[xs[1:] - 1] @ yf[ys[1:] - 1].T
        left_good = first.max(1)
        right_good = first.max(0)
        left_end = last.max(1)
        right_end = last.max(0)

    # Compare the conserved lengths of the opening and closing clauses.
    # A combined length match can hide two incompatible constituent lengths.
    def edges(lines, total):
        parts = [split_sentences(t) or [t] for t in lines]
        return (
            np.array([[max(1, len("".join(p[k].split()))) for k in (0, -1)] for p in parts]) / total
        )

    marks = _landmarks(texts)
    leadx, leady = edges(texts[0], lx[-1]), edges(texts[1], ly[-1])
    starts, ends, blocks, scores = [], [], [], []
    for a, b in STEPS:
        if a > n or b > m:
            continue
        i, j = np.nonzero(grid[: n + 1 - a, : m + 1 - b] & grid[a:, b:])
        if not len(i):
            continue
        u, v = i + a, j + b
        starts.append(i * width + j)
        ends.append(u * width + v)
        if not a or not b:
            blocks.append(None)
            scores.append(np.zeros(len(i)))
            continue
        raw = pooled[u, v] - pooled[u, j] - pooled[i, v] + pooled[i, j]
        cos = np.clip(raw / np.maximum(nx[i, a] * ny[j, b], 1e-8), -1, 1)
        scores.append(cos)
        sa = (lx[u] - lx[i]) / lx[-1]
        sb = (ly[v] - ly[j]) / ly[-1]
        diff = 1 - np.minimum(sa, sb) / np.maximum(sa, sb)
        hits = sim[(i[:, None] + np.arange(a))[:, :, None], (j[:, None] + np.arange(b))[:, None, :]]
        inside = np.column_stack((hits.max(2), hits.max(1)))
        ideal = np.column_stack((rx[i[:, None] + np.arange(a)], ry[j[:, None] + np.arange(b)]))
        regret = ideal - inside
        worst = inside.min(1) - back
        mean = inside.mean(1) - back
        best = inside.max(1) - back
        across = np.stack([mat[i, j + 1], mat[i + 1, j], mat[u + 1, v], mat[u, v + 1]]) - back
        cross = across.mean(0)
        delta = np.abs((ex[u] - ex[i]) - (ey[v] - ey[j]))
        size = a + b
        one = np.ones(len(i))
        baseline = (
            back * ((px[u] - px[i]) * (py[v] - py[j])) / np.maximum(nx[i, a] * ny[j, b], 1e-8)
        )
        z = cos - baseline.clip(-0.1, 0.75)
        digit_cost = np.minimum(2, delta[:, :10].sum(1))
        # Prior: evaluate the bridge that is lost when a cut moves.
        adj = (mat[i, j + 1] * 1.0 + mat[i + 1, j] + mat[u + 1, v] + mat[u, v + 1]) / 4 - 0.15
        anchor = (
            cos
            - 0.15
            - 0.35 * adj
            - (0.18 + 0.12 * typical) * diff
            + (0.09 - 0.04 * typical) * size
        )
        support = np.maximum(0.0, mean - 0.25 * peak)
        pa = ex[u, 13] - ex[i, 13]
        pb = ey[v, 13] - ey[j, 13]
        cuts = np.minimum(3, np.abs(pa - pb))
        internal = ((pa > a) | (pb > b)).astype(float)
        # A many-to-many match needs evidence beyond a count advantage.
        extra = []
        if atoms is not None:
            # A change of partner after splitting a unit is evidence of a
            # bad merge. Measure both endpoints against competing matches.
            start_hit = first[i, j]
            end_hit = last[u - 1, v - 1]
            head = start_hit - sim[i, j]
            tail = end_hit - sim[u - 1, v - 1]
            missing = left_good[i] + right_good[j] - 2 * start_hit
            missing += left_end[u - 1] + right_end[v - 1] - 2 * end_hit
            span = np.minimum(start_hit, end_hit) - back
            extra.extend(
                [
                    (head + tail) / peak,
                    (head + tail) * (size == 2),
                    span / peak,
                    span * (size == 2),
                    missing,
                    missing / peak,
                    (start_hit + end_hit - 2 * back) / peak,
                    span * internal,
                ]
            )
        if probes is not None:
            gain, contribution = _contribution(probes, pooled, nx, ny, i, j, a, b, cos, peak)
            extra.extend([gain, gain * (size - 2), gain * worst, gain * z])
            extra.extend(contribution)
        if atoms is not None:
            extra.extend(_coverage(flow, i, j, u, v, pa, pb))
        residual = np.abs(np.log((lx[u] - lx[i]) / (ly[v] - ly[j])) - ratio)
        dev = np.minimum(residual / spread, 4.0)
        shortfall = np.clip((level - cos) / scatter, -2.0, 4.0)
        extra.extend(
            [
                np.minimum(residual, 1.5),
                dev,
                dev**2 / 4,
                dev * (size == 2),
                dev * shortfall / 4,
                shortfall,
                shortfall * (size == 2),
                np.maximum(shortfall - 1.0, 0.0),
                (cos - back) / max(0.12, level - back),
                one * level,
                one * spread,
            ]
        )
        headx, heady = leadx[i, 0], leady[j, 0]
        tailx, taily = leadx[u - 1, 1], leady[v - 1, 1]
        left_err = 1 - np.minimum(headx, heady) / np.maximum(headx, heady)
        right_err = 1 - np.minimum(tailx, taily) / np.maximum(tailx, taily)
        err = (left_err + right_err) * 0.5
        shape = np.abs(headx / sa - heady / sb) + np.abs(tailx / sa - taily / sb)
        matched = internal * (pa == pb)
        kept = marks[u, v] - marks[i, v] - marks[u, j] + marks[i, j]
        lost = (marks[u, -1] - marks[i, -1] + marks[-1, v] - marks[-1, j]) - 2 * kept
        blocks.append(
            np.column_stack(
                [
                    one,
                    one * min(size - 2, 1),
                    one * (min(a, b) > 1),
                    z,
                    z / peak,
                    z**2,
                    cross,
                    worst,
                    mean,
                    best,
                    worst / peak,
                    mean / peak,
                    regret.max(1),
                    regret.sum(1),
                    regret.max(1) / peak,
                    diff,
                    diff**2,
                    diff * typical,
                    diff * (size == 2),
                    digit_cost,
                    np.minimum(2, delta[:, 10:12].sum(1)),
                    np.minimum(2, delta[:, 12]),
                    one * typical,
                    anchor,
                    support * size,
                    support,
                    (worst - 0.2 * peak) * size,
                    cuts,
                    cuts * internal,
                    cuts * typical,
                    internal,
                    internal * (size == 2),
                    np.minimum(3, delta[:, 14]),
                    np.minimum(2, delta[:, 15]),
                    np.minimum(2, delta[:, 16]),
                    np.maximum(0, worst / peak - 0.25),
                    np.minimum(0, worst / peak - 0.25),
                    np.minimum(0, mean / peak - 0.5),
                    np.maximum(0, best / peak - 0.85),
                    diff * (np.minimum(sa, sb) * min(n, m)) ** 0.5,
                    diff * internal,
                    shape * internal,
                    matched * shape,
                    internal * err,
                    err * matched,
                    diff * (size > 2) * typical,
                    diff**3,
                    diff * worst / peak,
                    np.minimum(1, cuts) * internal,
                    np.maximum(0, diff - 0.5) * internal,
                    np.minimum(2, kept[:, 0]),
                    np.minimum(2, kept[:, 1]),
                    np.minimum(2, lost[:, 0]),
                    np.minimum(2, lost[:, 1]),
                    np.minimum(1, kept.sum(1)) * (size == 2),
                    *extra,
                ]
            ).astype(np.float32)
        )
    f = next(block for block in blocks if block is not None).shape[1]
    for k, block in enumerate(blocks):
        if block is None:
            blocks[k] = np.zeros((len(starts[k]), f), dtype=np.float32)
    return Lattice(
        n,
        m,
        np.concatenate(starts),
        np.concatenate(ends),
        np.concatenate(blocks),
        np.concatenate(scores),
    )


class Lattice:
    """Grid vertices use row-major IDs. Process equal i+j values in parallel."""

    def __init__(self, n, m, start, end, features, cos):
        self.n, self.m = n, m
        self.start, self.end, self.features, self.cos = start, end, features, cos
        self.states = (n + 1) * (m + 1)

        def order(nodes):
            diag = nodes // (m + 1) + nodes % (m + 1)
            return np.split(np.argsort(diag, kind="stable"), np.cumsum(np.bincount(diag))[:-1])

        self.forward = order(end)
        self.reverse = order(start)[::-1]

    def partition(self, scores):
        """Forward/backward log normalizer and marginal mass of each edge."""
        f = np.full(self.states, -np.inf)
        r = np.full(self.states, -np.inf)
        f[0] = r[-1] = 0
        a, b = self.start, self.end
        for ids in self.forward:
            np.logaddexp.at(f, b[ids], f[a[ids]] + scores[ids])
        for ids in self.reverse:
            np.logaddexp.at(r, a[ids], r[b[ids]] + scores[ids])
        return f[-1], np.exp(f[a] + scores + r[b] - f[-1])

    def decode(self, scores):
        """Maximum additive path. Every edge advances at least one side."""
        best = np.full(self.states, -np.inf)
        best[0] = 0
        a, b = self.start, self.end
        for ids in self.forward:
            np.maximum.at(best, b[ids], best[a[ids]] + scores[ids])
        if not np.isfinite(best[-1]):
            raise ValueError("No complete alignment")
        trace = np.full(self.states, -1, dtype=int)
        ok = best[a] + scores == best[b]
        trace[b[ok]] = np.flatnonzero(ok)
        path = []
        k = self.states - 1
        while k:
            edge = trace[k]
            if edge < 0:
                raise RuntimeError("Missing alignment backpointer")
            path.append(edge)
            k = a[edge]
        return path[::-1]

    def link(self, edge):
        i, j = divmod(int(self.start[edge]), self.m + 1)
        u, v = divmod(int(self.end[edge]), self.m + 1)
        return tuple(range(i, u)), tuple(range(j, v))
