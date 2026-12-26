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


def features(texts, vectors, guide, radius=4, *, probes=None, atoms=None):
    """Construct feature rows for candidate edges. Keep order in sync with the fitted weights."""
    (x, lx, ex, wx, nx), (y, ly, ey, wy, ny) = (_sides(t, v) for t, v in zip(texts, vectors))
    n, m = len(x), len(y)
    width = m + 1
    grid = _grid(guide, n, m, radius)
    sim = x @ y.T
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
        left, right = atoms
        first = left[0] @ right[0].T
        last = left[1] @ right[1].T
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
            xx, yy, ax, ay = probes
            direct = np.full_like(cos, 0.0)
            aa, bb = ax[i, a], ay[j, b]
            have = (aa >= 0) & (bb >= 0)
            ids = np.where(have)[0]
            for start in range(0, len(ids), 256):
                sel = ids[start : start + 256]
                direct[sel] = np.einsum("ij,ij->i", xx[aa[sel]], yy[bb[sel]])
            gain = np.where(have, direct - cos, 0.0)
            extra.extend([gain, gain * (size - 2), gain * worst, gain * z])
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


def endpoints(texts, lookup):
    parts = [split_sentences(t) or [t] for t in texts]
    return tuple(np.stack([lookup[x[k]] for x in parts]) for k in (0, -1))
