"""Propose missing raw-text boundaries from changes in translation evidence."""

from __future__ import annotations

import numpy as np


def _sequence(scores, positions, expected):
    """Best increasing subset of cuts. Either side may skip any internal cut.

    The reward for a cut compares both neighboring translations with the
    swapped alternative. A weak change is allowed to remain inside a span.
    """
    n, k = scores.shape
    best = np.full((n + 2, k + 2), -np.inf)
    parent = np.zeros_like(best, dtype=int)
    best[0, 0] = 0.0
    for i in range(1, n + 2):
        # A jump consumes several reference units if an intervening break
        # lacks support. Only the final state can consume the last token.
        for j in [k + 1] if i == n + 1 else range(1, k + 1):
            reward = 0.0 if i == n + 1 else scores[i - 1, j - 1] - 0.10
            if reward < 0:
                continue
            step = positions[j] - positions[:j]
            length = expected[i] - expected[:i]
            error = np.abs(np.log(step[None, :] / length[:, None]))
            trials = best[:i, :j] - 0.16 * np.minimum(error, 2.0)
            p, q = divmod(int(trials.argmax()), j)
            parent[i, j] = p * (k + 2) + q
            best[i, j] = trials[p, q] + reward
    steps = [(n + 1, k + 1)]
    while steps[-1] != (0, 0):
        steps.append(divmod(int(parent[steps[-1]]), k + 2))
    return steps[::-1]


def project(dense, sparse, vectors):
    """Split only at whitespace. Preserve every existing break on the sparse side."""
    n = len(dense)
    if not sparse or n < 6 or n > 48 or n < 2 * len(sparse):
        return sparse
    words = [s.split() for s in sparse]
    cuts = np.cumsum([len(row) for row in words])
    tokens = [t for row in words for t in row]
    if len(tokens) < n or len(tokens) > 384:
        return sparse

    def join(a, b):
        return " ".join(tokens[a:b])

    pos = np.cumsum([0] + list(map(len, tokens)))
    length = np.cumsum([0] + [len("".join(s.split())) for s in dense])
    expected = length * (pos[-1] / length[-1])
    # Restrict context to approximately one side of a translation boundary.
    radius = 0.65 * pos[-1] / n
    idx = np.arange(1, len(tokens))
    lo = np.minimum(idx - 1, np.searchsorted(pos, pos[idx] - radius))
    hi = np.maximum(idx + 1, np.searchsorted(pos, pos[idx] + radius, side="right") - 1)
    windows = [join(a, b) for a, b in zip(lo, idx)] + [join(a, b) for a, b in zip(idx, hi)]
    left, right = np.split(vectors(windows), 2)
    ref = vectors(dense)
    scores = 0.5 * (ref[:-1] - ref[1:]) @ (left - right).T
    steps = _sequence(scores, pos, expected)
    if len(steps) - 2 < n / 3:
        return sparse
    # Re-evaluate a few alternatives using the two actual, nonoverlapping
    # spans. Alternate odd and even cuts so neighboring updates cannot cross.
    for parity in (1, 2):
        jobs = []
        spans = []
        for t in range(parity, len(steps) - 1, 2):
            (ia, a), (i, b), (ic, c) = steps[t - 1 : t + 2]
            options = np.arange(a + 1, c)
            change = scores[i - 1, options - 1]
            proximity = np.abs(pos[options] - pos[b]) / (pos[-1] / n)
            quality = change - 0.22 * proximity
            keep = np.argsort(-quality, kind="stable")[:4]
            options = np.unique(np.r_[b, options[keep]])
            spans.extend(join(a, j) for j in options)
            spans.extend(join(j, c) for j in options)
            jobs.append((t, ia, a, i, ic, c, options))
        if not jobs:
            continue
        encoded = vectors(spans)
        k = 0
        for t, ia, a, i, ic, c, options in jobs:
            width = len(options)
            first, second = np.split(encoded[k : k + 2 * width], 2)
            k += 2 * width

            def support(vs, start, end):
                unit = ref[start:end].sum(0)
                return vs @ unit / max(1e-9, np.linalg.norm(unit))

            err = np.abs(np.log((pos[options] - pos[a]) / (expected[i] - expected[ia])))
            err += np.abs(np.log((pos[c] - pos[options]) / (expected[ic] - expected[i])))
            gain = support(first, ia, i) + support(second, i, ic) - 0.10 * err
            steps[t] = (i, int(options[gain.argmax()]))
    chosen = sorted({0, *cuts, *(j for _, j in steps)})
    return [join(a, b) for a, b in zip(chosen, chosen[1:])]


def recover(columns, vectors):
    """Use only the primary pair. MT columns cannot influence its boundaries."""
    a, b = columns["src"], columns["tgt"]
    if len(a) < len(b):
        key, ref, other = "src", b, a
    else:
        key, ref, other = "tgt", a, b
    result = project(ref, other, vectors)
    if len(result) == len(other):
        return False
    columns[key] = result
    return True
