"""Reproduce the single structural model from local training data only."""

import argparse
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from align.dp import DPAligner
from align.embed import embed_texts
from align.precision import evidence, choose, adapt
from align.structured import PRIOR, features
from benchmark_mac import documents
from benchmark_multilingual import load


def reference(a, b, gold):
    """Yield monotone runs of exact reference links, skipping crossing spans."""
    i = j = left = right = 0
    path = []
    while i < len(a) or j < len(b):
        moves = [
            (len(x), len(y))
            for x, y in gold
            if (x or y) and x == tuple(range(i, i + len(x))) and y == tuple(range(j, j + len(y)))
        ]
        if not moves:
            if path:
                yield slice(left, i), slice(right, j), path
            path = []
            later = [(x[0], y[0]) for x, y in gold if x and y and x[0] > i and y[0] > j]
            if not later:
                return
            i, j = left, right = min(later, key=sum)
            continue
        u, v = min(moves)
        path.append((u, v))
        i += u
        j += v
    if path:
        yield slice(left, i), slice(right, j), path


langs = "eng zho_simpl lug deu orm fra hin wol mya swh ara ben umb luo lin ful ckb yor amh khm jpn tha urd spa".split()


def samples(root, seed, count, first, stop):
    """Draw independent document lengths, language pairs, omission and merge rates."""
    ds = {k: load(root, k, "diagnostic") for k in langs}
    rng = np.random.default_rng(seed)
    for _ in range(count):
        lang = rng.choice(langs, size=2, replace=False)
        units = [[], []]
        path = []
        length = int(rng.integers(12, min(38, stop - first) + 1))
        i = int(rng.integers(first, stop - length + 1))
        last = i + length
        drop = rng.uniform(0, 0.3)
        join = rng.uniform(0, 0.35)
        while i < last:
            sizes = [1, 1]
            side = int(rng.integers(2))
            if rng.random() < drop:
                sizes[side] = 0
            elif i + 1 < last and rng.random() < join:
                sizes[side] = 2
            width = max(sizes)
            for j, k in enumerate(lang):
                lines = ds[k]
                if width == 2 and sizes[j] == 1:
                    units[j].append(" ".join(lines[i : i + 2]))
                else:
                    units[j].extend(lines[i : i + sizes[j]])
            i += width
            path.append(tuple(sizes))
        yield (*units, path)


def splits(root):
    yield samples(root, 193, 180, 0, 96)
    yield samples(root, 194, 48, 96, 128)
    yield samples(root, 195, 132, 0, 128)


def simulated(seq):
    for a, b, path in seq:
        i = j = 0
        gold = set()
        for u, v in path:
            gold.add((tuple(range(i, i + u)), tuple(range(j, j + v))))
            i += u
            j += v
        yield ([a, b], gold)


def example(doc, encode, validation):
    (a, b), gold = doc
    mat = encode(a + b)
    x, y = mat[: len(a)], mat[len(a) :]
    seed = DPAligner(band_margin=12).align(a, b, src_vecs=x, tgt_vecs=y)
    atoms, (xx, yy, ax, ay) = evidence((a, b), (x, y), seed, encode)
    if validation:
        yield (
            features(
                (a, b),
                (x, y),
                [(step.src_n, step.tgt_n) for step in seed],
                3,
                probes=(xx, yy, ax, ay),
                atoms=atoms,
            ),
            gold,
        )
        return
    for lx, ly, path in reference(a, b, gold):
        pieces = []
        for (vec, idx), span in zip(atoms, (lx, ly)):
            offsets = idx[span.start : span.stop + 1]
            pieces.append((vec[offsets[0] : offsets[-1]], offsets - offsets[0]))
        yield case(a[lx], b[ly], x[lx], y[ly], path, pieces, (xx, yy, ax[lx], ay[ly]))


def case(a, b, x, y, path, atoms, probes):
    lat = features((a, b), (x, y), path, 1, probes=probes, atoms=atoms)
    ds = np.array([u * (len(b) + 1) + v for u, v in path])
    ends = ds.cumsum()
    mask = np.isin(lat.end * lat.states + lat.start, ends * lat.states + ends - ds)
    if mask.sum() != len(path):
        raise ValueError("Training path outside lattice")
    lat.features = lat.features.astype(float)
    return lat, lat.features[mask].sum(0)


def train(cases, reg):
    """Minimize regularized negative log likelihood of entire reference paths."""
    prior = np.zeros(cases[0][1].size)
    prior[PRIOR] = 12.0

    def objective(w):
        grad = reg * (w - prior)
        loss = reg * (w - prior) @ (w - prior) / 2
        for lattice, gold in cases:
            log_z, p = lattice.partition(lattice.features @ w)
            grad += lattice.features.T @ p - gold
            loss += log_z - gold @ w
        return loss, grad

    result = minimize(
        objective, prior, method="BFGS", jac=True, options={"maxiter": 180, "gtol": 0.005}
    )
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def score(cases, w, adjust=False):
    counts = np.zeros(3, int)
    for graph, gold in cases:
        values = graph.features @ w
        indices, _ = choose(graph, adapt(graph, values) if adjust else values)
        pred = {graph.link(i) for i in indices}
        counts += [len(gold & pred), len(pred), len(gold)]
    return 200 * counts[0] / sum(counts[1:])


def fit(mac, root, encode):
    natural = list(documents(mac, "dev"))
    train_set, valid_set, additional = [list(simulated(seq)) for seq in splits(root)]

    def graphs(data, validation=False):
        return [c for d in data for c in example(d, encode, validation)]

    train_cases = graphs(natural[:4] + train_set)
    validation = [graphs(group, True) for group in (natural[4:], valid_set)]
    best = (-1, None)
    weights = {}
    for reg in (0.08, 0.35, 1.5):
        w = weights[reg] = train(train_cases, reg)
        a, b = [score(group, w) for group in validation]
        print("reg", reg, "development F1", a, b, flush=True)
        best = max(best, ((a + b) / 2, reg))
    print("Selected regularization", best[1], flush=True)
    w = weights[best[1]]
    print(
        "After document adjustment",
        *[score(group, w, adjust=True) for group in validation],
        flush=True,
    )
    del validation
    train_cases.extend(graphs(natural[4:] + valid_set + additional))
    return train(train_cases, best[1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mac", type=Path)
    parser.add_argument("flores", type=Path)
    args = parser.parse_args()
    cache = {}

    def encode(texts, **kwargs):
        missing = list(dict.fromkeys(s for s in texts if s not in cache))
        if missing:
            cache.update(zip(missing, embed_texts(missing, **kwargs), strict=True))
        return np.stack([cache[s] for s in texts])

    print(fit(args.mac, args.flores, encode).round(8).tolist())
