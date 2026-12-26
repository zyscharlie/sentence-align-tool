"""Reproduce the two small structural models from local training data only."""

import argparse
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from align.dp import DPAligner
from align.embed import embed_texts
from align.precision import candidates, table
from align.structured import PRIOR, endpoints, features
from align.segment import split_sentences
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


def index(texts, vecs):
    sub = dict(zip(texts, vecs))
    missing = list(
        dict.fromkeys(t for line in texts for t in split_sentences(line) if t not in sub)
    )
    sub.update(zip(missing, embed_texts(missing)))
    return sub


def prose(root):
    for (a, b), gold in documents(root, "dev"):
        vecs = embed_texts(a + b)
        sub = index(a + b, vecs)
        x, y = vecs[: len(a)], vecs[len(a) :]
        old = DPAligner(band_margin=12).align(a, b, src_vecs=x, tgt_vecs=y)
        strings = [
            " ".join(side[start:stop])
            for side, ss in zip((a, b), candidates(old, len(a), len(b)))
            for start, stop in ss
        ]
        xx, yy, ax, ay = table(old, x, y, embed_texts(strings, batch_size=32))
        for lx, ly, path in reference(a, b, gold):
            probes = (xx, yy, ax[lx], ay[ly])
            yield case(a[lx], b[ly], x[lx], y[ly], path, sub, probes)


def compound(root):
    """Simulate independent edits with varying gap and fusion rates on dev only."""
    keys = "eng zho_simpl lug deu orm fra hin wol mya swh ara ben umb luo lin ful ckb yor amh khm jpn tha urd spa".split()
    ds = {}
    sub = {}
    for code in keys:
        lines = load(root, code, "diagnostic")
        texts = lines + [" ".join(lines[i : i + 2]) for i in range(len(lines) - 1)]
        vectors = embed_texts(texts)
        sub.update(index(texts, vectors))
        ds[code] = (lines, vectors)
    rng = np.random.default_rng(193)
    for _ in range(400):
        lang = rng.choice(keys, size=2, replace=False)
        units = [[], []]
        vecs = [[], []]
        path = []
        i = int(rng.integers(0, 80))
        stop = i + int(rng.integers(10, 47))
        rate = rng.uniform(0, 0.30)
        mix = rng.uniform(0, 0.35)
        while i < stop:
            sizes = [1, 1]
            side = int(rng.integers(2))
            if rng.random() < rate:
                sizes[side] = 0
            elif rng.random() < mix:
                sizes[side] = 2
            width = max(sizes)
            for j, k in enumerate(lang):
                texts, vs = ds[k]
                if width == 2 and sizes[j] == 1:
                    units[j].append(" ".join(texts[i : i + 2]))
                    vecs[j].append(vs[len(texts) + i])
                else:
                    units[j].extend(texts[i : i + sizes[j]])
                    vecs[j].extend(vs[i : i + sizes[j]])
            i += width
            path.append(tuple(sizes))
        yield case(*units, *map(np.array, vecs), path, sub)


def case(a, b, x, y, path, sub, probes=None):
    atoms = [endpoints(t, sub) for t in (a, b)]
    lat = features((a, b), (x, y), path, 1, probes=probes, atoms=atoms)
    ds = np.array([u * (len(b) + 1) + v for u, v in path])
    ends = ds.cumsum()
    mask = np.isin(lat.end * lat.states + lat.start, ends * lat.states + ends - ds)
    if mask.sum() != len(path):
        raise ValueError("Training path outside lattice")
    # Clause shape and lexical landmarks were added only to the compound model.
    if probes is not None:
        lat.features[:, 41:55] = 0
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
        objective, prior, method="BFGS", jac=True, options={"maxiter": 100, "gtol": 0.005}
    )
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=["prose", "compound"])
    parser.add_argument(
        "root", type=Path, help="MAC root for prose or FLORES-101 dev directory for compound"
    )
    args = parser.parse_args()
    cases, reg = (
        (prose(args.root), 0.25) if args.profile == "prose" else (compound(args.root), 0.15)
    )
    print(train(list(cases), reg).round(8).tolist())
