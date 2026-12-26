"""Evaluate pre-segmented parallel corpora with zero-based, two-column link files."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from align.dp import DPAligner
from align.embed import embed_texts
from align.pipeline import AlignConfig


def documents(root, src, tgt):
    files = sorted((root / "gold").glob("*"))
    if not files:
        raise ValueError("No gold files found")
    for f in files:
        cols = [(root / side / f.name).read_text(encoding="utf-8").splitlines()
                for side in (src, tgt)]
        gold = set()
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                a, b = line.split(":")[:2]
                gold.add((tuple(json.loads(a)), tuple(json.loads(b))))
        if not gold or not all(cols):
            raise ValueError(f"Empty reference in {f.name}")
        if any(sorted(j for link in gold for j in link[k]) != list(range(len(col)))
               for k, col in enumerate(cols)):
            print(f"Excluded {f.name} from both directions due to incomplete or duplicate gold IDs",
                  file=sys.stderr)
            continue
        yield f.name, cols, gold


def benchmark(root, src, tgt, *, precision=False):
    dp = DPAligner(band_margin=AlignConfig.band_margin, skip_penalty=AlignConfig.skip_penalty,
                   **({"precision": True} if precision else {}))
    results = []
    for _, (a, b), gold in documents(root, src, tgt):
        vecs = embed_texts(a + b)
        results.append((a, b, gold, vecs[:len(a)], vecs[len(a):]))
    return evaluate(dp, results)


def evaluate(dp, results):
    if not results:
        raise ValueError("No valid gold documents")
    report = {}
    for direction in ("forward", "reverse"):
        accepted = accepted_correct = 0
        matches = predicted = reference = gap_correct = gaps = 0
        for a, b, gold, x, y in results:
            if direction == "reverse":
                a, b, x, y = b, a, y, x
                gold = {(j, i) for i, j in gold}
            links = dp.align(a, b, src_vecs=x, tgt_vecs=y)
            pairs = [(p.src_indices, p.tgt_indices) for p in links]
            for k, col in enumerate([a, b]):
                if [j for link in pairs for j in link[k]] != list(range(len(col))):
                    raise ValueError("Output does not cover input in order")
            keep = {(l.src_indices, l.tgt_indices) for l in links if not l.needs_review}
            accepted += len(keep)
            accepted_correct += len(keep & gold)
            matches += len(gold.intersection(pairs))
            reference += len(gold)
            predicted += len(pairs)
            one_sided = {(i, j) for i, j in gold if not i or not j}
            gaps += len(one_sided)
            gap_correct += len(one_sided.intersection(pairs))
        report[direction] = dict(accepted=accepted, accepted_correct=accepted_correct,
                                 documents=len(results), correct=matches, predicted=predicted,
                                 gold=reference, f1=2*matches/(predicted+reference),
                                 gap_correct=gap_correct, gaps=gaps)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--src", default="src")
    p.add_argument("--tgt", default="tgt")
    p.add_argument("--precision", action="store_true", help="Use the local precision pass")
    args = p.parse_args()
    print(json.dumps(benchmark(args.root, args.src, args.tgt, precision=args.precision), indent=2))
