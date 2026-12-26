"""Strict, micro-averaged MAC link scores. No corpus text is written to disk."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from xml.etree import ElementTree as ET


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from align.dp import DPAligner
from align.embed import embed_texts
from align.pipeline import AlignConfig


def documents(root, split):
    paths = sorted((root / split / "intertext").glob("*_zh.*_en.xml"))
    expected = 6 if split == "dev" else 24
    if len(paths) != expected:
        raise ValueError(f"Expected {expected} adjudicated MAC files, found {len(paths)}")
    for path in paths:
        prefix, zh, en, _ = path.name.split(".")
        texts = []
        for suffix in (zh, en):
            tree = ET.parse(path.with_name(f"{prefix}.{suffix}.xml"))
            texts.append([s.text or "" for s in tree.iterfind("p/s")])
        gold = set()
        for link in ET.parse(path).iterfind("link"):
            # InterText stores target before source and uses one-based IDs.
            sides = link.attrib["xtargets"].split(";")
            gold.add(tuple(tuple(int(x.split(":")[1]) - 1 for x in side.split())
                           for side in reversed(sides)))
        for k, column in enumerate(texts):
            # Human annotations can contain crossing links. Preserve their order.
            if sorted(j for link in gold for j in link[k]) != list(range(len(column))):
                raise ValueError(f"Gold coverage failure in {path.name}")
        yield texts, gold


def benchmark(root, split, *, precision=False):
    config = AlignConfig()
    aligner = DPAligner(band_margin=config.band_margin, skip_penalty=config.skip_penalty,
                       **({"precision": True} if precision else {}))
    correct = predicted = reference = accepted = accepted_correct = 0
    for texts, gold in documents(root, split):
        src, tgt = texts
        vecs = embed_texts(src + tgt)
        links = aligner.align(src, tgt, src_vecs=vecs[:len(src)], tgt_vecs=vecs[len(src):])
        pairs = [(l.src_indices, l.tgt_indices) for l in links]
        for k, column in enumerate(texts):
            if [i for pair in pairs for i in pair[k]] != list(range(len(column))):
                raise ValueError("Predicted links dropped, duplicated or reordered units")
        keep = {(l.src_indices, l.tgt_indices) for l in links if not l.needs_review}
        accepted += len(keep)
        accepted_correct += len(keep & gold)
        correct += len(gold.intersection(pairs))
        predicted += len(pairs)
        reference += len(gold)
    return dict(split=split, accepted=accepted, accepted_correct=accepted_correct, correct=correct, predicted=predicted, gold=reference,
                precision=correct / predicted, recall=correct / reference,
                f1=2 * correct / (predicted + reference))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Checkout of github.com/bfsujason/mac")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--precision", action="store_true", help="Use the local precision pass")
    args = parser.parse_args()
    print(json.dumps(benchmark(args.root, args.split, precision=args.precision), indent=2))
