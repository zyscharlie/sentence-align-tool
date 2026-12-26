"""FLORES-101 diagnostic. Reports metric counts and never emits corpus text."""
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from align.clean import clean_text
from align.dp import DPAligner
from align.embed import embed_texts
from align.pipeline import AlignConfig
from align.segment import split_sentences


def f1(c):
    correct, predicted, expected = map(int, c)
    return round(200 * correct / max(1, predicted + expected), 2)


def counts(pred, gold):
    return np.array([len(pred & gold), len(pred), len(gold)])


def positions(units):
    """Internal boundaries in non-whitespace characters, ignoring the final stop."""
    return set(np.cumsum([len(re.sub(r"\s", "", t)) for t in units[:-1]]))


def boundaries(lines):
    total = np.zeros(3, dtype=int)
    for start in range(0, len(lines), 16):
        block = lines[start:start+16]
        observed = split_sentences(" ".join(block))
        if "".join("".join(observed).split()) != "".join("".join(block).split()):
            raise ValueError("Segmentation changed the text")
        total += counts(positions(observed), positions(block))
    return total


def load(root, lang, subset="evaluation"):
    lines = (root / f"{lang}.dev").read_text(encoding="utf-8").split("\n")
    if not lines[-1]:
        lines.pop()
    if len(lines) != 997 or any(not t.strip() for t in lines):
        raise ValueError(f"Expected 997 nonempty FLORES-101 dev rows for {lang}")
    rows = {"development": slice(0, 32), "diagnostic": slice(800, 928),
            "evaluation": slice(400, 528)}
    return [clean_text(t) for t in lines[rows[subset]]]


def encode(lines):
    joined = [" ".join(lines[i+j:i+j+2]) for i in range(0, len(lines), 16)
              for j in (2, 7, 12)]
    return embed_texts(lines + joined)


def mixed(left, right, block):
    """One document with 3 fused pairs and one omission in each direction."""
    texts, vectors = [[], []], [[], []]
    gold = set()
    i = 0
    while i < 16:
        sizes = [1, 1]
        if i in (2, 7, 12):
            sizes[(block + (i == 7)) % 2] = 2
        if i in (5, 10):
            sizes[(block + (i == 5)) % 2] = 0
        width = max(sizes)
        link = []
        for k, (lines, vecs) in enumerate((left, right)):
            start = len(texts[k])
            pos = 16 * block + i
            if sizes[k] == 1 and width == 2:
                texts[k].append(" ".join(lines[pos:pos+2]))
                vectors[k].append(vecs[len(lines) + 3*block + (2, 7, 12).index(i)])
            else:
                texts[k].extend(lines[pos:pos+sizes[k]])
                vectors[k].extend(vecs[pos:pos+sizes[k]])
            link.append(tuple(range(start, len(texts[k]))))
        gold.add(tuple(link))
        i += width
    return texts, [np.asarray(v) for v in vectors], gold


def evaluate(dp, left, right, blocks):
    strict, gaps, splits = [np.zeros(3, dtype=int) for _ in range(3)]
    for block in blocks:
        data, vecs, gold = mixed(left, right, block)
        path = dp.align(*data, src_vecs=vecs[0], tgt_vecs=vecs[1])
        pairs = [(p.src_indices, p.tgt_indices) for p in path]
        for k in range(2):
            if [j for pair in pairs for j in pair[k]] != list(range(len(data[k]))):
                raise ValueError("Broken path cover")
        for c, match in ((strict, lambda a, b: True), (gaps, lambda a, b: not a or not b),
                         (splits, lambda a, b: a and b and len(a) + len(b) > 2)):
            c += counts({p for p in pairs if match(*p)}, {p for p in gold if match(*p)})
    return strict, gaps, splits


def run(root, get_vectors=encode, subset="evaluation", *, links_only=False, precision=False):
    blocks = range(2) if subset == "development" else range(8)
    config = AlignConfig()
    dp = DPAligner(band_margin=config.band_margin, skip_penalty=config.skip_penalty,
                       **({"precision": True} if precision else {}))
    data = {}
    cuts = {}
    for f in sorted(root.glob("*.dev")):
        key = f.stem
        lines = load(root, key, subset)
        data[key] = (lines, get_vectors(lines))
        if not links_only:
            cuts[key] = boundaries(lines)
    if len(data) != 102 or "eng" not in data or "zho_simpl" not in data:
        raise ValueError("Supply the complete 102-file FLORES-101 dev directory")

    directions = [("eng", key) for key in data if key != "eng"]
    directions += [("zho_simpl", key) for key in data if key not in ("eng", "zho_simpl")]
    directions += [
        ("deu", "fra"), ("hin", "ben"), ("hin", "npi"), ("amh", "orm"),
        ("swh", "lug"), ("swh", "zul"), ("yor", "ibo"), ("khm", "mya"),
        ("tha", "lao"), ("urd", "pus"), ("ara", "ckb"), ("wol", "ful"),
    ]
    for x, y in directions:
        for a, b in ((x, y), (y, x)):
            c, g, s = evaluate(dp, data[a], data[b], blocks)
            row = {"source": a, "target": b}
            metrics = {} if links_only else {"target_boundary": cuts[b]}
            metrics.update(link=c, gap=g, split_merge=s)
            for key, score in metrics.items():
                row[key + "_f1"] = f1(score)
                for name, value in zip(("correct", "predicted", "gold"), score):
                    row[key + "_" + name] = int(value)
            yield row


def write(rows):
    writer = None
    for row in rows:
        if writer is None:
            writer = csv.DictWriter(sys.stdout, fieldnames=row, lineterminator="\n")
            writer.writeheader()
        writer.writerow(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="FLORES-101 dev directory with 102 .dev files")
    parser.add_argument("--subset", choices=["development", "diagnostic", "evaluation"], default="evaluation")
    parser.add_argument("--links-only", action="store_true",
                        help="Skip splitting, e.g. for older versions that may lose text")
    parser.add_argument("--precision", action="store_true", help="Use the local precision pass")
    args = parser.parse_args()
    write(run(args.root, subset=args.subset, links_only=args.links_only, precision=args.precision))
