"""Additional randomly edited FLORES-101 passages, with exact full and selective metrics."""

import argparse
from collections import Counter
from pathlib import Path
import random
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from align.clean import clean_text
from align.dp import DPAligner
from align.embed import embed_texts
from benchmark_multilingual import write

LANGUAGES = "eng zho_simpl fra jpn hin zul yor ibo khm mya hau wol tur tha lug luo orm amh umb ckb deu swh".split()


def edited(source, target, rng):
    # Adjacent omissions are allowed. Keep the last sentence if a fusion
    # would extend past the end of a block.
    sides = [[], []]
    gold = set()
    k = 0
    while k < len(source):
        sizes = [1, 1]
        side = rng.randrange(2)
        prob = rng.random()
        if prob < 0.13:
            sizes[side] = 0
        elif prob < 0.30 and k + 1 < len(source):
            sizes[side] = 2
        width = max(sizes)
        link = []
        for output, text, size in zip(sides, (source, target), sizes):
            start = len(output)
            if size == 1 and width == 2:
                output.append(" ".join(text[k : k + 2]))
            else:
                output.extend(text[k : k + size])
            link.append(tuple(range(start, len(output))))
        gold.add(tuple(link))
        k += width
    return sides, gold


def measure(path, reference, n, m):
    for size, field in ((n, "src_indices"), (m, "tgt_indices")):
        if [i for step in path for i in getattr(step, field)] != list(range(size)):
            raise ValueError("Broken ordered cover")
    predicted = {(p.src_indices, p.tgt_indices) for p in path}
    keep = {(p.src_indices, p.tgt_indices) for p in path if not p.needs_review}
    return Counter(
        correct=len(predicted & reference),
        predicted=len(predicted),
        gold=len(reference),
        accepted=len(keep),
        accepted_correct=len(keep & reference),
    )


def run(root, encode=embed_texts):
    rng = random.Random(17341)
    docs = {}
    for code in LANGUAGES:
        lines = (root / (code + ".dev")).read_text(encoding="utf-8").split("\n")
        if len(lines) not in (997, 998):
            raise ValueError("Expected FLORES-101 dev input")
        docs[code] = [clean_text(s) for s in lines[200:264]]
    pairs = [("eng", k) for k in LANGUAGES[1:]] + [("zho_simpl", k) for k in LANGUAGES[2:]]
    pairs += [("yor", "ibo"), ("amh", "orm"), ("swh", "lug"), ("khm", "mya"), ("swh", "zul")]
    engines = [DPAligner(band_margin=12, precision=flag) for flag in (False, True)]
    for x, y in pairs:
        for a, b in ((x, y), (y, x)):
            counts = [Counter(), Counter()]
            for i in range(0, 64, 16):
                (left, right), g = edited(docs[a][i : i + 16], docs[b][i : i + 16], rng)
                vs = encode(left + right)
                for dp, c in zip(engines, counts):
                    path = dp.align(left, right, src_vecs=vs[: len(left)], tgt_vecs=vs[len(left) :])
                    c.update(measure(path, g, len(left), len(right)))
            row = dict(source=a, target=b)
            for prefix, c in zip(("base", "precision"), counts):
                row.update({prefix + "_" + k: v for k, v in c.items()})
                row[prefix + "_f1"] = round(200 * c["correct"] / (c["predicted"] + c["gold"]), 3)
            yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    write(run(parser.parse_args().root))
