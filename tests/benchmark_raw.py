"""English to FLORES-101 workbook-style cells with and without line boundaries."""

import argparse
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from align.pipeline import AlignConfig, align_document
from align.dp import DPAligner
from benchmark_multilingual import counts, f1, load, write

LANGS = ("zho_simpl deu fra spa rus jpn ara hin ben guj urd npi amh khm mya tha "
         "hye kat swh yor wol ckb pus orm ibo zul").split()


def spans(pairs):
    """Score only exact matches of both input spans, including repeated text."""
    left = right = 0
    result = set()
    for a, b in pairs:
        end_a = left + len("".join(a.split()))
        end_b = right + len("".join(b.split()))
        result.add((left, end_a, right, end_b))
        left, right = end_a, end_b
    return result


def evaluate_cells(root, segmented, *, count_incomplete=False, precision=False):
    os.environ["ALIGN_LLM_REFINE"] = "0"
    sep = "\n" if segmented else " "
    kwargs = {"presegmented": True} if segmented else {}
    config = AlignConfig()
    dp = DPAligner(band_margin=config.band_margin, skip_penalty=config.skip_penalty,
                       **({"precision": True} if precision else {}))
    src = load(root, "eng")[:64]
    for lang in LANGS:
        tgt = load(root, lang)[:64]
        total = np.zeros(3, dtype=int)
        incomplete = 0
        for i in range(0, len(src), 16):
            a, b = src[i:i+16], tgt[i:i+16]
            doc = align_document(sep.join(a), sep.join(b), {}, aligner=dp, **kwargs)
            # Check both inputs independently of the application's own
            # normalization rules, which differed in older releases.
            intact = all("".join("".join(r[key] for r in doc.rows).split())
                         == "".join("".join(lines).split())
                         for key, lines in (("src", a), ("tgt", b)))
            if not intact and not count_incomplete:
                raise ValueError(f"Reconstruction failure for {lang}, block {i // 16}")
            observed = spans((r["src"], r["tgt"]) for r in doc.rows)
            score = counts(observed, spans(zip(a, b)))
            if not intact:
                incomplete += 1
                score[0] = 0  # Positions are unreliable when text went missing.
            total += score
        yield dict(target=lang, f1=f1(total), correct=total[0], predicted=total[1],
                   gold=total[2], incomplete_blocks=incomplete)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--presegmented", action="store_true")
    parser.add_argument("--count-incomplete", action="store_true",
                        help="Score incomplete blocks with zero hits instead of stopping")
    parser.add_argument("--precision", action="store_true", help="Use the local precision pass")
    args = parser.parse_args()
    write(evaluate_cells(args.root, args.presegmented, count_incomplete=args.count_incomplete, precision=args.precision))
