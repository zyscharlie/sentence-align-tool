"""Model-free checks for text boundaries, scoring and line-based input."""
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from align.clean import clean_text
from align.dp import DPAligner, _weak_match_scale
from align.pipeline import AlignConfig, align_dataframe, align_document
from align.segment import split_sentences
from cli import _build_config, build_parser, main


class TestMultilingual(unittest.TestCase):
    def test_boundaries(self):
        for first, second in [
            ("সে এল।", "আমি গেলাম।"), ("आज धूप है।", "कल बारिश होगी।"),
            ("ठीक छ।", "आज हो।"), ("کیا ہوا؟", "سب ٹھیک ہے۔"),
            ("وہ گھر پر ہے-", "سب ٹھیک ہے۔"),
            ("እንዴት ነህ፧", "ደህና ነኝ።"), ("សួស្តី។", "អរគុណ។"),
            ("နေကောင်းလား။", "နေကောင်းပါတယ်။"), ("Այո։", "Ոչ։"),
            ("Այո:", "Ոչ:"), ("გამარჯობა.", "როგორ ხარ?"),
            ("«أين؟»", "هنا."), ("Γιατί;", "Έτσι."),
            ("„Ja.“", "Danach ging er."), ("It cost 3.14.", "2020 was different."),
        ]:
            with self.subTest(first=first):
                self.assertEqual(split_sentences(clean_text(first + " " + second)),
                                 [clean_text(first), clean_text(second)])
        self.assertEqual(split_sentences("いいね！？」次。"), ["いいね！？」", "次。"])
        self.assertEqual(split_sentences("Wait; continue."), ["Wait; continue."])

    def test_language_metadata_and_mode(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.assertEqual(main(["languages"]), 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(len(set(data["embedding_languages"])), 109)
        self.assertEqual(set(data["experimental_languages"]), {"ps", "sd"})
        self.assertEqual(data["count"], len(set(data["languages"])))
        args = ["align", "-i", "in.xlsx", "-o", "out.xlsx"]
        for extra in ([], ["--presegmented"]):
            self.assertEqual(_build_config(build_parser().parse_args(args + extra)).presegmented,
                             bool(extra))

    def test_weak_signal_and_review(self):
        eye = np.eye(8, dtype=np.float32)
        x = eye[:4]
        y = 0.25 * x + np.sqrt(1 - 0.25**2) * eye[4:]
        self.assertGreater(_weak_match_scale(x, y), 0)
        self.assertEqual(_weak_match_scale(x, y), _weak_match_scale(y, x))
        self.assertEqual(_weak_match_scale(x, x), 0)
        self.assertEqual(_weak_match_scale(x, eye[4:]), 0)
        path = DPAligner().align(list("abcd"), list("甲乙丙丁"), src_vecs=x, tgt_vecs=y)
        self.assertEqual([p.align_type for p in path], ["1:1"] * 4)
        self.assertTrue(all(p.needs_review and abs(p.score - .25) < 1e-6 for p in path))

    @patch.dict(os.environ, {"ALIGN_LLM_REFINE": "0"})
    @patch("align.pipeline.embed_texts")
    def test_too_few_boundaries_need_review(self, embed):
        embed.side_effect = lambda texts, **kw: np.ones((len(texts), 2))
        result = align_document("One. Two. Three. Four. Five. Six. Seven.", "วันนี้อากาศดี", {})
        self.assertTrue(result.integrity.ok)
        self.assertTrue(result.rows)
        self.assertTrue(all(r["needs_review"] for r in result.rows))

    @patch.dict(os.environ, {"ALIGN_LLM_REFINE": "0"})
    @patch("align.pipeline.embed_texts")
    def test_supplied_lines_and_gap(self, embed):
        a, b = "เช้า\nเย็น", "Morning. Early.\nEvening"
        lookup = {"เช้า": [1, 0], "เย็น": [0, 1], "Morning. Early.": [1, 0],
                  "Evening": [0, 1], "Extra": [-1, -1]}
        embed.side_effect = lambda texts, **kw: np.array([lookup[t] for t in texts])
        config = AlignConfig(mt_cols=["other"], meta_cols=[], presegmented=True)
        out, stats = align_dataframe(pd.DataFrame([dict(src=a, tgt=b, other=a)]), config)
        self.assertEqual(stats["integrity_failures"], 0)
        self.assertEqual(out.src.tolist(), a.splitlines())
        self.assertEqual(out.tgt.tolist(), b.splitlines())
        self.assertEqual(out.other.tolist(), a.splitlines())
        gap = align_document("เช้า\nExtra\nเย็น", b, {}, presegmented=True)
        self.assertTrue(gap.integrity.ok)
        self.assertEqual([r["src_type"] for r in gap.rows], ["1:1", "1:0", "1:1"])
        self.assertTrue(gap.rows[1]["needs_review"])
        self.assertEqual(gap.rows[1]["tgt"], "")


if __name__ == "__main__":
    unittest.main()
