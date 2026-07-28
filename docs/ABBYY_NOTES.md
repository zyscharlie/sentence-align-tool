# Notes from ABBYY Aligner 2 (local study)

Source install inspected under `~/openclaw-data/abbyy/` and
`~/openclaw-data/abbyy-extracted/`, plus the prior write-up
`ABBYY_Aligner_分析.md`.

## What we borrowed (ideas, not code)

| ABBYY idea | Our implementation |
|---|---|
| Structure → paragraph → sentence cascade | `clean` → paragraph DP → sentence DP |
| Language-specific abbreviation splitting | Expanded `align/segment.py` lexicon + citation glue (法律-mined) |
| Gale-Church length prior | `align/dp.py` length term |
| 1:1 / 1:2 / 2:1 (+ wider N:M) | Banded DP with merges up to 3 |
| Bilingual dictionaries (`.abd`) for anchors | Replaced by **LaBSE** multilingual embeddings (109 langs) |
| Confidence / review queue | `needs_review` + GUI filter / F3 |

## Why not ship ABBYY binaries

Proprietary Windows binaries + license files. We keep a pure Python/MIT stack
that covers the language intersection LaBSE supports, without redistributing
ABBYY assets.
