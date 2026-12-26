# Sentence alignment accuracy

The evaluation compares the August 2 release (`d09b84a`) with the revised matcher.
Both used the same local LaBSE vectors, the workbook configuration and the
adjudicated [MAC corpus](https://github.com/bfsujason/mac/tree/64858bb9b679e0954326a959931b30860599c6a0).
The six development chapters informed the initial scoring settings. Later
changes for multilingual input used [additional data](multilingual.md).
The 24 test chapters were scored separately and reused for regression checks.

| MAC test | Exact links | Predicted links | Gold links | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| August release | 3,647 | 4,598 | 4,394 | 79.32% | 83.00% | 81.12% |
| Revised | 3,979 | 4,493 | 4,394 | 88.56% | 90.56% | 89.55% |

A link counts only if both index sequences match exactly, including empty sides.
Counts are pooled across chapters, following the [strict evaluator](https://github.com/bfsujason/aligner-eval/blob/main/utils/eval.py).
The 24 reconstructed gold files matched the GitHub gold files. Input sentences
came from MAC XML. The test uses provided boundaries and bypasses Excel parsing,
paragraph grouping, automatic sentence splitting and additional MT columns.

Correct 1-to-4 links rose from zero to 71 of 88. Correct 2-to-2 links
rose from 3 to 33 of 84. Of 49 one-sided links, 11 were recovered.
The ordered matcher cannot reproduce crossing translations. Review skipped text,
reordered clauses and other ambiguous groups before using them as training pairs.

## Comparison with other tools

The [published MAC results](https://github.com/bfsujason/aligner-eval#experiments-on-the-mac-corpus)
give 90.9% F1 for [Bertalign](https://github.com/bfsujason/bertalign) and
87.3% for [Vecalign](https://github.com/thompsonb/vecalign). These are author
results, not local reruns. Bertalign identifies likely one-to-one anchors before
its many-to-many pass. It is a strong candidate for long bilingual texts.
Vecalign targets very long documents with a multiscale search.
[Bertalign-Fast](https://github.com/bfsujason/bertalign_fast) uses static word
embeddings for CPU efficiency and reports 88.1% on MAC. Its [scorer](https://github.com/bfsujason/bertalign_fast/blob/main/bertalign_fast/eval.py)
handles gap recall differently. Treat rankings as indicative.

For multi-column workbooks, keep the current application. It attaches all MT
systems to one reference, carries domain and identifier fields through the
pipeline, and checks reconstruction independently in each column.

## Reproduce

Use the project virtual environment and a local checkout of MAC.
The offline flag assumes the LaBSE weights are already cached.

```sh
HF_HUB_OFFLINE=1 .venv/bin/python tests/benchmark_mac.py /path/to/mac --split dev
HF_HUB_OFFLINE=1 .venv/bin/python tests/benchmark_mac.py /path/to/mac --split test
```

For a workbook with sheets `en-to-do` and `zh-to-do`, use the optional smoke test.
It selects one document per domain plus a few missing translations, punctuation
cases and initial documents. It prints aggregate results only.

```sh
HF_HUB_OFFLINE=1 .venv/bin/python tests/test_pipeline_smoke.py /path/to/workbook.xlsx --domains
```

In the local sample, 66 documents produced 1,349 rows and 24 review flags.
All 66 reconstructed correctly after normalization. This check has no human
sentence labels, so review rate and reconstruction cannot measure accuracy.
