# Precision mode at `7839ac8`

This is the previous comparison. See [the experiment report](general-alignment.md)
for the current branch. Run the historical fitting commands on `7839ac8`.

Use `--precision --presegmented` on local workbooks with one sentence per
content line in every text column. Keep a whole document in a row. Both
options are also available in the GUI. The default path is unchanged.

**The 99% result depends on the task.** The second pass exceeds 99% exact-link
F1 on the Chinese–Japanese government documents and the original controlled
multilingual stress test. Fresh random edits, literary translations and raw
paragraphs are harder. Keep human review in the workflow.

## Results with reference links

Each row compares the default matcher from local revision `89b7dc1` with
precision mode on the same units. These results include every prediction,
including gaps and rows marked for review. F1 equals twice the exact matches
divided by the sum of predicted and reference links. The last two columns
give separate figures for the predictions that passed the review filter.

| Reference | Default F1 | Precision mode F1 | Hits / predicted / reference | Accepted | Correct among accepted |
|---|---:|---:|---:|---:|---:|
| Chinese → Japanese, Gov | 98.76% | **99.27%** | 1,759 / 1,773 / 1,771 | 86.18% | 1,526/1,528 (99.87%) |
| English → Icelandic, ParIce | 94.78% | 94.97% | 472 / 490 / 504 | 61.22% | 299/300 (99.67%) |
| German → French, Berg | 93.78% | 94.48% | 325 / 344 / 344 | 71.80% | 247/247 (100%) |
| Chinese → English, MAC test | 89.55% | 91.83% | 4,067 / 4,464 / 4,394 | 46.46% | 2,055/2,074 (99.08%) |

Reversing these inputs gave the same counts. Counting each document once,
4,127 of 4,149 accepted predictions were correct (99.47% precision).
That covers 58.68% of all 7,071 predictions. Of 79 reference gaps only
21 were recovered. Gap counts by corpus were 0/1, 3/20, 5/9 and 13/49
in table order. A small sample with zero observed errors can still have
errors in production.

The [source corpora and exclusions](multilingual.md) are unchanged. We
compared settings on Gov, Berg and ParIce during development. MAC test
chapters were excluded from fitting. The human annotators agreed at 99.24%
strict F1 with each other on MAC test before adjudication. This gives context
for the remaining 7.41 point gap on literary texts.

## Controlled stress tests

| Supplied boundaries | Default | Precision mode |
|---|---:|---:|
| [426 directions with fixed edits](precision-directions.csv) | 95.27% | 99.18% |
| [92 directions with fresh random edits](precision-random.csv) | 91.26% | 97.80% |

The first test uses FLORES-101 dev rows 401–528 with the original
[edit pattern](multilingual.md). There were 43,939 hits, 44,303 predictions
and 44,304 reference links. Of 426 directions, 333 reached 99% or higher,
265 improved and three declined (Croatian → English, Kabuverdianu → English
and Thai → English). Yoruba → Igbo reached 100%, Amharic → Oromo reached
96.62% and simplified Chinese → Umbundu reached 83.81%. The latter remains
unsafe for unattended use. Directions reuse content and differ in difficulty.
The aggregate is a development result. We used it while comparing designs.

For a separate check after choosing the weights, we used previously unused
rows 201–264 across 22 language files. In each block, each step has a 13%
chance of omitting one side and a 17% chance of joining two lines on one
side when a second line exists. Both the side and location vary. The fixed
random seed is 17341. There were 4,932 hits, 5,026 predictions and 5,060
reference links. Of 3,373 accepted predictions, 3,371 were correct (99.94%
at 67.11% coverage). These are synthetic edits to parallel text. Naturally
occurring omissions and reordering need independent evaluation.

## Raw text and review workload

[Raw paragraphs](precision-raw.csv) scored 68.03% exact-span F1, down from
68.60% across 26 English-source directions. Thai stayed at 0%. The raw
benchmark requires exact recovery of the original FLORES line breaks, which
can contain multiple sentences. Precision mode preserves individual unmatched
lines, increasing the number of predictions in poorly segmented groups.

An offline workbook check over 66 local documents produced 1,358 rows with
zero reconstruction failures and 1,183 review flags. Short groups, missing
references, additional translations and uncertain boundaries all contribute
to review workload. No human alignment labels were available for those rows.
Reconstruction alone cannot establish accuracy.

## How the second pass works

1. Run the existing matcher to propose a path. Search nearby alternatives
   up to nine units on one side and up to eight total for many-to-many links.
   Every path must cover both inputs in order.
2. Recheck the first and last constituent sentences of each unit with LaBSE.
   Compare length, internal cuts, competing translations, digits, shared
   identifiers and punctuation. For prose, encode plausible joined spans
   around weak matches and compare their similarity with the pooled estimate.
3. Score entire paths with two locally fitted semi-Markov models. Frequent
   internal sentence breaks or a combination of internal breaks and many
   gaps select the compound model. It estimates the marginal support for
   each link across possible paths, combines equivalent positions of gaps
   and optimizes a ratio of expected counts. Prose uses the highest-scoring
   path and gives more weight to the original scoring rule when most links
   are one-to-one.
4. Mark gaps, low cosine scores and links with less than 0.99 marginal mass
   for review. This internal threshold is a model heuristic. The exported
   score remains a cosine. A passing flag carries no fixed accuracy guarantee.

Groups with fewer than four units on either side or more than 768 on either
side retain the first pass and go to review. The upper limit bounds memory.
Precision mode uses the default LaBSE model and first-pass merge limit.
It adds local computation. It requires no external LLM. The existing optional
LLM setting remains separate. Changes to the scored text trigger review.

## Reproduce

Use the local environment with the pinned data sources in
[the original evaluation](multilingual.md). The following commands assume
the LaBSE model is cached. Repeated identical inputs can reuse embeddings.
For the published comparisons we reused normalized embeddings, checked
ordered coverage in both directions and kept every reference row in the
selected documents. Device and batching differences can change close scores.

```sh
export HF_HUB_OFFLINE=1 ALIGN_LLM_REFINE=0
python tests/benchmark_mac.py /path/to/mac --split test --precision
python tests/benchmark_gold.py /path/to/bertalign_fast/data/gov --precision
python tests/benchmark_gold.py /path/to/bertalign_fast/data/berg --precision
python tests/benchmark_gold.py /path/to/SentAlign/eval_data/parice --src eng --tgt isl --precision
python tests/benchmark_multilingual.py /path/to/flores101/dev --links-only --precision
python tests/benchmark_precision.py /path/to/flores101/dev
python tests/benchmark_raw.py /path/to/flores101/dev --precision
python tests/test_pipeline_smoke.py /path/to/workbook.xlsx --domains --precision
python tests/test_precision.py
```

The optional fitting script uses SciPy and prints coefficients. It does not
modify the installation. The prose fit uses seven monotone runs from the six
MAC development chapters. The compound fit uses 400 simulated documents from
24 FLORES-101 language files, dev rows 801–928. It varies omission and fusion
rates by document. Neither fit changes LaBSE. Only the fitted numerical
weights and aggregate evaluation counts are distributed here.

```sh
python tests/fit_precision.py prose /path/to/mac
python tests/fit_precision.py compound /path/to/flores101/dev
```

For further gains, prioritize labeled natural omissions and boundary errors
from the intended domain. Test automatic Thai and Pashto sentence boundaries
separately. For reordered passages, preserve ordered spreadsheet text and
record noncontiguous links separately. Measure every new model on untouched
documents, reporting full F1 and accepted coverage together.
