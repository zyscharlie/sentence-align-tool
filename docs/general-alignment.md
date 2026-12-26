# One alignment model for every document

**Keep the earlier matcher in the pipeline.** This experiment missed the 99% target.
Across 67 annotated documents the single model found 130 fewer correct links and
made 55 more predictions than [the previous precision mode](precision.md).
The [raw boundary repair](https://github.com/zyscharlie/sentence-align-tool/commit/54a81960c3735b19235157f78f341e584e3ba008)
is isolated in the preceding commit so it can be evaluated independently.

## Full coverage

For each group, exact F1 is twice the number of correct predictions divided by
the number of predictions plus the number of reference links. An exact match
requires every index on both sides to agree, including omitted units. Raw text
uses exact character spans on both sides after whitespace removal. Every
prediction counts, including all flags for manual review.

| Test | Previous F1 | Experiment F1 | Precision | Recall | Correct / predictions / reference |
|---|---:|---:|---:|---:|---:|
| Chinese → Japanese, Gov | 99.27% | 98.93% | 98.65% | 99.21% | 1,757 / 1,781 / 1,771 |
| English → Icelandic, ParIce | 94.97% | 81.16% | 84.85% | 77.78% | 392 / 462 / 504 |
| German → French, Berg | 94.48% | 91.30% | 89.64% | 93.02% | 320 / 357 / 344 |
| Chinese → English, MAC test | 91.83% | 90.22% | 88.91% | 91.58% | 4,024 / 4,526 / 4,394 |
| **Pooled annotated documents** | **94.05%** | **91.85%** | 91.12% | 92.59% | 6,493 / 7,126 / 7,013 |
| [Fixed edits, 426 directions](general-directions.csv) | 99.18% | 99.10% | 99.11% | 99.08% | 43,898 / 44,293 / 44,304 |
| [Seeded edits, 92 directions](general-random.csv) | 97.80% | 97.75% | 98.05% | 97.45% | 4,931 / 5,029 / 5,060 |
| [Raw English input, 26 targets](general-raw.csv) | 68.03% | 70.33% | 66.54% | 74.58% | 1,241 / 1,865 / 1,664 |

[Reference counts and reverse runs](general-reference.json) agree in both directions.
Pool each document once. The earlier pooled counts were 6,623 / 7,071 / 7,013.
The tests reuse content and have informed earlier development. Treat these as
regression checks. Do not combine the different tasks into one accuracy figure.

## Where predictions fail

| Annotated link type | Correct / predictions / reference | F1 |
|---|---:|---:|
| One to one | 4,688 / 4,911 / 4,867 | 95.89% |
| One to many or many to one | 1,719 / 1,995 / 1,877 | 88.79% |
| Many to many | 48 / 85 / 190 | 34.91% |
| Omission on either side | 38 / 135 / 79 | 35.51% |

Omission recovery rose from 21 to 38 of 79. The new model also made 97
false omission predictions. On ParIce it proposed 25 many-to-many links,
only two of which matched the three reference groups. A second run of ParIce
with the uncached benchmark CLI confirmed the regression.

A separate [search diagnostic](../tests/search_diagnostic.py) counts how
many reference links can coexist in an ordered path through the actual
candidate graph. It uses the reference **only after evaluation** and cannot
supply predictions to the matcher. Of the 520 missed references, at most
16 misses were unavoidable in that graph. Thirteen failed the allowed
span shapes and three more conflicted with the order or band. The totals
were zero each for Gov and ParIce, six for Berg and ten for MAC. At least
504 additional hits could have fit within the existing search. This
identifies a scoring problem. It does not show how to choose that path
on unseen input.

The next useful test is to train on naturally occurring alternatives
that are easy to confuse. Compare a proposed many-to-many link with its
best partition into smaller translations and gaps. Annotate whether each
constituent conveys information absent from the other candidates. Include
ordinary one-to-one documents and real omissions across independent
language pairs. Test on whole documents held out by source before adoption.

## Languages and raw input

On fixed edits, 40 directions improved, 342 tied and 44 declined. The
pooled score remained above 99% while 90 of the 426 directions fell
below that threshold. Umbundu → simplified Chinese dropped from 89.10%
to 76.33%. Swahili → Luganda rose from 95.15% to 96.62%. Omission
F1 was 97.66% and split or merge F1 was 99.27%.

Of the 92 seeded directions, 17 improved, 59 tied and 16 regressed.
Amharic → Oromo rose from 89.47% to 94.83%. Simplified Chinese → Luo
fell from 92.86% to 84.96%, and simplified Chinese → Umbundu fell from
97.30% to 90.91%. Yoruba → Igbo remained at 100% on these short passages.
Simulated changes to parallel sentences cannot validate a language for
unattended use.

Raw English → Thai rose from 0% to 64.79% and English → Pashto from
24.53% to 35.00%. Across the 26 targets, five improved, 18 tied and
three declined (Armenian, Georgian and Oromo). All 104 blocks reconstructed
both inputs. FLORES lines can contain multiple sentences, so even a
plausible sentence break may count as a mistaken line boundary.

A separate [boundary-only run](boundary-only.csv) used the previous
matcher unchanged to isolate the effect of recovering missing breaks.
On the entire raw test it scored **70.69% F1** (1,243 / 1,853 / 1,664),
with 72.46% on Thai and 36.21% on Pashto. All 24 other directions
were identical to the previous results. This is the first commit on
this branch. It has no effect on supplied sentence boundaries.

The 66-document local workbook check had zero reconstruction failures,
1,380 output rows and 1,214 review flags. The previous mode produced
1,358 rows and 1,183 flags. The workbook has no gold links. No private
text, embedding caches or workbook files are included.

## Algorithm

* Propose an ordered path with the existing matcher. Estimate typical
  translation lengths and similarity from reciprocal nearest neighbors,
  shrinking uncertain estimates toward the document totals.
* Compare each proposed group with alternatives that omit an outer unit.
  Re-encode plausible neighboring joins with the same local LaBSE encoder.
  Compare pooled vectors on both sides of a test if either joined encoding
  is unavailable. Use soft matches between all sentence fragments to
  measure support inside and outside the proposed group. Each fragment
  may remain unmatched. The fragment matrix is capped at 2.4 million cells.
* Score the graph with one fitted semi-Markov model. Estimate link
  frequencies from path probabilities, shrink them toward a common prior
  and adjust scores once. Decode the path maximizing a ratio of expected
  counts. There is no language, genre or document-type classifier.
* With raw input only, test for missing breaks when one primary column
  has at least twice as many units as the other. Compare adjacent windows
  around whitespace against the two neighboring translations in both
  orders. Find an increasing subset of candidate breaks and check nearby
  alternatives with complete spans. Keep existing cuts and flag the entire
  affected group for review. The search is bounded to 6–48 units on the
  denser side and at most 384 whitespace tokens on the other.
* Supplied lines bypass boundary recovery. Groups with fewer than four
  units on either side or over 768 units on either side keep the original
  first-pass path with review flags. The default matcher and optional
  LLM setting are unchanged. Extra encoding and path searches cost time.

## Fitting and reproduction

The [fitting script](../tests/fit_precision.py) uses the same training
sources as the preceding round. For development, fit on four MAC dev
chapters and 180 simulated documents from FLORES-101 dev rows 801–896.
Select regularization by mean full F1 across the last two MAC dev chapters
and 48 simulated documents from rows 897–928. Adding reciprocal calibration
changed the two development scores from 91.26% and 93.52% to 91.60% and
93.43%. The document adjustment gave 92.49% and 93.08%. These small
development gains did not transfer to the annotated tests.

Refit with all six development chapters and 360 simulated documents
from 24 files over rows 801–928. Crossing runs are skipped only during
monotone fitting. The simulation varies lengths, omissions and merges by
document. Freeze coefficients and inference before regression testing.
The benchmark scripts, [data sources and exclusions](multilingual.md)
are unchanged. All evaluation links were retained in the selected files.

Use the cached local LaBSE model and the [same evaluation commands](precision.md#reproduce).
The fixed test uses rows 401–528, the seeded test uses rows 201–264 with
seed 17341, and raw input uses rows 401–464. Repeated input strings reused
normalized embeddings. Batching and hardware can affect close decisions.
The following optional commands fit the weights or diagnose the search.

```sh
export HF_HUB_OFFLINE=1 ALIGN_LLM_REFINE=0
python tests/fit_precision.py /path/to/mac /path/to/flores101/dev
python tests/search_diagnostic.py /path/to/mac --mac
python tests/search_diagnostic.py /path/to/bertalign_fast/data/gov
python tests/search_diagnostic.py /path/to/bertalign_fast/data/berg
python tests/search_diagnostic.py /path/to/SentAlign/eval_data/parice --src eng --tgt isl
python tests/test_boundaries.py
python tests/test_general.py
```
