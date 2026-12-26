# Which language directions work well?

This report covers the default matcher. See the [current experiment](general-alignment.md) and [previous precision mode](precision.md).

Use the aligner with supplied sentence boundaries when you have them. A user
should still check gaps, reordering and low scores before exporting training
data. Raw Thai and Pashto need a separate segmentation step in this sample.
This evaluation does not support an unattended multilingual release.

The [LaBSE model card](https://huggingface.co/sentence-transformers/LaBSE/blob/836121a0533e5664b21c7aacc5d22951f2b8b25b/README.md)
lists 109 language tags. That describes the encoder. Automatic sentence
boundaries, omission detection and alignment quality vary considerably.
The CLI retains Pashto and Sindhi as experimental hints. FLORES includes
languages outside that model inventory and uses its own codes.

## Parallel documents with reference links

Scores below are micro-averaged exact-link F1 percentages with supplied
boundaries. Every index on both sides must match, including empty sides.
The two numbers in each score column follow the direction shown and its
reverse. Gap recovery counts correct one-sided links once in the forward run.

| Corpus and direction | Documents | August `d09b84a` | Revised | Revised gaps |
|---|---:|---:|---:|---:|
| [Berg](https://github.com/bfsujason/bertalign_fast/tree/c5b1986b2fe37c63022978afa98fcc0ae316a667/data/berg) German → French | 4 | 88.08 / 88.08 | 93.78 / 93.78 | 5/9 |
| [Gov](https://github.com/bfsujason/bertalign_fast/tree/c5b1986b2fe37c63022978afa98fcc0ae316a667/data/gov) Chinese → Japanese | 30 | 97.15 / 97.27 | 98.76 / 98.76 | 0/1 |
| [ParIce](https://github.com/steinst/SentAlign/tree/2c512a8346ad3fa69d5fd80beaa0c8b271397f39/eval_data/parice) English → Icelandic | 9 | 91.78 / 92.18 | 94.78 / 94.78 | 2/20 |
| [MAC](accuracy.md) Chinese → English | 24 | 81.12 / 81.03 | 89.55 / 89.55 | 11/49 |

Berg 001, 002 and 007 and ParIce u_1.txt failed the check that reference
IDs cover each input exactly once. Both versions exclude these files.
The small samples, especially Berg, warrant caution. The last scoring adjustment gained six
correct links on Berg and lost one on ParIce relative to the intermediate
local matcher. Natural omissions remain difficult.

## Controlled splits and omissions across 426 directions

[All scores and counts](multilingual.csv) · [Boundary scores by language](boundaries.csv)

We used the [FLORES-101](https://github.com/facebookresearch/flores/blob/main/flores200/README.md)
dev split with 102 language files, including two Chinese writing systems.
Development used rows 1–32 and 801–928. The scoring comparison used fresh
rows 401–528. This is an internal diagnostic on dev, with no official
devtest score. We included each language paired with English and simplified
Chinese, plus 12 additional pairs. Both orders give 213 pairs and 426
directions. The same content appears in many directions.

Each block of 16 consecutive rows has three two-row fusions, alternating
sides, and one omission per side. The engine receives the resulting units.
The reference has 13 links per block and 104 per direction. Reverse runs
apply the same perturbation recipe in the new order. Raw segmentation is
scored separately. F1 is twice the pooled hit count divided by the sum of
predicted and reference counts.

| Metric | August | Revised |
|---|---:|---:|
| All 44,304 reference links | 66.96 | 95.27 |
| 6,816 one-sided links | 0.00 | 89.99 |
| 10,224 splits and merges | 67.76 | 93.55 |

These are deliberately difficult edits to otherwise parallel translations.
The high frequency and regular placement of omissions strongly penalize
the August gap policy. In real documents there may be long omissions,
crossing translations or content unrelated to the other side. The controlled
result overstates how reliably the matcher can detect such gaps.

| Direction | August | Revised |
|---|---:|---:|
| English → German | 66.67 | 100.00 |
| English → Hindi | 66.67 | 98.55 |
| English → Oromo | 64.32 | 93.27 |
| English → Wolof | 63.32 | 91.35 |
| English → Umbundu | 54.73 | 80.20 |
| Yoruba → Igbo | 68.02 | 97.58 |
| Khmer → Burmese | 64.32 | 98.55 |
| Swahili → Luganda | 64.65 | 92.68 |
| Amharic → Oromo | 60.00 | 87.25 |
| Wolof → Fulah | 62.94 | 86.14 |
| Arabic → Central Kurdish | 62.63 | 82.00 |
| Simplified Chinese → Oromo | 54.08 | 76.53 |
| Simplified Chinese → Luo | 44.22 | 73.63 |
| Simplified Chinese → Umbundu | 47.72 | 68.37 |

The revised matcher exceeded the August score in all 426 directions.
Compared with the intermediate local matcher, pooled F1 rose from 92.77
to 95.27. English → Cebuano declined from 87.38 to 86.12. Some Cebuano
diagnostic rows have higher similarity to adjacent English lines, which
could reflect shifted references or encoder errors. All rows were retained.

## Raw paragraphs versus one sentence per line

[Exact-span results for all 26 targets](raw.csv)

We joined FLORES rows 401–464 into four 16-row cells per direction, with
English as source. This test has no synthetic edits. A correct output row
must exactly match both reference spans after normalization and whitespace
removal. A reference line may contain multiple sentences. A sensible split
inside one such line reduces the score, including in widely used languages.
The English splitter alone found 141 internal boundaries against 120 expected
over rows 401–528. Across all 102 files boundary F1 was 88.90%.

| English to | August raw | Revised raw | Revised with lines |
|---|---:|---:|---:|
| All 26 targets | 36.32 | 68.60 | 99.37 |
| German | 67.16 | 73.91 | 100.00 |
| Japanese | 76.12 | 75.91 | 100.00 |
| Bengali | 0.00 | 71.53 | 100.00 |
| Amharic | 0.00 | 72.06 | 100.00 |
| Khmer | 0.00 | 73.91 | 97.67 |
| Urdu | 0.00 | 66.17 | 100.00 |
| Wolof | 69.17 | 68.66 | 90.62 |
| Pashto | 0.00 | 24.07 | 100.00 |
| Thai | 0.00 | 0.00 | 100.00 |

The August version failed independent text reconstruction on 31 of 104
blocks. Each such block receives zero hits because offsets become unreliable.
All revised blocks reconstructed in order. A high score with supplied lines
is expected on this one-to-one task. The test measures how much boundaries
matter. It cannot establish performance on noisy translations.

We refined German quotes and Urdu hyphen handling during the segmentation
checks. A further Urdu check on rows 641–704 rose from 66.13 to 82.44 with
the hyphen rule. Raw-text results should be treated as diagnostic.

## Using the changes

- For trustworthy boundaries, keep one sentence per content line in all
  text columns and use [`--presegmented`](CLI.md) or the equivalent checkbox.
  Keep each document in its own workbook row. Unmatched lines remain visible.
- For paragraphs, the splitter recognizes more writing systems and preserves
  closing quotes. When the sentence count ratio exceeds the merge limit,
  the whole group is flagged for review.
- For longer units, the matcher gives relative length more weight and makes
  omissions less costly. When similarity peaks are weak but distinct against
  a low background, it reduces the bias toward oversized merges. The displayed
  cosine stays unchanged. The adjustment uses the existing LaBSE vectors.
- Before automating a direction, check a sample of real documents from that
  domain with human labels for missing lines, splits, merges and reordered
  passages. Measure gaps separately. A clean reconstruction only establishes
  that the text survived.

## Reproduce

Use the project environment and local copies of the linked datasets. The
runs used the same normalized LaBSE vectors for each version, with cached
embeddings for repeated inputs, Sentence Transformers 5.6.1 and PyTorch
2.13.0. Small numeric differences can occur across devices. No external LLM
was used. The offline setting assumes the model is already cached.

```sh
export HF_HUB_OFFLINE=1 ALIGN_LLM_REFINE=0
python tests/benchmark_gold.py /path/to/bertalign_fast/data/berg
python tests/benchmark_gold.py /path/to/bertalign_fast/data/gov
python tests/benchmark_gold.py /path/to/SentAlign/eval_data/parice --src eng --tgt isl
python tests/benchmark_mac.py /path/to/mac --split test
python tests/benchmark_multilingual.py /path/to/flores101/dev > directions.csv
python tests/benchmark_raw.py /path/to/flores101/dev > paragraphs.csv
python tests/benchmark_raw.py /path/to/flores101/dev --presegmented > lines.csv
```

To compare August with the same scripts, extract that commit to a temporary
directory. Run the gold and MAC commands above with the temporary tests
directory as well. The old splitter can drop text, so skip splitting on the
controlled task and count incomplete blocks on the raw task.

```sh
old=$(mktemp -d)
git archive d09b84a | tar -x -C "$old"
cp tests/benchmark_*.py "$old/tests/"
python "$old/tests/benchmark_multilingual.py" /path/to/flores101/dev --links-only
python "$old/tests/benchmark_raw.py" /path/to/flores101/dev --count-incomplete
```
