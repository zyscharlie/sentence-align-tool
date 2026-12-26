# CLI reference (for humans & LLM agents)

Non-interactive entry: `python cli.py …` or `./run.sh <subcommand> …`

## Agent workflow

```text
1) inspect  → discover sheets + columns (JSON)
2) align    → write aligned xlsx + optional summary JSON
3) (optional) --llm with BYOK key for micro-refine
```

## Commands

### `inspect`
```bash
python cli.py inspect -i data.xlsx
```
Stdout JSON:
```json
{
  "input": ".../data.xlsx",
  "sheets": [
    {"name": "en-to-do", "columns": ["domain", "src", "tgt", "gemini", "gpt", "name"]}
  ]
}
```

### `languages`
```bash
python cli.py languages
```

The JSON differentiates `embedding_languages` from `experimental_languages`.
The original `languages` and `count` fields describe the combined hints.
See [measured coverage](multilingual.md) for individual results.

### `align`
```bash
python cli.py align \
  -i data.xlsx -o out.xlsx \
  --sheets '*' \
  --src src --tgt tgt \
  --extra gemini --extra gpt \
  --meta domain --meta name \
  --json --summary-json out_summary.json
```

If each content line within **every** source, reference and MT cell already
represents one sentence, supply `--presegmented`. Blank lines and lines made
entirely of punctuation are ignored. The matcher can join consecutive units
and keeps unmatched source and reference lines available for review. Each
Excel row is one document with `para_idx=1`. Leave the flag off for wrapped
text or ordinary paragraphs. The GUI has the same option when mapping columns.

```bash
python cli.py align -i sentences.xlsx -o aligned.xlsx --presegmented --json
```

### Precision mode

```bash
python cli.py align -i sentences.xlsx -o aligned.xlsx --presegmented --precision --json
```

`--precision` uses local LaBSE to compare alternative sentence groups. Expect
more time and more review flags. It keeps unmatched rows visible. The
`score` column still contains cosine similarity. Use `needs_review` to
identify ambiguous paths and keep the human review queue. For training data,
also require `integrity_ok` and a present human translation. The same settings
are available in the GUI and as `AlignConfig(presegmented=True, precision=True)`.
See [evaluation and size limits](precision.md) before using this on raw text.

### Optional LLM refinement

To enable optional LLM refinement with your own key, use this command.

```bash
python cli.py align -i data.xlsx -o out.xlsx \
  --src src --tgt tgt --extra gemini --extra gpt \
  --llm \
  --llm-api-key "$SILICONFLOW_API_KEY" \
  --llm-base-url https://api.siliconflow.cn/v1 \
  --llm-model deepseek-ai/DeepSeek-V3 \
  --json
```

Env alternatives (no flag value needed for key if set):
- `SILICONFLOW_API_KEY` or `LLM_API_KEY`
- `LLM_BASE_URL`, `LLM_MODEL`
- `ALIGN_LLM_REFINE=1` also enables refine without `--llm`

### `gui`
```bash
python cli.py gui
python cli.py gui -i data.xlsx
```

## Exit codes

| Code | Meaning |
|------|---------|
| 0 | OK |
| 1 | Error (bad args, missing file/column/key, crash) |
| 2 | Completed; some docs failed integrity checks (output still written) |

## Notes for calling LLMs

- Always prefer `--json` / `--summary-json` over scraping human logs.
- Progress goes to **stderr**; JSON summary to **stdout** when `--json`.
- Never put API keys in the repo; pass `--llm-api-key` or env only.
- LLM refine only proposes adjacent-row merges; it does not invent text.
