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

With BYOK LLM refine:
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
