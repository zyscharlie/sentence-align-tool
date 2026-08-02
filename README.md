# Super-cool N-way Sentence Aligner for Corpus Cleaning

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> One-click desktop app: open an Excel parallel corpus → map columns → auto-align
> sentences across **N target columns** → review & fix → save.

**Languages:** English · [中文](#中文) · [Français](#français) · [日本語](#日本語) · [Русский](#русский)

---

## English

**Super-cool N-way Sentence Aligner for Corpus Cleaning**

One-click desktop app to align sentences from bilingual/multilingual Excel corpora.

### Quick start

```bash
# macOS / Linux — GUI
./run.sh

# Windows — GUI
run.bat
```

First run creates `.venv` and installs dependencies (incl. LaBSE download ~1.8 GB into HuggingFace cache). Then the GUI opens an Excel picker automatically.

Flow: **Open → pick sheets → map columns → Align → Save / manual fix**.

### CLI (humans + LLM agents)

Non-interactive API with stable JSON. Suitable for scripts and other LLMs.

```bash
# Discover sheets / columns (always JSON)
./run.sh inspect -i data.xlsx

# List supported languages
./run.sh languages

# Align (no LLM)
./run.sh align -i data.xlsx -o out.xlsx \
  --sheets 'en-to-do,zh-to-do' \
  --src src --tgt tgt \
  --extra gemini --extra gpt \
  --meta domain --meta name \
  --json --summary-json out_summary.json

# Align + BYOK LLM micro-refine (SiliconFlow / any OpenAI-compatible API)
./run.sh align -i data.xlsx -o out.xlsx \
  --src src --tgt tgt --extra gemini --extra gpt \
  --llm \
  --llm-api-key "$SILICONFLOW_API_KEY" \
  --llm-base-url https://api.siliconflow.cn/v1 \
  --llm-model deepseek-ai/DeepSeek-V3 \
  --json
```

Or: `python cli.py …` / `python main.py align …`

| Exit code | Meaning |
|-----------|---------|
| 0 | Success |
| 1 | Usage / runtime error |
| 2 | Finished but some docs failed integrity (file still written) |

Key via flag or env: `SILICONFLOW_API_KEY` / `LLM_API_KEY`. Never commit `.env`.

### Features

| Feature | Description |
|---------|-------------|
| **N‑way alignment** | Align `src` + `tgt` + any number of extra MT columns (gemini, gpt, deepl, …) |
| **LaBSE embeddings** | 109 languages, script-aware sentence segmentation |
| **CLI + GUI** | Non-interactive JSON CLI for agents; desktop GUI for humans |
| **Manual editor** | Merge, split, insert, delete rows with undo/redo |
| **Review mode** | Highlight rows needing review, F3/F4 navigation |
| **Integrity audit** | Auto-detect invented / dropped / reordered content |
| **Optional LLM refine** | BYOK via `--llm` / env; off by default |
| **Multi-language UI** | Built-in: English, 中文, Français, 日本語, Русский — switchable from menu |

### Input

Excel with at least `src` + `tgt` columns. Map any number of extra targets (gemini, gpt, deepl, …) — **N-way**. Optional meta: `domain`, `name`.

`tgt` is the alignment **spine**; every other text column attaches to it.

### Pipeline

1. Clean `\n\n+` → `\n`
2. Paragraph split + semantic N:M align (LaBSE + DP)
3. Sentence split (abbrev / citation / short-`Label:` safe)
4. Sentence align to **tgt** spine; attach all extra columns
5. Integrity audit (no invent / drop / reorder)
6. Optional LLM micro-refine (**off by default**, BYOK)

### Optional LLM micro-fix (BYOK)

Off by default. Enable per-run with `--llm`, or set `ALIGN_LLM_REFINE=1`.

```bash
cp .env.example .env
# SILICONFLOW_API_KEY=sk-...
# LLM_BASE_URL=https://api.siliconflow.cn/v1
# LLM_MODEL=deepseek-ai/DeepSeek-V3
```

Never commit `.env`. Keys stay on your machine.

### Manual editor shortcuts

| Shortcut | Action |
|----------|--------|
| Ctrl+1 | Merge rows |
| Ctrl+2 / Ctrl+Space | Split mark / confirm |
| Ctrl+3 | Insert blank |
| Ctrl+Del | Delete |
| Ctrl+Z / Y | Undo / Redo |
| F3 / F4 | Next / prev review |
| Ctrl+S | Save |

### Dev tests

```bash
python tests/test_segment.py
python tests/test_integrity.py
```

### Layout

```
align/     clean, segment, embed, dp, pipeline, integrity, languages, llm_refine
gui/       dialogs (N-way mapper), editor, app
cli.py     non-interactive CLI (agents + humans)
i18n/      multi-language translations (en, zh, fr, ja, ru)
main.py    entry (GUI, or CLI when subcommand given)
run.sh / run.bat
LICENSE    MIT
```

### Lessons from ABBYY

Lessons adapted from ABBYY Aligner 2 (local install under `openclaw-data/abbyy`):
paragraph-then-sentence pipeline, Gale-Church length prior, N:M DP, language-
aware abbreviation handling — implemented with modern embeddings instead of
bilingual `.abd` dictionaries.

---

## 中文

**超酷的多路句子对齐工具 — 语料清洗利器**

一键式桌面应用：打开 Excel 平行语料库 → 映射列 → 自动对齐 **N 个目标列** 的句子 → 审阅修正 → 保存。

### 快速开始

```bash
# macOS / Linux
./run.sh

# Windows
run.bat
```

首次运行会自动创建 `.venv` 并安装依赖（包括 LaBSE 模型下载 ~1.8GB 到 HuggingFace 缓存）。然后 GUI 自动弹出 Excel 选择器。

流程：**打开 → 选择工作表 → 映射列 → 对齐 → 保存 / 手动修正**。

### 功能特性

| 功能 | 说明 |
|------|------|
| **N路对齐** | 对齐 `src` + `tgt` + 任意数量的额外 MT 列（gemini, gpt, deepl...） |
| **LaBSE 嵌入** | 109 种语言，支持脚本感知的句子分割 |
| **手动编辑** | 合并、分割、插入、删除行，支持撤销/重做 |
| **审阅模式** | 高亮需要审阅的行，F3/F4 导航 |
| **完整性审计** | 自动检测编造/丢失/重排内容 |
| **可选 LLM 微调** | 自带密钥：`.env` → `ALIGN_LLM_REFINE=1` |
| **多语言界面** | 内置：English, 中文, Français, 日本語, Рyсский — 菜单切换 |

### 输入

Excel 文件，至少包含 `src` + `tgt` 两列。可映射任意数量的额外目标列（gemini, gpt, deepl...）—— **N路**。可选元数据列：`domain`, `name`。

`tgt` 是对齐的**主轴**；所有其他文本列都依附于它。

### 流水线

1. 清理 `\n\n+` → `\n`
2. 段落分割 + 语义 N:M 对齐（LaBSE + DP）
3. 句子分割（缩写/引文/短`Label:`安全处理）
4. 句子对齐到 **tgt** 主轴；附加所有额外列
5. 完整性审计（不编造/不丢失/不重排）
6. 可选 LLM 微调（**默认关闭**，自带密钥）

### 编辑快捷键

| 快捷键 | 操作 |
|--------|------|
| Ctrl+1 | 合并行 |
| Ctrl+2 / Ctrl+Space | 分割标记 / 确认 |
| Ctrl+3 | 插入空白 |
| Ctrl+Del | 删除 |
| Ctrl+Z / Y | 撤销 / 重做 |
| F3 / F4 | 下一个 / 上一个审阅 |
| Ctrl+S | 保存 |

---

## Français

**Super Aligneur de Phrases N-voies pour le Nettoyage de Corpus**

Application de bureau en un clic : ouvrez un corpus parallèle Excel → mappez les colonnes → alignez automatiquement les phrases sur **N colonnes cibles** → révisez et corrigez → sauvegardez.

### Démarrage rapide

```bash
# macOS / Linux
./run.sh

# Windows
run.bat
```

Le premier run crée `.venv` et installe les dépendances (incl. téléchargement LaBSE ~1,8 Go). L'interface s'ouvre automatiquement.

Flux : **Ouvrir → choisir les feuilles → mapper les colonnes → Aligner → Sauvegarder / correction manuelle**.

### Fonctionnalités

| Fonctionnalité | Description |
|----------------|-------------|
| **Alignement N-voies** | Alignez `src` + `tgt` + autant de colonnes MT supplémentaires (gemini, gpt, deepl…) |
| **Embeddings LaBSE** | 109 langues, segmentation de phrases sensible aux écritures |
| **Éditeur manuel** | Fusionner, scinder, insérer, supprimer des lignes avec annulation/rétablissement |
| **Mode révision** | Mettez en évidence les lignes à réviser, navigation F3/F4 |
| **Audit d'intégrité** | Détection automatique du contenu inventé/supprimé/réorganisé |
| **LLM optionnel** | BYOK : `.env` → `ALIGN_LLM_REFINE=1` |
| **Interface multilingue** | English, 中文, Français, 日本語, Рyсский — commutable depuis le menu |

### Raccourcis

| Raccourci | Action |
|-----------|--------|
| Ctrl+1 | Fusionner les lignes |
| Ctrl+2 / Ctrl+Space | Marqueur / Confirmer la scission |
| Ctrl+3 | Insérer une ligne vide |
| Ctrl+Del | Supprimer |
| Ctrl+Z / Y | Annuler / Rétablir |
| F3 / F4 | Ligne suivante / précédente |
| Ctrl+S | Sauvegarder |

---

## 日本語

**超クールなN-way文整列ツール — コーパスクリーニング用**

ワンクリックデスクトップアプリ：Excelパラレルコーパスを開く → 列をマッピング → **N個のターゲット列**の文を自動整列 → レビュー・修正 → 保存。

### クイックスタート

```bash
# macOS / Linux
./run.sh

# Windows
run.bat
```

初回実行時に `.venv` が作成され、依存関係がインストールされます（LaBSEモデル ~1.8GB のダウンロードを含む）。その後GUIが自動的に起動します。

### ショートカット

| ショートカット | 操作 |
|----------------|------|
| Ctrl+1 | 行を結合 |
| Ctrl+2 / Ctrl+Space | 分割マーカー / 確定 |
| Ctrl+3 | 空白行を挿入 |
| Ctrl+Del | 削除 |
| Ctrl+Z / Y | 元に戻す / やり直し |
| F3 / F4 | 次の / 前のレビュー |
| Ctrl+S | 保存 |

---

## Русский

**Супер-крутой N-путевой выравниватель предложений для очистки корпусов**

Однокликовое десктоп-приложение: откройте параллельный корпус Excel → сопоставьте столбцы → автоматически выровняйте предложения по **N целевым столбцам** → проверьте и исправьте → сохраните.

### Быстрый старт

```bash
# macOS / Linux
./run.sh

# Windows
run.bat
```

Первый запуск создаёт `.venv` и устанавливает зависимости (включая загрузку LaBSE ~1,8 ГБ). Затем GUI автоматически открывает выбор Excel.

### Горячие клавиши

| Клавиши | Действие |
|---------|----------|
| Ctrl+1 | Объединить строки |
| Ctrl+2 / Ctrl+Space | Маркер / Подтвердить разделение |
| Ctrl+3 | Вставить пустую строку |
| Ctrl+Del | Удалить |
| Ctrl+Z / Y | Отменить / Повторить |
| F3 / F4 | Следующая / Предыдущая строка |
| Ctrl+S | Сохранить |

---

## License

MIT — see [LICENSE](LICENSE).