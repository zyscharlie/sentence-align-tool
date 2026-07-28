#!/usr/bin/env bash
# Super-cool N-way Sentence Aligner for Corpus Cleaning
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -d .venv ]; then
    echo "Creating .venv and installing dependencies (first run)..."
    python3 -m venv .venv
    .venv/bin/pip install --quiet -U pip
    .venv/bin/pip install --quiet -r requirements.txt
    echo ""
    echo "------------------------------------------------------------"
    echo "  LaBSE model (~1.8 GB) will be downloaded on first align."
    echo "  This is a one-time download into your HuggingFace cache."
    echo "------------------------------------------------------------"
    echo ""
fi

.venv/bin/python main.py "$@"