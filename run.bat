@echo off
REM Super-cool N-way Sentence Aligner for Corpus Cleaning
cd /d "%~dp0"
if not exist .venv (
    echo Creating .venv and installing dependencies (first run)...
    python -m venv .venv
    .venv\Scripts\pip install --quiet -U pip
    .venv\Scripts\pip install --quiet -r requirements.txt
    echo.
    echo ------------------------------------------------------------
    echo   LaBSE model (~1.8 GB) will be downloaded on first align.
    echo   This is a one-time download into your HuggingFace cache.
    echo ------------------------------------------------------------
    echo.
)
.venv\Scripts\python main.py %*