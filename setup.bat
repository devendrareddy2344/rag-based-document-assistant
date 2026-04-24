@echo off
REM ─── RAG Document Q&A Bot — Windows Setup Script ────────────────────────
echo.
echo  ╔══════════════════════════════════════════════════════╗
echo  ║         RAG Document Q&A Bot — Setup Script          ║
echo  ╚══════════════════════════════════════════════════════╝
echo.

REM 1. Check Python version
python --version
if %errorlevel% neq 0 (
    echo [ERROR] Python not found. Install Python 3.11+ from https://python.org
    pause
    exit /b 1
)

REM 2. Create virtual environment
echo [1/5] Creating virtual environment...
python -m venv .venv
call .venv\Scripts\activate.bat

REM 3. Upgrade pip
echo [2/5] Upgrading pip...
python -m pip install --upgrade pip -q

REM 4. Install dependencies
echo [3/5] Installing dependencies (this may take a few minutes)...
pip install -r requirements.txt

REM 5. Generate PDF document
echo [4/5] Generating PDF knowledge document...
python create_pdf_doc.py

REM 6. Copy .env template if .env doesn't exist
if not exist .env (
    echo [5/5] Copying .env.example to .env ...
    copy .env.example .env
    echo.
    echo  ⚠  IMPORTANT: Open .env and add your OPENROUTER_API_KEY
    echo     Get your key at: https://openrouter.ai/keys
) else (
    echo [5/5] .env already exists — skipping.
)

echo.
echo  ✔  Setup complete!
echo.
echo  Next steps:
echo    1. Edit .env and add your OPENROUTER_API_KEY
echo    2. Run:  python index.py        ^(index documents^)
echo    3. Run:  python main.py         ^(CLI Q&A bot^)
echo    4. Run:  streamlit run app.py   ^(Web UI^)
echo.
pause
