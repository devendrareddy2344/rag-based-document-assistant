#!/usr/bin/env bash
# ─── RAG Document Q&A Bot — macOS/Linux Setup Script ──────────────────────────
set -e

echo ""
echo "╔══════════════════════════════════════════════════════╗"
echo "║         RAG Document Q&A Bot — Setup Script          ║"
echo "╚══════════════════════════════════════════════════════╝"
echo ""

# 1. Check Python
python3 --version || { echo "ERROR: Python 3.11+ required."; exit 1; }

# 2. Create venv
echo "[1/5] Creating virtual environment..."
python3 -m venv .venv
source .venv/bin/activate

# 3. Upgrade pip
echo "[2/5] Upgrading pip..."
pip install --upgrade pip -q

# 4. Install deps
echo "[3/5] Installing dependencies..."
pip install -r requirements.txt

# 5. Generate PDF
echo "[4/5] Generating PDF knowledge document..."
python create_pdf_doc.py

# 6. Setup .env
if [ ! -f .env ]; then
    echo "[5/5] Copying .env.example → .env ..."
    cp .env.example .env
    echo ""
    echo " ⚠  IMPORTANT: Edit .env and add your OPENROUTER_API_KEY"
    echo "    Get your key at: https://openrouter.ai/keys"
else
    echo "[5/5] .env already exists — skipping."
fi

echo ""
echo " ✔  Setup complete!"
echo ""
echo " Next steps:"
echo "   1. Edit .env — add OPENROUTER_API_KEY"
echo "   2. source .venv/bin/activate"
echo "   3. python index.py           # Index documents"
echo "   4. python main.py            # CLI Q&A bot"
echo "   5. streamlit run app.py      # Web UI"
echo ""
