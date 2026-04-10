#!/bin/bash
set -e

echo ""
echo "  ╔══════════════════════════════════╗"
echo "  ║     Offline Models - Setup       ║"
echo "  ║  No internet required.           ║"
echo "  ╚══════════════════════════════════╝"
echo ""

cd "$(dirname "$0")"

if [ ! -d "venv" ]; then
    echo "[1/2] Creating virtual environment..."
    python3 -m venv venv
else
    echo "[1/2] Virtual environment exists."
fi

source venv/bin/activate

echo "[2/2] Installing dependencies (offline from vendor/)..."
pip install --no-index --find-links=vendor/ -r requirements.txt -q

echo ""
echo "  Done! To run:"
echo ""
echo "    source venv/bin/activate"
echo "    python server.py"
echo ""
echo "  Then open http://localhost:8000"
echo ""
echo "  Add models by copying .gguf files into: models/"
echo "  Or drag & drop them in the web UI."
echo ""
