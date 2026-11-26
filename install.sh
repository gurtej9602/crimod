#!/usr/bin/env bash
# crimod macOS / Linux Installer
# Usage: bash install.sh

set -e

echo "============================================================"
echo "  crimod - IPL Dataset Q&A Agent Installer"
echo "============================================================"
echo

# Check Python
if ! command -v python3 &>/dev/null; then
  echo "[ERROR] Python 3.9+ is required. Install from https://python.org"
  exit 1
fi

echo "[1/3] Installing crimod from GitHub..."
pip3 install "git+https://github.com/gurtej9602/crimod.git" --quiet
echo "      Done!"

echo "[2/3] Installing Python packages..."
pip3 install pandas requests streamlit --quiet
echo "      Done!"

echo "[3/3] Ollama (optional, for AI-powered answers):"
echo "      Install from: https://ollama.com/download"
echo "      Then run:     ollama pull llama3.2:1b"
echo

echo "============================================================"
echo "  Installation complete!"
echo "  Run 'crimod' in any terminal to start the Q&A agent."
echo "============================================================"
