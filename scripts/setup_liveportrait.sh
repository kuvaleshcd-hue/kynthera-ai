#!/usr/bin/env bash
# Optional isolated setup helper for LivePortrait on Apple Silicon (macOS M2).
# Keeping LivePortrait in its own Python 3.10 environment avoids dependency conflicts.

set -euo pipefail

TARGET_DIR="${1:-$HOME/LivePortrait}"

echo "Cloning LivePortrait into: $TARGET_DIR"
if [ ! -d "$TARGET_DIR" ]; then
  git clone https://github.com/KlingAIResearch/LivePortrait.git "$TARGET_DIR"
fi

cd "$TARGET_DIR"

if command -v conda >/dev/null 2>&1; then
  echo "Creating Conda environment 'liveportrait' (Python 3.10)..."
  conda create -n liveportrait python=3.10 -y
  echo "Next steps:"
  echo "  conda activate liveportrait"
  echo "  pip install -r requirements_macOS.txt"
  echo "  huggingface-cli download KlingTeam/LivePortrait --local-dir pretrained_weights"
else
  echo "Conda not found. Creating Python venv instead (requires python3.10 or python3.11)..."
  python3.11 -m venv .venv
  echo "Next steps:"
  echo "  source $TARGET_DIR/.venv/bin/activate"
  echo "  pip install -r requirements_macOS.txt"
fi

echo ""
echo "Then add these lines to Avatar Copilot's .env file:"
echo "  AVATAR_BACKEND=liveportrait"
echo "  LIVEPORTRAIT_DIR=$TARGET_DIR"
echo "  LIVEPORTRAIT_PYTHON=<path-to-liveportrait-python>"
