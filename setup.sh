#!/usr/bin/env bash
# chess-review setup: venv + deps, then check for Stockfish and Maia-3 ONNX.
# Neither Stockfish (GPL-3.0) nor Maia-3 weights (AGPL-3.0) are bundled with
# this repo; this script only links/downloads them from their official homes
# onto your machine.
#
# Usage:
#   bash setup.sh                      # venv + deps + checks
#   bash setup.sh --download-stockfish # also fetch an official Stockfish build
set -euo pipefail
cd "$(dirname "$0")"

DOWNLOAD_SF=0
[ "${1:-}" = "--download-stockfish" ] && DOWNLOAD_SF=1

echo "==> Python virtualenv + dependencies"
python3 -m venv .venv
.venv/bin/pip install --quiet --upgrade pip
.venv/bin/pip install --quiet -r requirements.txt
echo "    ok"

echo "==> Stockfish"
mkdir -p stockfish models
if [ -x stockfish/stockfish ]; then
  echo "    found stockfish/stockfish"
elif command -v stockfish >/dev/null 2>&1; then
  ln -sf "$(command -v stockfish)" stockfish/stockfish
  echo "    linked system stockfish: $(command -v stockfish)"
elif [ "$DOWNLOAD_SF" = "1" ]; then
  # Pick the matching asset from the latest official Stockfish release.
  OS="$(uname -s)"; ARCH="$(uname -m)"
  case "$OS/$ARCH" in
    Linux/x86_64)  PATTERN="stockfish-ubuntu-x86-64.tar" ;;
    Linux/aarch64) PATTERN="stockfish-ubuntu-arm64.tar" ;;
    Darwin/arm64)  PATTERN="stockfish-macos-m1-apple-silicon.tar" ;;
    Darwin/x86_64) PATTERN="stockfish-macos-x86-64.tar" ;;
    *) echo "    no prebuilt asset known for $OS/$ARCH — install Stockfish manually"; PATTERN="" ;;
  esac
  if [ -n "$PATTERN" ]; then
    URL="$(curl -fsSL https://api.github.com/repos/official-stockfish/Stockfish/releases/latest \
      | grep -o "https://[^\"]*$PATTERN" | head -1)"
    if [ -n "$URL" ]; then
      echo "    downloading $URL"
      TMP="$(mktemp -d)"
      curl -fsSL "$URL" -o "$TMP/sf.tar"
      tar -xf "$TMP/sf.tar" -C "$TMP"
      BIN="$(find "$TMP" -type f -name 'stockfish*' ! -name '*.tar' | head -1)"
      cp "$BIN" stockfish/stockfish && chmod +x stockfish/stockfish
      rm -rf "$TMP"
      echo "    installed stockfish/stockfish (GPL-3.0, from official-stockfish)"
    else
      echo "    could not find asset $PATTERN in latest release — install manually"
    fi
  fi
else
  echo "    NOT FOUND. Install Stockfish (https://stockfishchess.org/download/),"
  echo "    or re-run with --download-stockfish, or set STOCKFISH_PATH."
fi

echo "==> Maia-3 5M ONNX"
if [ -f models/maia3-5m.fp32.onnx ]; then
  echo "    found models/maia3-5m.fp32.onnx"
else
  echo "    NOT FOUND. The weights are AGPL-3.0 and not redistributed here."
  echo "    Export the fp32 ONNX from https://github.com/CSSLab/maia3"
  echo "    (weights: https://huggingface.co/collections/MaiaChess/maia3),"
  echo "    then place it at models/maia3-5m.fp32.onnx or set MAIA_ONNX_PATH."
fi

echo
echo "Done. Try:"
echo "  .venv/bin/python review.py analyze-latest <your-chess.com-username>"
echo "  .venv/bin/python app.py    # http://localhost:8765"
