#!/bin/sh
# Rebuild every number and figure in the paper with one command.
#   ./run_all.sh [DATA_DIR]      default: data/ next to this script (about 6 GB once unpacked)
# Needs Python 3.12 or newer. Takes a few minutes after the download.
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
DATA="${1:-$here/data}"
mkdir -p "$DATA"
DATA="$(cd "$DATA" && pwd)"
cd "$here"
PY=.venv/bin/python
if [ ! -x "$PY" ]; then
  for p in python3.14 python3.13 python3.12 python3 none; do
    if command -v "$p" >/dev/null && "$p" -c 'import sys; sys.exit(sys.version_info < (3, 12))'; then break; fi
  done
  [ "$p" != none ] || { echo "Python 3.12 or newer is needed" >&2; exit 1; }
  "$p" -m venv .venv
  "$PY" -m pip install --quiet -r requirements.txt
fi
PAPER=../paper; [ -d "$PAPER" ] || PAPER=output   # beside the paper: write into it; on its own: output/
mkdir -p results "$PAPER/figures"
"$PY" get_data.py "$DATA"
"$PY" feed.py "$DATA/KuaiRand-1K/data" "$DATA/KuaiRand-Pure/data" results & feed=$!
"$PY" pause.py "$DATA/one_sec" results & pause=$!
"$PY" models.py results & models=$!
wait $feed; wait $pause; wait $models
"$PY" experiment.py results
"$PY" figures.py results "$PAPER/figures"
"$PY" macros.py results "$PAPER/numbers.tex"
echo "done"
