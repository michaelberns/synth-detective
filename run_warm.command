#!/bin/bash
# The warm start on this computer: trains the network that guesses the
# settings, then runs the fifth experiment (searches started at the guess
# against a cold start). Double click it, or run it in a terminal.
# It takes about two hours. The output is also written to runs/log_*.txt.
cd "$(dirname "$0")" || exit 1
PY=../.venv/bin/python
[ -x "$PY" ] || PY=python3
# one process per performance core
J=$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || sysctl -n hw.physicalcpu 2>/dev/null || echo 4)
mkdir -p runs
echo "python: $($PY --version 2>&1), torch $($PY -c 'import torch; print(torch.__version__)'), $J processes"
step() {
  name=$1; shift
  echo; echo "=== $name, started $(date +%H:%M) ==="
  caffeinate -i "$PY" "$@" -j "$J" 2>&1 | tee "runs/log_$name.txt"
}
step warm_train warmstart.py          # trains the network, writes warm/
step warm compare_warm.py             # fifth experiment, writes runs/compare_warm.json
echo; echo "=== all done $(date +%H:%M). the tables are at the end of runs/log_warm.txt ==="
