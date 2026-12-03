#!/bin/bash
# Runs every experiment again on this computer, from nothing.
# Double click it, or run it in a terminal. It can take a few hours.
# The output of every step is also written to runs/log_*.txt.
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
step run run.py                       # 142 searches: own targets, recorded notes, sounds that do not suit
step seeds compare_seeds.py           # genetic then CMA-ES with five seeds per target
step methods compare_methods.py       # second experiment
step budget compare_budget.py         # third experiment
step floor compare_floor.py           # fourth experiment
step warm_train warmstart.py          # trains the estimator for the warm start
step warm compare_warm.py             # fifth experiment
step paper compare_paper.py           # sixth experiment: the sounds of the SpiegeLib paper
echo; echo "=== all done $(date +%H:%M). start_viewer.command shows the results ==="
