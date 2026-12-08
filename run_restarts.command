#!/bin/bash
# The ninth experiment on this computer: our CMA-ES with a warm start and
# restarts, next to all results so far. And the measure of the paper with a
# floor, for the recorded notes.
# Double click it, or run it in a terminal. The output is also written to
# runs/log_restarts_*.txt.
#
# It needs the results of run_paper.command and run_thesis.command. They are
# kept, only the new search is run. About one and a half hours.
#
# It saves after every run. If it is stopped, start it again and it goes on
# where it was.
cd "$(dirname "$0")" || exit 1
PY=../.venv/bin/python
[ -x "$PY" ] || PY=python3
J=$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || sysctl -n hw.physicalcpu 2>/dev/null || echo 4)
mkdir -p runs
echo "python: $($PY --version 2>&1), $J processes"
step() {
  name=$1; shift
  echo; echo "=== $name, started $(date +%H:%M) ==="
  caffeinate -i "$PY" "$@" -j "$J" 2>&1 | tee "runs/log_$name.txt"
}
SYNTH=fm step restarts_thesis compare_thesis.py   # the 250 sounds of the eighth experiment, FM synth
step restarts_warm compare_warm.py                # our 8 targets and the 8 recorded notes
SYNTH=fm step restarts_paper_fm compare_paper.py  # the 25 targets of the paper, FM synth
step restarts_paper_own compare_paper.py          # the same with our own synth
echo; echo "=== all done $(date +%H:%M). the tables are at the end of the four files runs/log_restarts_*.txt ==="
