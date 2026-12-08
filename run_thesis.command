#!/bin/bash
# The eighth experiment on this computer: our warm start against the warm
# start of Shier's thesis, in the set up of the thesis (few renders).
# Double click it, or run it in a terminal. The output is also written to
# runs/log_thesis_*.txt.
#
# It needs the results of run_paper.command (warm/, warm_fm/, paper_nets/,
# paper_nets_fm/). They are kept, only what is new is run.
#
#   1. our own synth: our 8 targets and the 8 recorded notes, five seeds.
#      about 20 minutes
#   2. the FM synth: 250 sounds made by the synth itself, as in the thesis.
#      about three hours. the short searches of the thesis come first and
#      are done after about 40 minutes, the rest are two long searches for
#      reference
#
# It saves after every run. If it is stopped, start it again and it goes on
# where it was. "python compare_thesis.py table" prints the table of step 2
# from what is saved so far.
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
step thesis_own compare_warm.py
SYNTH=fm step thesis_fm compare_thesis.py
echo; echo "=== all done $(date +%H:%M). the tables are at the end of runs/log_thesis_own.txt and runs/log_thesis_fm.txt ==="
