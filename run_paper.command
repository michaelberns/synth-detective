#!/bin/bash
# The seventh experiment on this computer: the methods of the SpiegeLib paper
# on our synths, and our searches on a synth built like theirs.
# Double click it, or run it in a terminal. The output is also written to
# runs/log_*.txt.
#
# It needs the results of run_warm.command (warm/, runs/compare_warm.json,
# runs/compare_paper.json). They are kept, only what is new is run.
#
# It takes long: plan a night and maybe the day after. The searches (steps 1
# to 4) are several hours, training the CNN of the paper (steps 5 and 7) can
# be some hours each. Every step saves as it goes. If it is stopped, start it
# again and it goes on where it was.
cd "$(dirname "$0")" || exit 1
PY=../.venv/bin/python
[ -x "$PY" ] || PY=python3
# the two searches of the paper are built on the package deap
"$PY" -c 'import deap' 2>/dev/null || { echo "installing the package deap"; "$PY" -m pip install deap || exit 1; }
# one process per performance core
J=$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || sysctl -n hw.physicalcpu 2>/dev/null || echo 4)
mkdir -p runs
echo "python: $($PY --version 2>&1), torch $($PY -c 'import torch; print(torch.__version__)'), $J processes"
step() {
  name=$1; shift
  echo; echo "=== $name, started $(date +%H:%M) ==="
  caffeinate -i "$PY" "$@" -j "$J" 2>&1 | tee "runs/log_$name.txt"
}
# the searches first
step paper1_warm compare_warm.py               # 1. their two searches on our 8 targets and 8 notes
step paper2_own compare_paper.py               # 2. the same on the 25 targets of the paper, our own synth
SYNTH=fm step paper3_fm_train warmstart.py     # 3. our estimator for the FM synth, writes warm_fm/
SYNTH=fm step paper4_fm compare_paper.py       # 4. all searches on the 25 targets of the paper, FM synth
# then their four networks. the compare scripts are run again and add the rows of the networks
step paper5_nets paper_nets.py                 # 5. their networks for our own synth, writes paper_nets/
step paper6_warm compare_warm.py
step paper6_own compare_paper.py
SYNTH=fm step paper7_fm_nets paper_nets.py     # 7. their networks for the FM synth, writes paper_nets_fm/
SYNTH=fm step paper8_fm compare_paper.py
echo; echo "=== all done $(date +%H:%M). the tables are at the end of runs/log_paper6_warm.txt and runs/log_paper8_fm.txt ==="
