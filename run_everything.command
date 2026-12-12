#!/bin/bash
# Runs the experiments on this computer. Double click it, or run it in a terminal.
#
#   ./run_everything.command               every step that has no result yet
#   ./run_everything.command warm paper    only these steps, also when their result is there
#   ./run_everything.command list          the steps, and which of them have a result
#
# A step whose result is there is skipped, so a double click never throws
# results away. The three long experiments (warm, paper, thesis) save after
# every run and go on where they stopped. They are always started. When
# nothing is missing they only print their tables.
#
# To run a step again from nothing, name it: ./run_everything.command seeds
# Careful with "run": it writes runs/results.json new, and the matches that
# the later steps added for the viewer are then gone. To get them back, move
# runs/compare_warm.json and runs/compare_paper*.json away and run those
# steps again from nothing too.
#
# From nothing all steps together take more than a day. Leave the computer
# plugged in with the lid open. A computer that sleeps stops the run until
# it wakes up, and the seconds in the cost tables are then too high.
#
# The output of every step is also written to runs/log_<step>.txt.
cd "$(dirname "$0")" || exit 1

STEPS="run seeds methods budget floor train nets warm paper fm_train fm_nets fm_paper fm_thesis"

# what a step is: the synth it runs on, its script, the file that says it is done, and what it does
info() {
  S=; RESULT=
  case "$1" in
    run)       SCRIPT=run.py;             RESULT=runs/results.json;       WHAT="first experiment: every search on our own targets and on the recorded sounds";;
    seeds)     SCRIPT=compare_seeds.py;   RESULT=runs/seed_spread.json;   WHAT="genetic then CMA-ES with five seeds per target";;
    methods)   SCRIPT=compare_methods.py; RESULT=runs/compare.csv;        WHAT="second experiment: combined search and pitch start";;
    budget)    SCRIPT=compare_budget.py;  RESULT=runs/compare_budget.csv; WHAT="third experiment: 2000 against 10000 renders";;
    floor)     SCRIPT=compare_floor.py;   RESULT=runs/compare_floor.csv;  WHAT="fourth experiment: a loss for recorded notes";;
    train)     SCRIPT=warmstart.py;       RESULT=warm/estimator_settings.pt; WHAT="trains our estimator for the warm start";;
    nets)      SCRIPT=paper_nets.py;      RESULT=paper_nets/cnn.pt;       WHAT="trains the four networks of the paper on our own synth (hours)";;
    warm)      SCRIPT=compare_warm.py;    WHAT="fifth, seventh, eighth and ninth experiment on our own synth";;
    paper)     SCRIPT=compare_paper.py;   WHAT="sixth experiment: the 25 sounds of the paper on our own synth";;
    fm_train)  S=fm; SCRIPT=warmstart.py;      RESULT=warm_fm/estimator_settings.pt; WHAT="trains our estimator for the FM synth";;
    fm_nets)   S=fm; SCRIPT=paper_nets.py;     RESULT=paper_nets_fm/cnn.pt; WHAT="trains the four networks of the paper on the FM synth (hours)";;
    fm_paper)  S=fm; SCRIPT=compare_paper.py;  WHAT="seventh and ninth experiment: the 25 sounds of the paper on the FM synth";;
    fm_thesis) S=fm; SCRIPT=compare_thesis.py; WHAT="eighth and ninth experiment: the 250 sounds of the test of the thesis";;
    *) return 1;;
  esac
}

if [ "$1" = "list" ]; then
  for name in $STEPS; do
    info "$name"
    if [ -z "$RESULT" ]; then state="goes on where it stopped"
    elif [ -e "$RESULT" ]; then state="done ($RESULT)"
    else state="not run yet"; fi
    printf '%-10s %-18s %s\n           %s\n' "$name" "$SCRIPT" "$state" "$WHAT"
  done
  exit 0
fi

# the python of the project: a .venv in this folder or next to it, else python3
PY=python3
[ -x ../.venv/bin/python ] && PY=../.venv/bin/python
[ -x .venv/bin/python ] && PY=.venv/bin/python
"$PY" -c 'import torch, numpy, scipy, soundfile, cma, deap' || {
  echo "A package is missing. Install them with:  $PY -m pip install -r requirements.txt"; exit 1; }
# one process per performance core
J=$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || sysctl -n hw.physicalcpu 2>/dev/null || nproc 2>/dev/null || echo 4)
# on a Mac: do not go to sleep while a step runs
AWAKE=
command -v caffeinate >/dev/null 2>&1 && AWAKE="caffeinate -is"
mkdir -p runs
echo "python: $($PY --version 2>&1), torch $($PY -c 'import torch; print(torch.__version__)'), $J processes"

step() {
  name=$1; forced=$2
  info "$name" || { echo "There is no step named $name. ./run_everything.command list shows the steps."; exit 1; }
  if [ -z "$forced" ] && [ -n "$RESULT" ] && [ -e "$RESULT" ]; then
    echo; echo "=== $name: $RESULT is there, skipped ==="
    return
  fi
  echo; echo "=== $name ($WHAT), started $(date +%H:%M) ==="
  if [ -n "$S" ]; then
    SYNTH=$S $AWAKE "$PY" "$SCRIPT" -j "$J" 2>&1 | tee "runs/log_$name.txt"
  else
    $AWAKE "$PY" "$SCRIPT" -j "$J" 2>&1 | tee "runs/log_$name.txt"
  fi
}

if [ $# -gt 0 ]; then
  for name in "$@"; do step "$name" forced; done
else
  for name in $STEPS; do step "$name"; done
fi
echo; echo "=== done $(date +%H:%M). start_viewer.command shows the results, the tables are at the end of the files runs/log_*.txt ==="
