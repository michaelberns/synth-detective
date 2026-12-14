# Which loss for recorded notes? Tests the plain multi scale loss against
# versions with a floor.
#
#   python -m experiments.compare_floor -j 8     about 15 minutes, writes runs/compare_floor.csv and prints a summary
#   python -m experiments.compare_floor table    prints the summary again from the saved file
#
# This is the fourth experiment.
#
# Genetic then CMA-ES with 2000 renders on the 8 single notes in sounds/suited,
# once for every version of the loss in VERSIONS. evaluate.py then says how
# far off the pitch, the harmonics and the loudness of each match are.

import os
import sys
import numpy as np
import torch

from method.synth import render
from method.losses import multiscale, multiscale_floor
from method.search import run_ga_cmaes
from method.evaluate import report_card
from experiments.experiment import RUNS, SOUNDS, sound_path, load_wav, write_csv, saved_rows
from experiments.parallel import jobs_from_args, pmap

BUDGET = 2000
OUT = os.path.join(RUNS, 'compare_floor.csv')

VERSIONS = [
    # the loss we use on our own synth targets
    ('plain', multiscale),
    # floor at different levels. the match is brought to the loudness of the recording first.
    ('floor -40 dB', lambda x, y: multiscale_floor(x, y, -40.0)),
    ('floor -50 dB', lambda x, y: multiscale_floor(x, y, -50.0)),
    ('floor -60 dB', lambda x, y: multiscale_floor(x, y, -60.0)),
    ('floor -70 dB', lambda x, y: multiscale_floor(x, y, -70.0)),
    ('floor -80 dB', lambda x, y: multiscale_floor(x, y, -80.0)),
    ('floor -100 dB', lambda x, y: multiscale_floor(x, y, -100.0)),
    # the floor we chose, but without the loudness step
    ('floor -60 dB, loudness not matched', lambda x, y: multiscale_floor(x, y, -60.0, level=False)),
]


def run_note(i):
    group, fname, label, midi = SOUNDS[i]
    target = load_wav(sound_path(SOUNDS[i]))
    rows = []
    for version, loss_fn in VERSIONS:
        best, history = run_ga_cmaes(target, loss_fn, budget=BUDGET, seed=100 + i)
        with torch.no_grad():
            card = report_card(target, render(best[None, :]))
        rows.append({'note': label, 'loss': version, 'pitch_cents': round(card['pitch_cents'], 1),
                     'harmonics_db': round(card['harmonics_db'], 1), 'loudness_db': round(card['loudness_db'], 1)})
        print(rows[-1], flush=True)
    return rows


def summarise(rows):
    # in tune: the pitch of the match is less than 10 cents from the note.
    # good: in tune and the harmonics less than 10 dB off. A match can be in tune by the
    # pitch estimate and still be an inharmonic sound with only one partial on the note.
    print()
    print('%-36s %9s %9s %18s %17s' % ('loss', 'in tune', 'good', 'median harmonics', 'median loudness'))
    for version, loss_fn in VERSIONS:
        r = [x for x in rows if x['loss'] == version]
        tune = sum(abs(x['pitch_cents']) < 10 for x in r)
        good = sum(abs(x['pitch_cents']) < 10 and x['harmonics_db'] < 10 for x in r)
        print('%-36s %4d of %d %4d of %d %15.1f dB %14.1f dB' % (
            version, tune, len(r), good, len(r),
            np.median([x['harmonics_db'] for x in r]), np.median([x['loudness_db'] for x in r])))


if __name__ == '__main__':
    jobs, args = jobs_from_args(sys.argv[1:])      # -j N runs N notes at once
    if 'table' in args:
        summarise(saved_rows(OUT, 'compare_floor.py'))
        sys.exit()
    rows = []
    notes = [i for i, (group, fname, label, midi) in enumerate(SOUNDS) if group == 'suited']
    for part in pmap(run_note, notes, jobs):
        rows += part
    os.makedirs(RUNS, exist_ok=True)
    write_csv(rows, OUT)
    summarise(rows)
