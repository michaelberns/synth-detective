# Runs the experiment and writes everything the viewer needs into runs/.
#
#   python -m experiments.run              everything, 142 searches with 10000 renders each
#   python -m experiments.run -j 8         the same in 8 processes at once, one target per process
#   python -m experiments.run flute t03    only these targets, the others stay as they are in runs/results.json
#   python -m experiments.run table        prints the summary again from runs/results.json, nothing is run
#
# 1. make random target sounds with our own synth (so we know the true settings)
# 2. let every search look for each target, same similarity measure
#    (multi scale spectral) and same number of renders
# 3. run the genetic algorithm again with the other similarity measures
# 4. do the five searches for the recorded sounds in sounds/ as well. Those use
#    the multi scale loss with a floor (see losses.py). There are no true
#    settings for them. For single notes evaluate.py says how close a match is.
# 5. for the single notes, run the best search once more with the plain multi
#    scale loss, to show what goes wrong without the floor.
#
# Output: runs/results.json and one wav per target and per search.

import os
import sys
import json
import time
import shutil
import numpy as np
import torch

from method.synth import render, PARAMS, SR
from method.losses import LOSSES
from method.search import run_ga, run_grad, run_grad_pitch, run_hybrid, run_ga_cmaes
from method.search import run_cmaes, run_estimate, run_warm_cmaes, run_warm_grad, run_warm_cmaes_restarts
from paper_methods.paper_search import run_their_ga, run_their_nsga
from paper_methods.paper_search import run_cmaes_mfcc, run_warm_cmaes_mfcc, run_cmaes_two_stage, run_warm_cmaes_two_stage, run_warm_nsga
from paper_methods.paper_nets import run_their_net, NETS
from experiments.experiment import RUNS, SOUNDS, own_targets, sound_path, load_wav, save_wav, score_match, reference
from experiments.parallel import jobs_from_args, pmap

SEARCHES = {'ga': run_ga, 'grad': run_grad, 'grad_pitch': run_grad_pitch, 'hybrid': run_hybrid,
            'ga_cmaes': run_ga_cmaes,
            # not part of JOBS below. compare_warm.py runs these and adds them to runs/results.json,
            # and the server can start them live. the three warm ones need the network from warmstart.py
            'cmaes': run_cmaes, 'estimate': run_estimate, 'warm_cmaes': run_warm_cmaes, 'warm_grad': run_warm_grad,
            'warm_cmaes_restarts': run_warm_cmaes_restarts,
            # the six methods of the paper, rebuilt (paper_search.py needs the package deap,
            # paper_nets.py its trained networks). compare_warm.py runs them and adds them to runs/results.json
            'their_ga': run_their_ga, 'their_nsga': run_their_nsga,
            # combinations of their parts and ours
            'cmaes_mfcc': run_cmaes_mfcc, 'warm_cmaes_mfcc': run_warm_cmaes_mfcc, 'cmaes_two_stage': run_cmaes_two_stage,
            'warm_cmaes_two_stage': run_warm_cmaes_two_stage, 'warm_nsga': run_warm_nsga}
SEARCHES.update({'their_' + name: run_their_net(name) for name, label in NETS})

N_TARGETS = 8
BUDGET = 10000         # synth renders per search
OUT = RUNS

# names for the 8 synth targets, written after listening and looking at their settings
NAMES = ['soft low saw', 'muffled high tone', 'low FM growl', 'hollow square lead',
         'bright FM pluck', 'metallic mid tone', 'dark low swell', 'low FM drone']

# One line per recorded sound on what our synth can not do with it, and one on
# what could help. Written after looking at the matches. The viewer shows both.
LIMITS = {
    'flute': ('no breath noise and no wobble in loudness', 'a noise source and a slow loudness wobble'),
    'reed': ('single harmonics are about 3.5 dB off', 'a filter with more shape'),
    'brass': ('too dull, the strong high harmonics are missing', 'a second resonance in the filter'),
    'string': ('it gets brighter while it swells, our filter does not move', 'a filter that moves over time'),
    'organ': ('three harmonics and then nothing, our filter is too gentle for that', 'a steeper filter'),
    'piano': ('the genetic searches got stuck at an FM sound, the gradient ones are close',
              'more seeds, or a pitch start for the genetic search'),
    'guitar': ('uneven harmonics of a plucked string, and it rings longer than our decay',
               'a longer decay, a model of a plucked string'),
    'bass': ('it gets darker while it rings, our filter does not move', 'a filter that moves over time'),
    'trumpet': ('four notes in a row, our synth holds one pitch', 'cut the sound into notes first and match each one'),
    'robin': ('whistles at 3 to 7 kHz that glide, our pitch ends at 640 Hz',
              'a higher pitch range and a pitch that can glide'),
    'whale': ('the tone glides from 369 to 338 Hz, our pitch can not move', 'a pitch glide, two more settings'),
    'voice': ('speech changes pitch and tone colour all the time',
              'settings that change over time, which is another kind of model'),
    'train': ('several pitches at once, one oscillator makes one', 'more oscillators'),
    'detuned_lead': ('two detuned oscillators make the loudness dip, one can not',
                     'a second oscillator with a detune setting'),
}

# (name in the viewer, method, similarity measure)
JOBS = [('ga', 'ga', 'multiscale'),
        ('grad', 'grad', 'multiscale'),
        ('hybrid', 'hybrid', 'multiscale'),
        ('grad_pitch', 'grad_pitch', 'multiscale'),
        ('ga_cmaes', 'ga_cmaes', 'multiscale'),
        ('ga_logmel', 'ga', 'logmel'),
        ('ga_mfcc', 'ga', 'mfcc'),
        ('ga_waveform', 'ga', 'waveform')]
# recorded sounds: the same five searches, with the loss that has a floor
SOUND_JOBS = [(name, method, 'multiscale_floor') for (name, method, loss) in JOBS[:5]]
PLAIN_JOB = ('ga_cmaes_plain', 'ga_cmaes', 'multiscale')      # step 5, only for the single notes


def run_jobs(entry, target, jobs, seed):
    """Runs every search in jobs on one target and adds the results to entry['runs']."""
    for (name, method, loss_name) in jobs:
        t0 = time.time()
        best, history = SEARCHES[method](target, LOSSES[loss_name], budget=BUDGET, seed=seed)
        audio, scores, param_error, card = score_match(entry, target, best)
        fname = entry['id'] + '_' + name + '.wav'
        save_wav(fname, audio)
        entry['runs'].append({
            'name': name, 'method': method, 'loss': loss_name, 'budget': BUDGET, 'file': fname,
            'params': best.tolist(), 'history': history,
            'scores': scores, 'param_error': param_error, 'card': card,
        })
        print('%-12s %-14s loss %8.4f   %4.0f s' % (entry['id'], name, history[-1][1], time.time() - t0), flush=True)


def synth_target(i):
    """Target number i from our own synth, with all its searches."""
    true_params = own_targets(N_TARGETS)
    tid = 't%02d' % i
    p_true = true_params[i:i + 1]
    with torch.no_grad():
        target = render(p_true)
    save_wav(tid + '_target.wav', target)
    entry = {'id': tid, 'label': NAMES[i], 'file': tid + '_target.wav', 'true': p_true[0].tolist(),
             'main_loss': 'multiscale', 'reference': reference(target, 'multiscale'), 'runs': []}
    run_jobs(entry, target, JOBS, seed=i)
    return entry


def sound_target(i):
    """Recorded sound number i, with all its searches."""
    group, fname, label, midi = SOUNDS[i]
    path = sound_path(SOUNDS[i])
    target = load_wav(path)
    sid = fname[:-4]
    # the file is copied and not written again, so the server searches against exactly the same samples
    shutil.copy(path, os.path.join(OUT, sid + '_target.wav'))
    entry = {'id': sid, 'label': label, 'group': group, 'file': sid + '_target.wav', 'true': None,
             'note_hz': 440 * 2 ** ((midi - 69) / 12) if midi else None,
             'main_loss': 'multiscale_floor', 'reference': reference(target, 'multiscale_floor'),
             'limit': LIMITS[sid][0], 'potential': LIMITS[sid][1], 'runs': []}
    jobs = SOUND_JOBS + [PLAIN_JOB] if group == 'suited' else SOUND_JOBS
    run_jobs(entry, target, jobs, seed=100 + i)
    return entry


def make_target(task):
    """One target with all its searches. task = ('synth' or 'sound', number)."""
    kind, i = task
    return synth_target(i) if kind == 'synth' else sound_target(i)


def summarise(results):
    print()
    print('median final loss per search (each kind of target in its own loss)')
    for (name, method, loss_name) in JOBS[:5]:
        for kind, keep in (('synth targets', True), ('recorded', False)):
            # the targets of this script only. compare_paper.py adds the sounds of the paper to the same file
            vals = [r['scores'][t.get('main_loss', 'multiscale')] for t in results['targets']
                    if bool(t['true']) == keep and t.get('group') != 'paper'
                    for r in t['runs'] if r['name'] == name]
            if vals:
                print('  %-12s %-14s %.2f' % (name, kind, np.median(vals)))


def main():
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, 'results.json')
    jobs, only = jobs_from_args(sys.argv[1:])     # only = ids of the targets to run. empty = all of them
    if 'table' in only:
        if not os.path.exists(path):
            raise SystemExit(path + ' is missing. "python -m experiments.run" runs the experiment and writes it.')
        with open(path) as f:
            summarise(json.load(f))
        return
    old = {}
    if only and os.path.exists(path):
        with open(path) as f:
            old = {t['id']: t for t in json.load(f)['targets']}

    results = {
        'sr': SR,
        'budget': BUDGET,
        'params': [{'name': n, 'lo': lo, 'hi': hi, 'log': log, 'unit': u} for (n, lo, hi, log, u) in PARAMS],
        'targets': [],
    }
    todo = [('t%02d' % i, ('synth', i)) for i in range(N_TARGETS)]
    todo += [(fname[:-4], ('sound', i)) for i, (group, fname, label, midi) in enumerate(SOUNDS)]

    # what has to be searched, and what is kept from the last run
    tasks = []
    for tid, task in todo:
        if only and tid not in only:
            continue
        if task[0] == 'sound' and not os.path.exists(sound_path(SOUNDS[task[1]])):
            print('no file for', tid, '(run make_sounds.py first), skipped')
            continue
        tasks.append((tid, task))
    done = {}
    for (tid, task), entry in zip(tasks, pmap(make_target, [task for (tid, task) in tasks], jobs)):
        done[tid] = entry
        # written after every target so a stopped run still leaves something to look at
        results['targets'] = [done.get(t, old.get(t)) for (t, task) in todo if t in done or t in old]
        with open(path, 'w') as f:
            json.dump(results, f)
    results['targets'] = [done.get(t, old.get(t)) for (t, task) in todo if t in done or t in old]
    with open(path, 'w') as f:
        json.dump(results, f)

    summarise(results)


if __name__ == '__main__':
    main()
