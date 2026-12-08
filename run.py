# Runs the experiment and writes everything the viewer needs into runs/.
#
#   python run.py              everything, 142 searches with 10000 renders each
#   python run.py -j 8         the same in 8 processes at once, one target per process
#   python run.py flute t03    only these targets, the others stay as they are in runs/results.json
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
import wave
import shutil
import numpy as np
import torch

from synth import rand, render, PARAMS, N_PARAMS, SR, N
from losses import LOSSES, match_level
from search import run_ga, run_grad, run_grad_pitch, run_hybrid, run_ga_cmaes
from search import run_cmaes, run_estimate, run_warm_cmaes, run_warm_grad, run_warm_cmaes_restarts
from paper_search import run_their_ga, run_their_nsga
from paper_search import run_cmaes_mfcc, run_warm_cmaes_mfcc, run_cmaes_two_stage, run_warm_cmaes_two_stage, run_warm_nsga
from paper_nets import run_their_net, NETS
from evaluate import report_card
from parallel import jobs_from_args, pmap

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
OUT = 'runs'

# names for the 8 synth targets, written after listening and looking at their settings
NAMES = ['soft low saw', 'muffled high tone', 'low FM growl', 'hollow square lead',
         'bright FM pluck', 'metallic mid tone', 'dark low swell', 'low FM drone']

# recorded sounds from make_sounds.py: folder in sounds/, file, name in the viewer,
# and the midi number of the note when the sound is one single note.
# suited = single notes of real instruments, the kind of sound this is made for.
# not_ideal = sounds our synth can not make, kept to show where the method stops working.
SOUNDS = [('suited', 'flute.wav', 'flute, C5', 72),
          ('suited', 'reed.wav', 'reed instrument, D4', 62),
          ('suited', 'brass.wav', 'brass instrument, E4', 64),
          ('suited', 'string.wav', 'bowed string, E3', 52),
          ('suited', 'organ.wav', 'organ, C4', 60),
          ('suited', 'piano.wav', 'piano, A#3', 58),
          ('suited', 'guitar.wav', 'acoustic guitar, A3', 57),
          ('suited', 'bass.wav', 'electric bass, G2', 43),
          ('not_ideal', 'trumpet.wav', 'trumpet phrase', None),
          ('not_ideal', 'robin.wav', 'robin whistle', None),
          ('not_ideal', 'whale.wav', 'humpback whale call', None),
          ('not_ideal', 'voice.wav', 'spoken voice', None),
          ('not_ideal', 'train.wav', 'steam train whistle', None),
          ('not_ideal', 'detuned_lead.wav', 'detuned synth lead, A3', 57)]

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


def save_wav(name, x):
    x = x.detach().numpy().flatten()
    x = x / max(1.0, np.abs(x).max())      # a match at the loudness of a recording can go over full scale
    with wave.open(os.path.join(OUT, name), 'wb') as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(SR)
        f.writeframes((x * 32767).astype('<i2').tobytes())


def load_wav(path):
    with wave.open(path, 'rb') as f:
        data = np.frombuffer(f.readframes(f.getnframes()), dtype='<i2')
    x = torch.zeros(1, N)
    n = min(N, len(data))
    x[0, :n] = torch.tensor(data[:n] / 32768.0)
    return x


def score_match(entry, target, best):
    """The audio of a found match and the numbers we keep about it. Also used by server.py."""
    with torch.no_grad():
        audio = render(best[None, :])
        # every measure sees the match the way a search with that measure would see it
        scores = {k: fn(audio, target).item() for k, fn in LOSSES.items()}
    # how far off the settings are, on the 0..1 scale, averaged over all settings
    param_error = (best - torch.tensor(entry['true'])).abs().mean().item() if entry['true'] else None
    card = None
    if not entry['true']:
        # a recorded sound. for single notes: pitch, harmonics and loudness of the match against the note
        if entry.get('note_hz'):
            card = report_card(target, audio)
        # the match is saved as loud as the recording, so the two can be compared by ear
        audio = match_level(audio, target)
    return audio, scores, param_error, card


def reference(target, loss_name):
    """Two points to read a loss against: the loss of silence, and of random settings (median of 64)."""
    with torch.no_grad():
        random = render(rand(64, N_PARAMS, generator=torch.Generator().manual_seed(0)))
        return {'silence': LOSSES[loss_name](torch.zeros(1, N), target).item(),
                'random': LOSSES[loss_name](random, target).median().item()}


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
    # targets get their own seed so they can not match a start point of the searches
    true_params = rand(N_TARGETS, N_PARAMS, generator=torch.Generator().manual_seed(475))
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
    path = os.path.join('sounds', group, fname)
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


def main():
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, 'results.json')
    jobs, only = jobs_from_args(sys.argv[1:])     # only = ids of the targets to run. empty = all of them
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
        if task[0] == 'sound' and not os.path.exists(os.path.join('sounds', SOUNDS[task[1]][0], SOUNDS[task[1]][1])):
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

    print()
    print('median final loss per search (each kind of target in its own loss)')
    for (name, method, loss_name) in JOBS[:5]:
        for kind, keep in (('synth targets', True), ('recorded', False)):
            vals = [r['scores'][t.get('main_loss', 'multiscale')] for t in results['targets'] if bool(t['true']) == keep
                    for r in t['runs'] if r['name'] == name]
            if vals:
                print('  %-12s %-14s %.2f' % (name, kind, np.median(vals)))


if __name__ == '__main__':
    main()
