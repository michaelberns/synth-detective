# Runs the experiment and writes everything the viewer needs into runs/.
#
#   python run.py        (about two hours on a laptop cpu with 10000 renders)
#
# 1. make random target sounds with our own synth (so we know the true settings)
# 2. let every search look for each target, same similarity measure
#    (multi scale spectral) and same number of renders
# 3. run the genetic algorithm again with the other similarity measures
# 4. do the multi scale searches for the recorded sounds in sounds/ as well.
#    there are no true settings for those, only the loss says how close we get.
#
# Output: runs/results.json and one wav per target and per search.

import os
import json
import time
import wave
import numpy as np
import torch

from synth import render, PARAMS, N_PARAMS, SR, N
from losses import LOSSES
from search import run_ga, run_grad, run_grad_pitch, run_hybrid, run_ga_cmaes

SEARCHES = {'ga': run_ga, 'grad': run_grad, 'grad_pitch': run_grad_pitch, 'hybrid': run_hybrid,
            'ga_cmaes': run_ga_cmaes}

N_TARGETS = 8
BUDGET = 10000         # synth renders per search
OUT = 'runs'

# names for the 8 synth targets, written after listening and looking at their settings
NAMES = ['soft low saw', 'muffled high tone', 'low FM growl', 'hollow square lead',
         'bright FM pluck', 'metallic mid tone', 'dark low swell', 'low FM drone']

# recorded sounds from make_sounds.py: file in sounds/, name in the viewer
SOUNDS = [('trumpet.wav', 'trumpet phrase'), ('robin.wav', 'robin whistle'), ('whale.wav', 'humpback whale call'),
          ('voice.wav', 'spoken voice'), ('train.wav', 'steam train whistle')]

# (name in the viewer, method, similarity measure)
JOBS = [('ga', 'ga', 'multiscale'),
        ('grad', 'grad', 'multiscale'),
        ('hybrid', 'hybrid', 'multiscale'),
        ('grad_pitch', 'grad_pitch', 'multiscale'),
        ('ga_cmaes', 'ga_cmaes', 'multiscale'),
        ('ga_logmel', 'ga', 'logmel'),
        ('ga_mfcc', 'ga', 'mfcc'),
        ('ga_waveform', 'ga', 'waveform')]
SOUND_JOBS = JOBS[:5]      # recorded sounds: only the multi scale searches


def save_wav(name, x):
    data = (x.detach().numpy().flatten() * 32767).astype('<i2')
    with wave.open(os.path.join(OUT, name), 'wb') as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(SR)
        f.writeframes(data.tobytes())


def load_wav(path):
    with wave.open(path, 'rb') as f:
        data = np.frombuffer(f.readframes(f.getnframes()), dtype='<i2')
    x = torch.zeros(1, N)
    n = min(N, len(data))
    x[0, :n] = torch.tensor(data[:n] / 32768.0)
    return x


def run_jobs(entry, target, jobs, seed):
    """Runs every search in jobs on one target and adds the results to entry['runs']."""
    p_true = torch.tensor(entry['true']) if entry['true'] else None
    for (name, method, loss_name) in jobs:
        t0 = time.time()
        best, history = SEARCHES[method](target, LOSSES[loss_name], budget=BUDGET, seed=seed)
        with torch.no_grad():
            audio = render(best[None, :])
            scores = {k: fn(audio, target).item() for k, fn in LOSSES.items()}
        # how far off the settings are, on the 0..1 scale, averaged over all settings
        param_error = (best - p_true).abs().mean().item() if p_true is not None else None
        fname = entry['id'] + '_' + name + '.wav'
        save_wav(fname, audio)
        entry['runs'].append({
            'name': name, 'method': method, 'loss': loss_name, 'budget': BUDGET, 'file': fname,
            'params': best.tolist(), 'history': history,
            'scores': scores, 'param_error': param_error,
        })
        print('%-8s %-12s loss %8.4f   %4.0f s' % (entry['id'], name, history[-1][1], time.time() - t0), flush=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    # targets get their own seed so they can not match a start point of the searches
    true_params = torch.rand(N_TARGETS, N_PARAMS, generator=torch.Generator().manual_seed(475))

    results = {
        'sr': SR,
        'budget': BUDGET,
        'params': [{'name': n, 'lo': lo, 'hi': hi, 'log': log, 'unit': u} for (n, lo, hi, log, u) in PARAMS],
        'targets': [],
    }

    def write():
        # written after every target so a stopped run still leaves something to look at
        with open(os.path.join(OUT, 'results.json'), 'w') as f:
            json.dump(results, f)

    for i in range(N_TARGETS):
        tid = 't%02d' % i
        p_true = true_params[i:i + 1]
        with torch.no_grad():
            target = render(p_true)
        save_wav(tid + '_target.wav', target)
        entry = {'id': tid, 'label': NAMES[i], 'file': tid + '_target.wav', 'true': p_true[0].tolist(), 'runs': []}
        run_jobs(entry, target, JOBS, seed=i)
        results['targets'].append(entry)
        write()

    for i, (fname, label) in enumerate(SOUNDS):
        path = os.path.join('sounds', fname)
        if not os.path.exists(path):
            print('no', path, '(run make_sounds.py first), skipped')
            continue
        target = load_wav(path)
        sid = fname[:-4]
        save_wav(sid + '_target.wav', target)
        entry = {'id': sid, 'label': label, 'file': sid + '_target.wav', 'true': None, 'runs': []}
        run_jobs(entry, target, SOUND_JOBS, seed=100 + i)
        results['targets'].append(entry)
        write()

    print()
    print('median final loss per search')
    for (name, method, loss_name) in SOUND_JOBS:
        for kind, keep in (('synth targets', True), ('recorded', False)):
            vals = [r['scores']['multiscale'] for t in results['targets'] if bool(t['true']) == keep
                    for r in t['runs'] if r['name'] == name]
            if vals:
                print('  %-12s %-14s %.2f' % (name, kind, np.median(vals)))


if __name__ == '__main__':
    main()
