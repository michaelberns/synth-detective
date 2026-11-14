# Runs the experiment and writes everything the viewer needs into runs/.
#
#   python run.py
#
# 1. make random target sounds with our own synth (so we know the true settings)
# 2. let the genetic algorithm, the gradient method, the combined search and the
#    gradient method with a pitch start search for each target, same similarity
#    measure (multi scale spectral) and same number of renders
# 3. run the genetic algorithm again with the other similarity measures
#
# Output: runs/results.json and one wav per target and per search.

import os
import json
import time
import wave
import numpy as np
import torch

from synth import render, PARAMS, N_PARAMS, SR
from losses import LOSSES
from search import run_ga, run_grad, run_grad_pitch, run_hybrid, run_ga_cmaes

SEARCHES = {'ga': run_ga, 'grad': run_grad, 'grad_pitch': run_grad_pitch, 'hybrid': run_hybrid,
            'ga_cmaes': run_ga_cmaes}

N_TARGETS = 8
BUDGET = 2000          # synth renders per search
BIG_BUDGET = 10000     # for the one search that is allowed to run longer
OUT = 'runs'


def save_wav(name, x):
    data = (x.detach().numpy().flatten() * 32767).astype('<i2')
    with wave.open(os.path.join(OUT, name), 'wb') as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(SR)
        f.writeframes(data.tobytes())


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

    # (name in the viewer, method, similarity measure, renders)
    jobs = [('ga', 'ga', 'multiscale', BUDGET),
            ('grad', 'grad', 'multiscale', BUDGET),
            ('hybrid', 'hybrid', 'multiscale', BUDGET),
            ('grad_pitch', 'grad_pitch', 'multiscale', BUDGET),
            ('ga_cmaes', 'ga_cmaes', 'multiscale', BIG_BUDGET),
            ('ga_logmel', 'ga', 'logmel', BUDGET),
            ('ga_mfcc', 'ga', 'mfcc', BUDGET),
            ('ga_waveform', 'ga', 'waveform', BUDGET)]

    for i in range(N_TARGETS):
        tid = 't%02d' % i
        p_true = true_params[i:i + 1]
        with torch.no_grad():
            target = render(p_true)
        save_wav(tid + '_target.wav', target)
        entry = {'id': tid, 'file': tid + '_target.wav', 'true': p_true[0].tolist(), 'runs': []}

        for (name, method, loss_name, budget) in jobs:
            t0 = time.time()
            search = SEARCHES[method]
            best, history = search(target, LOSSES[loss_name], budget=budget, seed=i)
            with torch.no_grad():
                audio = render(best[None, :])
                scores = {k: fn(audio, target).item() for k, fn in LOSSES.items()}
            # how far off the settings are, on the 0..1 scale, averaged over all settings
            param_error = (best - p_true[0]).abs().mean().item()
            fname = tid + '_' + name + '.wav'
            save_wav(fname, audio)
            entry['runs'].append({
                'name': name, 'method': method, 'loss': loss_name, 'budget': budget, 'file': fname,
                'params': best.tolist(), 'history': history,
                'scores': scores, 'param_error': param_error,
            })
            print('%s  %-12s loss %8.4f   param error %.3f   %4.0f s'
                  % (tid, name, history[-1][1], param_error, time.time() - t0), flush=True)

        results['targets'].append(entry)
        # write after every target so a stopped run still leaves something to look at
        with open(os.path.join(OUT, 'results.json'), 'w') as f:
            json.dump(results, f)

    print()
    print('mean param error over %d targets' % N_TARGETS)
    for (name, method, loss_name, budget) in jobs:
        errs = [r['param_error'] for t in results['targets'] for r in t['runs'] if r['name'] == name]
        print('  %-12s %.3f' % (name, np.mean(errs)))


if __name__ == '__main__':
    main()
