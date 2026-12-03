# How do our searches compare with the SpiegeLib paper, on their own sounds?
#
# Shier, Tzanetakis and McNally (2020) put the data of their FM sound match
# experiment online: 25 target sounds from the Dexed synth, the matches of
# their six methods as audio, and their scores.
#   https://doi.org/10.5281/zenodo.3722784   (CC BY 4.0)
#
# This script
#   1. downloads that data once (33 MB) into sounds/paper/
#   2. runs our searches on their 25 targets
#   3. scores every match, theirs and ours, with their measure: the mean
#      absolute error of 20 MFCCs. mfcc() below is that measure written out
#      (it is librosa.feature.mfcc, as SpiegeLib calls it). Step 3 first
#      recomputes their 150 published scores from their audio to check it.
#   4. also scores every match, theirs and ours, with our measures
#   5. adds their targets and all matches to the viewer
#
#   python compare_paper.py -j 8      everything, writes runs/compare_paper.json
#   python compare_paper.py table     only prints the tables again from the saved file
#   python compare_paper.py quick     a small test: 4 targets, 1000 renders, network from warm_quick/
#
# What is not equal, and why the numbers need care:
# - Their sounds come from Dexed, and their methods search Dexed. A perfect
#   match exists for them. For our synth these sounds are like recordings.
# - Their audio is 44.1 kHz, our synth is 16 kHz, so our matches have nothing
#   above 8 kHz. Their measure is therefore given twice: as published, and
#   with everything above 8 kHz removed from all sounds (theirs too).
# - Their note is held for the whole second. Ours is released after 0.7 s.

import functools
import glob
import json
import math
import os
import sys
import time
import urllib.request
import zipfile
import numpy as np
import scipy.fft
import scipy.signal
import soundfile
import torch

import warmstart
from synth import render, N
from losses import multiscale_floor, log_spectral_distance, match_level, LOSSES
from search import run_cmaes, run_ga_cmaes, run_estimate, run_warm_cmaes
from evaluate import report_card
from run import save_wav, reference
from parallel import jobs_from_args, pmap

URL = 'https://zenodo.org/records/3722784/files/evaluation.zip?download=1'
DATA = os.path.join('sounds', 'paper')
N_TARGETS = 25
BUDGET = 10000
NOTE_HZ = 440 * 2 ** ((48 - 69) / 12)      # every target is midi note 48
OUT = os.path.join('runs', 'compare_paper.json')

# their six methods: folder in the data, name in the tables. the order is the order in their score file
THEIRS = [('mlp', 'MLP'), ('lstm', 'LSTM'), ('bi_lstm', 'LSTM++'), ('cnn', 'CNN'),
          ('ga', 'genetic algorithm'), ('nsga', 'NSGA-III')]
# ours: name, search, needs the network, name in the tables
OURS = [('estimate', run_estimate, True, 'network estimate alone, no search'),
        ('cmaes', run_cmaes, False, 'CMA-ES, cold start'),
        ('ga_cmaes', run_ga_cmaes, False, 'genetic then CMA-ES, cold start'),
        ('warm_cmaes', run_warm_cmaes, True, 'CMA-ES, warm start')]


# ---------------------------------------------------------------- their data

def get_data():
    """Downloads and unpacks the data of the paper, once."""
    if os.path.exists(os.path.join(DATA, 'evaluation', 'audio', 'output_0.wav')):
        return
    os.makedirs(DATA, exist_ok=True)
    path = os.path.join(DATA, 'evaluation.zip')
    if not os.path.exists(path):
        print('downloading the data of the paper (33 MB)', flush=True)
        urllib.request.urlretrieve(URL, path)
    with zipfile.ZipFile(path) as z:
        z.extractall(DATA)


def read(path):
    x, sr = soundfile.read(path, dtype='float32')
    assert sr == 44100, path
    return x


def their_match(method, i):
    # the file names are not regular (ga_predicition_3.wav), so look for the number
    return read(glob.glob(os.path.join(DATA, 'evaluation', method, '*_%d.wav' % i))[0])


def to_16k(x):
    """44.1 kHz -> 16 kHz, cut or padded to the one second our synth makes."""
    y = scipy.signal.resample_poly(x, 160, 441)[:N]
    return np.pad(y, (0, N - len(y)))


def to_44k(x, n):
    """16 kHz -> 44.1 kHz, cut or padded to n samples."""
    y = scipy.signal.resample_poly(x, 441, 160)[:n]
    return np.pad(y, (0, n - len(y)))


def below_8k(x):
    """The same sound with everything above 8 kHz removed."""
    return to_44k(to_16k(x), len(x))


# ---------------------------------------------------------------- their measure

def hz_to_mel(f):
    f = np.asarray(f, dtype=float)
    mel = f / (200.0 / 3)
    log = f >= 1000.0
    mel[log] = 15.0 + np.log(f[log] / 1000.0) / (math.log(6.4) / 27.0)
    return mel


def mel_to_hz(m):
    m = np.asarray(m, dtype=float)
    f = m * (200.0 / 3)
    log = m >= 15.0
    f[log] = 1000.0 * np.exp((math.log(6.4) / 27.0) * (m[log] - 15.0))
    return f


def mel_filters(sr, n_fft, n_mels=128):
    freqs = np.linspace(0, sr / 2, n_fft // 2 + 1)
    hz = mel_to_hz(np.linspace(hz_to_mel([0.0])[0], hz_to_mel([sr / 2])[0], n_mels + 2))
    fb = np.zeros((n_mels, len(freqs)))
    for i in range(n_mels):
        up = (freqs - hz[i]) / (hz[i + 1] - hz[i])
        down = (hz[i + 2] - freqs) / (hz[i + 2] - hz[i + 1])
        fb[i] = np.maximum(0, np.minimum(up, down)) * 2.0 / (hz[i + 2] - hz[i])
    return fb


def mfcc(y, sr=44100, n_fft=2048, hop=512, n_mfcc=20):
    """20 MFCCs per frame, the way librosa.feature.mfcc computes them with its
    default settings: 128 mel bands (Slaney), power in dB with 80 dB range, DCT."""
    y = np.pad(np.asarray(y, dtype=np.float32), n_fft // 2, mode='reflect')
    win = scipy.signal.get_window('hann', n_fft, fftbins=True).astype(np.float32)
    n = 1 + (len(y) - n_fft) // hop
    frames = np.stack([y[i * hop:i * hop + n_fft] * win for i in range(n)], axis=1)
    power = np.abs(np.fft.rfft(frames, axis=0)) ** 2
    db = 10 * np.log10(np.maximum(mel_filters(sr, n_fft) @ power, 1e-10))
    db = np.maximum(db, db.max() - 80.0)
    return scipy.fft.dct(db, type=2, norm='ortho', axis=0)[:n_mfcc]


def mfcc_error(target, match):
    """Their score: mean absolute error between the MFCCs of two sounds (44.1 kHz)."""
    return float(np.abs(mfcc(target) - mfcc(match)).mean())


def check_measure():
    """Recomputes their published scores from their audio. Returns the largest difference."""
    with open(os.path.join(DATA, 'evaluation', 'evaluation_scores.json')) as f:
        published = json.load(f)
    worst = 0.0
    for i in range(N_TARGETS):
        target = read(os.path.join(DATA, 'evaluation', 'audio', 'output_%d.wav' % i))
        for k, (method, label) in enumerate(THEIRS):
            ours = mfcc_error(target, their_match(method, i))
            worst = max(worst, abs(ours - published['target_%d' % i]['source_%d' % k]['mean_abs_error']))
    return worst


# ---------------------------------------------------------------- the experiment

def run_target(task):
    """Our searches on one of their targets, and all scores for it. task = (number, budget, network folder)."""
    i, budget, folder = task
    warmstart.OUT = folder
    have_net = os.path.exists(os.path.join(folder, 'estimator_settings.pt'))
    tid = 'paper_%02d' % i
    t44 = read(os.path.join(DATA, 'evaluation', 'audio', 'output_%d.wav' % i))
    t44_low = below_8k(t44)
    # their sounds are quiet (peak about 0.13). for the search the target is
    # brought to the peak level of our synth, and the match is scaled back for the scores.
    gain = 0.9 / (np.abs(to_16k(t44)).max() + 1e-8)
    target = torch.tensor(to_16k(t44) * gain, dtype=torch.float64)[None, :]

    def scores(row, m16):
        """m16: a match at 16 kHz and at the level of the search target, shape (1, N)."""
        m44 = to_44k(m16.numpy().flatten() / gain, len(t44))
        with torch.no_grad():
            row['loss'] = multiscale_floor(m16, target).item()
            row['lsd'] = log_spectral_distance(m16, target).item()
        row['mfcc_low'] = mfcc_error(t44_low, m44)       # everything above 8 kHz removed from both
        row['card'] = report_card(target, m16)
        return row, m44

    rows, shown = [], []
    for method, label in THEIRS:
        m44 = their_match(method, i)
        m16 = torch.tensor(to_16k(m44) * gain, dtype=torch.float64)[None, :]
        row, _ = scores({'target': tid, 'method': method, 'theirs': True}, m16)
        row['mfcc'] = mfcc_error(t44, m44)               # as published
        row['mfcc_low'] = mfcc_error(t44_low, below_8k(m44))
        rows.append(row)
        shown.append({'name': 'paper_' + method, 'audio': m16.numpy().flatten().tolist(), 'params': None, 'history': []})

    for name, search, needs_net, label in OURS:
        if needs_net and not have_net:
            continue
        t0 = time.time()
        best, history = search(target, multiscale_floor, budget=budget, seed=200 + i)
        with torch.no_grad():
            m16 = match_level(render(best[None, :]), target)
        row, m44 = scores({'target': tid, 'method': name, 'theirs': False, 'seconds': time.time() - t0,
                           'params': best.tolist()}, m16)
        row['mfcc'] = mfcc_error(t44, m44)
        rows.append(row)
        if name == 'estimate':
            history = [(1, history[0][1]), (budget, history[0][1])]      # a flat line in the loss plot
        shown.append({'name': name, 'audio': m16.numpy().flatten().tolist(), 'params': best.tolist(),
                      'history': [list(h) for h in history]})
        print('%-9s %-11s loss %7.4f   mfcc error %6.2f   %4.0f s' % (tid, name, row['loss'], row['mfcc'], row['seconds']),
              flush=True)
    return rows, {'id': tid, 'number': i, 'budget': budget, 'target': target.numpy().flatten().tolist(), 'runs': shown}


def add_to_viewer(item):
    """Puts one of their targets with all matches, theirs and ours, into runs/results.json."""
    path = os.path.join('runs', 'results.json')
    if not os.path.exists(path):
        return
    with open(path) as f:
        results = json.load(f)
    tid = item['id']
    target = torch.tensor([item['target']])
    save_wav(tid + '_target.wav', target)
    entry = {'id': tid, 'label': 'paper sound %d (Dexed, C3)' % item['number'], 'group': 'paper',
             'file': tid + '_target.wav', 'true': None, 'note_hz': NOTE_HZ, 'main_loss': 'multiscale_floor',
             'reference': reference(target, 'multiscale_floor'), 'runs': []}
    for s in item['runs']:
        audio = torch.tensor([s['audio']])
        fname = tid + '_' + s['name'] + '.wav'
        save_wav(fname, audio)
        with torch.no_grad():
            sc = {k: fn(audio, target).item() for k, fn in LOSSES.items()}
        run = {'name': s['name'], 'method': s['name'], 'loss': 'multiscale_floor', 'budget': item['budget'],
               'file': fname, 'params': s['params'], 'history': s['history'], 'scores': sc, 'param_error': None,
               'card': report_card(target, audio)}
        if s['params'] is None:
            # a match from the paper: it has no settings of our synth and can not be run again.
            # in the loss plot it is a flat line at the loss its audio gets
            run['external'] = True
            run['history'] = [[1, sc['multiscale_floor']], [item['budget'], sc['multiscale_floor']]]
        entry['runs'].append(run)
    results['targets'] = [t for t in results['targets'] if t['id'] != tid] + [entry]
    with open(path, 'w') as f:
        json.dump(results, f)


def med(values):
    values = sorted(values)
    n = len(values)
    return values[n // 2] if n % 2 else 0.5 * (values[n // 2 - 1] + values[n // 2])


def summarise(saved):
    rows = saved['rows']
    n = len(set(r['target'] for r in rows))
    print()
    print('their measure recomputed from their audio: largest difference to their published scores %.4f' % saved['check'])
    print()
    print('### %d target sounds of the SpiegeLib paper, %d renders for our searches' % (n, saved['budget']))
    print()
    print('| method | MFCC error, mean (their measure, as published) | MFCC error, median | '
          'MFCC error with everything above 8 kHz removed, mean | floor loss, median (our measure) | '
          'log spectral distance, median | in tune (within 10 cents) | harmonics off, median |')
    print('| --- | --- | --- | --- | --- | --- | --- | --- |')
    for kind, methods in (('theirs', [(m, label) for m, label in THEIRS]),
                          ('ours', [(m, label) for m, s, net, label in OURS])):
        for method, label in methods:
            r = [x for x in rows if x['method'] == method]
            if not r:
                continue
            print('| %s: %s | %.2f | %.2f | %.2f | %.2f | %.1f dB | %d of %d | %.1f dB |' % (
                kind, label, np.mean([x['mfcc'] for x in r]), med([x['mfcc'] for x in r]),
                np.mean([x['mfcc_low'] for x in r]), med([x['loss'] for x in r]), med([x['lsd'] for x in r]),
                sum(abs(x['card']['pitch_cents']) < 10 for x in r), len(r), med([x['card']['harmonics_db'] for x in r])))


def main():
    jobs, args = jobs_from_args(sys.argv[1:])
    if 'table' in args:
        with open(OUT) as f:
            summarise(json.load(f))
        return
    quick = 'quick' in args
    n, budget, folder = (4, 1000, 'warm_quick') if quick else (N_TARGETS, BUDGET, 'warm')
    out = OUT.replace('.json', '_quick.json') if quick else OUT
    get_data()
    check = check_measure()
    print('their measure recomputed from their audio: largest difference to their published scores %.4f' % check, flush=True)
    if not os.path.exists(os.path.join(folder, 'estimator_settings.pt')):
        print('no trained network in %s/, so only the cold searches run. "python warmstart.py" trains it.' % folder)

    saved = {'budget': budget, 'check': check, 'rows': []}
    os.makedirs('runs', exist_ok=True)
    for rows, item in pmap(run_target, [(i, budget, folder) for i in range(n)], jobs):
        saved['rows'] += rows
        with open(out, 'w') as f:
            json.dump(saved, f)
        if not quick:
            add_to_viewer(item)
    summarise(saved)


if __name__ == '__main__':
    main()
