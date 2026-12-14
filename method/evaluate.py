# How close is a match to a recorded note?
#
# A recorded sound has no true settings, and its loss never gets to 0, so the
# loss is hard to read. This file measures three things in units that mean
# something. The match is brought to the loudness of the recording first.
#
#   pitch      pitch of the match against the pitch of the note, in cents
#              (100 cents = one semitone, under about 10 cents is in tune)
#   harmonics  a held note is a stack of harmonics at 1, 2, 3 ... times the
#              pitch. How far off are their levels on average, in dB
#   loudness   the loudness over time in steps of 20 ms. How far off on
#              average, in dB
#
# For harmonics and loudness only the points count that can be heard in at
# least one of the two sounds (above -50 dB), and anything below -60 dB counts
# as -60 dB. Without that, noise far below hearing would decide the number.
#
#   python -m method.evaluate     prints the three numbers for every saved match of a recorded note

import json
import math
import os
import numpy as np

from method.synth import SR
from method.losses import match_level
from method.search import estimate_pitch

FLOOR = -60.0     # dB, everything below counts as this
HEARD = -50.0     # dB, a point counts when one of the two sounds is above this


def harmonic_levels(y, f0):
    """Level in dB of every harmonic of f0, measured over the held part of the note."""
    window = np.hanning(8000)
    part = y[2400:10400] * window                          # 0.15 s to 0.65 s
    mag = np.abs(np.fft.rfft(part, 65536)) / (window.sum() / 2)   # a full scale sine gives 1
    freq = np.fft.rfftfreq(65536, 1 / SR)
    levels = []
    k = 1
    while k * f0 < 7600 and k <= 40:
        # the strongest point close to k times the pitch (real instruments are a little off the exact multiple)
        width = min(0.025 * k, 0.4) * f0
        near = (freq > k * f0 - width) & (freq < k * f0 + width)
        levels.append(20 * math.log10(mag[near].max() + 1e-12))
        k += 1
    return np.array(levels)


def loudness_curve(y):
    """Loudness in dB for every 20 ms."""
    frames = y[:SR].reshape(50, 320)
    return 20 * np.log10(np.sqrt((frames ** 2).mean(axis=1)) + 1e-12)


def gap(a, b):
    """Mean difference in dB between two curves, over the points that can be heard in one of them."""
    heard = (a > HEARD) | (b > HEARD)
    if not heard.any():
        return 0.0
    a = np.maximum(a, FLOOR)
    b = np.maximum(b, FLOOR)
    return float(np.abs(a - b)[heard].mean())


def report_card(target, match):
    """target and match are (1, N) tensors. Returns the three numbers as a dict."""
    match = match_level(match, target)
    f_target = estimate_pitch(target)
    f_match = estimate_pitch(match)
    t = target.numpy().flatten()
    m = match.numpy().flatten()
    h_target = harmonic_levels(t, f_target)
    h_match = harmonic_levels(m, f_match)
    n = min(len(h_target), len(h_match))      # harmonic k of the match is compared with harmonic k of the note
    return {
        'pitch_cents': 1200 * math.log2(f_match / f_target),
        'harmonics_db': gap(h_target[:n], h_match[:n]),
        'loudness_db': gap(loudness_curve(t), loudness_curve(m)),
    }


if __name__ == '__main__':
    with open(os.path.join('runs', 'results.json')) as f:
        results = json.load(f)
    print('%-22s %-34s %12s %14s %13s' % ('note', 'search', 'pitch, cents', 'harmonics, dB', 'loudness, dB'))
    for t in results['targets']:
        for r in t['runs']:
            if r.get('card'):
                c = r['card']
                print('%-22s %-34s %+12.1f %14.1f %13.1f' % (
                    t['label'], r['name'] + ' (' + r['loss'] + ')', c['pitch_cents'], c['harmonics_db'], c['loudness_db']))
