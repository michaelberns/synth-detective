# What the experiment scripts share: run.py and the seven compare_*.py files.
#
# Every experiment script has the same shape and the same commands:
#
#   python <script>.py -j 8      runs the experiment in 8 processes and saves into runs/
#   python <script>.py table     prints the tables again from the saved file, nothing is run
#   python <script>.py quick     a small test of the script itself (the three long ones have it)
#
# Here are the parts they all need: the targets, reading and writing sounds,
# which trained networks are there, and small helpers for the tables.

import csv
import importlib.util
import math
import os
import statistics
import wave
import numpy as np
import torch

from method import synth      # sets 64 bit floats and one thread, has to come before any tensor is made
from method.synth import rand, render, PARAMS, N_PARAMS, SR, N
from method.losses import LOSSES, match_level
from method.evaluate import report_card

RUNS = 'runs'         # every result goes here
TARGET_SEED = 475     # the targets get their own seed so they can not match a start point of a search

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
NOTES = [s for s in SOUNDS if s[0] == 'suited']      # the 8 single notes


# ---------------------------------------------------------------- targets and sounds

def own_targets(n):
    """The true settings of the first n targets from our own synth, shape (n, N_PARAMS).
    A larger n only adds targets: the first 8 of 12 are the 8 of run.py."""
    return rand(n, N_PARAMS, generator=torch.Generator().manual_seed(TARGET_SEED))


def sound_path(sound):
    """Where the file of a recorded sound is. sound = one entry of SOUNDS."""
    return os.path.join('sounds', sound[0], sound[1])


def load_wav(path):
    """A 16 bit mono wav file as a tensor of shape (1, N), cut or padded to one second."""
    with wave.open(path, 'rb') as f:
        data = np.frombuffer(f.readframes(f.getnframes()), dtype='<i2')
    x = torch.zeros(1, N)
    n = min(N, len(data))
    x[0, :n] = torch.tensor(data[:n] / 32768.0)
    return x


def save_wav(name, x):
    """Writes a sound into runs/ as a 16 bit wav file."""
    x = x.detach().numpy().flatten()
    x = x / max(1.0, np.abs(x).max())      # a match at the loudness of a recording can go over full scale
    with wave.open(os.path.join(RUNS, name), 'wb') as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(SR)
        f.writeframes((x * 32767).astype('<i2').tobytes())


def to_hz(p):
    """The first setting (0..1) as a frequency in Hz. On our own synth that is the pitch."""
    lo, hi = PARAMS[0][1], PARAMS[0][2]
    return lo * (hi / lo) ** p


def semitones(p_found, p_true):
    """How far two values of the first setting are apart, in semitones. The first setting is on
    a log scale on both synths (the pitch, or the frequency ratio on the FM synth)."""
    lo, hi = PARAMS[0][1], PARAMS[0][2]
    return 12 * math.log2(hi / lo) * (p_found - p_true)


# ---------------------------------------------------------------- scoring a match

def score_match(entry, target, best):
    """The audio of a found match and the numbers we keep about it for the viewer.
    entry = the target as it is in runs/results.json. Also used by server.py."""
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


# ---------------------------------------------------------------- the trained networks

def network_folders(quick=False):
    """The folders of our estimator (warmstart.py) and of the networks of the paper (paper_nets.py)
    for the synth in use. The small test of a script uses the networks of the small tests."""
    from method import warmstart
    from paper_methods import paper_nets
    return tuple(m.OUT + '_quick' if quick else m.OUT for m in (warmstart, paper_nets))


def use_folders(folders):
    """Makes the searches of this process load their networks from these folders.
    A process started by -j N does not know about quick, so every task brings the folders along."""
    from method import warmstart
    from paper_methods import paper_nets
    warmstart.OUT, paper_nets.OUT = folders


def what_is_there(folders, their_net='cnn'):
    """What a method can need, and whether it is there:

      net          our estimator (warmstart.py)
      net_sound    its second version, trained on with a spectral loss (python -m method.warmstart sound)
      their_nets   the networks of the paper (paper_nets.py). their_net names the file to look for.
                   The CNN is trained last, so when it is there all four are
      deap         the package the searches of the paper and of the thesis are built on

    Says what is missing. A method whose needs are not all there is left out by the scripts."""
    have = {'net': os.path.exists(os.path.join(folders[0], 'estimator_settings.pt')),
            'net_sound': os.path.exists(os.path.join(folders[0], 'estimator_sound.pt')),
            'their_nets': os.path.exists(os.path.join(folders[1], their_net + '.pt')),
            'deap': importlib.util.find_spec('deap') is not None}
    if not have['net']:
        print('no trained estimator in %s/, so what needs it is left out. warmstart.py trains it.' % folders[0])
    if not have['their_nets']:
        print('no networks of the paper in %s/, so what needs them is left out. paper_nets.py trains them.' % folders[1])
    if not have['deap']:
        print('the package deap is missing, so the searches of the paper and of the thesis are left out. pip install deap')
    return have


# ---------------------------------------------------------------- saving and tables

def write_csv(rows, path):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    """The rows of a csv file written by write_csv. Numbers come back as numbers."""
    def value(v):
        for kind in (int, float):
            try:
                return kind(v)
            except ValueError:
                pass
        return v
    with open(path, newline='') as f:
        return [{k: value(v) for k, v in row.items()} for row in csv.DictReader(f)]


def saved_rows(path, what):
    """For "python <script>.py table": the rows of a csv file that an earlier run saved."""
    if not os.path.exists(path):
        raise SystemExit('%s is missing. "python %s" runs the experiment and writes it.' % (path, what))
    return read_csv(path)


def med(values):
    """The median of the values that are there. None if there are none."""
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def cell(x, fmt='%.2f'):
    """A table cell: the number, or "-" when there is none."""
    return '-' if x is None else fmt % x
