# Prepares the recorded sounds that are used as targets next to our own synth
# sounds. Every sound ends up as one second, 16 kHz, mono, peak 0.9.
#
#   pip install soundfile scipy
#   python -m experiments.make_sounds
#
# Two folders:
#
#   sounds/suited/      single notes of real instruments from the NSynth data
#                       set (Engel et al. 2017). One instrument, one note, held
#                       or left to ring. This is the kind of sound our synth is
#                       made for: one pitch and one tone colour.
#
#   sounds/not_ideal/   sounds our synth can not make: a phrase with several
#                       notes, a bird, a whale, speech, a train whistle, and a
#                       synth lead with two detuned oscillators. Kept to show
#                       where the method stops working.
#
# How the NSynth notes were picked: we measured the loud notes of the test set
# between A2 and C5 (how much of the energy sits on the harmonics, how much the
# pitch and the loudness wobble, how well the note is in tune) and took one
# clean note per instrument family. More on that in sounds/suited/CREDITS.txt.
#
# The NSynth test set is one file of 350 MB. It is downloaded once into
# sounds/nsynth-test.jsonwav.tar.gz and reused after that.
#
# Our synth holds a note for 0.7 s and then releases it. So every excerpt is
# 0.72 s of sound with a short fade at the end, and silence after that.
# Credits are in the CREDITS.txt of each folder.

import io
import os
import wave
import tarfile
import urllib.request
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly, butter, sosfiltfilt

SR = 16000
NSYNTH_URL = 'https://storage.googleapis.com/download.magenta.tensorflow.org/datasets/nsynth/nsynth-test.jsonwav.tar.gz'
NSYNTH_FILE = os.path.join('sounds', 'nsynth-test.jsonwav.tar.gz')
FLUID = 'https://raw.githubusercontent.com/gleitz/midi-js-soundfonts/gh-pages/FluidR3_GM/'
LIBROSA = 'https://raw.githubusercontent.com/librosa/data/main/audio/'

# file name here, name of the note in NSynth (instrument - midi pitch - velocity)
SUITED = [
    ('flute.wav', 'flute_acoustic_002-072-127'),
    ('reed.wav', 'reed_acoustic_011-062-100'),
    ('brass.wav', 'brass_acoustic_016-064-100'),
    ('string.wav', 'string_acoustic_071-052-127'),
    ('organ.wav', 'organ_electronic_001-060-100'),
    ('piano.wav', 'keyboard_acoustic_004-058-100'),
    ('guitar.wav', 'guitar_acoustic_010-057-100'),
    ('bass.wav', 'bass_electronic_018-043-075'),
]

# file name here, url, cut from the start of the note (True) or the loudest part (False)
NOT_IDEAL = [
    ('trumpet.wav', LIBROSA + 'sorohanro_-_solo-trumpet-06.ogg', False),
    ('robin.wav', LIBROSA + '456440__inspectorj__bird-whistling-robin-single-13.ogg', False),
    ('whale.wav', LIBROSA + 'glacier-bay-humpback.ogg', False),
    ('voice.wav', LIBROSA + '5703-47212-0000.ogg', False),
    ('train.wav', 'https://download.pytorch.org/torchaudio/tutorial-assets/steam-train-whistle-daniel_simon.wav', False),
    ('detuned_lead.wav', FLUID + 'lead_1_square-mp3/A3.mp3', True),
]

LENGTH = int(0.72 * SR)
FADE = int(0.02 * SR)


def loudest_start(x):
    """Start of the 0.72 s window with the most energy."""
    power = np.cumsum(np.concatenate([[0], x ** 2]))
    energy = power[LENGTH:] - power[:-LENGTH]
    return int(np.argmax(energy))


def note_start(x):
    """First sample that is louder than 2 % of the peak, minus 5 ms."""
    first = int(np.argmax(np.abs(x) > 0.02 * np.abs(x).max()))
    return max(0, first - int(0.005 * SR))


def cut_and_save(x, sr, folder, name, from_onset):
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        x = resample_poly(x, SR, sr)
    n0 = note_start(x) if from_onset else loudest_start(x)
    cut = x[n0:n0 + LENGTH].copy()
    if not from_onset:
        cut[:FADE] *= np.linspace(0, 1, FADE)
    cut[-FADE:] *= np.linspace(1, 0, FADE)
    out = np.zeros(SR)
    out[:len(cut)] = cut
    out = 0.9 * out / np.abs(out).max()
    os.makedirs(os.path.join('sounds', folder), exist_ok=True)
    with wave.open(os.path.join('sounds', folder, name), 'wb') as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(SR)
        f.writeframes((out * 32767).astype('<i2').tobytes())
    print('%-10s %-18s cut from %.2f s' % (folder, name, n0 / SR))


def main():
    # single notes from NSynth
    if not os.path.exists(NSYNTH_FILE):
        print('downloading the NSynth test set (350 MB), this takes a few minutes')
        urllib.request.urlretrieve(NSYNTH_URL, NSYNTH_FILE)
    wanted = {'nsynth-test/audio/' + note + '.wav': fname for fname, note in SUITED}
    with tarfile.open(NSYNTH_FILE, 'r:gz') as tar:
        for member in tar:
            if member.name in wanted:
                x, sr = sf.read(io.BytesIO(tar.extractfile(member).read()))
                cut_and_save(x, sr, 'suited', wanted.pop(member.name), True)
            if not wanted:
                break
    for missing in wanted:
        print('not found in the NSynth file:', missing)

    # the other sounds. Outdoor recordings can carry rumble far below what speakers
    # play (the whale recording has most of its energy near 18 Hz). It would decide
    # which part is the loudest and how loud the match is made, so everything
    # below 50 Hz is removed first.
    for name, url, from_onset in NOT_IDEAL:
        x, sr = sf.read(io.BytesIO(urllib.request.urlopen(url).read()))
        x = sosfiltfilt(butter(4, 50, 'highpass', fs=sr, output='sos'), x, axis=0)
        cut_and_save(x, sr, 'not_ideal', name, from_onset)


if __name__ == '__main__':
    main()
