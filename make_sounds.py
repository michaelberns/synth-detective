# Downloads a few recorded sounds and cuts one second out of each, in the same
# format as our synth targets (16 kHz, mono, peak 0.9). Writes sounds/*.wav.
#
#   pip install soundfile scipy
#   python make_sounds.py
#
# Our synth holds a note for 0.7 s and then releases it. So every excerpt is
# 0.72 s of sound with a short fade at both ends, and silence after that.
# Where to cut (start, in seconds) was picked by ear and by looking at the
# waveform. Credits are in sounds/CREDITS.txt.

import io
import os
import wave
import urllib.request
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SR = 16000
LIBROSA = 'https://raw.githubusercontent.com/librosa/data/main/audio/'

# file name, label in the viewer, url, start of the cut in seconds
SOUNDS = [
    ('trumpet.wav', 'trumpet phrase', LIBROSA + 'sorohanro_-_solo-trumpet-06.ogg', None),
    ('robin.wav', 'robin whistle', LIBROSA + '456440__inspectorj__bird-whistling-robin-single-13.ogg', None),
    ('whale.wav', 'humpback whale call', LIBROSA + 'glacier-bay-humpback.ogg', None),
    ('voice.wav', 'spoken voice', LIBROSA + '5703-47212-0000.ogg', None),
    ('train.wav', 'steam train whistle',
     'https://download.pytorch.org/torchaudio/tutorial-assets/steam-train-whistle-daniel_simon.wav', None),
]

LENGTH = int(0.72 * SR)
FADE = int(0.02 * SR)


def loudest_start(x):
    """Start of the 0.72 s window with the most energy."""
    power = np.cumsum(np.concatenate([[0], x ** 2]))
    energy = power[LENGTH:] - power[:-LENGTH]
    return int(np.argmax(energy))


os.makedirs('sounds', exist_ok=True)
for name, label, url, start in SOUNDS:
    data = urllib.request.urlopen(url).read()
    x, sr = sf.read(io.BytesIO(data))
    if x.ndim > 1:
        x = x.mean(axis=1)
    x = resample_poly(x, SR, sr)
    n0 = loudest_start(x) if start is None else int(start * SR)
    cut = x[n0:n0 + LENGTH].copy()
    cut[:FADE] *= np.linspace(0, 1, FADE)
    cut[-FADE:] *= np.linspace(1, 0, FADE)
    out = np.zeros(SR)
    out[:LENGTH] = cut
    out = 0.9 * out / np.abs(out).max()
    with wave.open(os.path.join('sounds', name), 'wb') as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(SR)
        f.writeframes((out * 32767).astype('<i2').tobytes())
    print('%-12s %-22s cut from %.2f s' % (name, label, n0 / SR))
