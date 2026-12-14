# The three numbers for a match to a recorded note, and the pitch estimate under them.
import math
import torch

from method.synth import SR, N
from method.search import estimate_pitch
from method.evaluate import report_card


def tone(hz, harmonics=(1.0, 0.5, 0.25)):
    t = torch.arange(N) / SR
    x = sum(a * torch.sin(2 * math.pi * hz * (k + 1) * t) for k, a in enumerate(harmonics))
    x = x * (t < 0.7)
    return (0.9 * x / x.abs().max())[None, :]


def test_pitch_estimate_on_plain_tones():
    for hz in (98.0, 220.0, 329.6, 523.3):
        cents = 1200 * math.log2(estimate_pitch(tone(hz)) / hz)
        assert abs(cents) < 3, (hz, cents)


def test_a_sound_matches_itself():
    card = report_card(tone(220.0), tone(220.0))
    assert abs(card['pitch_cents']) < 1e-6
    assert card['harmonics_db'] < 1e-6 and card['loudness_db'] < 1e-6


def test_a_semitone_up_is_100_cents():
    card = report_card(tone(220.0), tone(220.0 * 2 ** (1 / 12)))
    assert abs(card['pitch_cents'] - 100) < 3


def test_other_harmonics_are_seen():
    card = report_card(tone(220.0), tone(220.0, harmonics=(1.0, 0.05, 0.25)))
    assert abs(card['pitch_cents']) < 3
    assert card['harmonics_db'] > 3


def test_loudness_does_not_count():
    # the match is brought to the loudness of the recording first
    card = report_card(tone(220.0), 0.2 * tone(220.0))
    assert card['harmonics_db'] < 1e-6 and card['loudness_db'] < 1e-6
