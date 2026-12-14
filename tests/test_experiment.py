# What the experiment scripts share.
import math
import os
import pytest
import torch

from experiments import experiment
from experiments.experiment import own_targets, to_hz, semitones, load_wav, save_wav, write_csv, read_csv, med, cell
from experiments.experiment import SOUNDS, NOTES, sound_path
from experiments.parallel import jobs_from_args, pmap
from method.synth import N, N_PARAMS


def test_own_targets_only_grow():
    assert own_targets(8).shape == (8, N_PARAMS)
    assert torch.equal(own_targets(12)[:8], own_targets(8))
    assert torch.equal(own_targets(8), own_targets(8))


def test_pitch_helpers():
    assert abs(to_hz(0.0) - 80) < 1e-9 and abs(to_hz(1.0) - 640) < 1e-9
    assert abs(semitones(1.0, 0.0) - 36) < 1e-9           # 80 to 640 Hz are three octaves
    assert abs(semitones(0.5, 0.25) - 12 * math.log2(to_hz(0.5) / to_hz(0.25))) < 1e-9


def test_wav_files(tmp_path, monkeypatch):
    monkeypatch.setattr(experiment, 'RUNS', str(tmp_path))
    x = 0.5 * torch.sin(torch.arange(N) / 10.0)[None, :]
    save_wav('test.wav', x)
    y = load_wav(os.path.join(str(tmp_path), 'test.wav'))
    assert y.shape == (1, N)
    assert (x - y).abs().max() < 2 / 32768         # 16 bit
    save_wav('loud.wav', 3 * x)                    # over full scale: turned down, not clipped
    assert load_wav(os.path.join(str(tmp_path), 'loud.wav')).abs().max() <= 1.0


def test_csv_files(tmp_path):
    rows = [{'target': 't00', 'seed': 1, 'loss': 0.25}, {'target': 't01', 'seed': 2, 'loss': 1.5}]
    path = os.path.join(str(tmp_path), 'rows.csv')
    write_csv(rows, path)
    assert read_csv(path) == rows


def test_table_helpers():
    assert med([3, None, 1, 2]) == 2 and med([None]) is None and med([]) is None
    assert cell(None) == '-' and cell(1.234) == '1.23' and cell(2.0, '%.1f dB') == '2.0 dB'


def test_recorded_sounds():
    assert len(SOUNDS) == 14 and len(NOTES) == 8
    for sound in SOUNDS:
        if not os.path.exists(sound_path(sound)):
            pytest.skip('the recorded sounds are not here, python -m experiments.make_sounds builds them')
        assert load_wav(sound_path(sound)).shape == (1, N)


def test_jobs_from_args():
    assert jobs_from_args(['table']) == (1, ['table'])
    assert jobs_from_args(['-j', '8', 'quick']) == (8, ['quick'])
    assert jobs_from_args(['t03', '-j', '0']) == (1, ['t03'])


def test_pmap():
    assert list(pmap(abs, [-1, -2, -3], 1)) == [1, 2, 3]
    assert list(pmap(abs, [-1, -2, -3], 2)) == [1, 2, 3]                       # in the order of the items
    assert sorted(pmap(abs, [-1, -2, -3], 2, in_order=False)) == [1, 2, 3]     # as they finish
