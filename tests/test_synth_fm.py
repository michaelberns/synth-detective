# The second synth. It takes the place of the first one for a whole process
# (SYNTH=fm), so it is tested in a process of its own.
import os
import subprocess
import sys

CODE = r'''
import math, torch
from method import synth, synth_fm
from method.synth import render, N_PARAMS, PARAMS

assert synth.NAME == 'fm' and N_PARAMS == 5
assert [p[0] for p in PARAMS] == ['ratio', 'level_2', 'level_3', 'rate_2', 'rate_3']
p = synth.rand(3, N_PARAMS, generator=torch.Generator().manual_seed(1))
x = render(p)
assert x.shape == (3, 16000) and x.dtype == torch.float64
assert torch.allclose(x.abs().max(dim=1).values, torch.full((3,), 0.9), atol=1e-6)
full = synth.render_full(p)
assert full.shape == (3, synth_fm.STEPS * synth_fm.STEP) == (3, 44544)
assert torch.equal(render(p), render(p))

# the carrier is midi note 48. with the modulator turned all the way down the sound is that one tone
assert abs(synth_fm.F0 - 440 * 2 ** ((48 - 69) / 12)) < 0.01
quiet = torch.tensor([[0.5, 0.0, 0.0, 1.0, 1.0]])
spec = torch.fft.rfft(render(quiet)[0]).abs()
assert abs(int(spec.argmax()) - 131) <= 1          # one bin is 1 Hz

# levels and rates as in the envelope of Dexed
assert abs(synth_fm.octaves(torch.tensor(99.0)).item() - 15.0) < 1e-12
assert abs((synth_fm.octaves(torch.tensor(60.0)) - synth_fm.octaves(torch.tensor(52.0))).item() - 1.0) < 1e-12
assert synth_fm.per_step(torch.tensor(99.0)) > synth_fm.per_step(torch.tensor(50.0)) > 0

# the gradient method gets a slope, from the smooth copy of the synth
q = torch.full((1, N_PARAMS), 0.5, requires_grad=True)
render(q).pow(2).mean().backward()
assert torch.isfinite(q.grad).all() and q.grad.abs().sum() > 0
print('fm ok')
'''


def test_fm_synth():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    done = subprocess.run([sys.executable, '-c', CODE], cwd=root, env=dict(os.environ, SYNTH='fm'),
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    assert 'fm ok' in done.stdout


def test_unknown_synth_is_refused():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    done = subprocess.run([sys.executable, '-c', 'from method import synth'], cwd=root, env=dict(os.environ, SYNTH='nope'),
                          capture_output=True, text=True)
    assert done.returncode != 0 and 'no such synth' in done.stderr
