# Warm start: a parameter estimation network. It gets the target audio and
# predicts the synth settings. A search is then initialised at that estimate
# and not at a random point.
#
# The idea is from Shier, Tzanetakis and McNally (SpiegeLib, 2020) and Shier's
# thesis (2021). There a network predicts the settings of a VST synth and a
# genetic algorithm is initialised with the prediction. Their synth is a black
# box, so the network could only be trained with a parameter loss (how far
# the predicted settings are off). The network here is trained the same way.
# A search of ours (CMA-ES or the gradient method) then starts at its
# estimate: run_warm_cmaes and run_warm_grad in search.py.
#
#   python -m method.warmstart           trains the network, writes warm/
#   python -m method.warmstart -j 8      the same, the training sounds are rendered in 8 processes
#   python -m method.warmstart quick     a small test (few sounds, few rounds), writes warm_quick/
#   python -m method.warmstart sound     also trains a second network, see below
#   SYNTH=fm python -m method.warmstart  the same for the FM synth (synth_fm.py), writes warm_fm/
#
# Training needs no data set. The sounds are rendered by our own synth from
# random settings, the same way the 8 synth targets are made.
#
# The second network (optional, an experiment of our own). Our synth is
# differentiable, theirs was not. So a network can also be trained with a
# spectral loss: its estimate is rendered by the synth and compared with the
# target (the multi scale loss with a floor). The hope: two different settings can sound
# the same (FM depth 0 makes the FM ratio meaningless), the first network is
# punished for those, this one is not. It starts as a copy of the first
# network. compare_warm.py tests it when warm/estimator_sound.pt exists.

import json
import os
import statistics
import sys
import time
import numpy as np
import torch
from torch import nn

from method import synth      # sets 64 bit floats and one thread, has to come first
from method.synth import render, rand, N_PARAMS, PARAMS
from method.losses import stft_mag, MEL, multiscale, multiscale_floor
from experiments.parallel import jobs_from_args, pmap

OUT = 'warm' if synth.NAME == 'own' else 'warm_' + synth.NAME      # one folder per synth
N_TRAIN = 60000       # sounds to train on
N_VAL = 2000          # sounds kept aside to check the network, never trained on
CHUNK = 500           # sounds rendered per piece of work
ROUNDS = 30           # times the settings network sees every training sound
SOUND_STEPS = 600     # training steps of the second network, 32 sounds each
SETTINGS_WEIGHT = 5.0  # how much of the settings error stays in the error of the second network
DATA_SEED = 9000      # seeds 9000, 9001, ... make the training sounds. targets use 475, searches small numbers

# Everything below this level counts as silence, as in the floor loss. A full
# scale tone has a mel power of about 60000 here, 0.05 is about 60 dB below.
FLOOR = 0.05


def features(x):
    """Audio (batch, N) -> what the network sees: a log mel picture, 64 bands
    by 32 points in time, shape (batch, 1, 64, 32), in 32 bit.
    The sound is first scaled to the peak level every sound of our synth has,
    so a quiet recording looks like a loud one."""
    x = 0.9 * x / (x.abs().max(dim=1, keepdim=True).values + 1e-8)
    power = stft_mag(x, 1024, 512) ** 2
    return torch.log(MEL @ power + FLOOR).float()[:, None]


class Estimator(nn.Module):
    """Four small convolution layers, then two dense layers. About 590 000 weights.
    The output goes through a sigmoid, so every estimate is a valid setting (0..1)."""

    def __init__(self):
        super().__init__()

        def block(a, b):
            return [nn.Conv2d(a, b, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)]

        self.conv = nn.Sequential(*block(1, 16), *block(16, 32), *block(32, 64),
                                  nn.Conv2d(64, 64, 3, padding=1), nn.ReLU())
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(64 * 8 * 4, 256), nn.ReLU(), nn.Linear(256, N_PARAMS))

    def forward(self, f):
        f = (f - 3.0) / 4.0          # brings the log mel values to about -1.5 .. 2
        return torch.sigmoid(self.head(self.conv(f)))


# ---------------------------------------------------------------- using it

_loaded = {}


def load(kind='settings', folder=None):
    """The trained network. kind = 'settings' or 'sound'."""
    folder = folder or OUT
    key = (kind, folder)
    if key not in _loaded:
        path = os.path.join(folder, 'estimator_%s.pt' % kind)
        if not os.path.exists(path):
            raise FileNotFoundError(path + ' is missing. Run warmstart.py first, it trains the network.')
        net = Estimator().float()
        net.load_state_dict(torch.load(path))
        net.eval()
        _loaded[key] = net
    return _loaded[key]


def estimate(target, kind='settings', folder=None):
    """Target audio (1, N) -> the settings the network predicts, shape (N_PARAMS,).
    Kept a little away from 0 and 1 so a search can still move in both directions."""
    with torch.no_grad():
        p = load(kind, folder)(features(target))[0].double()
    return p.clamp(0.02, 0.98)


def training_seconds(rounds):
    """The seconds a training took, from the log of its rounds. Every round notes the seconds since
    the start. A round that took more than ten times as long as the median round is a computer that
    slept in between, and it counts as a median round. Returns the seconds, and how many rounds
    were counted that way."""
    ends = [r['seconds'] for r in rounds]
    each = [b - a for a, b in zip([0.0] + ends[:-1], ends)]
    typical = statistics.median(each)
    slept = [d for d in each if d > 10 * typical]
    if not slept:
        return ends[-1], 0
    return sum(each) - sum(slept) + len(slept) * typical, len(slept)


def training_cost(folder=None):
    """What the network cost once: renders, and seconds for rendering and for training.
    None where it is not known (no network, or trained before the time was noted)."""
    path = os.path.join(folder or OUT, 'training.json')
    if not os.path.exists(path):
        return None
    with open(path) as f:
        log = json.load(f)
    seconds, slept = training_seconds(log['settings'])
    return {'renders': log['renders_for_training'], 'rendering': log.get('seconds_rendering'),
            'training': seconds, 'slept': slept}


def cost_cells(cost):
    """Two table cells for a training cost: renders, and minutes (rendering + training)."""
    if cost is None:
        return '-', '-'
    rendering = '?' if cost['rendering'] is None else '%.0f' % (cost['rendering'] / 60)
    return '%d' % cost['renders'], '%s + %.0f%s' % (rendering, cost['training'] / 60, ' (slept)' if cost.get('slept') else '')


def cost_notes(costs):
    """The notes under a cost table, for what its cells can not say themselves."""
    costs = [c for c in costs if c]
    if any(c['rendering'] is None for c in costs):
        print()
        print('"?": the time for rendering the training sounds was not noted when that network was trained.')
    if any(c.get('slept') for c in costs):
        print()
        print('"(slept)": one round of that training took more than ten times as long as the median round, so the '
              'computer slept in between. It is counted as a median round.')


# ---------------------------------------------------------------- training

def make_chunk(task):
    """One piece of the training sounds: random settings, rendered, turned into
    what the network sees. task = (seed, number of sounds)."""
    seed, n = task
    p = rand(n, N_PARAMS, generator=torch.Generator().manual_seed(seed))
    with torch.no_grad():
        f = features(render(p))
    return p.float().numpy(), f.numpy().astype(np.float16)     # 16 bit is enough for a picture and halves the memory


def make_data(n, first_seed, jobs):
    tasks = [(first_seed + k, min(CHUNK, n - k * CHUNK)) for k in range((n + CHUNK - 1) // CHUNK)]
    ps, fs = [], []
    t0 = time.time()
    for k, (p, f) in enumerate(pmap(make_chunk, tasks, jobs)):
        ps.append(p)
        fs.append(f)
        if (k + 1) % 20 == 0 or k + 1 == len(tasks):
            print('  rendered %6d of %d sounds   %4.0f s' % (min((k + 1) * CHUNK, n), n, time.time() - t0), flush=True)
    return torch.tensor(np.concatenate(ps)), torch.tensor(np.concatenate(fs))


def semitones(p_est, p_true):
    """How far two values of the first setting are apart, in semitones (pitch, or the ratio on the FM synth)."""
    lo, hi = PARAMS[0][1], PARAMS[0][2]
    return 12 * np.log2(hi / lo) * (p_est - p_true)


def check(net, val_p, val_f, n_sound=256):
    """How good are the estimates on sounds the network has never seen?"""
    net.eval()
    with torch.no_grad():
        est_p = torch.cat([net(val_f[i:i + 500].float()) for i in range(0, len(val_f), 500)])
    net.train()
    return check_estimates(est_p, val_p, n_sound)


def check_estimates(est_p, val_p, n_sound=256):
    """Estimated settings against the true ones. Also used by paper_nets.py for the networks of the paper."""
    with torch.no_grad():
        off = semitones(est_p[:, 0], val_p[:, 0]).abs()
        # the sound of the estimate against the sound of the true settings, on a part of the sounds
        a = render(est_p[:n_sound].double().clamp(0.02, 0.98))
        b = render(val_p[:n_sound].double())
        sound = multiscale(a, b)       # one loss per pair
        # the same with the true pitch put in: how good are the other nine settings on their own?
        forced = torch.cat([val_p[:n_sound, :1], est_p[:n_sound, 1:]], dim=1).double().clamp(0.02, 0.98)
        sound_forced = multiscale(render(forced), b)
    return {
        'setting_error': (est_p - val_p).abs().mean().item(),
        'setting_error_each': (est_p - val_p).abs().mean(dim=0).tolist(),
        'pitch_median_semitones': off.median().item(),
        'pitch_within_half_semitone': (off < 0.5).float().mean().item(),
        'pitch_within_two_semitones': (off < 2).float().mean().item(),
        'sound_loss_median': sound.median().item(),
        'sound_loss_true_pitch_median': sound_forced.median().item(),
    }


def show(tag, c):
    first = PARAMS[0][0]      # the pitch on our own synth, the ratio on the FM synth. both are on a log scale
    print('  %-12s setting error %.3f   %s off %.2f st (median), %2.0f %% within half a semitone, %2.0f %% within two'
          '   sound loss %.2f, with the true %s %.2f' % (
              tag, c['setting_error'], first, c['pitch_median_semitones'], 100 * c['pitch_within_half_semitone'],
              100 * c['pitch_within_two_semitones'], c['sound_loss_median'], first, c['sound_loss_true_pitch_median']),
          flush=True)


def train_settings(net, train_p, train_f, val_p, val_f, rounds, log):
    """Network 1, parameter loss: the error is how far the predicted settings are off (0..1 scale)."""
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(1)
    t0 = time.time()
    for r in range(rounds):
        if r == rounds * 2 // 3:
            for group in opt.param_groups:      # smaller steps for the last third
                group['lr'] = 2e-4
        order = torch.randperm(len(train_p), generator=g)
        total = 0.0
        for i in range(0, len(order) - 63, 64):
            idx = order[i:i + 64]
            loss = (net(train_f[idx].float()) - train_p[idx]).abs().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        c = check(net, val_p, val_f, n_sound=64)
        c.update(round=r + 1, train_loss=total / (len(order) // 64), seconds=time.time() - t0)
        log.append(c)
        show('round %d' % (r + 1), c)


def train_sound(net, train_p, val_p, val_f, steps, log):
    """Network 2, spectral loss: the estimate is rendered by the synth and compared with the target.
    The error is the multi scale loss with a floor, and its slope goes back
    through the synth into the network.
    The pitch is left out of that: the estimate is rendered with the true pitch.
    The multi scale loss says little about which way a wrong pitch has to move
    (that is why the gradient search alone ends at a wrong pitch so often), and
    in a first test it pulled the predicted pitch away. So the pitch keeps
    learning from the settings error, which stays in with a weight."""
    opt = torch.optim.Adam(net.parameters(), lr=1e-4)
    g = torch.Generator().manual_seed(2)
    t0 = time.time()
    total, count = 0.0, 0
    for step in range(steps):
        idx = torch.randint(len(train_p), (32,), generator=g)
        true_p = train_p[idx]
        with torch.no_grad():
            target = render(true_p.double())
            f = features(target)
        est_p = net(f)
        heard = torch.cat([true_p[:, :1], est_p[:, 1:]], dim=1)      # true pitch, predicted rest
        audio = render(heard.double().clamp(0.02, 0.98))
        sound = multiscale_floor(audio, target, level=False)       # one loss per sound
        loss = sound.mean() + SETTINGS_WEIGHT * (est_p - true_p).abs().mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        total += sound.mean().item()
        count += 1
        if (step + 1) % 100 == 0 or step + 1 == steps:
            c = check(net, val_p, val_f, n_sound=64)
            c.update(step=step + 1, train_sound_loss=total / count, seconds=time.time() - t0)
            log.append(c)
            show('step %d' % (step + 1), c)
            total, count = 0.0, 0


def main():
    jobs, args = jobs_from_args(sys.argv[1:])
    quick = 'quick' in args
    second = 'sound' in args
    out = OUT + '_quick' if quick else OUT
    n_train, n_val, rounds, steps = (4000, 500, 4, 100) if quick else (N_TRAIN, N_VAL, ROUNDS, SOUND_STEPS)
    os.makedirs(out, exist_ok=True)

    t0 = time.time()
    print('rendering the sounds to check with')
    val_p, val_f = make_data(n_val, DATA_SEED - 100, jobs)
    print('rendering the sounds to train on')
    train_p, train_f = make_data(n_train, DATA_SEED, jobs)

    log = {'train_sounds': n_train, 'check_sounds': n_val, 'rounds': rounds, 'settings': []}
    # renders and time spent on training, to be honest about what the warm start costs
    log['renders_for_training'] = n_train + n_val
    log['seconds_rendering'] = time.time() - t0
    log['processes'] = jobs

    torch.manual_seed(0)
    net = Estimator().float()
    print('the network, trained with the parameter loss')
    train_settings(net, train_p, train_f, val_p, val_f, rounds, log['settings'])
    torch.save(net.state_dict(), os.path.join(out, 'estimator_settings.pt'))
    log['settings_final'] = check(net, val_p, val_f)

    if second:
        print('second network, trained on with the spectral loss')
        log.update(sound_steps=steps, sound=[])
        train_sound(net, train_p, val_p, val_f, steps, log['sound'])
        torch.save(net.state_dict(), os.path.join(out, 'estimator_sound.pt'))
        log['sound_final'] = check(net, val_p, val_f)
        log['renders_for_training_sound'] = 2 * 32 * steps

    # for comparison: what random settings score on the same check sounds
    with torch.no_grad():
        random_p = rand(256, N_PARAMS, generator=torch.Generator().manual_seed(3))
        log['random_sound_loss_median'] = multiscale(render(random_p), render(val_p[:256].double())).median().item()

    with open(os.path.join(out, 'training.json'), 'w') as f:
        json.dump(log, f)
    print()
    print('on %d sounds the network has never seen:' % n_val)
    show('settings', log['settings_final'])
    if second:
        show('sound', log['sound_final'])
    print('  random settings score a sound loss of %.2f (median)' % log['random_sound_loss_median'])
    print('  renders spent on training: %d' % log['renders_for_training'])


if __name__ == '__main__':
    main()
