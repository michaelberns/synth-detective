# The four networks of the SpiegeLib paper (Shier, Tzanetakis and McNally 2020),
# rebuilt in PyTorch and trained on sounds of our synths.
#
# Each network gets a sound and predicts the synth settings in one step, with
# no search after it. In the paper they are called MLP, LSTM, LSTM++ and CNN.
# Their library builds them in TensorFlow and does not install next to ours,
# so this file follows its source (spiegelib 0.0.4: estimator/mlp.py, lstm.py,
# hwy_blstm.py, highway_layer.py, conv6.py, tf_estimator_base.py) and their
# experiment (github.com/spiegelib/vst-fm-sound-match, dataset_generation and
# train_deep_learning_models). Kept the same:
#
#   data       50000 sounds from random settings to train on, 10000 to test
#   features   MLP, LSTM, LSTM++: 13 MFCCs per frame (frame 2048, hop 1024),
#              every value scaled with its mean and spread over the training
#              sounds. CNN: the magnitude spectrogram (frame 512, hop 256),
#              scaled with one mean and one spread. All at 44.1 kHz.
#   networks   layer for layer as in their files, with the start values Keras
#              gives the weights
#   training   Adam (0.001), 64 sounds per step in a fixed order, the error is
#              the root of the mean squared setting error, at most 100 rounds,
#              stopped when the error on the test sounds has not improved for
#              10 rounds. The weights of the last round are kept (theirs too).
#
# Different: their networks predict 9 settings of Dexed. Here they predict the
# settings of the synth in use (10 on our own synth, 5 on the FM synth).
#
#   python -m paper_methods.paper_nets -j 8            trains the four networks on our own synth, writes paper_nets/
#   SYNTH=fm python -m paper_methods.paper_nets -j 8   the same on the FM synth, writes paper_nets_fm/
#   python -m paper_methods.paper_nets quick           a small test (few sounds, few rounds), writes paper_nets_quick/
#
# The spectrograms of the 60000 sounds are kept in a file while the networks
# train (about 5.5 GB) and deleted at the end. A network that is trained is
# saved right away. Started again, the script only trains what is missing.
#
# At the end every network is checked on the same 2000 unseen sounds as our
# own network (warmstart.py), so the numbers can be put side by side.

import json
import os
import sys
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from method import synth      # sets 64 bit floats and one thread, has to come first
from method import warmstart
from method.synth import render, rand, N_PARAMS
from paper_methods.paper_search import sound, to_44k, frames, mfcc_13
from experiments.parallel import jobs_from_args, pmap

OUT = 'paper_nets' if synth.NAME == 'own' else 'paper_nets_' + synth.NAME      # one folder per synth
N_TRAIN = 50000
N_TEST = 10000
CHUNK = 500           # sounds rendered per piece of work
ROUNDS = 100
PATIENCE = 10
DATA_SEED = 30000     # seeds 30000, 30001, ... make these sounds. no other script uses them

# name in the files, name in the paper
NETS = [('mlp', 'MLP'), ('lstm', 'LSTM'), ('bi_lstm', 'LSTM++'), ('cnn', 'CNN')]


# ---------------------------------------------------------------- features

def mfcc_frames(y):
    """spgl.features.MFCC(num_mfccs=13, frame_size=2048, hop_size=1024, time_major=True): shape (frames, 13)."""
    return mfcc_13(y).T.astype(np.float32)


def spectrogram(y):
    """spgl.features.STFT(fft_size=512, hop_size=256, output='magnitude', time_major=True): shape (frames, 257)."""
    return np.abs(np.fft.rfft(frames(y, 512, 256), axis=0)).T.astype(np.float32)


# ---------------------------------------------------------------- the four networks

def keras_start(module):
    """Gives the weights the start values Keras gives them, so training starts as theirs did."""
    for m in module.modules():
        if isinstance(m, (nn.Linear, nn.Conv2d)):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)
        if isinstance(m, nn.LSTM):
            for name, w in m.named_parameters():
                if 'weight_ih' in name:
                    nn.init.xavier_uniform_(w)
                elif 'weight_hh' in name:
                    nn.init.orthogonal_(w)
                else:
                    nn.init.zeros_(w)
                    if 'bias_ih' in name:
                        h = m.hidden_size
                        w.data[h:2 * h] = 1.0       # the forget gate starts open
                    else:
                        w.requires_grad_(False)     # PyTorch has a second bias that Keras does not have. it stays 0


def small_start(layer):
    """Their last layer of the LSTM networks starts with small random weights (spread 0.01)."""
    nn.init.normal_(layer.weight, std=0.01)
    nn.init.normal_(layer.bias, std=0.01)


class MLP(nn.Module):
    """Three dense layers on all MFCC values of the sound in one row."""

    def __init__(self, shape, n_out):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(shape[0] * shape[1], 50), nn.ReLU(), nn.Linear(50, 40),
                                 nn.ReLU(), nn.Linear(40, 30), nn.ReLU(), nn.Linear(30, n_out))
        keras_start(self)

    def forward(self, x):
        return self.net(x)


class LSTM(nn.Module):
    """Three LSTM layers over the MFCC frames, the state after the last frame gives the settings."""

    def __init__(self, shape, n_out):
        super().__init__()
        self.lstm = nn.LSTM(shape[1], 100, num_layers=3, batch_first=True)
        self.drop = nn.Dropout(0.2)
        self.out = nn.Linear(100, n_out)
        keras_start(self)
        small_start(self.out)

    def forward(self, x):
        return self.out(self.drop(self.lstm(x)[0][:, -1]))


class Highway(nn.Module):
    """A highway layer: a gate decides per value how much is changed and how much passes through."""

    def __init__(self, dim):
        super().__init__()
        self.gate = nn.Linear(dim, dim)
        self.change = nn.Linear(dim, dim)
        self.drop = nn.Dropout(0.2)

    def forward(self, x):
        gate = self.drop(torch.sigmoid(self.gate(x)))
        changed = self.change(x)
        self.penalty = 0.01 * (changed ** 2).sum() / len(x)
        return gate * F.elu(changed) + (1.0 - gate) * x


class HwyBLSTM(nn.Module):
    """LSTM++ of the paper: one LSTM layer read in both directions, then six highway layers."""

    def __init__(self, shape, n_out):
        super().__init__()
        self.lstm = nn.LSTM(shape[1], 128, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(0.2)
        self.dense = nn.Linear(256, 64)
        self.highway = nn.ModuleList([Highway(64) for k in range(6)])
        self.out = nn.Linear(64, n_out)
        keras_start(self)
        for h in self.highway:
            nn.init.constant_(h.gate.bias, -1.0)        # the gates start mostly closed
        small_start(self.out)

    def forward(self, x):
        ends = self.lstm(x)[1][0]                        # the last state of both directions
        x = F.elu(self.dense(self.drop(torch.cat([ends[0], ends[1]], dim=1))))
        # their layers are held small: 0.01 times the sum of the squared values, per sound
        self.penalty = 0.01 * (x ** 2).sum() / len(x)
        for h in self.highway:
            x = h(x)
            self.penalty = self.penalty + h.penalty
        return F.elu(self.out(x))


class Conv6(nn.Module):
    """CNN of the paper: six convolution layers on the spectrogram (time by frequency), then one dense layer."""

    def __init__(self, shape, n_out):
        super().__init__()
        sizes = [(1, 32, (3, 3), (2, 2)), (32, 71, (3, 3), (2, 2)), (71, 128, (3, 4), (2, 3)),
                 (128, 128, (3, 3), (2, 2)), (128, 128, (3, 3), (2, 2)), (128, 128, (3, 3), (1, 2))]
        layers = []
        for a, b, kernel, stride in sizes:
            layers += [nn.Conv2d(a, b, kernel, stride), nn.ReLU()]
        self.conv = nn.Sequential(*layers, nn.Dropout(0.2), nn.Flatten())
        with torch.no_grad():
            left = self.conv(torch.zeros(1, 1, *shape)).shape[1]
        self.out = nn.Linear(left, n_out)
        keras_start(self)

    def forward(self, x):
        return self.out(self.conv(x[:, None]))


CLASSES = {'mlp': MLP, 'lstm': LSTM, 'bi_lstm': HwyBLSTM, 'cnn': Conv6}
FEATURE = {'mlp': 'mfcc', 'lstm': 'mfcc', 'bi_lstm': 'mfcc', 'cnn': 'stft'}


# ---------------------------------------------------------------- using them

_loaded = {}


def load(name, folder=None):
    """A trained network with the numbers its features are scaled with."""
    folder = folder or OUT
    if (name, folder) not in _loaded:
        path = os.path.join(folder, name + '.pt')
        if not os.path.exists(path):
            raise FileNotFoundError(path + ' is missing. Run paper_nets.py first, it trains the networks.')
        scale = dict(np.load(os.path.join(folder, 'scale.npz')))
        kind = FEATURE[name]
        shape = (int(scale[kind + '_frames']), 13 if kind == 'mfcc' else 257)
        net = CLASSES[name](shape, N_PARAMS).float()
        net.load_state_dict(torch.load(path))
        net.eval()
        _loaded[(name, folder)] = (net, scale)
    return _loaded[(name, folder)]


def estimate(y, name, folder=None):
    """A sound at 44.1 kHz (numpy) -> the settings network `name` predicts, shape (N_PARAMS,).
    The networks have no limit on their output, so it is cut to the valid range 0..1 (Dexed did the same)."""
    net, scale = load(name, folder)
    kind = FEATURE[name]
    n = int(scale['samples'])
    y = np.pad(y, (0, max(0, n - len(y))))[:n]           # the length the networks were trained on
    f = mfcc_frames(y) if kind == 'mfcc' else spectrogram(y)
    f = (f - scale[kind + '_mean']) / scale[kind + '_std']
    with torch.no_grad():
        return net(torch.tensor(f, dtype=torch.float32)[None])[0].double().clamp(0, 1)


def run_their_net(name):
    """A network as a 'search' with the arguments of the searches in search.py: one render, no search."""

    def run(target, loss_fn, budget=1, seed=0, on_step=None, target_full=None):
        y = np.asarray(target_full if target_full is not None else to_44k(target.numpy())[0], dtype=np.float32)
        p = estimate(y, name)
        with torch.no_grad():
            loss = loss_fn(render(p[None, :]), target).item()
        if on_step:
            on_step(1, loss, p)
        return p, [(1, loss)]

    return run


def training_cost(name, folder=None):
    """What network `name` cost once: renders, and seconds for rendering and for training.
    The four networks share the same sounds, so the renders are spent once for all of them."""
    path = os.path.join(folder or OUT, 'training.json')
    if not os.path.exists(path):
        return None
    with open(path) as f:
        log = json.load(f)
    if name not in log['nets']:
        return None
    seconds, slept = warmstart.training_seconds(log['nets'][name]['rounds'])
    return {'renders': log['renders_for_training'], 'rendering': log.get('seconds_rendering'),
            'training': seconds, 'slept': slept, 'rounds': len(log['nets'][name]['rounds'])}


# ---------------------------------------------------------------- training

def make_chunk(task):
    """One piece of the sounds: random settings, rendered, turned into both kinds of features."""
    seed, n = task
    p = rand(n, N_PARAMS, generator=torch.Generator().manual_seed(seed))
    ys = np.concatenate([sound(p[a:a + 100]) for a in range(0, n, 100)])
    return (p.float().numpy(), np.stack([mfcc_frames(y) for y in ys]),
            np.stack([spectrogram(y) for y in ys]).astype(np.float16))      # 16 bit halves the file, as in warmstart.py


def make_data(n, first_seed, jobs, stft_path, chunk=CHUNK):
    """Renders n sounds. Returns settings, MFCC frames, and the spectrograms as a file on disk.
    Also the sum and the sum of squares of all spectrogram values, for the scaling."""
    tasks = [(first_seed + k, min(chunk, n - k * chunk)) for k in range((n + chunk - 1) // chunk)]
    ps, ms, stft = [], [], None
    total, squares, done = 0.0, 0.0, 0
    t0 = time.time()
    for k, (p, m, s) in enumerate(pmap(make_chunk, tasks, jobs)):
        if stft is None:
            stft = np.lib.format.open_memmap(stft_path, mode='w+', dtype=np.float16, shape=(n,) + s.shape[1:])
        stft[done:done + len(s)] = s
        s = s.astype(np.float64)
        total, squares, done = total + s.sum(), squares + (s ** 2).sum(), done + len(s)
        ps.append(p)
        ms.append(m)
        if (k + 1) % 20 == 0 or k + 1 == len(tasks):
            print('  rendered %6d of %d sounds   %4.0f s' % (done, n, time.time() - t0), flush=True)
    stft.flush()
    return np.concatenate(ps), np.concatenate(ms), stft, total, squares


def batch(x, i, scale):
    """64 sounds from position i, scaled, as 32 bit."""
    part = np.asarray(x[i:i + 64], dtype=np.float32)
    return torch.from_numpy((part - scale[0]) / scale[1])


def error(net, x, y):
    """Their error: the root of the mean squared setting error of the step, plus what holds the layers small."""
    return torch.sqrt(((net(x) - y) ** 2).mean()) + getattr(net, 'penalty', 0.0)


def train(net, train_x, train_p, test_x, test_p, scale, rounds, patience, log):
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, eps=1e-7)       # the values of Keras
    train_p, test_p = torch.from_numpy(train_p), torch.from_numpy(test_p)
    best, waited = float('inf'), 0
    t0 = time.time()
    for r in range(rounds):
        net.train()
        total = 0.0
        for i in range(0, len(train_p), 64):
            loss = error(net, batch(train_x, i, scale), train_p[i:i + 64])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(train_p[i:i + 64])
        net.eval()
        with torch.no_grad():
            test = sum(error(net, batch(test_x, i, scale), test_p[i:i + 64]).item() * len(test_p[i:i + 64])
                       for i in range(0, len(test_p), 64)) / len(test_p)
        log.append({'round': r + 1, 'train_error': total / len(train_p), 'test_error': test, 'seconds': time.time() - t0})
        print('  round %3d   error on the training sounds %.4f, on the test sounds %.4f   %5.0f s' % (
            r + 1, total / len(train_p), test, time.time() - t0), flush=True)
        if test < best:
            best, waited = test, 0
        else:
            waited += 1
            if waited >= patience:
                print('  no better for %d rounds, stopped' % patience)
                break


def predict(net, x, scale):
    net.eval()
    with torch.no_grad():
        return torch.cat([net(batch(x, i, scale)) for i in range(0, len(x), 64)])


def main():
    jobs, args = jobs_from_args(sys.argv[1:])
    quick = 'quick' in args
    out = OUT + '_quick' if quick else OUT
    n_train, n_test, n_check, rounds, patience = (2000, 500, 500, 6, 3) if quick else (
        N_TRAIN, N_TEST, warmstart.N_VAL, ROUNDS, PATIENCE)
    os.makedirs(out, exist_ok=True)
    files = [os.path.join(out, 'stft_%s.npy' % part) for part in ('train', 'test', 'check')]

    # a run that was stopped goes on with the first network that is not trained yet
    log = {'synth': synth.NAME, 'train_sounds': n_train, 'test_sounds': n_test, 'check_sounds': n_check,
           'renders_for_training': n_train + n_test, 'nets': {}}
    log_path = os.path.join(out, 'training.json')
    if os.path.exists(log_path):
        with open(log_path) as f:
            old = json.load(f)
        if all(old.get(k) == log[k] for k in ('synth', 'train_sounds', 'test_sounds', 'check_sounds')):
            log['nets'] = {name: entry for name, entry in old['nets'].items()
                           if 'check' in entry and os.path.exists(os.path.join(out, name + '.pt'))}
            log.update({k: old[k] for k in ('seconds_rendering', 'processes') if k in old})
    todo = [(name, label) for name, label in NETS if name not in log['nets']]
    for name in log['nets']:
        print('%s is trained already and is kept' % name)

    if todo:
        t0 = time.time()
        print('rendering the sounds to train on')
        train_p, train_m, train_s, total, squares = make_data(n_train, DATA_SEED, jobs, files[0])
        print('rendering the sounds to test on')
        test_p, test_m, test_s = make_data(n_test, DATA_SEED + 1000, jobs, files[1])[:3]
        print('rendering the sounds to check with (the same as in warmstart.py)')
        check_p, check_m, check_s = make_data(n_check, warmstart.DATA_SEED - 100, jobs, files[2], warmstart.CHUNK)[:3]

        # their scaling. MFCC: every value of every frame with its own mean and spread over the training
        # sounds (a spread of 0 counts as 1). spectrogram: one mean and one spread for everything
        m_std = train_m.std(axis=0)
        m_std[m_std == 0] = 1.0
        count = train_s.size
        s_mean = total / count
        scales = {'mfcc': (train_m.mean(axis=0), m_std),
                  'stft': (np.float32(s_mean), np.float32(np.sqrt(squares / count - s_mean ** 2)))}
        np.savez(os.path.join(out, 'scale.npz'), samples=sound(torch.full((1, N_PARAMS), 0.5)).shape[1],
                 mfcc_frames=train_m.shape[1], stft_frames=train_s.shape[1],
                 mfcc_mean=scales['mfcc'][0], mfcc_std=scales['mfcc'][1],
                 stft_mean=scales['stft'][0], stft_std=scales['stft'][1])
        data = {'mfcc': (train_m, test_m, check_m), 'stft': (train_s, test_s, check_s)}

        # the processes that rendered are done. the training may now use their cpu cores
        torch.set_num_threads(jobs)
        log['seconds_rendering'] = time.time() - t0
        log['processes'] = jobs
    for name, label in todo:
        kind = FEATURE[name]
        tr, te, ch = data[kind]
        torch.manual_seed(0)
        net = CLASSES[name](tr.shape[1:], N_PARAMS).float()
        weights = sum(w.numel() for w in net.parameters() if w.requires_grad)
        print('%s (%s in their files), %d weights' % (label, name, weights), flush=True)
        entry = {'label': label, 'weights': weights, 'rounds': []}
        train(net, tr, train_p, te, test_p, scales[kind], rounds, patience, entry['rounds'])
        torch.save(net.state_dict(), os.path.join(out, name + '.pt'))
        # on unseen sounds, measured like our own network. the estimate is cut to the valid range first
        est = predict(net, ch, scales[kind]).clamp(0, 1)
        entry['check'] = warmstart.check_estimates(est, torch.from_numpy(check_p))
        log['nets'][name] = entry
        with open(log_path, 'w') as f:
            json.dump(log, f)
    for path in files:
        if os.path.exists(path):
            os.remove(path)

    print()
    print('on %d sounds the networks have never seen:' % n_check)
    for name, label in NETS:
        warmstart.show(label, log['nets'][name]['check'])
    ours = os.path.join(warmstart.OUT + ('_quick' if quick else ''), 'training.json')
    if os.path.exists(ours):
        with open(ours) as f:
            warmstart.show('ours', json.load(f)['settings_final'])


if __name__ == '__main__':
    main()
