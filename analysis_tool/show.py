# Shows what is in a saved file that an editor can not show as text: a trained network (.pt),
# the numbers a network scales its input with (.npz), or a sound (.wav).
#
#   python -m analysis_tool.show paper_nets/cnn.pt             a network of the paper, rebuilt
#   python -m analysis_tool.show warm/estimator_settings.pt    the network of our warm start
#   python -m analysis_tool.show paper_nets/scale.npz
#   python -m analysis_tool.show runs/t04_ga.wav
#
# A network is built with its class from paper_methods/paper_nets.py or method/warmstart.py
# and loaded from the file, so the layers printed are the ones the experiments used. The
# training numbers come from training.json in the same folder. A file of the FM synth
# (a folder that ends in _fm) is opened with SYNTH=fm, so the network has the right size.

import json
import os
import sys
import wave

import numpy as np


def folder_synth(path):
    """The FM synth for the folders that end in _fm. Has to be set before method.synth is imported."""
    folder = os.path.basename(os.path.dirname(os.path.abspath(path)))
    if folder.endswith('_fm') and 'SYNTH' not in os.environ:
        os.environ['SYNTH'] = 'fm'
    return 'the FM synth' if os.environ.get('SYNTH') == 'fm' else 'our own synth'


def training(path):
    """training.json next to the file, or None."""
    p = os.path.join(os.path.dirname(path), 'training.json')
    return json.load(open(p)) if os.path.exists(p) else None


def show_net(path):
    synth_name = folder_synth(path)
    import torch
    folder = os.path.dirname(path)
    name = os.path.splitext(os.path.basename(path))[0]

    if name.startswith('estimator_'):
        from method import warmstart
        net = warmstart.load(name[len('estimator_'):], folder)
        print('The parameter estimation network of our warm start, trained on %s.' % synth_name)
        print('In: the log mel spectrogram of a sound. Out: an estimate of every setting, 0 to 1.')
    else:
        from paper_methods import paper_nets
        if name not in paper_nets.CLASSES:
            print('%s holds %d saved tensors, no network of this project has that name.' % (path, len(torch.load(path))))
            return
        net, _ = paper_nets.load(name, folder)
        label = {'mlp': 'MLP', 'lstm': 'LSTM', 'bi_lstm': 'LSTM++', 'cnn': 'CNN'}[name]
        print('The %s of the SpiegeLib paper, rebuilt, trained on %s.' % (label, synth_name))
        print('In: the %s of a sound. Out: an estimate of every setting.' % (
            'MFCC frames' if paper_nets.FEATURE[name] == 'mfcc' else 'spectrogram'))

    print()
    print('The layers:')
    print(net)
    print()
    print('%-44s %-18s %10s' % ('saved tensor', 'shape', 'numbers'))
    total = 0
    for key, t in net.state_dict().items():
        total += t.numel()
        print('%-44s %-18s %10d' % (key, 'x'.join(str(s) for s in t.shape) or '1', t.numel()))
    print('%-44s %-18s %10d' % ('all together', '', total))

    info = training(path)
    if info is None:
        return
    print()
    if name.startswith('estimator_'):
        end = info['settings_final']
        print('Trained on %d sounds for %d rounds (%d renders).' % (info['train_sounds'], info['rounds'], info['renders_for_training']))
        print('On %d check sounds: mean setting error %.3f, pitch within half a semitone for %.0f %%.' % (
            info['check_sounds'], end['setting_error'], 100 * end['pitch_within_half_semitone']))
    else:
        n = info['nets'][name]
        last = n['rounds'][-1]
        print('Trained on %d sounds for %d rounds. Last round: train error %.4f, test error %.4f.' % (
            info['train_sounds'], last['round'], last['train_error'], last['test_error']))
        print('On %d check sounds: mean setting error %.3f.' % (info['check_sounds'], n['check']['setting_error']))


def show_npz(path):
    d = np.load(path)
    print('%s holds %d arrays.' % (path, len(d.files)))
    print()
    for key in d.files:
        a = d[key]
        if a.size <= 4:
            print('%-14s %s' % (key, a.tolist()))
        else:
            print('%-14s %s numbers, %s, from %.4g to %.4g, mean %.4g' % (
                key, 'x'.join(str(s) for s in a.shape), a.dtype, a.min(), a.max(), a.mean()))


def show_wav(path):
    with wave.open(path) as f:
        rate, n, channels, width = f.getframerate(), f.getnframes(), f.getnchannels(), f.getsampwidth()
        raw = f.readframes(n)
    x = np.frombuffer(raw, dtype={2: np.int16, 4: np.int32}[width]).astype(np.float64)
    x /= 2.0 ** (8 * width - 1)
    peak = np.abs(x).max()
    rms = np.sqrt(np.mean(x ** 2))
    print('%s: %.2f s, %d Hz, %d channel%s, %d bit.' % (path, n / rate, rate, channels, '' if channels == 1 else 's', 8 * width))
    print('peak %.1f dB, rms %.1f dB (0 dB is full scale).' % (20 * np.log10(peak + 1e-12), 20 * np.log10(rms + 1e-12)))

    # the entry of the sound in runs/results.json, if it is a target or a match of the first experiment
    results = os.path.join('runs', 'results.json')
    if os.path.basename(os.path.dirname(os.path.abspath(path))) != 'runs' or not os.path.exists(results):
        return
    name = os.path.basename(path)
    for t in json.load(open(results))['targets']:
        if t['file'] == name:
            print('The target "%s" (%s).' % (t['label'], t['id']))
            return
        for r in t['runs']:
            if r.get('file') == name:
                print('The match of the search %s on "%s" (%s), %d renders, %s loss %.4f.' % (
                    r['name'], t['label'], t['id'], r['budget'], r['loss'], r['scores'][r['loss']]))
                return


def main():
    if len(sys.argv) != 2:
        sys.exit('python -m analysis_tool.show <file>   a .pt, .npz or .wav file')
    path = os.path.relpath(sys.argv[1])
    kind = os.path.splitext(path)[1].lower()
    if kind == '.pt':
        show_net(path)
    elif kind == '.npz':
        show_npz(path)
    elif kind == '.wav':
        show_wav(path)
    else:
        print('%s is a text file. Open it in the editor.' % path)


if __name__ == '__main__':
    main()
