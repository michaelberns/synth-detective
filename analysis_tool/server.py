# Small local server for the viewer.
#
#   python -m analysis_tool.server        then open http://localhost:8000/viewer
#
# Start it in the folder of the repo. It serves the files of that folder
# (runs/, sounds/), the viewer under /viewer (the files of
# analysis_tool/viewer), and it can run one search at a time in the
# background so the viewer can show it while it is running.
#
#   /api/start?target=t00_target.wav&method=ga&measure=multiscale&budget=2000
#              (add &seed=3 to repeat one exact run, without it the seed is the clock)
#   /api/status      progress of the search as json
#   /api/best.wav    the best match so far as audio
#   /api/stop
#   /api/sounds      every sound of runs/ in one answer
#
# A search that runs to the end is also saved into runs/ (wav + an entry in
# results.json), so it is still there after a reload of the page.

import io
import os
import json
import time
import wave
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

import torch

from method.synth import render, SR
from method.losses import LOSSES, match_level
from experiments.experiment import load_wav, score_match
from experiments.run import SEARCHES

PORT = 8000

state = {'running': False, 'stop': False, 'step': 0, 'renders': 0, 'budget': 0,
         'loss': None, 'params': None, 'history': [], 'saved': None}
# the recording that the running search has to match. None for our own synth
# targets. Not part of state because state is sent to the page as json.
recording = None


def find_entry(target_file):
    """The entry of a target in runs/results.json."""
    name = os.path.basename(target_file)
    with open(os.path.join('runs', 'results.json')) as f:
        results = json.load(f)
    for t in results['targets']:
        if t['file'] == name:
            return t
    return None


def load_target(entry):
    """The target a search has to match.
    For our own targets it is rendered again from the true settings. The wav
    file in runs/ is not used for that: it is rounded to 16 bit, and the multi
    scale loss reacts strongly to that rounding in the quiet parts (the true
    settings then score 0.2 to 5.7 and not 0)."""
    if entry['true']:
        with torch.no_grad():
            return render(torch.tensor([entry['true']]))
    return load_wav(os.path.join('runs', entry['file']))   # a recorded sound, there are no settings to render it from


def repair_old_saves():
    """Searches saved before load_target existed were scored against the 16 bit
    wav. Their settings are fine, their loss numbers are not. Score them again
    against the exact target. The loss over time can not be recovered, so only
    the end point is kept."""
    path = os.path.join('runs', 'results.json')
    if not os.path.exists(path):
        return
    with open(path) as f:
        results = json.load(f)
    fixed = 0
    for t in results['targets']:
        if not t['true']:
            continue
        with torch.no_grad():
            target = render(torch.tensor([t['true']]))
        for r in t['runs']:
            if r.get('rerun') and not r.get('exact_target'):
                with torch.no_grad():
                    audio = render(torch.tensor([r['params']]))
                    r['scores'] = {k: fn(audio, target).item() for k, fn in LOSSES.items()}
                r['history'] = [[r['history'][-1][0], r['scores'][r['loss']]]]
                r['exact_target'] = True
                fixed += 1
    if fixed:
        with open(path, 'w') as f:
            json.dump(results, f)
        print('scored %d older saved searches again against the exact target' % fixed)


def wav_bytes(x):
    x = x.numpy().flatten()
    x = x / max(1.0, abs(x).max())      # a match at the loudness of a recording can go over full scale
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(SR)
        f.writeframes((x * 32767).astype('<i2').tobytes())
    return buf.getvalue()


def worker(target_file, method, measure, budget, seed):
    global recording

    def on_step(renders, loss, params):
        state['renders'] = renders
        state['loss'] = loss
        state['params'] = params.tolist()
        state['history'].append([renders, loss])
        state['step'] += 1
        if state['stop']:
            return 'stop'

    try:
        entry = find_entry(target_file)
        target = load_target(entry)
        recording = None if entry['true'] else target
        best, history = SEARCHES[method](target, LOSSES[measure], budget=budget, seed=seed, on_step=on_step)
        if not state['stop']:
            state['saved'] = save_result(entry['id'], target, method, measure, budget, best, history)
    finally:
        state['running'] = False


def save_result(target_id, target, method, measure, budget, best, history):
    """Add a finished search to runs/results.json, the same way run.py does."""
    path = os.path.join('runs', 'results.json')
    with open(path) as f:
        results = json.load(f)
    entry = None
    for t in results['targets']:
        if t['id'] == target_id:
            entry = t
    if entry is None:
        return None

    audio, scores, param_error, card = score_match(entry, target, best)
    name = '%s_%s_%d' % (method, measure, budget)
    fname = entry['id'] + '_' + name + '.wav'
    with open(os.path.join('runs', fname), 'wb') as f:
        f.write(wav_bytes(audio))
    saved = {
        'name': name, 'method': method, 'loss': measure, 'budget': budget, 'file': fname, 'rerun': True,
        'exact_target': True, 'seed': state.get('seed'),
        'params': best.tolist(), 'history': [list(h) for h in history], 'scores': scores,
        'param_error': param_error, 'card': card,
    }
    # a new run of the same search with the same budget replaces the old one
    entry['runs'] = [r for r in entry['runs'] if r['name'] != name] + [saved]
    with open(path, 'w') as f:
        json.dump(results, f)
    return saved


def all_sounds(folder='runs'):
    """Every wav file that results.json names, in one answer.
    Asked for one by one that is more than a thousand requests, which takes the
    browser some seconds. The answer is: 4 bytes with the length of a json list, that list
    with [file, number of bytes] per sound, then the files one after the
    other."""
    with open(os.path.join(folder, 'results.json')) as f:
        results = json.load(f)
    names = []
    for t in results['targets']:
        names.append(t['file'])
        names += [r['file'] for r in t['runs']]
    index, parts = [], []
    for name in names:
        path = os.path.join(folder, os.path.basename(name))
        if os.path.isfile(path):
            with open(path, 'rb') as f:
                data = f.read()
            index.append([name, len(data)])
            parts.append(data)
    head = json.dumps(index).encode()
    return len(head).to_bytes(4, 'little') + head + b''.join(parts)


VIEWER = os.path.join('analysis_tool', 'viewer')      # what the address /viewer shows


class Handler(SimpleHTTPRequestHandler):

    def translate_path(self, path):
        # /viewer/... are the files of analysis_tool/viewer. Everything else is a file of the repo,
        # so the pages of the viewer still find the sounds under ../runs/.
        clean = urlparse(path).path
        if clean == '/viewer' or clean.startswith('/viewer/'):
            path = '/' + VIEWER.replace(os.sep, '/') + path[len('/viewer'):]
        return super().translate_path(path)

    def send(self, body, ctype='application/json', code=200):
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.cache_set = True
        self.end_headers()
        self.wfile.write(body)

    def end_headers(self):
        # The files of viewer/ and runs/ change while one works on them. Without this line a browser
        # keeps showing its old copy for some minutes. With it the browser asks every time if its
        # copy is still the newest one, and only loads a file again when it has changed.
        if not getattr(self, 'cache_set', False):
            self.send_header('Cache-Control', 'no-cache')
        self.cache_set = False
        super().end_headers()

    def do_GET(self):
        url = urlparse(self.path)
        q = parse_qs(url.query)

        if url.path == '/api/status':
            self.send(json.dumps(state).encode())

        elif url.path == '/api/start':
            if state['running']:
                self.send(b'{"error": "busy"}', code=409)
                return
            state.update(running=True, stop=False, step=0, renders=0, loss=None, params=None,
                         history=[], saved=None, budget=int(q['budget'][0]))
            # new seed every time, so two live runs on the same target differ
            seed = int(q['seed'][0]) if 'seed' in q else int(time.time())
            state['seed'] = seed
            args = (q['target'][0], q['method'][0], q['measure'][0], int(q['budget'][0]), seed)
            threading.Thread(target=worker, args=args, daemon=True).start()
            self.send(b'{"ok": true}')

        elif url.path == '/api/stop':
            state['stop'] = True
            self.send(b'{"ok": true}')

        elif url.path == '/api/best.wav':
            if state['params'] is None:
                self.send(b'', code=404)
                return
            with torch.no_grad():
                audio = render(torch.tensor([state['params']]))
                if recording is not None:
                    audio = match_level(audio, recording)    # as loud as the recording, like the saved matches
            self.send(wav_bytes(audio), ctype='audio/wav')

        elif url.path == '/api/sounds':
            self.send(all_sounds(), ctype='application/octet-stream')

        else:
            super().do_GET()

    def log_message(self, fmt, *args):
        pass  # keep the terminal quiet


if __name__ == '__main__':
    repair_old_saves()
    print('open http://localhost:%d/viewer' % PORT)
    ThreadingHTTPServer(('localhost', PORT), Handler).serve_forever()
