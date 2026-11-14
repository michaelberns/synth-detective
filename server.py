# Small local server for the viewer.
#
#   python server.py        then open http://localhost:8000/viewer
#
# It serves the files in this folder, and it can run one search at a time in
# the background so the viewer can show it while it is running.
#
#   /api/start?target=t00_target.wav&method=ga&measure=multiscale&budget=2000
#              (add &seed=3 to repeat one exact run, without it the seed is the clock)
#   /api/status      progress of the search as json
#   /api/best.wav    the best match so far as audio
#   /api/stop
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

import numpy as np
import torch

from synth import render, SR, N
from losses import LOSSES
from search import run_ga, run_grad, run_grad_pitch, run_hybrid, run_ga_cmaes

SEARCHES = {'ga': run_ga, 'grad': run_grad, 'grad_pitch': run_grad_pitch, 'hybrid': run_hybrid,
            'ga_cmaes': run_ga_cmaes}

PORT = 8000

state = {'running': False, 'stop': False, 'step': 0, 'renders': 0, 'budget': 0,
         'loss': None, 'params': None, 'history': [], 'saved': None}


def load_wav(path):
    with wave.open(path, 'rb') as f:
        data = np.frombuffer(f.readframes(f.getnframes()), dtype='<i2')
    x = torch.zeros(1, N)
    n = min(N, len(data))
    x[0, :n] = torch.tensor(data[:n] / 32768.0)
    return x


def load_target(target_file):
    """The target a search has to match.
    For our own targets it is rendered again from the true settings. The wav
    file in runs/ is not used for that: it is rounded to 16 bit, and the multi
    scale loss reacts strongly to that rounding in the quiet parts (the true
    settings then score 0.2 to 5.7 and not 0)."""
    name = os.path.basename(target_file)
    with open(os.path.join('runs', 'results.json')) as f:
        results = json.load(f)
    for t in results['targets']:
        if t['file'] == name and t['true']:
            with torch.no_grad():
                return render(torch.tensor([t['true']]))
    return load_wav(os.path.join('runs', name))   # a recorded sound, there are no settings to render it from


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
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(SR)
        f.writeframes((x.numpy().flatten() * 32767).astype('<i2').tobytes())
    return buf.getvalue()


def worker(target_file, method, measure, budget, seed):
    target = load_target(target_file)

    def on_step(renders, loss, params):
        state['renders'] = renders
        state['loss'] = loss
        state['params'] = params.tolist()
        state['history'].append([renders, loss])
        state['step'] += 1
        if state['stop']:
            return 'stop'

    search = SEARCHES[method]
    try:
        best, history = search(target, LOSSES[measure], budget=budget, seed=seed, on_step=on_step)
        if not state['stop']:
            state['saved'] = save_result(target_file, target, method, measure, budget, best, history)
    finally:
        state['running'] = False


def save_result(target_file, target, method, measure, budget, best, history):
    """Add a finished search to runs/results.json, the same way run.py does."""
    path = os.path.join('runs', 'results.json')
    with open(path) as f:
        results = json.load(f)
    entry = None
    for t in results['targets']:
        if t['file'] == os.path.basename(target_file):
            entry = t
    if entry is None:
        return None

    with torch.no_grad():
        audio = render(best[None, :])
        scores = {k: fn(audio, target).item() for k, fn in LOSSES.items()}
    name = '%s_%s_%d' % (method, measure, budget)
    fname = entry['id'] + '_' + name + '.wav'
    with open(os.path.join('runs', fname), 'wb') as f:
        f.write(wav_bytes(audio))
    saved = {
        'name': name, 'method': method, 'loss': measure, 'budget': budget, 'file': fname, 'rerun': True,
        'exact_target': True, 'seed': state.get('seed'),
        'params': best.tolist(), 'history': [list(h) for h in history], 'scores': scores,
        'param_error': (best - torch.tensor(entry['true'])).abs().mean().item() if entry['true'] else None,
    }
    # a new run of the same search with the same budget replaces the old one
    entry['runs'] = [r for r in entry['runs'] if r['name'] != name] + [saved]
    with open(path, 'w') as f:
        json.dump(results, f)
    return saved


class Handler(SimpleHTTPRequestHandler):

    def send(self, body, ctype='application/json', code=200):
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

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
            self.send(wav_bytes(audio), ctype='audio/wav')

        else:
            super().do_GET()

    def log_message(self, fmt, *args):
        pass  # keep the terminal quiet


if __name__ == '__main__':
    repair_old_saves()
    print('open http://localhost:%d/viewer' % PORT)
    ThreadingHTTPServer(('localhost', PORT), Handler).serve_forever()
