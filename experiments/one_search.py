# One search on one of our 8 test sounds, with a small number of renders.
#
# Made for the debugger: put a breakpoint inside a search (method/search_*.py),
# start this file, and step through one round of the search. Without a
# breakpoint it prints how the search goes. It writes nothing into runs/.
#
#   python -m experiments.one_search grad                   gradient descent on "bright FM pluck", 2000 renders
#   python -m experiments.one_search cmaes --sound 2        CMA-ES on "low FM growl"
#   python -m experiments.one_search warm_cmaes_restarts --renders 10000
#   python -m experiments.one_search                        asks for the search, the sound and the renders
#
# The searches: grad, grad_pitch, ga, hybrid, cmaes, warm_cmaes,
# warm_cmaes_restarts, and every other name of SEARCHES in run.py. The warm
# ones need the trained network in warm/.
#
# The sound and the seed are the ones of run.py (the seed is the number of
# the sound), so with 10000 renders this is one search of the first
# experiment again.

import argparse
import time
import torch

from method.synth import render, PARAMS
from method.losses import LOSSES
from experiments.experiment import own_targets, semitones, to_hz
from experiments.run import SEARCHES, NAMES, N_TARGETS


def ask(args):
    """Asks in the terminal for the search, the sound and the renders. Enter keeps the value in brackets."""
    names = sorted(SEARCHES)
    for i, n in enumerate(names):
        print('%2d  %s' % (i, n))
    a = input('which search, name or number [warm_cmaes_restarts]: ').strip() or 'warm_cmaes_restarts'
    args.search = names[int(a)] if a.isdigit() and int(a) < len(names) else a
    if args.search not in SEARCHES:
        raise SystemExit('no search is called %s' % args.search)
    print()
    for i in range(N_TARGETS):
        print('%2d  %s' % (i, NAMES[i]))
    args.sound = int(input('which sound, 0 to %d [%d]: ' % (N_TARGETS - 1, args.sound)).strip() or args.sound)
    args.renders = int(input('how many renders, the experiments use 10000 [%d]: ' % args.renders).strip() or args.renders)
    print()


def main():
    ap = argparse.ArgumentParser(description='One search on one of our 8 test sounds.')
    ap.add_argument('search', nargs='?', choices=sorted(SEARCHES), help='which search. asks if left out')
    ap.add_argument('--sound', type=int, default=4, help='number of the test sound, 0 to 7 (4 is "bright FM pluck")')
    ap.add_argument('--renders', type=int, default=2000, help='how many sounds the search may render')
    ap.add_argument('--seed', type=int, default=None, help='the seed of the search. the number of the sound if left out')
    ap.add_argument('--loss', default='multiscale', choices=sorted(LOSSES), help='the similarity measure')
    args = ap.parse_args()
    if args.search is None:
        ask(args)
    seed = args.sound if args.seed is None else args.seed

    # the target: a sound of our own synth, so the true settings are known
    true = own_targets(N_TARGETS)[args.sound]
    with torch.no_grad():
        target = render(true[None, :])
    print('search %s on sound %d "%s", %d renders, seed %d, loss %s' % (
        args.search, args.sound, NAMES[args.sound], args.renders, seed, args.loss))
    print('the true pitch is %.1f Hz' % to_hz(true[0].item()))
    print()
    print('%8s  %10s  %s' % ('renders', 'best loss', 'pitch of the best match'))

    # called by the search after every step. prints a line when the best match got better
    shown = {'loss': float('inf'), 'renders': -args.renders}

    def on_step(renders, loss, params):
        better = loss < shown['loss'] * 0.99
        due = renders - shown['renders'] >= args.renders / 40
        if better and due:
            off = semitones(params[0].item(), true[0].item())
            print('%8d  %10.4f  %7.1f Hz, %+.2f semitones' % (renders, loss, to_hz(params[0].item()), off))
            shown.update(loss=loss, renders=renders)

    t0 = time.time()
    best, history = SEARCHES[args.search](target, LOSSES[args.loss], budget=args.renders, seed=seed, on_step=on_step)
    seconds = time.time() - t0

    print()
    print('%-10s %8s %8s' % ('setting', 'true', 'found'))
    for i, p in enumerate(PARAMS):
        print('%-10s %8.3f %8.3f' % (p[0], true[i].item(), best[i].item()))
    off = semitones(best[0].item(), true[0].item())
    print()
    print('loss at the end: %.4f after %d renders, %.0f s. An exact match has 0.' % (history[-1][1], history[-1][0], seconds))
    print('pitch: %+.2f semitones off. %s' % (off, 'The right pitch.' if abs(off) < 0.5 else 'A wrong pitch.'))


if __name__ == '__main__':
    main()
