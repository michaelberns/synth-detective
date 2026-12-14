# The searches, one file per algorithm. This file is the list of them, so
# that the rest of the code can write "from method.search import run_cmaes".
#
#   search_gradient.py   run_grad, run_grad_pitch (and estimate_pitch)
#   search_genetic.py    run_ga
#   search_hybrid.py     run_hybrid: genetic, then gradient
#   search_cmaes.py      run_cmaes, run_cmaes_restarts, run_ga_cmaes
#   search_warm.py       run_estimate, run_warm_cmaes, run_warm_cmaes_restarts, run_warm_grad
#
# All get the target audio, a similarity measure and a budget counted in
# synth renders, and return the best settings they found plus the history
# [(renders so far, best loss so far), ...].
#
# on_step is optional. It is called after every step with (renders, best loss,
# best settings) so the server can show the search while it runs. If it
# returns 'stop' the search ends early.

from method.search_gradient import run_grad, run_grad_pitch, estimate_pitch
from method.search_genetic import run_ga
from method.search_hybrid import run_hybrid
from method.search_cmaes import run_cmaes, run_cmaes_restarts, run_ga_cmaes
from method.search_warm import run_estimate, run_warm_cmaes, run_warm_cmaes_restarts, run_warm_grad


def more_renders(search, factor=2.5):
    """The same search with 2.5 times the renders it is given. Our searches get 10000 renders, the
    NSGA-III of the SpiegeLib paper uses 23000. This gives ours 25000, to compare at their number too."""
    def run(target, loss_fn, budget=2000, **more):
        return search(target, loss_fn, budget=int(factor * budget), **more)
    return run


def fixed_renders(search, renders):
    """The same search with a set number of renders, whatever the experiment gives it. For the comparison
    with Shier's thesis, whose searches use about 850 and about 2000 renders."""
    def run(target, loss_fn, budget=None, **more):
        return search(target, loss_fn, budget=renders, **more)
    return run
