# Runs one function on a list of items in several processes at once.
#
# Every script takes "-j N" on the command line. N is the number of processes,
# 1 if it is left out. Each process uses one cpu thread (set in synth.py), and
# the result of a search does not depend on N: same seed, same numbers.



def jobs_from_args(args):
    """Takes "-j N" out of the argument list. Returns (N, the other arguments)."""
    args = list(args)
    jobs = 1
    if '-j' in args:
        k = args.index('-j')
        jobs = max(1, int(args[k + 1]))
        del args[k:k + 2]
    return jobs, args


def pmap(fn, items, jobs, in_order=True):
    """fn(item) for every item, one result at a time as they finish.
    in_order=True gives the results in the order of the items. With False a result comes as soon
    as it is done, so a script that saves after every result does not wait for a slow item."""
    items = list(items)
    if jobs <= 1 or len(items) <= 1:
        for item in items:
            yield fn(item)
        return
    import multiprocessing
    with multiprocessing.get_context('spawn').Pool(min(jobs, len(items))) as pool:
        for result in (pool.imap if in_order else pool.imap_unordered)(fn, items):
            yield result
