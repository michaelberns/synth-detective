# Synth Detective

CSC 475/575 term project, University of Victoria. Michael Berns, Janav
Dhingra, Abhay Cheruthottathil.

Give the system a target sound, and it searches for the synth settings that
recreate it. The repo has two synths, the searches (genetic algorithm,
gradient descent through a differentiable synth, CMA-ES, and CMA-ES with a
warm start from a parameter estimation network), the similarity measures
that guide them, and a viewer to see and hear every target next to its
matches. Our searches are compared with the methods of SpiegeLib (Shier,
Tzanetakis and McNally 2020) and of Shier's thesis (2021), which are rebuilt
here so that both sides run on the same synth and the same sounds.

## The project in short

The first system was our own synth with 10 settings, a spectral loss, and
two standard searches: a genetic algorithm and gradient descent. It did not
find the settings. Gradient descent stopped at wrong pitches, and the
genetic algorithm could not settle. After 10000 renders it ended at a
median loss of 2.16, where an exact match is 0. Four steps fixed that:

1. CMA-ES, a search that adapts its step size. It can reach an exact match,
   but only 15 of 40 runs ended below a loss of 0.1.
2. A warm start. A small network estimates the settings and CMA-ES starts
   its search there. Now 29 of 40 runs end below 0.1.
3. A loss with a floor for recordings, so that the matches to recorded
   notes are in tune.
4. Restarts, for the runs that settle in a wrong place.

The tables below compare the final method with the published methods. The
theory page (`viewer/theory.html`) explains the same in 12 steps, and
[docs/demo.md](docs/demo.md) has the steps of the live demo.

## Results in short

All numbers are from runs on one Mac. Every point names the experiment in
[docs/experiments.md](docs/experiments.md) that has the full tables.

Our best method: a small network estimates the settings from the sound, and
CMA-ES starts its search there (warm start), on the multi scale spectral
loss.

**1. Against the SpiegeLib paper (Shier, Tzanetakis, McNally 2020).** Their
25 target sounds, their measure (MFCC error, lower is better), everything on
the same FM synth. Seventh experiment.

| method | renders | MFCC error, mean | median |
| --- | --- | --- | --- |
| their best, NSGA-III, as published (on Dexed) | about 23000 | 0.89 | 0.82 |
| their NSGA-III rebuilt on our FM synth | 23000 | 0.58 | 0.44 |
| their NSGA-III rebuilt, stopped at our renders | 10000 | 1.13 | 1.24 |
| ours: CMA-ES, cold start | 10000 | 1.04 | 0.30 |
| ours: CMA-ES, warm start | 10000 | 0.25 | 0.15 |
| ours: CMA-ES, warm start, with restarts | 10000 | 0.23 | 0.09 |

**2. Against the warm start of Shier's thesis (2021).** The test of the
thesis: 250 sounds made by the synth from random settings. Eighth and ninth
experiment.

| method | renders | MFCC error, mean | better than the NSGA-III of the thesis on |
| --- | --- | --- | --- |
| thesis: NSGA-III | 2000 | 2.56 | - |
| thesis: warm start NSGA (WS-NSGA) | 850 | 2.83 | 89 of 250 sounds |
| ours: CMA-ES, warm start | 850 | 1.60 | 205 of 250 |
| ours: CMA-ES, warm start | 2000 | 0.32 | 242 of 250 |
| ours: CMA-ES, warm start, with restarts | 10000 | 0.04 | 249 of 250 |
| paper: NSGA-III | 23000 | 0.57 | 249 of 250 |

**3. On recorded notes.** 8 notes of real instruments, five seeds each, on
our own synth. Neither the paper nor the thesis tests on recordings. Seventh
and eighth experiment.

| method | renders | loss, median | in tune |
| --- | --- | --- | --- |
| paper: genetic algorithm | 20000 | 6.93 | 0 of 40 |
| paper: NSGA-III | 23000 | 5.90 | 10 of 40 |
| thesis: NSGA-III | 2000 | 6.23 | 4 of 40 |
| thesis: WS-NSGA | 850 | 6.90 | 1 of 40 |
| ours: CMA-ES, cold start | 10000 | 2.88 | 40 of 40 |
| ours: CMA-ES, warm start | 10000 | 3.07 | 40 of 40 |
| ours: CMA-ES, warm start, with restarts | 10000 | 2.99 | 40 of 40 |

**What we claim.** In a like for like test (same synth, same sounds, their
measure) our warm started CMA-ES reaches a lower error than the rebuilt
methods of the paper and of the thesis, with fewer renders.

**What we do not claim.**

- That we beat the published numbers. Those are from Dexed. Ours are from
  `synth_fm.py`, our copy of their Dexed set up.
- That the WS-NSGA here is exactly the one of the thesis. Its code is not
  public, it is rebuilt from the text.
- That the warm start helps on recordings. There a cold start is as good
  (2.88 against 3.07). The network has only seen sounds of the synth.
- That the match on recordings is close. The loss stays near 3. Restarts and
  more renders do not change that, so the synth is the limit there, not the
  search.

## Start here

    pip install -r requirements.txt
    python server.py          # then open http://localhost:8000/viewer
    python -m pytest          # the tests, a minute or two

The results of all experiments are in the repo (`runs/`), so the viewer
works right away. On a Mac `start_viewer.command` starts it with a double
click.

- **The viewer** shows every target and every match with its spectrogram,
  its settings and its sound, and can run a search live. See
  [docs/viewer.md](docs/viewer.md).
- **The theory page** (`viewer/theory.html`, the link "theory" in the
  viewer) explains the project in 12 steps that are read in order: the
  first system and what went wrong with it, every fix up to the final
  method, the test against the published methods, and where the method
  stops. Formulas, all numbers and sources are in folds under each step.
- **The tables** of an experiment are printed again from its saved file,
  for example `python compare_warm.py table`.

## Run the experiments again

    ./run_everything.command list     # the steps, and which have a result
    ./run_everything.command          # every step that has no result yet
    ./run_everything.command floor    # one step again from nothing

A step whose result is there is skipped, so nothing is thrown away by
accident. All steps together take more than a day. The three long
experiments save after every run and go on where they stopped. Without the
launcher: every script takes `-j N` for N processes, and `SYNTH=fm` in front
of a command runs it on the FM synth.

    python warmstart.py -j 8                  # trains our estimator
    SYNTH=fm python compare_paper.py -j 8     # the 25 sounds of the paper on the FM synth

The numbers do not depend on N. On another computer or another PyTorch the
same seed gives other numbers, see the first experiment in
[docs/experiments.md](docs/experiments.md). The recorded sounds are in the
repo. `python make_sounds.py` builds them again
(downloads 350 MB once).

## What is in here

The method:

    synth.py           our synth in PyTorch: 10 settings, all scaled to 0..1
    synth_fm.py        a second synth, built like the Dexed set up of the SpiegeLib paper:
                       two operator FM, 5 settings. SYNTH=fm picks it
    losses.py          the similarity measures: multi scale spectral, the same with a
                       floor for recordings, log mel, MFCC, waveform, log spectral distance
    search.py          our searches: genetic algorithm, gradient method, CMA-ES,
                       and the warm started ones, with and without restarts
    warmstart.py       the parameter estimation network of the warm start, and its training
    paper_search.py    the searches of the paper and of the thesis (genetic algorithm,
                       NSGA-III, WS-NSGA) and their measure, rebuilt from their source
    paper_nets.py      the four networks of the paper (MLP, LSTM, LSTM++, CNN), rebuilt
    evaluate.py        for a recorded note: how far off pitch, harmonics and loudness are
    parallel.py        runs the targets of a script in several processes

The experiments (all with the same commands, see `experiment.py`):

    run.py                first experiment: every search on our own targets and on recordings
    compare_seeds.py      the same search with five seeds per target
    compare_methods.py    second: combined search and pitch start
    compare_budget.py     third: 2000 against 10000 renders
    compare_floor.py      fourth: a loss for recorded notes
    compare_warm.py       fifth, seventh, eighth, ninth: warm start, the methods of the paper
                          and of the thesis, and restarts, on our own synth
    compare_paper.py      sixth, seventh, ninth: the 25 target sounds of the paper
    compare_thesis.py     eighth, ninth: the test of the thesis on 250 sounds
    experiment.py         what these scripts share
    run_everything.command    runs them all, step by step

The rest:

    server.py, viewer/    the viewer, and its page on the theory
    make_sounds.py        downloads and cuts the recorded sounds
    sounds/               8 single notes that suit the synth, 6 sounds that do not
    runs/                 the results: json and csv files, and a wav file per match
    warm*/, paper_nets*/  the trained networks, one folder per synth
    tests/                the tests
    docs/                 the experiments in full, the viewer, the limits, the status

## More to read

- [docs/experiments.md](docs/experiments.md): the nine experiments with all
  tables.
- [docs/limits.md](docs/limits.md): what is not done and what the numbers
  can not claim.
- [docs/viewer.md](docs/viewer.md): how to use the viewer.
- [docs/status.md](docs/status.md): where the project stands, on one page.
- [CHANGES.md](CHANGES.md): what changed, and why.

## Credits

- The recorded notes are from the NSynth data set (Engel et al. 2017, CC BY
  4.0). The other recordings are credited in `sounds/not_ideal/CREDITS.txt`.
- The 25 target sounds and the published scores are from the data of the
  SpiegeLib paper (https://doi.org/10.5281/zenodo.3722784, CC BY 4.0).
  `compare_paper.py` downloads the files. Copies at 16 kHz of the targets and
  of the published matches are in `runs/`, for the viewer.
- `synth_fm.py` follows the source of Dexed (github.com/asb2m10/dexed) and
  its msfa engine. `paper_search.py` and `paper_nets.py` follow the source
  of SpiegeLib (github.com/spiegelib/spiegelib).
