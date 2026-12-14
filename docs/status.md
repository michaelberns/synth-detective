# Synth Detective: where the project stands

Michael Berns, Janav Dhingra, Abhay Cheruthottathil. CSC 475/575.

This is the short version. All tables and experiments are in
[experiments.md](experiments.md), the methods are explained in
`analysis_tool/viewer/theory.html`, and [CHANGES.md](../CHANGES.md) lists what changed
last.

## Update, 12 December 2026: theory page and clean up

- `analysis_tool/viewer/theory.html` has the full method with its formulas and the results
  of all nine experiments, with pages for the restarts, the searches of the
  thesis, the mixes, the costs, the limits and the closing point.
  Later the same day the page was put into one reading order of 12 steps,
  see [CHANGES.md](../CHANGES.md).
- The code is cleaned up: one launcher (`run_everything.command`), the same
  commands for every experiment script, shared parts in `experiments/experiment.py`,
  tests (`python -m pytest`), pinned versions, a short README and this
  `docs` folder. No experiment was run again and no number changed.

**Still to do.** A GitHub repo (the local repo has no remote yet), and the
live demo for the presentation.

## Update, 9 December 2026: all runs are done

Every experiment has run on the Mac and its numbers are in the README and in
[experiments.md](experiments.md). No run is open.

Our best method: a small network estimates the settings from the sound, and
CMA-ES starts its search there (warm start), on the multi scale spectral
loss.

**Against the SpiegeLib paper.** Their 25 targets, their measure (MFCC
error), everything on the same FM synth (`method/synth_fm.py`, our copy of their
Dexed set up).

| method | renders | MFCC error, mean |
| --- | --- | --- |
| their NSGA-III, as published (on Dexed) | about 23000 | 0.89 |
| their NSGA-III rebuilt on our FM synth | 23000 | 0.58 |
| ours: CMA-ES, cold start | 10000 | 1.04 |
| ours: CMA-ES, warm start | 10000 | 0.25 |
| ours: CMA-ES, warm start, with restarts | 10000 | 0.23 |

**Against the warm start of Shier's thesis.** 250 sounds made by the synth
from random settings.

| method | renders | MFCC error, mean | better than the NSGA-III of the thesis on |
| --- | --- | --- | --- |
| thesis: NSGA-III | 2000 | 2.56 | - |
| thesis: warm start NSGA (WS-NSGA) | 850 | 2.83 | 89 of 250 |
| ours: CMA-ES, warm start | 850 | 1.60 | 205 of 250 |
| ours: CMA-ES, warm start | 2000 | 0.32 | 242 of 250 |
| ours: CMA-ES, warm start, with restarts | 10000 | 0.04 | 249 of 250 |

**On recorded notes** (8 notes, five seeds, our own synth). The searches of
the paper and the thesis are out of tune on most notes (0 to 10 of 40 in
tune, loss 5.9 to 6.9). Ours is in tune on 40 of 40, loss 2.9 to 3.1.

**What we claim.** In a like for like test (same synth, same sounds, their
measure) our warm started CMA-ES reaches a lower error than the rebuilt
methods of the paper and of the thesis, with fewer renders.

**Limits we state.**

- The comparison runs on our FM copy, not on Dexed, so we do not claim to
  beat the published numbers.
- The WS-NSGA is rebuilt from the text of the thesis, its code is not
  public.
- The warm start does not help on recordings (2.88 cold, 3.07 warm).
- On recorded notes the synth is the limit. Restarts and more renders do not
  lower the loss.
- The 25 targets of the paper have one seed per search.

**A first test of a bigger synth (outside this repo, one seed).** 20
settings instead of 10: two equaliser bands, an envelope on the filter, a
curved decay, noise. It lowered the loss on the recorded notes by about a
sixth. It is an outlook, not a result.

**Closing point.** No single measure, search or synth fits every sound, each
has to be chosen for the task. The Ugly Duckling theorem (Watanabe 1969)
gives the reason for the measure, the No Free Lunch theorem (Wolpert and
Macready 1997) for the search.

## Update, 5 December 2026: after the feedback on the progress report

The feedback pointed to SpiegeLib (Shier, Tzanetakis, McNally 2020) and
Shier's thesis. Three things came out of it.

**1. Warm start (fifth experiment, run on the Mac 3 to 4 December).** A
network predicts the settings from the target and the search starts there.
On our own 8 targets CMA-ES with a warm start is our best search: median
loss 0.017 against 0.21 from a cold start, 29 of 40 runs below 0.1 against
15. On recorded notes it gives no gain (2.88 cold, 3.07 warm).

**2. Their target sounds (sixth experiment, run on the Mac 4 December).**
Our searches on the 25 Dexed targets of the paper, scored with their
measure (MFCC error, their 150 published scores are reproduced exactly). By
their measure all six of their methods were ahead of us (ours 14.3 to 15.4,
their NSGA-III 0.89). The synth was the reason: our saw and square
oscillator can not make FM sine sounds.

**3. The same synth on both sides (seventh experiment, run on the Mac 6 to
7 December, results in the update above).**

- `method/synth_fm.py`: a second synth built like their Dexed set up (two operator
  FM, 5 settings, follows the Dexed source). `SYNTH=fm` picks it.
- `paper_methods/paper_search.py`: their genetic algorithm and NSGA-III rebuilt from their
  source. `paper_methods/paper_nets.py`: their four networks rebuilt in PyTorch. All six
  run on both of our synths.
- Mixes of their parts and ours: CMA-ES with their MFCC objective, CMA-ES
  in two stages (their objective, then our loss), NSGA-III with a warm
  start (our own reading of the hybrid of the thesis, the eighth experiment
  rebuilds the hybrid as the thesis describes it).
- Every table gives both measures (theirs and ours), and there is a cost
  table: renders and seconds per target, plus the one time training cost.

## Status of 16 November 2026 (progress report)

### What existed

A working prototype: a differentiable synth with 10 settings, five search
methods, five similarity measures, and a viewer to look at and listen to
every target and every match. It was run on three kinds of targets, with
10000 synth renders per search:

- 8 sounds from our own synth, where the true settings are known
- 8 recorded single notes of real instruments from NSynth
- 6 recorded sounds that are outside of what our synth can do

### What worked

- **Our own targets.** The searches that use CMA-ES are the only ones that
  get close to the true settings. Genetic then CMA-ES with five seeds per
  target: 14 of 40 runs end below a loss of 0.1, 14 end above 1, and the
  pitch is right in 39 of 40. The seed decides which it is. The median of all
  40 runs is 0.25. The gradient method alone often stops at the wrong pitch
  (right on 6 of 8).
- **The numbers are repeatable on one computer.** Everything runs in 64 bit
  with one thread per process. In 32 bit, losses under about 0.5 were partly
  rounding noise. On another computer the same seed still gives other
  numbers.
- **Recorded single notes.** Every match sounds at the pitch of the note on
  all 8 notes, within 4 cents. On 3 of them (bowed string, bass, piano) the
  genetic searches reach that with the pitch setting on a multiple of the
  note or at the lower end of the range, and FM fills in the rest. The
  gradient searches have the pitch setting on the note for all 8. In the best
  match of each note the loudness over time is 0.3 to 2.6 dB off and the
  harmonics are 2.0 to 7.6 dB off.
- **The loss had to change for recordings.** The plain multi scale loss gets
  only 3 of the 8 notes right. It compares levels far below hearing, and in a
  recording that is noise. With a floor at -60 dB and a loudness step, 7 or 8
  of the 8 notes come out right, depending on the search.

### What does not work, why, and what could help

None of the fixes in the last column is built into the repo.

| limit | seen on | what could help |
| --- | --- | --- |
| the pitch can not move | whale call, robin | a pitch glide (two more settings) |
| one oscillator | detuned lead, train whistle | a second oscillator with a detune setting, more voices for several pitches |
| the filter does not move | bass, bowed string | an envelope on the cutoff (about three more settings) |
| the filter has one fixed shape | organ, brass, reed, guitar | a steeper filter, a second resonance |
| the decay is a straight line of at most 500 ms | guitar, bass | a longer decay that falls in a curve |
| no noise and no wobble | flute | a noise source, a slow wobble on the loudness |
| one note per sound | trumpet phrase, robin | cut the sound into notes first (onset detection), then match each note |
| the settings are fixed for the whole sound | spoken voice | settings that change over time, as in DDSP. That is another kind of model |
| a search can get stuck | piano | more seeds, a pitch start for the genetic search too |

Every added setting makes the search harder. What each one costs in renders
is open.

### Known limits of the method

These are not fixed. They limit what the numbers can claim. The full list is
in [limits.md](limits.md).

- **Seeds.** The early experiments rest on one or two runs per target. Five
  seeds per target turned out too few for a number per target: the median
  per target moved a lot between two computers.
- **Which CMA-ES version is best is open.** In the budget experiment plain
  CMA-ES has a lower median than genetic then CMA-ES (0.34 against 1.06, 12
  targets, one seed). In an earlier run it was the other way round.
- **Budget.** The searches are compared at the same number of renders. The
  gradient method takes about 2.5 times as long per render.
- **Tuning.** Learning rate, mutation size and CMA-ES step size are fixed
  values. The -60 dB floor was chosen on the same 8 notes we report on.
- **Pitch check.** It accepts a pitch setting on a multiple of the note, so
  it can not see the 3 of 8 cases above.
- **Setting error.** It counts settings that do not change the sound.
- **Own targets are the easy case.** They come from the same synth with no
  noise, so a perfect match exists. There are only 8.
- **Synth.** FM can alias, the filter works on the whole second at once, and
  the note length is fixed at 0.7 s.

## Where to look

- `python -m analysis_tool.server`, then http://localhost:8000/viewer : every target and
  match, with spectrograms, the settings found, and live searches
- [experiments.md](experiments.md) : every experiment with its tables
- `analysis_tool/viewer/theory.html` : the project in 12 steps, with the formulas and the
  results
- `sounds/suited`, `sounds/not_ideal` : the recordings, with credits
