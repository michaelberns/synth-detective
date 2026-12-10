# Synth Detective (prototype)

CSC 475/575 term project. Michael Berns, Janav, Abbay.

Give the system a target sound, and it searches for the synth settings that
recreate it. We compare a genetic algorithm with gradient descent through a
differentiable synth, and we compare similarity measures.

This repo is the working prototype, not the final repo.

## Results in short

All numbers are from runs on one Mac. Every point names the experiment
further down that has the full tables.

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

## What is in here

    synth.py     the synth in PyTorch, 10 settings, all scaled to 0..1
    synth_fm.py  a second synth, built like the Dexed set up of the SpiegeLib paper:
                 one sine wave that a second one modulates (FM), 5 settings.
                 SYNTH=fm in front of a command runs it with this synth
    losses.py    5 similarity measures: multi scale spectral, the same with a
                 floor for recordings, log mel, MFCC, waveform
    search.py    genetic algorithm, gradient method (Adam with restarts),
                 the combined search, the gradient method with a pitch start,
                 and three versions of CMA-ES
    evaluate.py  for a recorded note: how far off pitch, harmonics and loudness
                 of a match are
    run.py       the experiment, writes runs/
    make_sounds.py   downloads and cuts the recorded sounds into sounds/
    compare_methods.py   the four searches on 12 targets with 2 seeds, writes runs/compare.csv
    compare_budget.py    five searches at 2000 and at 10000 renders, writes runs/compare_budget.csv
    compare_floor.py     the plain loss against the loss with a floor on the recorded notes
    compare_seeds.py     genetic then CMA-ES with five seeds per target, writes runs/seed_spread.json
    warmstart.py         warm start: trains the parameter estimation network, writes warm/
    paper_search.py      the two searches of the SpiegeLib paper (genetic algorithm, NSGA-III),
                         rebuilt from their source so they run on our synths
    paper_nets.py        the four networks of the paper (MLP, LSTM, LSTM++, CNN), rebuilt and
                         trained on sounds of our synths, writes paper_nets/
    compare_warm.py      warm started searches against a cold start, and the six methods of the
                         paper on the same targets, writes runs/compare_warm.json
    compare_paper.py     our searches and their six methods on the 25 target sounds of the paper,
                         scored with their measure, writes runs/compare_paper.json
    compare_thesis.py    our warm start against the warm start of Shier's thesis, in the set up
                         of the thesis, writes runs/compare_thesis_fm.json
    parallel.py  runs the targets of a script in several processes at once
    server.py    local server for the viewer, can also run one search live
    sounds/suited      8 single notes of real instruments, the kind of sound this is made for
    sounds/not_ideal   6 sounds our synth can not make, kept to show the limit
    runs/        output of the last run: wav files, results.json and the csv
                 files of the compare scripts
    REPORT.md    one page on where the project stands
    CHANGES.md   what changed last
    viewer/      browser page to look at and listen to targets and matches
                 viewer/theory.html explains every method: idea, formula, paper

## How to run

    pip install torch numpy scipy soundfile cma deap
    python run.py -j 8   # only needed to redo the runs. -j 8 = 8 processes at once
    python server.py     # then open http://localhost:8000/viewer

On a Mac the `.command` files do the same with a double click:
`run_everything.command` runs every experiment again from nothing and writes
a log per step into `runs/`, `start_viewer.command` starts the server and
opens the viewer. `run_warm.command` runs only the fifth and sixth
experiment (trains the estimator, compares warm with cold, then the sounds
of the SpiegeLib paper). `run_paper.command` adds the seventh: the methods
of the paper on our synths. `run_thesis.command` adds the eighth: the warm
start of Shier's thesis against ours. `run_restarts.command` adds the ninth:
our search with restarts. Every script takes `-j N`. The numbers do not
depend on N. The three compare scripts of these experiments save after every
run. Started again, they only do what is missing.

Without the server the viewer still shows the saved runs: open
`viewer/index.html` and drop the `runs` folder on the page. The live search
needs the server.

The recorded sounds are in the repo. `python make_sounds.py` builds them again
(downloads 350 MB once).

## The synth

Oscillator (saw and square mix, 40 harmonics, with FM) into a lowpass filter
with resonance into an ADSR envelope. 16 kHz, mono, one second, note held for
0.7 s. Settings: pitch, wave mix, FM ratio, FM depth, cutoff, resonance,
attack, decay, sustain, release.

The filter does not move over time, so it is applied by multiplying the
spectrum of the whole sound with the filter curve. The envelope is built from
clamps. That keeps everything differentiable.

## The experiment

`python run.py`. Every search gets 10000 synth renders. Three kinds of targets:

- 8 random sounds rendered with our own synth, so the true settings are known.
- 8 recorded single notes of real instruments from the NSynth data set
  (`sounds/suited`). This is the kind of sound the project is made for.
- 6 recorded sounds that our synth can not make (`sounds/not_ideal`). They
  show where the method stops working.

The searches:

- Genetic algorithm: population 32, tournament selection, uniform crossover,
  gaussian mutation, the best one is always kept.
- Gradient method: Adam on the settings (through a sigmoid), 8 random restarts,
  best restart wins.
- Gradient with pitch start, genetic then gradient, genetic then CMA-ES: see
  the experiments below and `viewer/theory.html`.

On our own targets all searches use the multi scale spectral loss, and the
genetic algorithm is also run with the other three measures. On recordings
they use the multi scale loss with a floor (short: floor loss), because the
plain one fails there. See the fourth experiment.

## Results on our own synth targets (10000 renders)

Every number in this file comes from one run of `run_everything.command` on
16 November 2026 (macOS, Python 3.9, PyTorch 2.8, 64 bit floats, one cpu
thread per process). Where a number is older, the text says so.

One run per search and target. The numbers move a lot from run to run (see the
table after this one), so read them as a first look.

| search | measure used | median loss | mean setting error (0..1) | pitch within half a semitone |
| --- | --- | --- | --- | --- |
| genetic | multi scale | 2.16 | 0.070 | 7 of 8 |
| gradient | multi scale | 4.82 | 0.135 | 6 of 8 |
| genetic then gradient | multi scale | 1.18 | 0.080 | 7 of 8 |
| gradient, pitch start | multi scale | 5.03 | 0.163 | 6 of 8 |
| genetic then CMA-ES | multi scale | 0.17 | 0.044 | 8 of 8 |
| genetic | log mel | 3.78 | 0.084 | 6 of 8 |
| genetic | MFCC | 6.13 | 0.122 | 2 of 8 |
| genetic | waveform | 12.92 | 0.244 | 4 of 8 |

The loss column is always the multi scale loss of the final match, also for
the searches that were guided by another measure.

### Genetic then CMA-ES with five seeds per target

The 0.17 above is one seed per target. Four more seeds for each target, same
search, same 10000 renders (`compare_seeds.py`). The first loss in each row is
the run from the table above. The numbers are in `runs/seed_spread.json`.

| target | loss of the five seeds | median | best | worst |
| --- | --- | --- | --- | --- |
| t00 soft low saw | 0.47, 0.014, 0.47, 0.47, 0.017 | 0.47 | 0.014 | 0.47 |
| t01 muffled high tone | 2.20, 2.29, 0.004, 0.032, 2.35 | 2.20 | 0.004 | 2.35 |
| t02 low FM growl | 0.001, 0.002, 0.001, 0.38, 0.29 | 0.002 | 0.001 | 0.38 |
| t03 hollow square lead | 0.11, 0.43, 0.18, 0.000, 0.000 | 0.11 | 0.000 | 0.43 |
| t04 bright FM pluck | 0.14, 0.094, 3.70, 2.04, 2.22 | 2.04 | 0.094 | 3.70 |
| t05 metallic mid tone | 3.92, 0.000, 5.13, 3.91, 5.10 | 3.92 | 0.000 | 5.13 |
| t06 dark low swell | 0.092, 1.57, 3.62, 3.00, 3.27 | 3.00 | 0.092 | 3.62 |
| t07 low FM drone | 0.19, 0.025, 0.21, 0.005, 0.18 | 0.18 | 0.005 | 0.21 |

- The median of all 40 runs is 0.25. The median of the 8 target medians is
  1.25. So the 0.17 of the single seed table is on the lucky side, and one
  number does not describe this search.
- The seed decides. 14 of 40 runs end below 0.1, 26 below 0.5 and 14 above 1.
  On every target at least one seed ends below 0.1. On t04, t05 and t06 most
  seeds end above 2.
- The pitch is within half a semitone in 39 of 40 runs.
- Five seeds are too few for a number per target. The same 40 runs with the
  same seeds on another computer (Linux, another PyTorch version) gave a
  median of the target medians of 0.24 and not 1.25. Single targets moved a
  lot (t01 from 0.04 to 2.20, t02 from 0.29 to 0.002). The share of runs
  that end low stayed about the same (15 of 40 below 0.1 there, 14 here).

### 32 bit against 64 bit, and threads

- Until 16 November 2026 the synth ran in 32 bit floats. The sum of 40
  harmonics and the fft then leave rounding noise near -120 dB, and the log
  part of the multi scale loss compares down to that level. A match close to
  the true settings could not score below about 0.04, and some scored much
  higher. One saved match was stored as 0.57 and scores 0.04 in 64 bit.
- In 32 bit the same seed ended at 0.04 on one cpu thread and at 0.92 on two.
  In 64 bit the number of threads still changes a loss in the 12th digit, and
  in a test with a small budget one gradient search of 30 ended somewhere
  else because of it. So every process now uses one thread, and more cores
  are used by running several targets at once (`-j N`). Then the same seed
  gives the same result on any number of cores of one computer.
- Between two computers the numbers still differ, see the last point of the
  seed table. A search follows tiny differences, so "same seed" only means
  "same result" on the same computer with the same PyTorch.
- 64 bit does not make the search more reliable. It removes the floor under
  the low losses (the best runs now end below 0.001) and makes a run
  repeatable on one computer.
- One search with 10000 renders takes about 75 s for genetic then CMA-ES and
  about 190 s for the gradient method on one core of an Apple M series cpu.

## Results on recorded single notes (10000 renders)

Eight notes from the test set of NSynth, one per instrument family, the first
0.72 s of each (credits in `sounds/suited/CREDITS.txt`).

A recording has no true settings, and its loss never gets to 0. So
`evaluate.py` measures three things on the audio of every match:

- pitch off: the pitch of the match against the pitch of the note, in cents.
  100 cents are one semitone. Under about 10 cents a note is in tune.
- harmonics off: how far the levels of the harmonics are off on average, in dB.
- loudness off: how far the loudness over time is off on average, in dB.

The best of the five searches for each note (the one with the lowest loss):

| note | loss of the five searches | best search | pitch off | harmonics off | loudness off |
| --- | --- | --- | --- | --- | --- |
| flute, C5 | 4.21 to 4.22 | gradient, pitch start | -1 c | 3.6 dB | 1.7 dB |
| reed instrument, D4 | 3.98 to 4.08 | genetic then CMA-ES | +1 c | 3.4 dB | 0.8 dB |
| brass instrument, E4 | 6.39 to 6.63 | genetic then CMA-ES | 0 c | 7.6 dB | 0.6 dB |
| bowed string, E3 | 4.29 to 4.41 | genetic then CMA-ES | +3 c | 6.8 dB | 1.0 dB |
| organ, C4 | 1.43 to 1.52 | genetic then CMA-ES | -2 c | 6.5 dB | 0.6 dB |
| piano, A#3 | 1.06 to 2.10 | gradient | 0 c | 2.0 dB | 0.5 dB |
| acoustic guitar, A3 | 1.63 to 1.69 | gradient, pitch start | +1 c | 5.9 dB | 0.3 dB |
| electric bass, G2 | 1.22 to 1.39 | gradient, pitch start | +3 c | 3.8 dB | 2.6 dB |

How far off the harmonics are, in dB, for every search. The last column is
genetic then CMA-ES guided by the plain multi scale loss. A match is good when
it is in tune and its harmonics are less than 10 dB off.

| note | genetic | gradient | genetic then gradient | gradient, pitch start | genetic then CMA-ES | genetic then CMA-ES, plain loss |
| --- | --- | --- | --- | --- | --- | --- |
| flute, C5 | 3.3 | 3.6 | 3.7 | 3.6 | 3.6 | wrong pitch (-1199 c) |
| reed instrument, D4 | 3.5 | 3.7 | 3.7 | 3.7 | 3.4 | 4.2 |
| brass instrument, E4 | 7.6 | 8.0 | 7.5 | 8.1 | 7.6 | 7.4 |
| bowed string, E3 | 6.8 | 6.0 | 6.8 | 6.0 | 6.8 | wrong pitch (-26 c) |
| organ, C4 | 7.5 | 6.7 | 6.5 | 6.5 | 6.5 | 20.0 |
| piano, A#3 | 17.7 | 2.0 | 17.7 | 1.9 | 17.7 | 14.8 |
| acoustic guitar, A3 | 6.5 | 6.5 | 6.6 | 5.9 | 6.6 | 5.5 |
| electric bass, G2 | 5.0 | 2.9 | 5.2 | 3.8 | 4.7 | wrong pitch (-23 c) |
| good matches | 7 of 8 | 8 of 8 | 7 of 8 | 8 of 8 | 7 of 8 | 3 of 8 |

- With the floor loss every match sounds at the pitch of the note. The
  largest distance in these 40 runs is 4 cents. That is the pitch we measure
  on the audio, not the pitch setting. In 3 of the 8 notes the three genetic
  searches did not put the pitch setting on the note: three times the note on
  the bowed string, two times the note on the bass, and the lower end of the
  range (80 Hz) on the piano. FM fills in the rest. The two gradient searches
  have the pitch setting on the note for all 8. Our pitch check can not see
  this, because it accepts any pitch between 80 and 640 Hz that fits.
- On 7 of 8 notes the five searches end within 0.24 of each other in loss. So
  there the synth is the limit and not the search. In the best match of each
  note the loudness over time is 0.3 to 2.6 dB off and the harmonics are 2.0
  to 7.6 dB off.
- The piano is the exception. The three searches that start with the genetic
  algorithm end at an FM sound with the pitch setting at 80 Hz. One FM
  sideband sits on the note, so our pitch estimate calls it in tune, but the
  harmonics are 17.7 dB off. The two gradient searches find a plain tone at
  the note. The three genetic ones share their first 2000 renders (same
  seed), so this is one miss and not three.
- The gradient method was the weakest search on our own targets. Here it is at
  least as good as the others (median loss 2.86 and 2.88 against 3.03 to 3.09
  for the three genetic ones). Two things differ from our own targets, the
  loss and the kind of sound. We do not know yet which one causes this.
- With the plain loss only 3 of 8 matches are good (reed, brass, guitar). The
  flute match is an octave too low, string and bass are out of tune. Organ and
  piano are in tune by the pitch estimate but have harmonics 15 to 20 dB off.
- Very different settings can give about the same match. On the bowed string
  the genetic searches put the pitch setting on three times the note and add
  the rest with FM, the gradient searches put it on the note with no FM. The
  loss is 4.29 to 4.36 against 4.41. Where a setting matters the searches
  agree: on the flute all five have the same pitch, wave, cutoff, resonance
  and attack within a few percent.

## Results on sounds that do not suit our synth (10000 renders)

Six sounds our synth can not make (credits in `sounds/not_ideal/CREDITS.txt`).
They are in the viewer on purpose, to show the limits.

| sound | why it fails | what the matches do | what could help |
| --- | --- | --- | --- |
| trumpet phrase | four notes in a row, our synth holds one pitch | the first note, then almost silence | cut the sound into notes first and match each one |
| robin whistle | whistles at 3 to 7 kHz that glide, our pitch ends at 640 Hz | a click of 25 ms | a higher pitch range and a pitch that can glide |
| humpback whale call | the tone glides from 369 to 338 Hz, our pitch can not move | one held tone at 364 Hz | a pitch glide, two more settings |
| spoken voice | speech changes pitch and tone colour all the time | a dark rumble | settings that change over time, which is another kind of model |
| steam train whistle | several pitches at once, one oscillator makes one | the strongest pitch plus strong FM | more oscillators |
| detuned synth lead | two detuned oscillators make the loudness dip, one can not | right pitch and tone, no dip | a second oscillator with a detune setting |

The loss, with two points to read it against: silence, and the median of 64
random settings.

| sound | loss of the five searches | best search | random settings (median) | silence |
| --- | --- | --- | --- | --- |
| trumpet phrase | 5.12 to 5.17 | genetic then CMA-ES | 8.38 | 6.93 |
| robin whistle | 4.86 to 4.91 | genetic then CMA-ES | 8.57 | 4.54 |
| humpback whale call | 5.59 to 5.90 | genetic then gradient | 10.82 | 9.38 |
| spoken voice | 3.96 to 4.11 | genetic | 5.78 | 5.46 |
| steam train whistle | 5.14 to 6.09 | genetic then gradient | 10.04 | 9.41 |
| detuned synth lead, A3 | 5.64 to 7.21 | gradient | 14.68 | 14.18 |

- The loss alone does not tell a good match from a bad one. The brass note
  ends at 6.39 and is a good match, the robin ends at 4.86 and is a click.
  Read against silence it says more: the notes end at 21 to 50 % of the loss
  that silence gets, these six sounds at 40 to 107 %.
- On the robin, silence would get a lower loss (4.54) than the best match
  (4.86). The loudness step does not let a search choose silence.

## Limits and what could help

What the recordings show about our synth and our searches, from small change
to big change. None of this is built or tested yet.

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

- Every added setting makes the search harder. What each one costs in renders
  is open.
- A check before the search could tell the user that a sound does not suit
  the synth: is there one pitch, is it steady, is the sound harmonic? We made
  these measurements by hand to pick the eight notes.

## What we see so far (open questions)

- On our own targets the gradient method often stops at the wrong pitch, also
  with 10000 renders. On the recorded notes it does not. Why?
- Some settings can not be recovered in principle. When FM depth is close to 0
  the FM ratio does not change the sound. When sustain is close to 1 the decay
  does not matter. Setting error punishes these cases even when the match
  sounds right.
- FM gives the search more than one way to a note: the pitch setting on the
  note, or on a multiple of it with FM filling in the rest. Both can match
  about equally well. For someone who wants to read the settings that is a
  problem.
- How should a match to a recording be judged? The loss does not say it. For
  single notes we now measure pitch, harmonics and loudness, and even there a
  match can be in tune by the estimate and still wrong (the piano). For sounds
  that are not one note we have no number at all.
- The waveform distance is a bad guide, as expected. With 10000 renders log
  mel is clearly behind multi scale (3.78 against 2.16).
- Which of the limits above is worth building first?

## Second experiment: combined search and pitch start

`python compare_methods.py`. 12 targets, 2 seeds each, 2000 renders, multi
scale loss. The combined search runs the
genetic algorithm for half the budget and then the gradient method from its 8
best candidates. The pitch start sets the pitch of every gradient restart to an
autocorrelation estimate of the target.

| search | mean loss | median loss | mean setting error | pitch within half a semitone |
| --- | --- | --- | --- | --- |
| genetic | 4.39 | 4.09 | 0.143 | 18 of 24 |
| gradient | 7.15 | 6.85 | 0.186 | 11 of 24 |
| gradient, pitch start | 6.72 | 6.28 | 0.197 | 13 of 24 |
| genetic then gradient | 3.58 | 2.95 | 0.139 | 19 of 24 |

- The combined search has a lower loss than the genetic algorithm alone in 21
  of 24 runs, and lower than the gradient method alone in all 24.
- It does not repair a wrong pitch from the genetic stage (1 of 6 such runs).
- The pitch start helps when the estimate is right: 11 of 12 such runs end at
  the right pitch, against 2 of 12 when it is wrong. But the estimate is right
  for only 6 of 12 targets. FM with a ratio that is not a whole number makes
  the sound inharmonic. Over all runs it is not better than random starts by
  a clear margin (mean loss 6.72 against 7.15).
- No run of any method gets below a loss of 1 with 2000 renders (the lowest
  is 1.38). An exact match would be 0.

Two checks on why no method gets to 0 (not in the repo as scripts, numbers from
one run each, made earlier in 32 bit and not repeated):

- Gradient method started 0.03 away from the true settings (8 starts, 250
  steps, 6 targets): the start loss is already 3.4 to 10.7, and it ends at
  0.65 to 4.9. So the loss rises very fast around the true settings, and the
  gradient method is slow even when it starts next to the answer.
- Four times the budget (8000 renders, 4 targets): combined search 0.95 to
  3.5, genetic algorithm 2.0 to 4.2. Better, but still not solved.

## Third experiment: can any search reach an exact match?

`python compare_budget.py`. 12 targets, one seed, multi
scale loss, 2000 and 10000 renders. CMA-ES is an evolutionary search that
adapts its step size and its search directions while it runs (Hansen and
Ostermeier 2001, used for synth matching by Bogdan 2026). We use the `cma`
package.

| search | median loss, 2000 | median loss, 10000 | pitch right, 10000 | loss below 0.5, 10000 |
| --- | --- | --- | --- | --- |
| genetic | 4.38 | 2.78 | 9 of 12 | 0 of 12 |
| genetic then gradient | 3.38 | 2.18 | 9 of 12 | 1 of 12 |
| CMA-ES | 4.88 | 0.34 | 10 of 12 | 7 of 12 |
| CMA-ES, 4 starts | 5.90 | 2.50 | 10 of 12 | 5 of 12 |
| genetic then CMA-ES | 4.27 | 1.06 | 10 of 12 | 6 of 12 |

- An exact match is possible. On t02, genetic then CMA-ES ends at a loss of
  0.001 with all 10 settings within 0.001 of the true values. Plain CMA-ES
  does the same on t03 and t10.
- It is not reliable. Below a loss of 0.1 are 4 of 12 targets for plain
  CMA-ES and 2 of 12 for genetic then CMA-ES. t09 ends an octave too low with
  every search.
- Which of the three CMA-ES versions is best is not settled. In this run
  plain CMA-ES has the lowest median (0.34 against 1.06 for genetic then
  CMA-ES). In our earlier run it was the other way round. With one seed and
  12 targets the difference is inside the seed spread shown above. What
  holds in both runs: the CMA-ES searches reach losses below 0.5 on about
  half of the targets, and the searches with a fixed step size almost never
  do (1 of 24 here).
- Our explanation for that, not proven yet: the loss rises very fast around
  the true settings, and a fixed step keeps jumping over the lowest point.
- A low loss does not mean the settings are right. On t01 plain CMA-ES ends
  at a loss of 0.06 with one setting 0.42 away from the true value. Different
  settings can give the same sound (see Hayes, Saitis and Fazekas, ISMIR
  2025).
- With 2000 renders CMA-ES gives no advantage.
- The result depends a lot on the random seed, see the table with five seeds
  per target above.
- On t00 three of the five seeds end at 0.47. In the run of the main table 9
  of the 10 settings are right and only the FM ratio differs (true 0.54,
  found 0.25). The FM depth of this target is close to 0, so the ratio hardly
  changes the sound.
- Tried and dropped (earlier, in 32 bit): after CMA-ES, try every setting on
  its own over its whole range (64 values) and settle again. Lower loss in 6
  of 14 runs, no gain or slightly worse in 8. Not a reliable fix.

The viewer has the 10000 render result of genetic then CMA-ES for the first 8
targets. `viewer/theory.html` has a page on what recent papers do differently.

## Fourth experiment: a loss for recorded notes

On recorded notes the plain multi scale loss often leads to a wrong note. Two
things in a recording cause that:

- The log part of the plain loss compares everything down to below -120 dB.
  Our synth is silent between its harmonics and after the note, a recording
  never is. Those quiet places are most of the spectrogram, so matching the
  noise pays more than matching the note.
- Our synth has no volume setting, its output is always scaled to the same
  peak. A recording with the same peak can be louder or quieter on average.
  The search can only change that by bending the envelope.

The floor loss (`multiscale_floor` in `losses.py`) treats everything below
-60 dB as silence, and brings the match to the loudness (RMS) of the
recording before it compares.

`python compare_floor.py`: genetic then CMA-ES with 2000
renders on the 8 notes, one seed, once for every version of the loss.

| loss | in tune | good | harmonics off, median | loudness off, median |
| --- | --- | --- | --- | --- |
| plain | 4 of 8 | 2 of 8 | 12.8 dB | 2.2 dB |
| floor -40 dB | 7 of 8 | 6 of 8 | 7.4 dB | 2.2 dB |
| floor -50 dB | 8 of 8 | 6 of 8 | 6.8 dB | 1.3 dB |
| floor -60 dB (the one we use) | 8 of 8 | 7 of 8 | 6.8 dB | 1.4 dB |
| floor -70 dB | 8 of 8 | 7 of 8 | 6.1 dB | 1.3 dB |
| floor -80 dB | 8 of 8 | 7 of 8 | 6.5 dB | 1.2 dB |
| floor -100 dB | 6 of 8 | 6 of 8 | 7.5 dB | 1.4 dB |
| floor -60 dB, loudness not matched | 7 of 8 | 7 of 8 | 6.2 dB | 1.5 dB |

- The plain loss gets 2 of 8 notes right with 2000 renders (3 of 8 with
  10000, see above).
- Any floor between -60 and -80 dB gets 7 of 8. Inside that range we see no
  clear difference, so -60 dB is a choice and not a tuned value. The note
  they miss is the piano, the same miss as in the main results.
- The floor was chosen by looking at these same 8 notes. Notes that were not
  used for the choice are needed to confirm it.
- Without the loudness step the flute ends an octave too low. On the other
  notes it makes no clear difference.
- One seed and 2000 renders. This is a first look and not a proof.

Our pitch estimate was also wrong for recordings. It only looked at whole
samples and stopped at the first point above 90 % of the highest
autocorrelation value. On the 8 notes it was 15 to 95 cents sharp, and an
octave low on the brass. It now works at 8 points per sample, walks to the
top of the peak and fits a parabola. On the 8 notes it is now within 7 cents
of the note names. On 300 clean notes of our own synth the largest error is
3.5 cents and the median is 0.06. The gradient method with pitch start was
run again with it for all tables in this file.

## Fifth experiment: warm start (learned initialisation)

`python warmstart.py`, then `python compare_warm.py`. `run_warm.command` does
both.

A parameter estimation network predicts the synth settings from the target
audio. The search is initialised at that estimate and not at a random point.

Why: every search so far is a cold start. It has no prior knowledge of the
target, and where it starts often decides where it ends. A run that starts
in the basin of a wrong local minimum stays there. That is the seed
dependence in the five seed table above. A warm start replaces the random
initialisation with an informed one. The network gives a coarse estimate in
one forward pass, the iterative search refines it.

Based on: SpiegeLib (Shier, Tzanetakis and McNally 2020) and Shier's thesis
(2021), which the feedback on our progress report pointed us to. There a
network predicts the settings of a VST FM synth and a multi objective
genetic algorithm (NSGA-III) is warm started with the prediction. In the
thesis this hybrid reaches about the same audio error as the plain genetic
algorithm in about 40 % of the time. We apply the idea to our own best
search.

Method:

- Estimator (`warmstart.py`). Input: log mel spectrogram of the sound (64
  bands, 32 frames). Output: the 10 settings in 0..1. A small convolutional
  network, four convolution layers and two dense layers, about 590 000
  weights. Trained supervised on 60000 sounds that our own synth renders
  from random settings, 30 epochs, with a parameter loss (mean absolute
  error of the settings). No external data set is needed.
- CMA-ES, warm start. The mean is initialised at the estimate with a step
  size of 0.1. The cold start uses the middle of the range and 0.25.
- Gradient, warm start. The restarts are initialised at the estimate and at
  7 perturbed copies of it. In the thesis the synth is a black box, so this
  one is only possible with a differentiable synth.
- Budget. The estimate counts as one render. The 62000 renders for training
  are spent once and amortised over all targets, they are not counted per
  search, as in the thesis.
- Baselines: CMA-ES and genetic then CMA-ES from a cold start. 8 own targets
  and 8 recorded notes, five seeds each, 10000 renders. The best loss so far
  is also noted after 500, 1000, 2000 and 5000 renders.
- One more score for a finished match: the log spectral distance in dB, with
  the same floor at -60 dB. The thesis reports it. No search of ours
  optimises it, so it is an independent check.
- Domain. Our own targets are not in the training set (other seeds), but
  they are drawn from the same distribution. The recorded notes are out of
  distribution for the network, it was never trained on a recording.

In the viewer every target has four more rows after the run: the network
estimate (to see and hear where a warm start began), CMA-ES, CMA-ES with
warm start and gradient with warm start. `viewer/theory.html` has the method
with its formula.

### Results

From one run of `run_warm.command` on the Mac, 3 to 4 December 2026. The
tables are printed by `python compare_warm.py table`.

The estimator on 2000 sounds it was not trained on: mean setting error
0.051, pitch off by 0.68 semitones (median), within half a semitone for 39 %
and within two for 85 %. The sound of the estimate scores a multi scale loss
of 8.29 (median). Random settings score 20.37.

Our own 8 targets, multi scale loss, five seeds each. Median loss after this
many renders, over all 40 runs:

| search | 500 | 1000 | 2000 | 5000 | 10000 |
| --- | --- | --- | --- | --- | --- |
| network estimate alone, no search | 6.53 after 1 render | | | | |
| CMA-ES, cold start | 7.48 | 6.08 | 3.95 | 0.35 | 0.21 |
| genetic then CMA-ES, cold start | - | - | - | - | 0.25 |
| CMA-ES, warm start | 4.44 | 3.11 | 1.11 | 0.06 | 0.02 |
| gradient, warm start | 3.64 | 3.14 | 1.96 | 1.30 | 1.00 |

Genetic then CMA-ES plans its two parts by the full budget, so only its end
point can be compared.

The end of the runs (10000 renders):

| search | runs | below 0.1 | below 0.5 | above 1 | pitch within half a semitone | mean setting error | log spectral distance, median | best to worst seed, median over the targets |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| network estimate alone, no search | 8 | 0 | 0 | 8 | 3 | 0.040 | 3.1 dB | - |
| CMA-ES, cold start | 40 | 15 | 25 | 15 | 35 | 0.072 | 0.1 dB | 0.39 |
| genetic then CMA-ES, cold start | 40 | 14 | 26 | 14 | 39 | 0.060 | 0.2 dB | 1.40 |
| CMA-ES, warm start | 40 | 29 | 33 | 6 | 40 | 0.017 | 0.0 dB | 0.16 |
| gradient, warm start | 40 | 0 | 1 | 18 | 40 | 0.043 | 0.4 dB | 0.63 |

- On our own targets CMA-ES with a warm start is the best search we have. 29
  of 40 runs end below 0.1, against 15 and 14 for the two cold starts. 6 runs
  end above 1, against 15 and 14.
- It needs fewer renders. Its median after 5000 renders (0.06) is lower than
  that of the cold start after 10000 (0.21).
- The seed matters less. Best to worst seed is 0.16 (median over the
  targets), against 0.39 and 1.40.
- t04 and t05 end above 2 in all five cold CMA-ES runs. With the warm start
  all ten runs on them end at about 0.01 or below.
- It does not solve everything. t06 ends at about 2.0 on all five seeds, and
  one run on t01 ends at 4.11, higher than any cold run on that target.
- The estimate alone is not a match (median loss 6.53). Its settings are
  close (0.040) but its pitch is within half a semitone on 3 of 8 only. The
  search after it is needed.
- The gradient method does not profit. From the estimate it never ends below
  0.1. It keeps the pitch (40 of 40) but stays at a median of 1.00.
- Genetic then CMA-ES repeats the five seed table above run for run (same
  seeds, same computer).

The 8 recorded notes, floor loss, five seeds each:

| search | 500 | 1000 | 2000 | 5000 | 10000 |
| --- | --- | --- | --- | --- | --- |
| network estimate alone, no search | 6.38 after 1 render | | | | |
| CMA-ES, cold start | 4.64 | 4.10 | 3.05 | 2.88 | 2.88 |
| genetic then CMA-ES, cold start | - | - | - | - | 3.03 |
| CMA-ES, warm start | 3.93 | 3.51 | 3.17 | 3.07 | 3.07 |
| gradient, warm start | 3.69 | 3.58 | 3.14 | 3.06 | 3.03 |

| search | runs | in tune (within 10 cents) | harmonics off, median | loudness off, median | log spectral distance, median |
| --- | --- | --- | --- | --- | --- |
| network estimate alone, no search | 8 | 0 | 13.3 dB | 1.8 dB | 5.8 dB |
| CMA-ES, cold start | 40 | 40 | 6.0 dB | 0.7 dB | 2.4 dB |
| genetic then CMA-ES, cold start | 40 | 39 | 6.0 dB | 0.8 dB | 3.1 dB |
| CMA-ES, warm start | 40 | 40 | 6.5 dB | 0.8 dB | 2.8 dB |
| gradient, warm start | 40 | 35 | 6.1 dB | 0.8 dB | 3.0 dB |

- On recordings the warm start gives no gain. It is ahead for the first 1000
  renders and behind at the end (3.07 against 2.88).
- The three CMA-ES searches end within 0.3 of each other on every note. So
  on recordings the synth is the limit and not the start of the search.
- The estimator has never heard a recording. Its estimate is in tune on 0 of
  8 notes.
- The run took 22 hours on the Mac and not the two hours we planned. For
  most of the night single runs took hours, so the Mac was most likely
  asleep. The numbers do not depend on that.

A second network is in the code as an option (`python warmstart.py sound`).
It is fine tuned with a spectral loss: its estimate is rendered by the synth
and compared with the target, and the gradient goes back through the synth.
In a small test on another computer (20000 training sounds) it did not beat
the first network. With the spectral loss on all settings the predicted
pitch drifted (median 1.4 semitones off before, 3.7 to 5.3 after 200 steps).
With the true pitch used for the render the pitch held better (1.7), but the
sound of the estimate did not improve. It is not part of the standard run.

## Sixth experiment: the target sounds of the SpiegeLib paper

`python compare_paper.py`. It is the last step of `run_warm.command`.

How do our searches do on sounds that other people have matched before?
Shier, Tzanetakis and McNally (2020) put the data of their FM sound match
experiment online (https://doi.org/10.5281/zenodo.3722784, CC BY 4.0): 25
target sounds from the Dexed synth, the matches of their six methods as
audio (MLP, LSTM, LSTM++, CNN, a genetic algorithm, NSGA-III), and their
scores. The script downloads it once (33 MB) into `sounds/paper/`.

- Their measure. They score a match with the mean absolute error of 20
  MFCCs (librosa, 44.1 kHz). `mfcc()` in `paper_search.py` is that measure
  written out. As a check the script first recomputes their 150 published
  scores from their audio. They come out the same (difference 0.0000).
- Our searches run on their 25 targets: CMA-ES, genetic then CMA-ES, CMA-ES
  with warm start, and the network estimate alone. 10000 renders, floor
  loss, one seed. The targets are resampled to 16 kHz and brought to the
  peak level of our synth for the search. The match is scaled back and
  resampled to 44.1 kHz for the score.
- Every match, theirs and ours, gets their measure and our measures (floor
  loss, log spectral distance, pitch, harmonics).

What is not equal, so the table needs care:

- Their sounds come from Dexed, and their methods search Dexed. A perfect
  match exists for them. For our synth these sounds are like recordings.
- Dexed builds its sound from sine waves (FM). Our oscillator is a saw and
  square mix. A plain sine tone, which several of the 25 targets are close
  to, is outside of what our synth can make.
- Their audio is 44.1 kHz, ours is 16 kHz, so our matches have nothing above
  8 kHz. Their measure is therefore given twice: as published, and with
  everything above 8 kHz removed from all sounds, theirs too.
- Their note is held for the whole second. Ours is released after 0.7 s.

So this table compares synth plus search, not the search alone. A fair test
of the searches needs the same synth on both sides. The seventh experiment
below builds that, in both directions.

In the viewer the 25 targets are a fourth group. Under each target are the
six matches of the paper and ours, to see and hear side by side.

### Results

From the same run on the Mac, 4 December 2026 (`python compare_paper.py
table`). 25 targets, 10000 renders for our searches, one seed.

| method | MFCC error, mean (their measure) | MFCC error, median | MFCC error with everything above 8 kHz removed, mean | floor loss, median (our measure) | log spectral distance, median | in tune (within 10 cents) | harmonics off, median |
| --- | --- | --- | --- | --- | --- | --- | --- |
| theirs: MLP | 8.93 | 8.55 | 8.59 | 6.76 | 5.6 dB | 9 of 25 | 20.3 dB |
| theirs: LSTM | 5.61 | 6.12 | 5.17 | 6.68 | 2.9 dB | 11 of 25 | 2.4 dB |
| theirs: LSTM++ | 6.50 | 4.91 | 6.03 | 8.43 | 6.4 dB | 8 of 25 | 1.7 dB |
| theirs: CNN | 8.12 | 7.88 | 7.72 | 8.15 | 5.3 dB | 8 of 25 | 3.7 dB |
| theirs: genetic algorithm | 3.27 | 2.25 | 3.10 | 3.26 | 1.6 dB | 16 of 25 | 0.2 dB |
| theirs: NSGA-III | 0.89 | 0.82 | 0.83 | 0.44 | 0.3 dB | 25 of 25 | 0.0 dB |
| ours: network estimate alone, no search | 25.80 | 25.19 | 25.34 | 17.15 | 10.4 dB | 0 of 25 | 23.6 dB |
| ours: CMA-ES, cold start | 14.73 | 14.12 | 15.04 | 7.19 | 4.5 dB | 14 of 25 | 12.4 dB |
| ours: genetic then CMA-ES, cold start | 15.36 | 17.08 | 15.40 | 7.06 | 3.7 dB | 14 of 25 | 12.1 dB |
| ours: CMA-ES, warm start | 14.32 | 16.45 | 14.34 | 7.15 | 5.0 dB | 11 of 25 | 13.3 dB |

- By their measure all six of their methods are ahead of us. Our best search
  for a target beats their MLP on 1 of 25 targets, their LSTM on 1, their
  LSTM++ on 2, their CNN on 3, and their two genetic searches on none.
- By our floor loss we are level with their four networks (7.06 to 7.19
  against 6.68 to 8.43) and behind their two genetic searches. Our best
  search for a target beats their networks on 11 to 14 of 25 targets, their
  genetic algorithm on 5, NSGA-III on none.
- The band above 8 kHz is not the reason. With it removed from all sounds
  the numbers hardly move.
- The synth is the reason. Our matches have the harmonics 12 to 13 dB off,
  their two genetic searches 0.0 to 0.2 dB. On 11 of the 25 targets our best
  match (lowest floor loss) is not in tune, and on 5 of those it is more
  than 600 cents away. On the recorded notes our CMA-ES searches were in
  tune in 119 of 120 runs.
- Where the target suits our synth we get close by our measures: on 8 of the
  25 targets our best match has a floor loss under 4, is in tune and has the
  harmonics 5 to 8 dB off. Their MFCC error is still 6.6 to 14.1 there.
- The warm start gives no gain here either (14.32 against 14.73 mean, and a
  worse median). The estimator has never heard these sounds.
- NSGA-III against their own genetic algorithm is the comparison that is
  about the search: same synth, 0.89 against 3.27. NSGA-III judges a
  candidate by three measures at once.
- A note on their data: in `evaluation_stats.json` the labels mean and
  median are the other way round. Its "mean" is the median of the 25 scores
  in `evaluation_scores.json` and its "median" is their mean. The table
  above is computed from the 25 scores.

## Seventh experiment: the same synth on both sides

`run_paper.command` runs all of it. The results are at the end of this section.

The sixth experiment compares our synth plus our search with their synth
plus their search. Two things are mixed there. This experiment separates
them, in both directions:

1. Our searches on a synth like theirs. `synth_fm.py` is a second synth,
   built like the Dexed set up of the paper. Our searches run on it
   unchanged, on their 25 targets.
2. Their methods on our sounds. Their six methods are rebuilt from their
   source and run on our own synth, on our 8 targets and the 8 recorded
   notes. They also run on the FM synth, where the published numbers are
   there to check the rebuild against.

### The second synth (`synth_fm.py`)

In the paper Dexed is set up as a two operator FM synth: one sine wave (the
carrier) at a fixed note, and a second sine wave (the modulator) that bends
its phase. 9 settings are left free. 4 of them belong to parts of the
envelope that never play in a held note of one second, so 5 change the
sound: the frequency ratio of the modulator, two levels and two rates of its
envelope. `synth_fm.py` has these 5.

Dexed is open source, so the synth follows its code and not a text book FM
formula: the same sine and exponent tables of whole numbers, the same
envelope steps, the same 64 sample blocks, the same filter that removes very
low frequencies at the end. The sound comes out at 44.1 kHz, like their
files. Whole number tables have no slope, so the gradient search gets the
slope of a smooth copy of the same synth (a straight through estimator). The
sound it is judged on is the exact one.

How close it is: with hand set values it reaches an MFCC error of 0.40 to
0.64 against three of their target files, where their own NSGA-III reaches
0.04 to 0.52 on the same three. The very quiet extra tones in their files
(72 dB under the peak) are there at the same frequencies. Not copied: a
short wait at the start of some envelope stages, and what is left in the
filter from the sound Dexed rendered before.

`SYNTH=fm` in front of a command picks this synth: `SYNTH=fm python
warmstart.py` trains a network for it (`warm_fm/`), `SYNTH=fm python
compare_paper.py` runs the comparison (`runs/compare_paper_fm.json`).

### Their six methods, rebuilt

Their library pins old versions of scipy and numba and needs TensorFlow, so
it does not install next to ours. Both files below follow its source
(spiegelib 0.0.4) and the notebooks of their experiment
(github.com/spiegelib/vst-fm-sound-match).

- `paper_search.py`: the genetic algorithm and NSGA-III. Like theirs they
  are built on the package DEAP, with the same operators and numbers: 300
  candidates, 100 generations. The genetic algorithm follows one measure,
  the error of 13 MFCCs. NSGA-III follows three at once: that error, the
  error of 22 spectral numbers (centroid, bandwidth, flatness, rolloff,
  contrast), and the error of the magnitude spectrum of the whole sound.
  Their features come from librosa at 44.1 kHz. Here they are written out in
  numpy and checked against librosa (largest difference 0.0004).
- `paper_nets.py`: the four networks, in PyTorch, layer for layer, with the
  start values Keras gives the weights. Trained as in their notebooks: 50000
  sounds from random settings, 10000 to test, Adam, at most 100 rounds,
  stopped when the test error has not improved for 10 rounds.

What is different from the paper: the networks predict the settings of our
synths (10 or 5), not 9 settings of Dexed. And the sounds of our own synth
are 16 kHz, so they are resampled to 44.1 kHz for their features.

Renders. Their searches run 100 generations, which is 20000 renders for the
genetic algorithm and 23000 for NSGA-III. Ours get 10000. So every run of
their searches gives two rows: what it would give back if stopped at 10000
renders, and the end of its own 100 generations.

The other way round too: our CMA-ES from a cold start, with a warm start,
and in two stages with a warm start (see below) also run with 25000 renders,
a little more than their NSGA-III uses.

Both measures. Their searches minimise MFCC errors, ours minimise the multi
scale loss. A table with only one of the two measures favours one side. So
every table here has both.

### Mixing the parts

Their searches and ours differ in two things at once: the search, and what
it minimises. These combinations test which part matters (the last block of
`paper_search.py`):

- CMA-ES with their objective: our CMA-ES, told to minimise the error of 13
  MFCCs like their genetic algorithm. From a cold and from a warm start.
- CMA-ES in two stages: their objective for the first half of the renders,
  then our loss from where that ended. The thought behind it: the MFCC error
  is smooth and leads into the right region, our loss is sharp and finds the
  exact point there. From a cold and from a warm start.
- NSGA-III with a warm start: their NSGA-III, with the first population
  placed around the estimate of our network. This is our own reading of the
  hybrid idea of Shier's thesis (2021). The eighth experiment rebuilds the
  hybrid as the thesis describes it.

### What every method costs

Both compare scripts end with a cost table. Per target: renders and seconds
of one run. Once: the renders and minutes for training the network a method
needs. The training is paid once and then used for every target.

### Results

**Their 25 targets on the FM synth.** MFCC error is the measure of the
paper. The floor loss is our measure. In tune means within 10 cents.

| method | MFCC error, mean | median | floor loss, median | in tune |
| --- | --- | --- | --- | --- |
| theirs, as published: MLP | 8.93 | 8.55 | 6.76 | 9 of 25 |
| theirs, as published: LSTM | 5.61 | 6.12 | 6.68 | 11 of 25 |
| theirs, as published: LSTM++ | 6.50 | 4.91 | 8.43 | 8 of 25 |
| theirs, as published: CNN | 8.12 | 7.88 | 8.15 | 8 of 25 |
| theirs, as published: genetic algorithm | 3.27 | 2.25 | 3.26 | 16 of 25 |
| theirs, as published: NSGA-III | 0.89 | 0.82 | 0.44 | 25 of 25 |
| theirs rebuilt: MLP | 10.39 | 9.02 | 8.58 | 8 of 25 |
| theirs rebuilt: LSTM | 7.34 | 5.97 | 6.51 | 11 of 25 |
| theirs rebuilt: LSTM++ | 7.70 | 6.87 | 6.10 | 10 of 25 |
| theirs rebuilt: CNN | 10.58 | 8.17 | 7.43 | 7 of 25 |
| theirs rebuilt: genetic algorithm, their 100 generations | 4.97 | 4.63 | 4.48 | 11 of 25 |
| theirs rebuilt: NSGA-III, stopped at 10000 renders | 1.13 | 1.24 | 0.59 | 24 of 25 |
| theirs rebuilt: NSGA-III, their 100 generations | 0.58 | 0.44 | 0.26 | 25 of 25 |
| ours: network estimate alone | 5.19 | 4.32 | 5.11 | 13 of 25 |
| ours: CMA-ES, cold start | 1.04 | 0.30 | 0.15 | 25 of 25 |
| ours: CMA-ES, warm start | 0.25 | 0.15 | 0.06 | 25 of 25 |
| ours: gradient, cold start | 5.81 | 2.86 | 2.58 | 20 of 25 |
| ours: gradient, warm start | 0.98 | 0.71 | 0.36 | 24 of 25 |
| mix: CMA-ES with their objective, cold start | 1.48 | 0.33 | 0.18 | 23 of 25 |
| mix: CMA-ES with their objective, warm start | 0.45 | 0.24 | 0.10 | 24 of 25 |
| mix: CMA-ES, their objective then our loss, cold start | 1.02 | 0.15 | 0.08 | 25 of 25 |
| mix: CMA-ES, their objective then our loss, warm start | 0.28 | 0.06 | 0.07 | 25 of 25 |
| mix: NSGA-III, warm start, their 100 generations | 0.49 | 0.36 | 0.18 | 25 of 25 |

What it shows:

- The rebuild is close to the published numbers but not the same. The
  methods come out in the same order. The rebuilt networks and the rebuilt
  genetic algorithm are 1 to 2.5 worse than published, the rebuilt NSGA-III
  is better (0.58 against 0.89).
  The synth is a copy, not Dexed.
- Three steps for their best method against ours: 0.89 as published, 0.58
  when only the synth changes, 0.25 when only the method changes.
- CMA-ES with a warm start, with 10000 renders, is ahead of their NSGA-III
  with 23000. Stopped at 10000 renders their NSGA-III is at 1.13.
- The warm start is what makes the difference: 1.04 cold, 0.25 warm.
- 25000 renders give the same result as 10000 for our searches.

**Their 25 targets on our own synth.** Every method ends between 14 and 16
(ours 14.3 to 15.4, their NSGA-III rebuilt 14.2). No search gets a Dexed
sound out of our synth. So the gap in the sixth experiment came from the
synth, not from the search.

**Their methods on our sounds, on our own synth.** 40 runs each (8 sounds,
five seeds).

| method | renders | own targets: loss, median | pitch right | recorded notes: loss, median | in tune |
| --- | --- | --- | --- | --- | --- |
| paper: genetic algorithm, their 100 generations | 20000 | 8.62 | 8 of 40 | 6.93 | 0 of 40 |
| paper: NSGA-III, stopped at our renders | 10000 | 5.95 | 24 of 40 | 6.54 | 8 of 40 |
| paper: NSGA-III, their 100 generations | 23000 | 2.39 | 32 of 40 | 5.90 | 10 of 40 |
| ours: CMA-ES, cold start | 10000 | 0.21 | 35 of 40 | 2.88 | 40 of 40 |
| ours: CMA-ES, warm start | 10000 | 0.017 | 40 of 40 | 3.07 | 40 of 40 |
| mix: CMA-ES with their objective, cold start | 10000 | 6.52 | 17 of 40 | 6.40 | 0 of 40 |
| mix: CMA-ES with their objective, warm start | 10000 | 2.48 | 27 of 40 | 6.82 | 0 of 40 |
| mix: CMA-ES, their objective then our loss, warm start | 10000 | 0.11 | 39 of 40 | 2.81 | 37 of 40 |
| mix: NSGA-III, warm start, their 100 generations | 23000 | 0.47 | 40 of 40 | 5.90 | 4 of 40 |

What it shows:

- What a search minimises matters more than which search it is. Our CMA-ES
  with their MFCC objective is as far off as their searches, and out of
  tune on every recorded note. The MFCC error does not hold the pitch.
- Two stages (their objective first, then our loss) give no clear gain over
  our loss alone.
- On recorded notes the warm start does not help. All our CMA-ES runs end
  near 3 and in tune. The network was trained on sounds of the synth only.

**The networks alone**, error of the settings on 2000 sounds they have not
seen (0 is exact, 0.33 is guessing):

| network | own synth | FM synth |
| --- | --- | --- |
| paper: MLP | 0.111 | 0.130 |
| paper: LSTM | 0.085 | 0.102 |
| paper: LSTM++ | 0.083 | 0.106 |
| paper: CNN | 0.075 | 0.129 |
| ours | 0.051 | 0.099 |

**Costs.** One run on one cpu core. Training is paid once for all targets.

| method | renders per target | seconds per target, own synth | FM synth |
| --- | --- | --- | --- |
| ours: CMA-ES, 10000 renders | 10000 | 79 | 72 |
| ours: CMA-ES, 25000 renders | 25000 | 188 | - |
| paper: genetic algorithm | 20000 | 123 | 88 |
| paper: NSGA-III | 23000 | 204 | 174 |

| network | renders for training | minutes of training, own synth | FM synth |
| --- | --- | --- | --- |
| ours | 62000 | 28 | 24 |
| paper: MLP | 60000 | 0.5 | 0.3 |
| paper: LSTM | 60000 | 24 | 34 |
| paper: LSTM++ | 60000 | 26 | 28 |
| paper: CNN | 60000 | 250 | 161 |

Rendering the training sounds takes 1 to 2 minutes on 8 cores. Three
numbers in the cost tables that the scripts print are wrong, and the tables
here correct them:

- The CNN on our own synth shows 954 minutes. The Mac slept for 12 hours
  inside one round. 28 rounds of 9 minutes are 250 minutes.
- The seconds of the first four searches on our own synth (CMA-ES cold and
  warm, genetic then CMA-ES, gradient) are from the first runs, where one
  task ran several searches and the Mac slept in between. The 79 seconds
  above are from the runs with restarts, which use the same 10000 renders.
- The rendering time of our first network was not logged.

## Eighth experiment: the warm start of the thesis against ours

`run_thesis.command` runs it. The results are at the end of this section.

The warm start is the idea of Shier's thesis (2021, chapter 5). Its hybrid,
the warm start NSGA (WS-NSGA), lets a network predict the settings and starts
a short NSGA-III from there: the first 100 candidates are the prediction, 49
mutated copies of it and 50 random ones, and the search runs 10 generations.
In the thesis it reaches the error of the plain NSGA-III (100 candidates, 25
generations) in 40 % of the time: MFCC error 1.3 against 1.4, on 250 sounds
of Dexed with 7 free settings.

Our seventh experiment does not answer how our warm start compares with
that one, for two reasons. The thesis works with far fewer renders (about
850 for the WS-NSGA and 2000 for its NSGA-III, we used 10000 and their
searches 23000). And the NSGA-III with a warm start that we ran there was
our own reading of the idea, not the WS-NSGA as the thesis describes it.

So this experiment follows the thesis:

- `run_thesis_nsga` and `run_thesis_ws_nsga` in `paper_search.py` are its two
  searches, with its numbers. The code of the WS-NSGA is not public, so it
  is rebuilt from the text. The thesis does not say how the 49 copies are
  mutated. Here it is one pass of the mutation of the search itself.
- The test is the test of the thesis: 250 sounds made by the synth itself
  from random settings, so an exact match exists. Scored with the MFCC
  error and the error of the settings.
- Our CMA-ES gets the same numbers of renders, 850 and 2000, from a cold
  and from a warm start.
- The WS-NSGA runs twice: started from the LSTM++ of the paper, which is
  the kind of network the thesis uses, and started from our estimator. That
  separates the network from the search.
- For reference, our CMA-ES with 10000 renders and the NSGA-III of the
  paper with its 23000 run on the same 250 sounds.
- On real sounds too. `compare_warm.py` runs the two searches of the thesis
  and our CMA-ES with 850 and 2000 renders on our own synth: our 8 targets
  and the 8 recorded notes, five seeds each. The thesis itself has no test
  on recorded sounds.

What is not the same as in the thesis: the synth (Dexed with 7 settings
there, our FM synth with 5 here) and the network (its LSTM++ has 7 highway
layers and was trained on 80000 sounds, ours is the one of the paper). So
the numbers of the thesis are printed next to ours for reference, and the
comparison that counts is the one inside our table, where everything runs
on the same synth and the same sounds.

### Results

The thesis, as published (Dexed with 7 settings, 250 sounds, for reference):

| method | MFCC error, mean | spread | setting error, mean | time per sound |
| --- | --- | --- | --- | --- |
| MFCC-LSTM++ alone | 4.1 | 3.9 | 0.148 | 0.07 s |
| genetic algorithm | 4.0 | 3.0 | 0.240 | 41 s |
| NSGA-III (100 candidates, 25 generations) | 1.4 | 2.5 | 0.212 | 75 s |
| WS-NSGA (10 generations) | 1.3 | 1.8 | 0.151 | 30 s |

Our FM synth, 250 sounds made by the synth from random settings. Better: on
how many sounds the MFCC error is lower than that of the NSGA-III of the
thesis.

| method | renders | seconds | MFCC error, mean | spread | median | setting error, mean | better |
| --- | --- | --- | --- | --- | --- | --- | --- |
| our estimator alone | 1 | 0.0 | 4.81 | 3.72 | 3.98 | 0.102 | 34 of 250 |
| LSTM++ of the paper alone | 1 | 0.0 | 6.89 | 4.43 | 6.35 | 0.112 | 9 of 250 |
| thesis: NSGA-III (100 candidates, 25 generations) | 1975 | 15.2 | 2.56 | 2.02 | 2.15 | 0.159 | - |
| thesis: WS-NSGA from the LSTM++ (10 generations) | 851 | 6.5 | 2.83 | 1.86 | 2.40 | 0.112 | 89 of 250 |
| thesis: WS-NSGA from our estimator (10 generations) | 848 | 6.4 | 2.32 | 1.66 | 1.94 | 0.102 | 138 of 250 |
| ours: CMA-ES, warm start, 850 renders | 833 | 6.0 | 1.60 | 1.63 | 1.27 | 0.105 | 205 of 250 |
| ours: CMA-ES, cold start, 850 renders | 832 | 6.0 | 4.63 | 4.48 | 3.03 | 0.194 | 68 of 250 |
| ours: CMA-ES, warm start, 2000 renders | 1985 | 14.6 | 0.32 | 1.09 | 0.01 | 0.100 | 242 of 250 |
| ours: CMA-ES, cold start, 2000 renders | 1984 | 13.9 | 1.81 | 3.69 | 0.33 | 0.173 | 204 of 250 |
| ours: CMA-ES, warm start, 10000 renders | 9985 | 91.9 | 0.21 | 0.91 | 0.00 | 0.097 | 242 of 250 |
| paper: NSGA-III (300 candidates, 100 generations) | 22799 | 182.0 | 0.57 | 0.61 | 0.36 | 0.121 | 249 of 250 |

The same searches on our own synth, 40 runs each:

| method | renders | own targets: loss, median | recorded notes: loss, median | in tune |
| --- | --- | --- | --- | --- |
| thesis: NSGA-III | 2000 | 8.89 | 6.23 | 4 of 40 |
| thesis: WS-NSGA from the LSTM++ | 850 | 7.04 | 6.90 | 1 of 40 |
| thesis: WS-NSGA from our estimator | 850 | 5.52 | 6.19 | 1 of 40 |
| ours: CMA-ES, warm start, 850 renders | 850 | 3.53 | 3.60 | 32 of 40 |
| ours: CMA-ES, cold start, 850 renders | 850 | 7.25 | 4.12 | 21 of 40 |
| ours: CMA-ES, warm start, 2000 renders | 2000 | 1.11 | 3.17 | 40 of 40 |
| ours: CMA-ES, cold start, 2000 renders | 2000 | 3.95 | 3.05 | 40 of 40 |

What it shows:

- The claim of the thesis does not show up in our rebuild. There the WS-NSGA
  reaches the error of the NSGA-III in 40 % of the time (1.3 against 1.4).
  Here it uses 43 % of the renders and ends a little behind (2.83 against
  2.56). With our estimator as the start it is ahead (2.32).
- With the same 850 renders our warm started CMA-ES is at 1.60, and better
  than the NSGA-III of the thesis on 205 of 250 sounds. With the same 2000
  renders it is at 0.32.
- Both parts count. The better network moves the WS-NSGA from 2.83 to 2.32.
  The other search moves it from 2.32 to 1.60.
- With few renders the warm start decides: 4.63 cold against 1.60 warm at
  850 renders.
- On recorded notes the searches of the thesis are out of tune on almost
  every note. Ours is in tune on 32 of 40 after 850 renders and on 40 of 40
  after 2000.

## Ninth experiment: restarts, and their measure with a floor

`run_restarts.command` runs it. The results are at the end of this section.

Two things the eighth experiment left open.

### The sounds we still miss

On 8 of the 250 sounds of the eighth experiment our CMA-ES with a warm
start, with 10000 renders, was not better than the short NSGA-III of the
thesis with 2000. The saved runs show why. CMA-ES converges early: after a
few thousand renders all its candidates lie on one point. If that point is a
wrong dip, the rest of the renders changes nothing. That is also why 25000
renders gave the same result as 10000. Two kinds of misses:

- The estimate is right next to the true settings, but the dip there is so
  narrow (mostly in the frequency ratio) that the first step size of 0.1
  steps over it. The search wanders off, and its best candidate stays the
  estimate itself.
- The estimate is wrong, and the search converges in the dip next to it.

`run_warm_cmaes_restarts` in `search.py` ends a run when it has converged
and starts a new one, until the renders are used up:

1. from the estimate with step size 0.1, which is the search as before
2. from the estimate with step size 0.02, for the narrow dip
3. and on: from a random place with step size 0.25, for the wrong estimate

The best candidate of all runs is the answer. Up to the point where the
first run converges it is the same search as before, so it costs no extra
renders. Restarts are a standard part of CMA-ES (Auger and Hansen 2005).

It runs in all three compare scripts next to the search without restarts.

### The measure of the paper on recorded notes

On the recorded notes the MFCC error of the paper put all methods between
8.4 and 11.2, also the ones that are out of tune. The measure counts
everything down to 80 dB under the loudest point of the sound. In a
recording that is noise, and a synth has no noise, so every match is far off
there by the same amount. It is the effect that made us add a floor to our
own loss in the second experiment.

`compare_warm.py` now gives the measure three times: as published (80 dB),
and counting down to 60 dB and to 40 dB only. Nothing is searched again for
this, the saved matches are scored again.

### Results

**Restarts.** The search with a warm start, without and with restarts.

| test | measure | without | with restarts |
| --- | --- | --- | --- |
| 250 sounds of the thesis test, 2000 renders | MFCC error, mean | 0.32 | 0.32 |
| 250 sounds of the thesis test, 10000 renders | MFCC error, mean | 0.21 | 0.04 |
| the same | spread | 0.91 | 0.27 |
| the same | better than the NSGA-III of the thesis | 242 of 250 | 249 of 250 |
| 25 targets of the paper, FM synth, 10000 renders | MFCC error, mean | 0.25 | 0.23 |
| the same | median | 0.15 | 0.09 |
| our own targets, 10000 renders | loss, median | 0.017 | 0.017 |
| recorded notes, 10000 renders | loss, median | 3.07 | 2.99 |

- Restarts repair the misses. On the 250 sounds the mean error falls to a
  fifth, and one sound is left where the NSGA-III of the thesis is better.
- They need a long search. With 2000 renders the first run has not
  converged, so no restart happens.
- They cost nothing where the search was right already (our own targets).
- On recorded notes they change little. All runs converge to about the same
  loss, so the synth is the limit there, not the search.

**The measure of the paper on recorded notes.** MFCC error, median of 40
runs, counted down to 80 dB (as published), 60 dB and 40 dB under the
loudest point.

| method | in tune | 80 dB | 60 dB | 40 dB |
| --- | --- | --- | --- | --- |
| ours: CMA-ES, cold start | 40 of 40 | 8.06 | 5.65 | 2.49 |
| ours: CMA-ES, warm start | 40 of 40 | 9.93 | 6.33 | 2.87 |
| paper: genetic algorithm | 0 of 40 | 7.79 | 6.56 | 4.51 |
| paper: NSGA-III | 10 of 40 | 7.76 | 6.54 | 4.88 |
| thesis: NSGA-III | 4 of 40 | 9.28 | 8.29 | 5.99 |
| thesis: WS-NSGA from the LSTM++ | 1 of 40 | 10.67 | 9.10 | 6.78 |

As published, the measure does not separate the methods on recordings: the
searches that are out of tune score as well as ours or better. Counted down
to 40 dB only, it puts them in the order that the pitch check and our loss
give. A measure has to be chosen for the kind of sound it is used on.

## Not done yet

- The comparison with the paper and the thesis runs on `synth_fm.py`, our
  copy of their Dexed set up, not on Dexed itself.
- The WS-NSGA of the thesis is rebuilt from the text. How its 49 copies are
  mutated is our choice.
- The 25 targets of the paper have one seed per search.
- On recorded notes the synth is the limit. A first test outside this repo
  (two equaliser bands, an envelope on the filter, a curved decay and
  noise, 20 settings) lowered the loss by about a sixth on one seed. It is
  not part of the results.
- The seconds of the first searches on our own synth are not usable (see
  the costs in the seventh experiment).
- Only 8 notes and one seed per search on the recordings. That the gradient
  method keeps up there needs more notes and more seeds before we can claim it.
- No search reaches an exact match reliably on our own targets. With 10000
  renders it works on some targets.
- The newer losses from the papers (spectral optimal transport, scattering) are not tried.
- The floor at -60 dB is a choice in the middle of a range that works, it is not tuned.
- The pitch estimate fails on inharmonic FM sounds, and it can call an
  inharmonic match in tune when one partial sits on the note.
- Two seeds per search in the second experiment, five for genetic then CMA-ES
  on our own targets, one everywhere else. The ranking of the searches is not
  settled by that, and five seeds turned out too few for a number per target.
- The searches are compared at the same number of renders, not the same
  time. The gradient method takes about 2.5 times as long per render.
- Learning rate, mutation size and CMA-ES step size are fixed values that
  were not tuned. A better learning rate could change how the gradient
  method ranks.
- The pitch check accepts a pitch setting on a multiple of the note. It needs
  a check on the setting itself, or on the harmonics.
- Setting error counts settings that do not change the sound (the FM ratio
  when the FM depth is 0).
- The filter wraps around: it works on the spectrum of the whole second, so
  ringing from the end can show up at the start. Not measured.
- The note length is fixed at 0.7 s.
- No tests for the Python code, and no pinned versions in requirements.txt.
- The filter is static and the FM can alias at high pitch with high depth.
- The plain multi scale loss reacts strongly to tiny noise in quiet parts. A
  target that went through a 16 bit wav file scores 0.2 to 5.7 against its own
  true settings, where the exact target scores 0. For our own targets the
  server renders the target again from its settings. The recordings use the
  floor loss, which does not have this problem. Our own targets still use the
  plain loss.

## Viewer

The list on the left has three groups: the 8 targets from our own synth, the
8 recorded notes, and the 6 sounds that do not suit our synth. Click a target
to open it, the matches that the searches found are listed under it. Click a
match and it is shown under its target. A row can also be dragged onto plot A
or B.

- A (blue) is the target, B (orange) is the match.
- `o` or the overlay button puts both spectrograms in one picture. Blue is
  energy only the target has, orange is energy only the match has, white is
  where they agree.
- The table on the right has the settings each search found. For our own
  targets it also has the true settings and the setting error. For a recorded
  note it has pitch off, harmonics off and loudness off. Red marks a setting
  more than 0.15 off, a pitch more than 50 cents off, or harmonics more than
  10 dB off.
- The number next to a match in the list is the setting error for our own
  targets and the floor loss for recordings.
- Matches for recordings are saved at the loudness of the recording, so both
  can be compared by ear.
- The small plot at the bottom right is the spectrum at the cursor, target and
  match as two lines.
- The buttons at the top right start a new search on the open target. "renders
  per search" sets the budget (2000 to 20000). "run all" runs every search one
  after the other. The match, the table and the loss curve update while a
  search runs. Every new run uses a new random seed, so it will not land on
  the saved result.
- A search that runs to the end is saved into `runs/` and shows up as "new ..."
  under its target, also after a reload. A search that is stopped is not saved.
- Both small plots on the right can be popped out into a bigger window. In the
  big loss plot every search can be switched on and off.
- Drag on a plot to zoom, double click to zoom out. Space and `b` play A and B.

The spectrogram uses one FFT per pixel column (Hann window, zero padded to
4096), so it stays sharp when zooming in. Zooming in further than about one
window length (64 ms at window 1024) shows nothing new, the picture turns into
flat stripes. `mean |A - B|` is computed on the plot pixels and is only for
looking, it is not one of our measures.
