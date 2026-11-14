# Synth Detective (prototype)

CSC 475/575 term project. Michael Berns, Janav, Abbay.

Give the system a target sound, and it searches for the synth settings that
recreate it. We compare a genetic algorithm with gradient descent through a
differentiable synth, and we compare similarity measures.

This repo is the working prototype, not the final repo.

## What is in here

    synth.py     the synth in PyTorch, 10 settings, all scaled to 0..1
    losses.py    4 similarity measures: multi scale spectral, log mel, MFCC, waveform
    search.py    genetic algorithm, gradient method (Adam with restarts),
                 the combined search, the gradient method with a pitch start,
                 and three versions of CMA-ES
    run.py       the experiment, writes runs/
    compare_methods.py   the four searches on 12 targets with 2 seeds, writes runs/compare.csv
    compare_budget.py    five searches at 2000 and at 10000 renders, writes runs/compare_budget.csv
    server.py    local server for the viewer, can also run one search live
    runs/        output of the last run: wav files and results.json
    viewer/      browser page to look at and listen to targets and matches
                 viewer/theory.html explains every method: idea, formula, paper

## How to run

    pip install torch numpy cma
    python run.py        # about 5 minutes on a laptop cpu, only needed to redo the runs
    python server.py     # then open http://localhost:8000/viewer

Without the server the viewer still shows the saved runs: open
`viewer/index.html` and drop the `runs` folder on the page. The live search
needs the server.

## The synth

Oscillator (saw and square mix, 40 harmonics, with FM) into a lowpass filter
with resonance into an ADSR envelope. 16 kHz, mono, one second, note held for
0.7 s. Settings: pitch, wave mix, FM ratio, FM depth, cutoff, resonance,
attack, decay, sustain, release.

The filter does not move over time, so it is applied by multiplying the
spectrum of the whole sound with the filter curve. The envelope is built from
clamps. That keeps everything differentiable.

## The experiment

8 random targets rendered with our own synth, so the true settings are known.
Every search gets 2000 synth renders.

- Genetic algorithm: population 32, tournament selection, uniform crossover,
  gaussian mutation, the best one is always kept.
- Gradient method: Adam on the settings (through a sigmoid), 8 random restarts
  with 250 steps each, best restart wins.

Both use the multi scale spectral loss. The genetic algorithm is also run with
the other three measures.

## First results

One run, 8 targets, one seed per search. Too small to conclude anything yet.

| search | measure used | mean setting error (0..1) | pitch within half a semitone |
| --- | --- | --- | --- |
| genetic | multi scale | 0.125 | 6 of 8 |
| gradient | multi scale | 0.195 | 4 of 8 |
| genetic | log mel | 0.119 | 6 of 8 |
| genetic | MFCC | 0.160 | 3 of 8 |
| genetic | waveform | 0.353 | 3 of 8 |

Mean error per setting, multi scale loss:

| setting | genetic | gradient |
| --- | --- | --- |
| pitch | 0.006 | 0.094 |
| wave mix | 0.187 | 0.171 |
| FM ratio | 0.111 | 0.319 |
| FM depth | 0.071 | 0.243 |
| cutoff | 0.022 | 0.039 |
| resonance | 0.209 | 0.185 |
| attack | 0.154 | 0.251 |
| decay | 0.351 | 0.266 |
| sustain | 0.119 | 0.239 |
| release | 0.021 | 0.139 |

## What we see so far (open questions)

- The gradient method often stops at the wrong pitch. In t01 the target is
  373 Hz and it ends at 248 Hz. The loss curve goes flat early.
- Pitch, cutoff and release are found well by the genetic algorithm. Decay,
  resonance and wave mix are not, with either method.
- Some settings can not be recovered in principle. When FM depth is close to 0
  the FM ratio does not change the sound. When sustain is close to 1 the decay
  does not matter. Setting error punishes these cases even when the match
  sounds right.
- Neither method reaches a loss near 0 in 2000 renders, even though an exact
  match exists for every target.
- The waveform distance is a bad guide, as expected. Log mel does about as
  well as multi scale in this run.

## Second experiment: combined search and pitch start

`python compare_methods.py` (about 45 minutes on a laptop cpu). 12 targets,
2 seeds each, 2000 renders, multi scale loss. The combined search runs the
genetic algorithm for half the budget and then the gradient method from its 8
best candidates. The pitch start sets the pitch of every gradient restart to an
autocorrelation estimate of the target.

| search | mean loss | median loss | mean setting error | pitch within half a semitone |
| --- | --- | --- | --- | --- |
| genetic | 4.63 | 4.67 | 0.140 | 17 of 24 |
| gradient | 7.22 | 6.46 | 0.207 | 12 of 24 |
| gradient, pitch start | 6.25 | 5.41 | 0.189 | 13 of 24 |
| genetic then gradient | 3.64 | 3.64 | 0.135 | 19 of 24 |

- The combined search has a lower loss than the genetic algorithm alone in 21
  of 24 runs, and lower than the gradient method alone in 23 of 24.
- It does not repair a wrong pitch from the genetic stage (2 of 7 such runs).
- The pitch start works when the estimate is right (8 of 8 runs end at the
  right pitch). But the estimate is right for only 4 of 12 targets. FM with a
  ratio that is not a whole number makes the sound inharmonic.
- No run of any method gets below a loss of 1. An exact match would be 0.

Two checks on why no method gets to 0 (not in the repo as scripts, numbers from
one run each):

- Gradient method started 0.03 away from the true settings (8 starts, 250
  steps, 6 targets): the start loss is already 3.4 to 10.7, and it ends at
  0.65 to 4.9. So the loss rises very fast around the true settings, and the
  gradient method is slow even when it starts next to the answer.
- Four times the budget (8000 renders, 4 targets): combined search 0.95 to
  3.5, genetic algorithm 2.0 to 4.2. Better, but still not solved.

## Third experiment: can any search reach an exact match?

`python compare_budget.py` (about 45 minutes). 12 targets, one seed, multi
scale loss, 2000 and 10000 renders. CMA-ES is an evolutionary search that
adapts its step size and its search directions while it runs (Hansen and
Ostermeier 2001, used for synth matching by Bogdan 2026). We use the `cma`
package.

| search | median loss, 2000 | median loss, 10000 | pitch right, 10000 | loss below 0.5, 10000 |
| --- | --- | --- | --- | --- |
| genetic | 5.14 | 2.02 | 10 of 12 | 0 of 12 |
| genetic then gradient | 3.93 | 1.50 | 10 of 12 | 0 of 12 |
| CMA-ES | 4.70 | 3.31 | 8 of 12 | 4 of 12 |
| CMA-ES, 4 starts | 5.41 | 0.81 | 9 of 12 | 5 of 12 |
| genetic then CMA-ES | 3.50 | 0.60 | 11 of 12 | 5 of 12 |

- An exact match is possible. On t00, genetic then CMA-ES ends at a loss of
  0.04 with all 10 settings within 0.001 of the true values.
- It is not reliable. Genetic then CMA-ES is below a loss of 0.1 on 3 of 12
  targets. t09 ends an octave too low with every search.
- The searches with a fixed step size (genetic, gradient) never get below 0.5,
  even with 10000 renders. Our explanation, not proven yet: the loss rises very
  fast around the true settings, and a fixed step keeps jumping over the
  lowest point.
- CMA-ES alone can lock on to a wrong pitch. Starting it from the genetic
  result helps (pitch right in 11 of 12).
- A low loss does not mean the settings are right. On t01 the loss is 0.05 but
  one setting is 0.17 away from the true value. Different settings can give
  the same sound (see Hayes, Saitis and Fazekas, ISMIR 2025).
- With 2000 renders CMA-ES gives no advantage.
- The result depends a lot on the random seed. Genetic then CMA-ES on t00 with
  10 seeds and 10000 renders: one run ends at 0.04, four end near 0.53 and
  five between 0.87 and 0.94.
- It even depends on rounding. The saved t00 result (0.04, seed 0) was made
  with PyTorch on one thread. With the same seed on two threads, which is how
  the server runs, it ends at 0.92. The target then differs in the last digits
  and the search ends in another dip. So the saved t00 result can not be
  repeated from the page, and a single run says little.
- The 8 saved runs again with their own seeds under the server's conditions:
  median loss 0.64, against 0.27 for the saved ones. One target got better,
  five got worse, two stayed the same.
- On t00 all these runs agree on 9 of the 10 settings. Only the FM ratio
  differs (true 0.54, found 0.25 or 0.03). The FM depth of this target is
  close to 0, so the ratio hardly changes the sound.
- Tried and dropped: after CMA-ES, try every setting on its own over its
  whole range (64 values) and settle again. Lower loss in 6 of 14 runs, no
  gain or slightly worse in 8. Not a reliable fix.

The viewer has the 10000 render result of genetic then CMA-ES for the first 8
targets. `viewer/theory.html` has a page on what recent papers do differently.

## Not done yet

- Only synthetic targets. No real instrument sounds (NSynth) yet.
- No search reaches an exact match reliably. With 10000 renders it works on some targets.
- The newer losses from the papers (spectral optimal transport, scattering) are not tried.
- The pitch estimate fails on inharmonic FM sounds.
- Two seeds per search, so only a first look at the spread over repeated runs.
- The filter is static and the FM can alias at high pitch with high depth.
- The multi scale loss reacts strongly to tiny noise in quiet parts. A target
  that went through a 16 bit wav file scores 0.2 to 5.7 against its own true
  settings, where the exact target scores 0. For our own targets the server
  now renders the target again from its settings. For recorded sounds this
  has to be solved first, for example with a larger constant inside the log.

## Viewer

The list on the left has the 8 targets. Click a target to open it, the matches
that the searches found are listed under it. Click a match and it is shown
under its target. A row can also be dragged onto plot A or B.

- A (blue) is the target, B (orange) is the match.
- `o` or the overlay button puts both spectrograms in one picture. Blue is
  energy only the target has, orange is energy only the match has, white is
  where they agree.
- The table on the right has the true settings and the found settings.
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
looking, it is not one of our four measures.
