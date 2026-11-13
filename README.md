# Synth Detective (prototype)

CSC 475/575 term project. Michael Berns, Janav, Abbay.

Give the system a target sound, and it searches for the synth settings that
recreate it. We compare a genetic algorithm with gradient descent through a
differentiable synth, and we compare similarity measures.

This repo is the working prototype, not the final repo.

## What is in here

    synth.py     the synth in PyTorch, 10 settings, all scaled to 0..1
    losses.py    4 similarity measures: multi scale spectral, log mel, MFCC, waveform
    search.py    genetic algorithm and gradient method (Adam with restarts)
    run.py       the experiment, writes runs/
    server.py    local server for the viewer, can also run one search live
    runs/        output of the last run: wav files and results.json
    viewer/      browser page to look at and listen to targets and matches
                 viewer/theory.html explains every method: idea, formula, paper

## How to run

    pip install torch numpy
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

## Not done yet

- Only synthetic targets. No real instrument sounds (NSynth) yet.
- No combined search (genetic first, then gradient).
- One seed per search, so no spread over repeated runs.
- The filter is static and the FM can alias at high pitch with high depth.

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
- "genetic" and "gradient" at the top right start a new search on the open
  target. The match, the table and the loss curve update while it runs. Every
  live run uses a new random seed, so it will not land on the saved result.
- Drag on a plot to zoom, double click to zoom out. Space and `b` play A and B.

The spectrogram uses one FFT per pixel column (Hann window, zero padded to
4096), so it stays sharp when zooming in. Zooming in further than about one
window length (64 ms at window 1024) shows nothing new, the picture turns into
flat stripes. `mean |A - B|` is computed on the plot pixels and is only for
looking, it is not one of our four measures.
