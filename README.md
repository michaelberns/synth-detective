# Synth Detective (prototype)

CSC 475/575 term project. Michael Berns, Janav, Abbay.

Give the system a target sound, and it searches for the synth settings that
recreate it. We compare a genetic algorithm with gradient descent through a
differentiable synth, and we compare similarity measures.

This repo is the working prototype, not the final repo.

## What is in here

    synth.py     the synth in PyTorch, 10 settings, all scaled to 0..1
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

    pip install torch numpy cma
    python run.py -j 8   # only needed to redo the runs. -j 8 = 8 processes at once
    python server.py     # then open http://localhost:8000/viewer

On a Mac the two `.command` files do the same with a double click:
`run_everything.command` runs every experiment again from nothing and writes
a log per step into `runs/`, `start_viewer.command` starts the server and
opens the viewer. Every script takes `-j N`. The numbers do not depend on N.

Without the server the viewer still shows the saved runs: open
`viewer/index.html` and drop the `runs` folder on the page. The live search
needs the server.

The recorded sounds are in the repo. `python make_sounds.py` builds them again
(needs `pip install soundfile scipy` and downloads 350 MB once).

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

All of this is computed in 64 bit floats since 16 November 2026. Before that
the synth ran in 32 bit, and losses under about 0.5 were partly rounding noise
(see "32 bit against 64 bit" below). The 8 targets are the same as before.

One run per search and target. The numbers move a lot from run to run (see the
table after this one), so read them as a first look.

| search | measure used | median loss | mean setting error (0..1) | pitch within half a semitone |
| --- | --- | --- | --- | --- |
| genetic | multi scale | 2.16 | 0.070 | 7 of 8 |
| gradient | multi scale | 5.63 | 0.168 | 5 of 8 |
| genetic then gradient | multi scale | 1.40 | 0.092 | 7 of 8 |
| gradient, pitch start | multi scale | 5.03 | 0.151 | 6 of 8 |
| genetic then CMA-ES | multi scale | 0.19 | 0.055 | 8 of 8 |
| genetic | log mel | 3.78 | 0.084 | 6 of 8 |
| genetic | MFCC | 6.13 | 0.122 | 2 of 8 |
| genetic | waveform | 12.92 | 0.244 | 4 of 8 |

The loss column is always the multi scale loss of the final match, also for
the searches that were guided by another measure.

### Genetic then CMA-ES with five seeds per target

The 0.19 above is one seed per target. Four more seeds for each target, same
search, same 10000 renders, all in 64 bit. The first loss in each row is the
run from the table above. The numbers are in `runs/seed_spread.json`.

| target | loss of the five seeds | median | best | worst |
| --- | --- | --- | --- | --- |
| t00 soft low saw | 0.47, 0.053, 0.47, 0.47, 0.013 | 0.47 | 0.013 | 0.47 |
| t01 muffled high tone | 0.027, 2.28, 0.002, 0.042, 2.29 | 0.04 | 0.002 | 2.29 |
| t02 low FM growl | 0.33, 0.010, 0.001, 0.43, 0.29 | 0.29 | 0.001 | 0.43 |
| t03 hollow square lead | 0.22, 0.36, 0.18, 0.000, 0.15 | 0.18 | 0.000 | 0.36 |
| t04 bright FM pluck | 0.011, 0.17, 3.71, 0.099, 2.36 | 0.17 | 0.011 | 3.71 |
| t05 metallic mid tone | 3.91, 0.000, 5.12, 5.11, 5.18 | 5.11 | 0.000 | 5.18 |
| t06 dark low swell | 0.075, 0.003, 3.62, 3.00, 1.87 | 1.87 | 0.003 | 3.62 |
| t07 low FM drone | 0.17, 0.13, 0.19, 0.019, 0.021 | 0.13 | 0.019 | 0.19 |

- The median of all 40 runs is 0.18. The median of the 8 target medians is
  0.24. That is the number to quote for this search, not the best seed.
- The seed still decides a lot. 15 of 40 runs end below 0.1, 29 below 0.5 and
  11 above 1. On every target at least one seed gets close to the true
  settings, and on t05 only one of five does.
- The pitch is within half a semitone in 39 of 40 runs.

### 32 bit against 64 bit

- In 32 bit the sum of 40 harmonics and the fft leave rounding noise near
  -120 dB. The log part of the multi scale loss compares down to that level.
  So a match close to the true settings could not score below about 0.04, and
  some scored much higher. The saved match for t04 was stored as 0.57. The
  same settings score 0.04 in 64 bit.
- The 8 saved 32 bit matches of genetic then CMA-ES, scored again in 64 bit:
  median 0.11, against the 0.27 that was stored.
- In 32 bit the same seed ended at 0.04 on one cpu thread and at 0.92 on two.
  In 64 bit the number of threads still changes a loss in the 12th digit, and
  in a test with a small budget one gradient search of 30 ended somewhere
  else because of it. So every process now uses one thread, and more cores
  are used by running several targets at once (`-j N`). Then the same seed
  gives the same result on any number of cores. Between two computers or two
  PyTorch versions the numbers can still differ.
- 64 bit does not make the search more reliable. It makes the numbers
  repeatable and removes the floor under the low losses (the best runs now
  end below 0.001). The spread over seeds is as large as before.
- One search with 10000 renders in 64 bit takes about 90 s for genetic then
  CMA-ES and about 300 s for the gradient method on one cpu core.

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
| flute, C5 | 4.20 to 4.23 | genetic then CMA-ES | -1 c | 3.7 dB | 1.7 dB |
| reed instrument, D4 | 4.02 to 4.08 | genetic | +2 c | 3.5 dB | 1.0 dB |
| brass instrument, E4 | 6.39 to 6.63 | genetic then CMA-ES | 0 c | 7.6 dB | 0.6 dB |
| bowed string, E3 | 4.34 to 4.54 | genetic then gradient | +3 c | 6.8 dB | 1.1 dB |
| organ, C4 | 1.43 to 1.54 | genetic then gradient | -2 c | 6.7 dB | 0.6 dB |
| piano, A#3 | 1.05 to 2.10 | gradient, pitch start | 0 c | 1.9 dB | 0.5 dB |
| acoustic guitar, A3 | 1.55 to 1.68 | gradient | 0 c | 5.2 dB | 0.5 dB |
| electric bass, G2 | 1.13 to 1.39 | gradient, pitch start | +3 c | 3.4 dB | 2.1 dB |

How far off the harmonics are, in dB, for every search. The last column is
genetic then CMA-ES guided by the plain multi scale loss. A match is good when
it is in tune and its harmonics are less than 10 dB off.

| note | genetic | gradient | genetic then gradient | gradient, pitch start | genetic then CMA-ES | genetic then CMA-ES, plain loss |
| --- | --- | --- | --- | --- | --- | --- |
| flute, C5 | 3.5 | 3.6 | 3.7 | 3.6 | 3.7 | wrong pitch (-2184 c) |
| reed instrument, D4 | 3.5 | 3.8 | 3.7 | 3.7 | 3.7 | 4.5 |
| brass instrument, E4 | 7.6 | 8.0 | 7.5 | 8.1 | 7.6 | 7.4 |
| bowed string, E3 | 6.8 | 6.0 | 6.8 | 6.0 | 6.7 | wrong pitch (-11 c) |
| organ, C4 | 7.5 | 6.7 | 6.7 | 6.7 | 7.4 | 20.2 |
| piano, A#3 | 17.7 | 2.1 | 17.7 | 1.9 | 17.7 | 14.7 |
| acoustic guitar, A3 | 6.5 | 5.2 | 6.6 | 7.0 | 6.6 | 6.8 |
| electric bass, G2 | 5.0 | 3.8 | 5.2 | 3.4 | 4.7 | 15.6 |
| good matches | 7 of 8 | 8 of 8 | 7 of 8 | 8 of 8 | 7 of 8 | 3 of 8 |

- With the floor loss every match sounds at the pitch of the note. The
  largest distance in these 40 runs is 5 cents. That is the pitch we measure
  on the audio, not the pitch setting. In 3 of the 8 notes the three genetic
  searches did not put the pitch setting on the note: three times the note on
  the bowed string, two times the note on the bass, and the lower end of the
  range (80 Hz) on the piano. FM fills in the rest. The two gradient searches
  have the pitch setting on the note for all 8.
- The searches on the recordings were run in 32 bit. Their matches were scored
  again in 64 bit. With the floor loss no loss moves by more than 0.001, so
  they were not searched again. With the plain loss the largest change is
  0.28 (reed, 7.46 to 7.74).
- On 7 of 8 notes the five searches end within 0.26 of each other in loss. So
  there the synth is the limit and not the search. In the best match of each
  note the loudness over time is 0.5 to 2.1 dB off and the harmonics are 1.9
  to 7.6 dB off.
- The piano is the exception. The three searches that start with the genetic
  algorithm end at an FM sound with the pitch setting at 80 Hz. One FM
  sideband sits on the note, so our pitch estimate calls it in tune, but the
  harmonics are 17.7 dB off. The two gradient searches find a plain tone at
  the note. The three genetic ones share their first 2000 renders (same
  seed), so this is one miss and not three.
- The gradient method was the weakest search on our own targets. Here it is at
  least as good as the others (median loss 2.81 against 3.05 to 3.09 for the
  three genetic ones). Two things differ from our own targets, the loss and
  the kind of sound. We do not know yet which one causes this.
- With the plain loss only 3 of 8 matches are good. The flute match is almost
  two octaves too low. Organ, piano and bass are in tune by the pitch estimate
  but are FM sounds with harmonics 15 to 20 dB off.
- Very different settings can give about the same match. On the bowed string
  the genetic searches put the pitch setting on three times the note and add
  the rest with FM, the gradient searches put it on the note with no FM. The
  loss is 4.34 to 4.54 against 4.41. Where a setting matters the searches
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
| trumpet phrase | 5.12 to 5.17 | genetic then gradient | 8.38 | 6.93 |
| robin whistle | 4.86 to 4.89 | genetic then CMA-ES | 8.57 | 4.54 |
| humpback whale call | 5.59 to 5.67 | genetic then gradient | 10.82 | 9.38 |
| spoken voice | 3.96 to 4.11 | genetic | 5.77 | 5.46 |
| steam train whistle | 5.13 to 6.10 | genetic | 10.04 | 9.41 |
| detuned synth lead, A3 | 5.64 to 7.15 | gradient, pitch start | 14.68 | 14.18 |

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

The numbers in the second, third and fourth experiment were made in 32 bit
and are not redone yet. Their low losses (under about 0.5) carry rounding noise.

`python compare_methods.py` (about 45 minutes on a laptop cpu). 12 targets,
2 seeds each, 2000 renders, multi scale loss. This was done before run.py went
to 10000 renders. The combined search runs the
genetic algorithm for half the budget and then the gradient method from its 8
best candidates. The pitch start sets the pitch of every gradient restart to an
autocorrelation estimate of the target.

| search | mean loss | median loss | mean setting error | pitch within half a semitone |
| --- | --- | --- | --- | --- |
| genetic | 4.63 | 4.67 | 0.140 | 17 of 24 |
| gradient | 7.22 | 6.46 | 0.207 | 12 of 24 |
| gradient, pitch start | 6.65 | 6.25 | 0.213 | 14 of 24 |
| genetic then gradient | 3.64 | 3.64 | 0.135 | 19 of 24 |

- The combined search has a lower loss than the genetic algorithm alone in 21
  of 24 runs, and lower than the gradient method alone in 23 of 24.
- It does not repair a wrong pitch from the genetic stage (2 of 7 such runs).
- The pitch start helps when the estimate is right: 10 of 12 such runs end at
  the right pitch, against 4 of 12 when it is wrong. But the estimate is right
  for only 6 of 12 targets. FM with a ratio that is not a whole number makes
  the sound inharmonic. Over all runs it is not better than random starts by
  a clear margin (mean loss 6.65 against 7.22).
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
- In 32 bit it even depended on rounding. The t00 result of 0.04 (seed 0)
  was made on one cpu thread. With the same seed on two threads it ended at
  0.92. The 8 runs of the main table repeated on two threads had a median of
  0.64 against 0.27. That is fixed by 64 bit, see "32 bit against 64 bit"
  above. The seed spread is not, see the table with five seeds per target.
- On t00 all these runs agree on 9 of the 10 settings. Only the FM ratio
  differs (true 0.54, found 0.25 or 0.03). The FM depth of this target is
  close to 0, so the ratio hardly changes the sound.
- Tried and dropped: after CMA-ES, try every setting on its own over its
  whole range (64 values) and settle again. Lower loss in 6 of 14 runs, no
  gain or slightly worse in 8. Not a reliable fix.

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

`python compare_floor.py` (about 15 minutes): genetic then CMA-ES with 2000
renders on the 8 notes, one seed, once for every version of the loss.

| loss | in tune | good | harmonics off, median | loudness off, median |
| --- | --- | --- | --- | --- |
| plain | 2 of 8 | 2 of 8 | 12.2 dB | 2.5 dB |
| floor -40 dB | 7 of 8 | 6 of 8 | 7.5 dB | 1.3 dB |
| floor -50 dB | 8 of 8 | 6 of 8 | 6.5 dB | 1.3 dB |
| floor -60 dB (the one we use) | 8 of 8 | 7 of 8 | 6.5 dB | 1.4 dB |
| floor -70 dB | 8 of 8 | 7 of 8 | 6.8 dB | 1.5 dB |
| floor -80 dB | 8 of 8 | 7 of 8 | 6.5 dB | 1.3 dB |
| floor -100 dB | 7 of 8 | 6 of 8 | 7.2 dB | 1.0 dB |
| floor -60 dB, loudness not matched | 7 of 8 | 7 of 8 | 5.9 dB | 1.6 dB |

- The plain loss gets 2 of 8 notes right with 2000 renders (3 of 8 with
  10000, see above).
- Any floor between -60 and -80 dB gets 7 of 8. Inside that range we see no
  clear difference, so -60 dB is a choice and not a tuned value. The note
  they miss is the piano, the same miss as in the main results.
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

## Not done yet

- Only 8 notes and one seed per search on the recordings. That the gradient
  method keeps up there needs more notes and more seeds before we can claim it.
- No search reaches an exact match reliably on our own targets. With 10000
  renders it works on some targets.
- The newer losses from the papers (spectral optimal transport, scattering) are not tried.
- The floor at -60 dB is a choice in the middle of a range that works, it is not tuned.
- The pitch estimate fails on inharmonic FM sounds, and it can call an
  inharmonic match in tune when one partial sits on the note.
- Two seeds per search in the second experiment, one in the others, so only a
  first look at the spread over repeated runs.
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
