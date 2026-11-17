# Synth Detective: where the project stands

16 November 2026. Michael Berns, Janav, Abbay. CSC 475/575.

This is the short version. All tables and experiments are in `README.md`,
the methods are explained in `viewer/theory.html`, and `CHANGES.md` lists
what changed last.

## What exists

A working prototype: a differentiable synth with 10 settings, five search
methods, five similarity measures, and a viewer to look at and listen to
every target and every match. It was run on three kinds of targets, with
10000 synth renders per search:

- 8 sounds from our own synth, where the true settings are known
- 8 recorded single notes of real instruments from NSynth
- 6 recorded sounds that are outside of what our synth can do

## What works

- **Our own targets.** The searches that use CMA-ES are the only ones that
  get close to the true settings. Genetic then CMA-ES with five seeds per
  target: 14 of 40 runs end below a loss of 0.1, 14 end above 1, and the
  pitch is right in 39 of 40. The seed decides which it is. The median of all
  40 runs is 0.25. The gradient method alone often stops at the wrong pitch
  (right on 6 of 8).
- **The numbers are repeatable now, on one computer.** Everything runs in 64
  bit with one thread per process, and all results in the repo come from one
  local run of `run_everything.command`. In 32 bit, losses under about 0.5
  were partly rounding noise. On another computer the same seed still gives
  other numbers.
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

## What does not work, why, and what could help

None of the fixes in the last column is built or tested yet.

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

## Known limits of the method

These are not fixed. They limit what the numbers above can claim.

- **Seeds.** Only genetic then CMA-ES has five seeds per target, and even
  that is too few: the median per target moved a lot between two computers.
  All other comparisons rest on one or two runs per target.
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

## Questions for the prof

1. On the recorded notes the gradient method is at least as good as the
   genetic searches. On our own targets it is the weakest. Is that the loss
   (floor against plain) or the kind of sound (real notes have no strong FM)?
2. How should a match to a recording be judged? The loss does not say it. We
   now measure pitch, harmonics and loudness for single notes. For sounds
   that are not one note we have no number.
3. Which of the limits above is worth building first?
4. The results move a lot with the random seed, and with five seeds per
   target the median still moved between two computers. How many seeds do we
   need before we can claim a ranking?
5. With FM the search can reach a note in more than one way (pitch setting on
   the note, or on a multiple of it with FM filling in the rest). Should the
   synth or the search prevent that?

## Where to look

- `python server.py`, then http://localhost:8000/viewer : every target and
  match, with spectrograms, the settings found, and live searches
- `README.md` : every experiment with its table
- `viewer/theory.html` : every method with idea, formula and paper
- `sounds/suited`, `sounds/not_ideal` : the recordings, with credits
