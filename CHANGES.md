# Changes

## 14 November 2026: real notes, sounds that do not suit, a loss for recordings

Sounds

- New folder `sounds/suited`: 8 single notes of real instruments from the
  NSynth test set (flute, reed, brass, bowed string, organ, piano, guitar,
  bass). They replace nothing, they are the first recordings of the kind the
  project is made for.
- New folder `sounds/not_ideal`: the five recordings from before (trumpet
  phrase, robin, whale, voice, train whistle) moved here, plus a detuned synth
  lead. Rumble below 50 Hz is now removed from them first. The whale excerpt
  had 94 % of its energy near 18 Hz.
- `make_sounds.py` builds both folders.

Method

- New loss for recordings, `multiscale_floor` in `losses.py`: everything below
  -60 dB counts as silence, and the match is brought to the loudness of the
  recording before it is compared. The plain loss got 3 of the 8 notes right,
  this one 7 or 8 depending on the search.
- New `evaluate.py`: for a recorded note, how far off pitch (cents), harmonics
  (dB) and loudness (dB) of a match are.
- Pitch estimate in `search.py` fixed. It was 15 to 95 cents sharp on the
  recorded notes and an octave low on the brass. Now within 7 cents.
- The gradient method with pitch start was run again with the fixed estimate.
  Its row in the main table changed from 4.09 / 0.147 / 6 of 8 to
  4.82 / 0.171 / 7 of 8.
- `run.py`: recordings get five searches with the new loss, the single notes
  one more with the plain loss to compare. `python run.py flute t03` runs only
  the named targets.
- New `compare_floor.py`: the plain loss against floors from -40 to -100 dB.

Results

- All recordings were searched again: 14 sounds, 78 searches, 10000 renders
  each. The earlier results for the five old recordings are replaced.
- Every target now stores the loss of silence and of random settings, as two
  points to read its loss against.
- Scores of a match are computed on the match as the synth gives it. The
  saved audio of a match for a recording is brought to the loudness of the
  recording.

Viewer

- Three groups in the list: our own targets, recorded notes, sounds that do
  not suit our synth.
- Every recording shows one line on why it fails or what is still off, and
  one line on what could help.
- For recorded notes the table shows the note, and pitch off, harmonics off
  and loudness off for every match. Red marks a wrong note or harmonics more
  than 10 dB off.
- The list shows plain numbers with a heading (setting error or loss), and
  long names wrap.
- Live searches work on recordings and use the right loss.
- Three new theory pages: the recorded sounds, the loss with a floor, how
  close a match is.

Removed

- The 25 "new ..." reruns from the viewer (on request).
