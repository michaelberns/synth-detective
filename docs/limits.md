# Not done yet, and known limits

What the numbers of the project can not claim, and what is open. Step 11 of
`analysis_tool/viewer/theory.html` ("Where it works, where it stops") has the same in
short.

- The comparison with the paper and the thesis runs on `method/synth_fm.py`, our
  copy of their Dexed set up, not on Dexed itself.
- The WS-NSGA of the thesis is rebuilt from the text. How its 49 copies are
  mutated is our choice.
- The 25 targets of the paper have one seed per search.
- On recorded notes the synth is the limit. A first test outside this repo
  (two equaliser bands, an envelope on the filter, a curved decay and
  noise, 20 settings) lowered the loss by about a sixth on one seed. It is
  not part of the results.
- The seconds of the first searches on our own synth are not usable (see
  the costs in the seventh experiment in [experiments.md](experiments.md)).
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
- The tests (`python -m pytest`) check the parts and that the saved results
  give the numbers of the README. They do not run an experiment again.
- The filter is static and the FM can alias at high pitch with high depth.
- The plain multi scale loss reacts strongly to tiny noise in quiet parts. A
  target that went through a 16 bit wav file scores 0.2 to 5.7 against its own
  true settings, where the exact target scores 0. For our own targets the
  server renders the target again from its settings. The recordings use the
  floor loss, which does not have this problem. Our own targets still use the
  plain loss.
