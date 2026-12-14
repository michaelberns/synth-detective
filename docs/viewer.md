# The viewer

    python -m analysis_tool.server        then open http://localhost:8000/viewer

On a Mac `start_viewer.command` does the same with a double click. Without
the server the viewer still shows the saved runs: open `analysis_tool/viewer/index.html`
and drop the `runs` folder on the page. The live search needs the server.

`analysis_tool/viewer/theory.html` (the link "theory" at the top right) explains the
project in 12 steps that are read in order, from the first system to the
final method and its limits. The formulas, all numbers and the sources are
in folds under each step.

The list on the left works in two steps.

1. **Open a sound.** The sounds are in four groups: the 8 sounds made by our
   own synth, the 8 recorded notes, the 6 recordings our synth can not make,
   and the 25 sounds of the SpiegeLib paper. Click one to open it.
2. **Pick a match.** The matches of the open sound are listed under it, in
   blocks: our final method, the steps on the way, the first searches,
   other measures and experiments, and the methods of the paper, rebuilt.
   For a sound of the paper the blocks sit under three headings: published
   by the paper (made on Dexed), on our FM synth, and on our own synth. The
   last one is folded, a click on its heading opens it.

Click a match and it is shown under its target. A row can also be dragged
onto plot A or B.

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
- The two plots at the top right are always in view. The first is the best
  loss so far against renders. It shows the match that is picked (thick),
  our final method, and genetic, gradient and CMA-ES from a cold start as a
  reference. The second is the spectrum at the cursor, target and match as
  two lines.
- The fold "run a new search on this sound" on the right has a button for
  every search. "renders per search" sets the budget (2000 to 20000). "run all" runs every search one
  after the other. The match, the table and the loss curve update while a
  search runs. Every new run uses a new random seed, so it will not land on
  the saved result.
- A search that runs to the end is saved into `runs/` and shows up as "new ..."
  under its target, also after a reload. A search that is stopped is not saved.
- Both plots on the right can be popped out into a bigger window. In the
  big loss plot every search can be switched on and off.
- Drag on a plot to zoom, double click to zoom out. Space and `b` play A and B.

The spectrogram uses one FFT per pixel column (Hann window, zero padded to
4096), so it stays sharp when zooming in. Zooming in further than about one
window length (64 ms at window 1024) shows nothing new, the picture turns into
flat stripes. `mean |A - B|` is computed on the plot pixels and is only for
looking, it is not one of our measures.

