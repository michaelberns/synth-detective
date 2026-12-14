# Changes

## 14 December 2026, later: the code in folders by role, and a set up for Cursor

A clean up of the code for the hand in, in a new folder
(`synth-detective-final`). No number of an experiment changed, and no line
of an algorithm.

- The code is in four folders: `method/` (what we implemented),
  `paper_methods/` (the 8 paper methods we rebuilt), `experiments/` (the
  scripts behind every number) and `analysis_tool/` (the server, the viewer,
  the theory page). Results and data stay where they were
  (`runs/`, `sounds/`, the folders of the trained networks).
- A script is started as a module from the folder of the repo:
  `python -m experiments.compare_warm table`, `python -m analysis_tool.server`.
  `run_everything.command` and `start_viewer.command` do that already. The
  addresses of the viewer are the same as before
  (http://localhost:8000/viewer).
- `search.py` is split into one file per algorithm: `search_gradient.py`,
  `search_genetic.py`, `search_hybrid.py`, `search_cmaes.py`,
  `search_warm.py`. `search.py` is the list of them. Checked: every search
  gives the same settings and the same history as before for the same seed.
- `make_sounds.py` no longer runs when it is only imported.
- New: `experiments/one_search.py` runs one search on one test sound with
  few renders and prints how the best match gets better. For stepping
  through a search in the debugger.
- New: `.vscode/` with the two extensions to install (Python, Python
  Debugger), the python of the project, one debug entry per search, the
  server, the tests, and three tasks. The README has a section "Open it in
  Cursor".
- The README has the map of the code by folder. The commands in the docs
  are the new ones. The older entries below still name the files by their
  old places.
- 71 tests pass (one new for `one_search.py`).

## 14 December 2026: all sounds in one request

Changed: `server.py`. New: `tests/test_server_sounds.py`. No number of an
experiment changed.

- `server.py` has a new request `/api/sounds` that gives all sounds of
  `runs/` in one answer, for a page that shows or plays all of them. Asked
  for one by one that is more than a thousand requests. New test:
  `tests/test_server_sounds.py`.
- `server.py` sends `Cache-Control: no-cache` with every file, so a browser
  asks each time if its copy is still the newest. Before, a browser could
  show an old viewer for some minutes after a change.

## 13 December 2026: the viewer inside another page

No number changed. `viewer/app.js`.

- `viewer/app.js` has two small functions at its end (`showPair`,
  `viewerReady`) for a page that shows the viewer in a frame and picks one
  sound and one match.

## 12 December 2026: the viewer shows what to do, and the graphs come first

No number changed. `viewer/app.js`, `viewer/index.html`, `viewer/style.css`.

- The list on the left has two steps now: "1. open a sound" and "2. pick a
  match". The matches of the open sound are sorted into blocks with a
  heading each: our final method, steps on the way, first searches, other
  measures and experiments, methods of the paper rebuilt.
- For a sound of the paper the blocks sit under three headings: published
  by the paper (made on Dexed), on our FM synth, on our own synth. The last
  one is folded. The long prefixes in every row ("FM synth: paper method
  rebuilt: ...") are gone, and "paper sound 7 (Dexed, C3)" is "paper sound
  7" in the list.
- The two graphs are at the top of the right side and bigger, each with a
  title. The loss graph shows only the match that is picked, our final
  method and three searches as a reference, in colour, with their names
  under the graph. Pop out still shows every search.
- The buttons that start a new search are in a fold, "run a new search on
  this sound".
- `docs/viewer.md` and `docs/demo.md` follow.

## 12 December 2026: the theory page is one reading path now

No number changed. Only `viewer/theory.html` and the sentences that point to
it.

The theory page was a reference with 27 pages, sorted by kind (synths,
searches, measures). It had everything, but no thread. It is now 12 steps
that are read in order:

1. The task and the result
2. The synth
3. How two sounds are compared
4. The first searches, and what went wrong
5. CMA-ES
6. Warm start
7. Recorded sounds need another loss
8. The test against published methods: set up
9. The test against published methods: results
10. Restarts
11. What it works on, and where it stops
12. Closing point

- Every step is written new and short: the problem the step before left
  open, the idea, the main formula, what it gave in numbers, and what was
  still open. A button at the end leads to the next step.
- Nothing of the old page is lost. Its steps, formulas, tables and sources
  are in folds under the step they belong to ("All steps and formulas",
  "All numbers of this step", "Code and sources").
- Three pages stay as they were, under "more": What every method costs,
  What recent papers do, Log spectral distance. The closing point is also
  unchanged.
- Links with the old page names (for example `theory.html#ga`) lead to the
  step that has that content now.
- The README has a short new section, "The project in short", in the same
  order. New `docs/demo.md` with the steps of the live demo.

## 12 December 2026: code clean up

No experiment was run again and no number changed. The tables of all
experiments were printed before and after from the saved result files and
are the same, and 44 small searches on both synths give the same result as
before, digit for digit.

One structure

- One launcher. `run_everything.command` now runs all nine experiments and
  has a name for every step (`./run_everything.command list`). A step whose
  result is there is skipped, so a double click no longer starts everything
  from nothing. `run_warm.command`, `run_paper.command`,
  `run_thesis.command` and `run_restarts.command` are gone, their steps are
  in `docs/experiments.md`.
- One shape for the experiment scripts. `run.py` and the seven
  `compare_*.py` files all take `-j N` and `table`. `table` prints the
  tables again from the saved file. It is new in `run.py`,
  `compare_seeds.py`, `compare_methods.py`, `compare_budget.py` and
  `compare_floor.py`.
- New `experiment.py` with what these scripts share: the targets, the list
  of recorded sounds, reading and writing wav and csv files, the check
  which trained networks are there, and the helpers for the tables. Each of
  these was written out in several scripts before.

Timings

- `compare_warm.py`: the seconds of the first four searches on our own
  synth were saved with one timer for several searches. The cost table now
  shows "-" for them and says why. The result file is not changed.
- `warmstart.py`, `paper_nets.py`: a round of training that took more than
  ten times as long as the median round (a computer that slept) counts as
  a median round. The CNN on our own synth comes out at 250 minutes, as the
  README had it by hand, and no longer at 954. `training.json` is not
  changed.
- The rendering time of our first network was never logged. The cost table
  shows "?" and says so.

Tests and versions

- New `tests/` (`python -m pytest`, 68 tests): the two synths, the
  measures, every search, the warm start and the restarts, the measure and
  the searches of the paper and the thesis, the shared parts, the `table`
  command of every script, and that the result files in `runs/` give the
  numbers of "Results in short".
- `requirements.txt` has the versions the results were made with
  (Python 3.9.6, torch 2.8.0, numpy 2.0.2, scipy 1.13.1, soundfile 0.13.1,
  cma 4.5.0, deap 1.4.3).

Documents

- The README is short now (about 180 lines, was 1260): what the project is, the
  results in short, how to start, what is in the repo.
- New `docs/`: `experiments.md` (the nine experiments with all tables,
  moved from the README as they were), `limits.md` ("Not done yet"),
  `viewer.md`, and `status.md` (was `REPORT.md`, brought up to date).
- The README no longer calls the repo a prototype, and it has the full
  names of the team.
- Corrected in the text: the floor of our loss is from the fourth
  experiment (the ninth said second), and of the 9 free settings of the
  paper 2 act only after the key is let go and 3 give the frequency ratio
  (the text said that 4 never play).

## 12 December 2026: the theory page has the full method and the results

- `viewer/theory.html`: nine new pages. "Results in short" (the three
  comparisons, what we claim and do not claim), "Restarts" (ninth
  experiment), "Searches of Shier's thesis" (eighth experiment), "Mixing
  the parts", "What every method costs", "MFCC error of the paper", "Log
  spectral distance", "Limits" and "Closing point" (the Ugly Duckling
  theorem for the measure, the No Free Lunch theorem for the search).
- More detail on the pages that were there. CMA-ES: the full update
  equations and the numbers the `cma` package uses in our set up. Warm
  start: the features, the network and its training as in `warmstart.py`.
  Second synth: the modulation index and the envelope as in `synth_fm.py`.
  Methods of the paper: the numbers of the two searches, and the tables of
  the seventh experiment. Synth: the output scaling.
- Every formula is taken from the code, every number from the README.
- Corrected: the second synth page said that 4 of the 9 free settings of
  the paper never play. As `synth_fm.py` has it, 2 act only after the key
  is let go and 3 give one number, the frequency ratio.
- The menu has two new groups, "compared with other work" and "in the end".
  A page that is opened directly (theory.html#warm) no longer starts a few
  pixels under the header.

## 9 December 2026: the results of the seventh, eighth and ninth experiment

- All runs on the Mac are done: `run_paper.command`, `run_thesis.command`
  and `run_restarts.command`.
- README: a new section "Results in short" at the top, with the three
  comparisons that count (the paper, the thesis, recorded notes) and what we
  claim and do not claim.
- README: results with tables and a short reading in the seventh, eighth and
  ninth experiment.
- README: the cost tables are corrected by hand where the printed ones are
  wrong (a sleeping Mac inside the training of the CNN, and seconds of the
  first searches that include other searches of the same task).
- README: the NSGA-III with a warm start of the seventh experiment is named
  as our own reading of the idea of the thesis, not its hybrid.
- The result files of the runs are in the repo: `runs/*.json`, the wav files
  of the matches, and the trained networks in `warm_fm/`, `paper_nets/` and
  `paper_nets_fm/`.

## 8 December 2026: restarts, and the measure of the paper with a floor

Why

- On 8 of the 250 sounds of the eighth experiment we were not better than
  the short NSGA-III of the thesis. Our CMA-ES converges early and then
  spends the rest of its renders on one point.
- On the recorded notes the MFCC error of the paper did not separate any
  method. It counts down to 80 dB under the loudest point, which in a
  recording is noise.

Code

- `search.py`: `run_warm_cmaes_restarts`. When a run has converged, a new
  one starts: from the estimate with a small step, then from random places.
  The best of all runs is the answer.
- It runs in `compare_warm.py`, `compare_paper.py` and `compare_thesis.py`
  next to the search without restarts, and is in the viewer.
- `compare_warm.py`: the MFCC error also counted down to 60 dB and to 40 dB
  only. Old results are scored again, not searched again.
- New `run_restarts.command`.

Not run on the Mac yet. README, ninth experiment, describes the method.

## 7 December 2026: the warm start of the thesis against ours

Why

- The warm start is the idea of Shier's thesis. The seventh experiment did
  not compare with it directly: the thesis works with about 850 and 2000
  renders, we used 10000, and our NSGA-III with a warm start was our own
  reading of the idea.

Code

- `paper_search.py`: `run_thesis_nsga` (100 candidates, 25 generations) and
  `run_thesis_ws_nsga` (the warm start NSGA of the thesis: prediction, 49
  mutated copies, 50 random candidates, 10 generations), rebuilt from the
  text of the thesis.
- New `compare_thesis.py`: 250 sounds made by the synth itself, as in the
  thesis. Its two searches, our CMA-ES with the same numbers of renders,
  and two long searches for reference. Saves after every run.
- `compare_warm.py` runs the same on our own synth, on our 8 targets and
  the 8 recorded notes: the two searches of the thesis, and our CMA-ES with
  850 and 2000 renders (`fixed_renders` in `search.py`).
- New `run_thesis.command` for both.

Not run on the Mac yet. README, eighth experiment, describes the method.

## 5 December 2026: the methods of the paper on our synths, a second synth, costs

Why

- On the paper sounds all six methods of the paper were ahead of us, and the
  synth was the reason. The table compared synth plus search. Now both sides
  can run on the same synth, in both directions.

Code

- New `synth_fm.py`: a two operator FM synth built like the Dexed set up of
  the paper, 5 settings, 44.1 kHz. It follows the code of Dexed (tables of
  whole numbers, envelope, filter). `SYNTH=fm` in front of a command picks
  it. `synth.py` is unchanged in what it renders.
- New `paper_search.py`: their genetic algorithm and NSGA-III, rebuilt from
  their source on the package DEAP. Their features and their score written
  out in numpy. At the end three combinations of their parts and ours:
  CMA-ES with their objective, the same followed by CMA-ES with our loss,
  and NSGA-III with a warm start.
- New `paper_nets.py`: their four networks (MLP, LSTM, LSTM++, CNN) in
  PyTorch, trained on sounds of the synth in use. Writes `paper_nets/`.
- `compare_warm.py` and `compare_paper.py` run all of these next to our
  searches. Both now save after every run and go on where they stopped (the
  last run on the Mac lost hours to this). Old result files are kept and
  only filled up.
- Both end with a cost table: renders and seconds per target, and the
  renders and minutes for training a network once. `warmstart.py` and
  `paper_nets.py` note their time for this.
- `compare_warm.py` has one more column, the MFCC error of the paper. Their
  searches minimise MFCC errors and ours the multi scale loss, so every
  table gives both measures.
- Our searches got 10000 renders, their NSGA-III uses 23000. Both compare
  scripts now also run three of ours with 25000 (`more_renders` in
  `search.py`).
- `parallel.py`: `pmap` can give results as they finish.
- New `run_paper.command` for all of this. `pip install deap` is new, the
  launcher does it.

Viewer

- "paper method rebuilt: ..." under every target: their methods run on our
  synth. "paper: ..." stays what it was, the audio of their own matches.
- "FM synth: ..." under the paper targets: matches made with the second
  synth, with the settings of that synth in the table.
- `viewer/theory.html`: two new pages, "Methods of the SpiegeLib paper" and
  "Second synth (FM)".

Not run on the Mac yet. README, seventh experiment, describes the method.
The results follow.

## 5 December 2026: results of the warm start and of the paper sounds

- `run_warm.command` was run on the Mac (3 to 4 December, 22 hours). New in
  the repo: `warm/` (the trained estimator), `runs/compare_warm.json`,
  `runs/compare_paper.json`, and the wav files of the new searches and of
  the 25 paper targets with all matches.
- README: results of the fifth and sixth experiment. `viewer/theory.html`:
  "What we measured" under Warm start.
- In short: on our own targets CMA-ES with a warm start is the best search
  (29 of 40 runs below 0.1, against 15 cold). On recordings and on the paper
  sounds it gives no gain. On the paper sounds all six methods of the paper
  are ahead of us by their measure, and the synth is the reason.

## 3 December 2026: warm start, from the feedback on the progress report

Why

- The feedback points to SpiegeLib and Shier's thesis. Their main idea: a
  network predicts the settings and the search is warm started with the
  prediction. Our weak point is that the seed decides how a search ends, and
  an informed initialisation aims at that.

Code

- New `warmstart.py`: features, the parameter estimation network, training
  on sounds from our own synth, `estimate(target)`. Writes `warm/`.
- `search.py`: `run_cmaes` takes an optional `start` (nothing changes without
  it). New `run_estimate`, `run_warm_cmaes`, `run_warm_grad`.
- `losses.py`: new `log_spectral_distance`. It is not in `LOSSES`, so no
  saved result and no search changes.
- New `compare_warm.py`, the fifth experiment. New `run_warm.command`, and
  two more steps at the end of `run_everything.command`.
- README: fifth experiment described. No results yet, the run on the Mac is
  still to do.

Viewer

- `compare_warm.py` adds the first seed of the new searches to
  `runs/results.json`: the network estimate, CMA-ES, CMA-ES with warm start
  and gradient with warm start. They show up under every target like the
  other searches, and they can be started live (`run.py`: four more entries
  in `SEARCHES`, the experiment of `run.py` itself is unchanged).
- The network estimate can be seen and heard on its own. When a warm started
  search is selected, the settings table has the estimate as a column next
  to the result.
- `viewer/theory.html`: new entry "Warm start".

Sounds of the SpiegeLib paper

- New `compare_paper.py`, the sixth experiment. It downloads the 25 target
  sounds of the paper and the matches of its six methods, runs our searches
  on the targets and scores everything with their measure (MFCC error) and
  with ours. Their 150 published scores are recomputed first as a check.
- Viewer: fourth group "target sounds of the SpiegeLib paper". The matches
  of the paper are listed next to ours. They have no settings of our synth
  and can not be run live.
- `.gitignore`: `sounds/paper/` (the downloaded data, 61 MB unpacked).

Not done

- The results are not in the README and the theory page yet.
- The comparison with the paper is synth plus search. The same synth on both
  sides (a differentiable FM synth like their Dexed set up) is not built.

## 16 November 2026, evening: all results from one local run

- `run_everything.command` was run on the Mac (Python 3.9, PyTorch 2.8).
  Every file in `runs/` and every table in the README, the status page and
  the theory page now comes from that run.
- What changed in the picture:
  - Genetic then CMA-ES, five seeds per target: median of the target medians
    1.25, not 0.24 as on the other computer. 14 of 40 runs below 0.1 (15
    there). The README now reports the share of runs and not one median.
  - Budget experiment: plain CMA-ES has the lowest median at 10000 renders
    (0.34), genetic then CMA-ES 1.06. The README no longer calls one CMA-ES
    version the best.
  - Recorded notes: same picture as before, numbers moved in the last digit.
- New section "Known limits of the method" in `REPORT.md`, and more points
  under "Not done yet" in the README.

## 16 November 2026, later: one click to run everything again

- Every script takes `-j N` and then runs N targets at once (`parallel.py`).
- `synth.py` sets one cpu thread per process. With two threads a loss
  changed in the 12th digit and one gradient search of 30 ended elsewhere.
  Checked after that with a small budget: 1 and 2 processes give identical
  results.
- New `compare_seeds.py`. The five seed table was made with a loose script
  before, now it is part of the repo and prints the table.
- `run_everything.command` runs all five experiments again from nothing,
  `start_viewer.command` starts the viewer.
- Viewer: the spectrogram is written straight into the canvas. The scaled
  second canvas left white stripes in Brave.

## 16 November 2026: 64 bit floats

Why

- In 32 bit, losses under about 0.5 were partly rounding noise. The saved t04
  match was stored as 0.57 and is 0.04 in 64 bit. The same seed ended at 0.04
  on one cpu thread and at 0.92 on two.

Code

- `synth.py` sets 64 bit floats for everything. Random numbers are still
  drawn in 32 bit and then widened (`rand`, `randn` in `synth.py`), so the 8
  targets and the start populations are the same as before.
- `search.py`: the CMA-ES candidates are no longer rounded to 32 bit.

Results

- All 64 searches on our own 8 targets were run again in 64 bit. Main table in
  the README replaced. Genetic then CMA-ES: median loss 0.19 (was 0.27).
- New: genetic then CMA-ES with five seeds per target, 40 runs,
  `runs/seed_spread.json`. Median of the target medians 0.24. This replaces
  the single seed number as the one to quote.
- The same seed now gives the same result on one and on two cpu threads.
- The matches for the recordings were scored again in 64 bit and not searched
  again. With the floor loss no loss moved by more than 0.001.
- Live searches saved from the page are now also 64 bit. None were stored for
  our own targets at the time of the change.

Wording

- "Right note on all 8" was too strong. The matches sound at the right pitch
  on all 8. On bowed string, bass and piano the genetic searches have the
  pitch setting on a multiple of the note or at the range limit.

Not redone

- The second and third experiment in the README (`compare_methods.py`,
  `compare_budget.py`, `compare_floor.py`) are still the 32 bit numbers.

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
