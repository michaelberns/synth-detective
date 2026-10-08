# Synth Detective

Find the synthesizer parameters that reproduce a target sound.

Group project, Music Information Retrieval 475/575. Team: Michael Berns, Janav, Abbay.

The project compares three ways of searching a synth's parameter space:

| method | idea | strength | weakness |
|---|---|---|---|
| `ga` | genetic algorithm | explores the whole space, no gradients needed | thousands of renders |
| `gd` | Adam on a differentiable synth | fast and precise near a solution | pitch has many local minima, random starts often land in the wrong octave |
| `hybrid` | GA finds promising regions, Adam zooms in | aims for the best of both | more moving parts |

All methods run with the same synth, the same similarity measures and the same render budget, so they can be compared fairly. Repeating a search with different seeds gives a spread per parameter, which we use as an estimate of how much each found parameter can be trusted.

## Quick start

```bash
pip install -r requirements.txt

# 1. render 1000 synthetic targets with known parameters and index the sample library
python scripts/make_targets.py --n 1000

# 2. run the tests
python -m pytest tests -q

# 3. compare the three methods on 20 synthetic targets at 2000 renders each
python scripts/run_eval.py --targets synthetic --n 20 --budget 2000
python scripts/plot_results.py results/eval_synthetic_b2000.csv

# 4. start the demo app
streamlit run app/streamlit_app.py
```

Optional: real instrument notes from NSynth (downloads about 300 MB):

```bash
python scripts/get_nsynth.py --families keyboard brass string synth_lead --per-family 200
```

## The demo app

`streamlit run app/streamlit_app.py` opens a live comparison page, with three more pages in the sidebar.

**Live comparison.** A compact search box over every sample in `data/` (free text such as `saw bright C4`, `brass`, `220hz` or a file name, plus source, family, MIDI pitch range and tag filters), or a wav upload that is onset-aligned and trimmed to one second. The chosen target is shown with its player, waveform and spectrogram. One settings row sets the similarity measure (log mel by default), the render budget, the seed and pitch-tracker seeding. **Run** then executes four methods one after another on the same target with the same budget: the genetic algorithm, Adam from random starts, the GA-then-Adam hybrid, and the hybrid seeded from a pitch tracker. Each method has its own column whose spectrogram, progress bar and loss update a few times per second while it runs, next to the target's spectrogram for comparison. Below, a shared loss-versus-renders chart and a comparison table fill in as methods finish: best loss, renders, seconds, the distance under every measure and, for synthetic targets with known parameters, the parameter error and the pitch error in semitones. **Stop** ends the run after the current method. The layout is drawn in full before the first search starts, so nothing on the page moves while a run is in progress.

**Uncertainty.** Repeats the search with several seeds and shows the spread of every parameter, with a tight / moderate / loose label. Each run's result can be played.

**Presets.** Edit the ten parameters with sliders, listen, see the distance to the current target, load a result from the last comparison run, and save or load preset files. Uncertainty from the previous page is shown next to the slider labels.

**Results.** Browse the CSV files written by `scripts/run_eval.py`, with summary tables and plots.

## Code layout

```
synth_detective/
  params.py       parameter spec, 0-1 normalisation (log for pitch-like and time-like params)
  synth.py        differentiable subtractive + FM synth, band-limited oscillators, resonant filter, ADSR
  losses.py       multi-scale spectral, log mel, MFCC, waveform L2 (GA fitness and GD loss)
  genetic.py      tournament selection, uniform crossover, Gaussian mutation, elitism
  gradient.py     Adam on sigmoid-squashed parameters, many starts in one batch
  pipeline.py     run_method("ga" | "gd" | "hybrid", ...) with a shared render budget
  data.py         synthetic targets, NSynth subset, the searchable sample library
  align.py        onset alignment, trimming, noise and pitch-shift robustness helpers
  evaluate.py     run any method on any target set, write CSV, summaries, paired Wilcoxon tests
  uncertainty.py  multi-seed runs, per-parameter spread, spread vs error correlation
  presets.py      preset JSON save / load
scripts/
  make_targets.py     render synthetic targets and index the library
  get_nsynth.py       download and subset NSynth
  run_eval.py         full comparison at equal budget
  run_uncertainty.py  repeated runs per target
  loss_surfaces.py    loss vs pitch shift, time shift and gain, plus gradient checks
  plot_results.py     tables and figures from a results CSV
  match_one.py        match one wav or one library search hit from the command line
app/
  streamlit_app.py  the demo: live comparison page and sidebar navigation
  live_run.py       runs the four methods in a background thread
  other_pages.py    Uncertainty, Presets and Results pages
  ui_helpers.py     fixed-size spectrogram / waveform PNGs, wav bytes, parameter tables
tests/test_all.py     unit tests for every module
```

## The synth

Ten parameters, all searched in 0-1:

| parameter | range | scale |
|---|---|---|
| pitch | MIDI 36 to 84 | linear in MIDI (log in Hz) |
| waveform | 0 sine, 1 triangle, 2 saw, 3 square | continuous crossfade |
| fm_ratio | 0.5 to 8 | log |
| fm_amount | 0 to 6 | linear |
| cutoff | 100 Hz to 8 kHz | log |
| resonance | Q 0.5 to 10 | log |
| attack | 1 ms to 500 ms | log |
| decay | 10 ms to 1 s | log |
| sustain | 0 to 1 | linear |
| release | 10 ms to 1 s | log |

Each waveform is a sum of band-limited sinusoids, and the waveform parameter crossfades between neighbouring harmonic tables, so there is no discrete switch and the pitch gradient stays well behaved. Harmonics near Nyquist fade out smoothly. The filter is applied as a second-order resonant low-pass magnitude response in the frequency domain, which is exact, static and fast to batch. The note is held for 0.75 s and released, and the output is peak normalised, so there is no separate gain parameter to confuse the search.

## What the loss surfaces show

`python scripts/loss_surfaces.py` sweeps one target along pitch, time shift and gain for every measure and writes `results/loss_surfaces.png`.

![loss surfaces](results/loss_surfaces.png)

- The multi-scale spectral loss has a very narrow basin in pitch, with extra minima at the octave and the fifth. This is the Turian and Henry (2020) problem. Random starts almost never land inside the basin.
- Log mel and MFCC have broad, nearly monotonic basins out to about 5 semitones. They guide a search towards the right pitch far better, which is why the app defaults to log mel.
- Waveform L2 is nearly flat in pitch and oscillates with time shift, so it is only useful as a baseline.
- All measures are smooth in gain, which the synth sidesteps anyway by peak normalising.

The script also checks every analytic gradient against a finite difference in float64. All agree to within 2 percent, and most to 6 or more digits. The pitch axis is so rugged that the check only converges with a step of 1e-8, which is the same ruggedness that makes gradient descent from a random pitch unreliable.

Both the genetic and the gradient stage accept `pitch_seed=True` (flag `--pitch-seed` in `scripts/run_eval.py`, checkbox in the app). A pyin pitch tracker runs on the target and seeds half the GA population, or every gradient start, at that pitch.

## First results (20 synthetic targets, 2000 renders each, one seed)

`python scripts/run_eval.py --targets synthetic --n 20 --budget 2000 --losses mss logmel`

| guiding loss | method | best loss | success rate | mean param error (0-1) | pitch error (semitones) | seconds |
|---|---|---|---|---|---|---|
| log mel | GA | 1.10 | 0.45 | 0.178 | 8.9 | 4.5 |
| log mel | Adam | 1.36 | 0.30 | 0.209 | 12.5 | 12.4 |
| log mel | hybrid | 1.09 | 0.50 | 0.173 | 8.8 | 14.1 |
| MSS | GA | 1.55 | 0.10 | 0.150 | 9.4 | 6.3 |
| MSS | Adam | 1.97 | 0.00 | 0.238 | 15.6 | 19.3 |
| MSS | hybrid | 1.61 | 0.10 | 0.153 | 9.6 | 12.7 |

Paired Wilcoxon tests over the 20 targets: the GA beats Adam from random starts on both loss and parameter error (p < 0.001), the hybrid also beats Adam (p < 0.001), and GA and hybrid are not distinguishable yet (p = 0.15 on loss, p = 0.47 on error). This matches Hagiwara et al. (2022) and Bogdan (2026), and leaves the central question open: with this budget the gradient stage adds little on top of the GA. Pitch is still the hardest parameter. Things to try next are a larger budget, pitch seeding, and lower Adam learning rates for the refinement stage.

Uncertainty, `python scripts/run_uncertainty.py --method hybrid --loss logmel --n 6 --seeds 4 --budget 1000`: pooling all parameters over 6 targets, the standard deviation across seeds correlates with the actual error with Spearman rho = 0.83 (p < 1e-15). Cutoff and release are the most tightly constrained parameters, decay the loosest. So the spread does look like a usable trustworthiness estimate.

These numbers come from a single seed on a laptop-class CPU and are a starting point, not the final comparison.

## Evaluation outputs

Every row in a results CSV holds the target, method, loss, seed, budget, best loss, distance under all four measures, the found parameters, per-parameter error when ground truth is known, a success flag, renders used and wall-clock seconds. `summarize()` averages per method and `paired_tests()` runs Wilcoxon signed-rank tests between methods paired by target and seed.

## References

See the project proposal for the full list. Main sources: DDSP (Engel et al. 2020), Masuda and Saito 2021, Horner et al. 1993, Yee-King et al. 2018, Hagiwara et al. 2022, Bogdan 2026, Turian and Henry 2020, Hayes et al. 2023, Yang et al. 2023, Salimi et al. 2025, NSynth (Engel et al. 2017).
