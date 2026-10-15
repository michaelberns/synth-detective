# FM mode comparison: legacy vs carrier

`Synth(fm_mode="legacy")` renders harmonic k as `sin(k * (2*pi*f0*t + I*sin(2*pi*f0*r*t)))`, so harmonic k has modulation index `k*I`. `Synth(fm_mode="carrier")` renders `sin(k*2*pi*f0*t + I*sin(2*pi*f0*r*t))`, so every harmonic has modulation index `I`.

40 synthetic targets per mode (same random parameters, seed 1234), logmel loss, search budget 1500 renders (search seed 0), Adam: 4 starts at truth + 0.05 normalised Gaussian noise, 200 steps, lr 0.03. Pitch sweep: 193-point grid (0.25 semitone). 'within 1 st' = within one semitone of the true pitch. Param error = mean absolute normalised (0-1) error over all 10 parameters. Total run time 14.2 min.

| metric | legacy | carrier |
|---|---|---|
| pyin pitch within 1 st | 38% | 40% |
| sweep (others at truth) within 1 st | 100% | 100% |
| sweep (others at 0.5) within 1 st | 10% | 18% |
| Adam from truth+0.05: mean final loss | 0.742 | 0.564 |
| Adam from truth+0.05: median final loss | 0.648 | 0.413 |
| Adam from truth+0.05: pitch within 1 st | 65% | 88% |
| GA: pitch within 1 st | 15% | 35% |
| GA: mean param error | 0.187 | 0.208 |
| GA: mean final loss | 1.085 | 1.108 |
| hybrid: pitch within 1 st | 12% | 40% |
| hybrid: mean param error | 0.187 | 0.195 |
| hybrid: mean final loss | 1.057 | 1.015 |

Reproduce: `python scripts/fm_mode_comparison.py --n 40 --budget 1500`

## Why the carrier model does better

The two oscillators sound similar at low FM amounts but differ in how the modulator reaches the upper harmonics.

- **Legacy multiplies the modulation index by the harmonic number.** Harmonic k is `sin(k*(phase + I*sin(...)))`, so its index is `k*I`. With 48 harmonics and I up to 6 the top of the spectrum is phase-modulated with index up to 288. Bessel sidebands of that order spread each harmonic into hundreds of components, and the sidebands of neighbouring harmonics overlap and interfere.
- **Carrier gives every harmonic the same index.** Harmonic k is `sin(k*phase + I*sin(...))`, a bank of parallel FM operators at the harmonic frequencies with a shared modulator. Each harmonic has the same Bessel envelope and sideband spacing, so the spectrum stays one comb around f0 with a predictable sideband pattern.

A direct diagnostic on 64 random patches (logmel loss, `scratchpad/spectral_diag.json`):

| diagnostic | legacy | carrier |
|---|---|---|
| energy on the harmonic comb (within 3% of an integer multiple of f0) | 43% | 43% |
| local extrema of the loss along a ±2 semitone pitch sweep, others at truth | 28.8 | 16.8 |

The overall share of energy on the comb is the same, because a non-integer FM ratio puts sidebands off the comb in both modes. What changes is the shape of the loss surface: the pitch ridge has about half as many spurious minima in carrier mode, because the high-harmonic sideband clouds no longer slide across each other as pitch moves. That is what the search numbers show.

- **Local optimisation is where the gain is.** Adam from a point 0.05 away from the truth ends at a median loss of 0.41 instead of 0.65 and keeps the pitch 88% of the time instead of 65%. The fine ridges that trapped Adam in legacy mode are mostly gone.
- **Global search finds the pitch two to three times as often.** GA pitch-within-a-semitone goes from 15% to 35% and hybrid from 12% to 40% at the same 1500-render budget, because the basin around the true pitch is wider and smoother.
- **The neutral-parameter pitch sweep improves but stays poor** (10% to 18%). With the other nine parameters at 0.5 the filter cutoff, envelope and waveform are wrong, and the logmel loss is dominated by those errors rather than by pitch. This is a loss-design problem, not an oscillator problem.

## What did not improve, and caveats

- **Mean parameter error is unchanged** (GA 0.187 vs 0.208, hybrid 0.187 vs 0.195, within noise at n = 40). Getting the pitch right more often does not yet pull the other parameters along; the final losses are still around 1.0, far from zero, so the searches are not converging in either mode at this budget.
- **pyin barely moves** (38% to 40%). The pitch tracker fails on both modes, so the difficulty for pyin comes from FM sidebands at non-integer ratios in general, not from the index-times-k coupling specifically.
- **Adam still does not reach zero** from truth + 0.05 (median 0.41). The remaining gap is the next thing to diagnose, most likely the envelope and filter parameters, which the logmel loss weights weakly.
- Targets rendered with one mode are not comparable to the other, so `data/synthetic` (legacy) must be regenerated before switching the default. The flag defaults to legacy for that reason.
- One seed per target; rates on 40 targets have a standard error of about 7 percentage points.
