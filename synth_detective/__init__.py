"""Synth Detective: find synthesizer parameters that reproduce a target sound.

Modules
-------
params      parameter specification and 0-1 normalisation
synth       differentiable subtractive + FM synthesizer in PyTorch
losses      similarity measures (multi-scale spectral, log mel, MFCC, waveform L2)
genetic     genetic algorithm search
gradient    Adam refinement stage
pipeline    GA -> gradient hybrid, and a common `run_method` entry point
data        synthetic target generation, NSynth subset, sample library + search
align       onset alignment and trimming of real recordings
evaluate    run any method on any target set and write CSV rows
uncertainty multi-seed runs and per-parameter spread
presets     save / load preset files
"""

SAMPLE_RATE = 16000
DURATION = 1.0
N_SAMPLES = int(SAMPLE_RATE * DURATION)

from .params import PARAM_SPEC, PARAM_NAMES, N_PARAMS, denormalize, normalize  # noqa: E402,F401
from .synth import Synth  # noqa: E402,F401
from .losses import get_loss, LOSS_NAMES  # noqa: E402,F401
