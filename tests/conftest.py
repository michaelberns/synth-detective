# The tests run from the folder of the repo, like the scripts do: they find
# runs/, sounds/ and the trained networks by their path from there, and the
# code by its folder (method, paper_methods, experiments, analysis_tool).
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
os.environ.pop('SYNTH', None)      # the tests are for our own synth. the FM synth is tested in a process of its own
