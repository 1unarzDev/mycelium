"""detfit: fit the simulator's per-frame person-detection model from public real imagery.

Run modules from the repo root with the detector venv, e.g.
    ~/.cache/optsearch-det-venv/bin/python -I -m optsearch.detfit.evaluate --dataset hituav
(`-I` isolates from the cwd; the module path is added by optsearch/detfit/run.sh.)
Data lives outside git under DETDATA (see common.py). Downloaded archives are untrusted: nothing inside them is run.
"""
