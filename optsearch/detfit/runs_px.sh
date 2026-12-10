#!/usr/bin/env bash
# Controlled pixels-on-target runs: the same frames downscaled (thermal) to emulate higher altitude / coarser optics.
set -u
PY="$HOME/.cache/optsearch-det-venv/bin/python -I optsearch/detfit/evaluate.py"
retry() { for t in 1 2 3 4 5 6; do "$@" && return 0; echo "retry $t: $*"; sleep 20; done; }
retry $PY --dataset aos --weights hituavft.pt --aos_sites O1 O2 O3 O4 --dtag_suffix=-open --max_per_site 150 --input_w 384
retry $PY --dataset aos --weights hituavft.pt --aos_sites O1 O2 O3 O4 --dtag_suffix=-open --max_per_site 150 --input_w 256
retry $PY --dataset aos --weights hituavft.pt --aos_sites O1 O2 O3 O4 --dtag_suffix=-open --max_per_site 150 --input_w 192
retry $PY --dataset hituav --part heldout --weights hituavft.pt --input_w 480
retry $PY --dataset hituav --part heldout --weights hituavft.pt --input_w 320
retry $PY --dataset visdrone --weights yolo11s.pt --input_w 960
