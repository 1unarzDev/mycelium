#!/usr/bin/env bash
# Thermal experiment set (run from the repo root). hituavft.pt = yolo11s fine-tuned on HIT-UAV training days.
# Each line is retried (the shared machine's earlyoom may SIGTERM it); finished outputs are skipped.
set -u
PY="$HOME/.cache/optsearch-det-venv/bin/python -I optsearch/detfit/evaluate.py"
retry() { for t in 1 2 3 4 5 6; do "$@" && return 0; echo "retry $t: $*"; sleep 20; done; }
retry $PY --dataset hituav --part heldout --weights hituavft.pt --blur 0 2 4 8 16
retry $PY --dataset hituav --part heldout --weights hituavft.pt --occ 0.25 0.5 0.75
retry $PY --dataset hituav --part heldout --weights yolo11s.pt
retry $PY --dataset aos --weights hituavft.pt
retry $PY --dataset aos --weights hituavft.pt --aos_sites O1 O2 O3 O4 --dtag_suffix=-open --max_per_site 150 --blur 2 4 8 16
retry $PY --dataset aos --weights hituavft.pt --aos_sites O1 O2 O3 O4 --dtag_suffix=-open --max_per_site 150 --occ 0.25 0.5 0.75
retry $PY --dataset wisard --modality thermal --weights hituavft.pt
retry $PY --dataset wisard --modality thermal --weights yolo11s.pt
