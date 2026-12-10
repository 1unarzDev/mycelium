#!/usr/bin/env bash
# WiSARD (subset) runs; --force so a re-run picks up frames fetched since the last run.
set -u
PY="$HOME/.cache/optsearch-det-venv/bin/python -I optsearch/detfit/evaluate.py"
retry() { for t in 1 2 3 4 5 6; do "$@" && return 0; echo "retry $t: $*"; sleep 20; done; }
retry $PY --dataset wisard --modality rgb --weights yolo11s.pt --force
retry $PY --dataset wisard --modality rgb --weights yolo11s.pt --input_w 1280 --force
retry $PY --dataset wisard --modality rgb --weights yolo11s.pt --input_w 1920 --batch 4 --force
retry $PY --dataset wisard --modality rgb --weights yolo11s.pt --blur 4 8 --force
retry $PY --dataset wisard --modality thermal --weights hituavft.pt --force
retry $PY --dataset wisard --modality thermal --weights yolo11s.pt --force
