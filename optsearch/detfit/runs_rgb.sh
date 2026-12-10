#!/usr/bin/env bash
# RGB experiment set: off-the-shelf COCO yolo11s (run from the repo root).
set -u
PY="$HOME/.cache/optsearch-det-venv/bin/python -I optsearch/detfit/evaluate.py"
retry() { for t in 1 2 3 4 5 6; do "$@" && return 0; echo "retry $t: $*"; sleep 20; done; }
retry $PY --dataset visdrone --weights yolo11s.pt
retry $PY --dataset visdrone --weights yolo11s.pt --input_w 1280
retry $PY --dataset visdrone --weights yolo11s.pt --max_items 700 --blur 2 4 8 16
retry $PY --dataset visdrone --weights yolo11s.pt --max_items 700 --occ 0.25 0.5 0.75
