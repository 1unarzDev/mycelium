#!/usr/bin/env bash
# Fine-tune YOLO11s on VisDrone train (person) with RAM back-off: wait for >= 6 GB available before each (re)start,
# resume from last.pt if the host OOM guard kills the run. Run from the repo root.
set -u
export TMPDIR=$HOME/.cache/drones-runs/2026-12/optsearch/scratch/w3
PY="$HOME/.cache/optsearch-det-venv/bin/python -I optsearch/detfit/finetune.py --dataset visdrone --epochs 40 --workers 2 --batch 16 --name visdrone_yolo11s"
avail() { awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo; }
for t in 1 2 3 4 5 6 7 8; do
  until [ "$(avail)" -ge 6 ]; do echo "$(date +%T) waiting for RAM ($(avail) GB available)"; sleep 60; done
  if [ $t -eq 1 ]; then $PY && break; else $PY --resume && break; fi
  echo "$(date +%T) training exited (attempt $t); will resume"
  sleep 30
done
echo "train_visdrone done"
