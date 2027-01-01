#!/usr/bin/env bash
# Resource-limited local pipeline: sync → download → clean → prepare → 20-step
# speed test. Self-sufficient: recreates the venv and data if they are missing.
# Leaves ~half the CPU cores to the user; niced so foreground apps win.
set -euo pipefail

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4
export RAYON_NUM_THREADS=4

echo "=== 0/4 sync (recreates .venv if missing) ==="
uv sync --extra train

echo "=== 0b/4 base model (needed for --init-from) ==="
uv run gs-tts base

echo "=== 1/4 download (skipped if data/dialogs already present) ==="
if [ ! -f data/dialogs/metadata.csv ]; then
  uv run gs-tts download --dataset dialogs --speaker M --emotion neutral
fi

echo "=== 2/4 clean ==="
nice -n 10 uv run gs-tts clean

echo "=== 3/4 prepare (stress marks + CTC alignment; the long step) ==="
nice -n 10 uv run gs-tts prepare

echo "=== 4/4 20-step speed test (GAN phase on, batch 4500) ==="
nice -n 10 caffeinate -i uv run tiny-voca-ru-train \
  --data-dir work/prepared --init-from base --init-voice F \
  --output work/speedtest --device cpu --steps 20 --save-every 100 \
  --batch-frames 4500 --gan-start 10 --log-every 5

echo "=== done — read elapsed from the log above ==="
