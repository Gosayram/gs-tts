#!/usr/bin/env bash
# Resource-limited pipeline: clean → prepare → 20-step speed test for Masha.
# Leaves ~half the CPU cores to the user; niced so foreground apps win.
# Waits for the dialogs download to finish before starting.
set -euo pipefail

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4
export RAYON_NUM_THREADS=4

echo "waiting for the dialogs download to finish …"
while pgrep -f "[g]s-tts download" >/dev/null; do sleep 30; done
test -f work/metadata.csv || { echo "work/metadata.csv missing — download failed?"; exit 1; }

echo "=== 1/3 clean (rust logic via python wrapper) ==="
nice -n 10 uv run gs-tts clean

echo "=== 2/3 prepare (stress marks + CTC alignment; the long step) ==="
nice -n 10 uv run gs-tts prepare

echo "=== 3/3 20-step speed test (GAN phase on, batch 4500) ==="
nice -n 10 caffeinate -i uv run tiny-voca-ru-train \
  --data-dir work/prepared --init-from base --init-voice F \
  --output work/speedtest --device cpu --steps 20 --save-every 100 \
  --batch-frames 4500 --gan-start 10 --log-every 5

echo "=== done — read elapsed from the log above ==="
