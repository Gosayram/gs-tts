"""Convert extracted SOVA RuDevices shards into sova_ru_devices_metadata.csv.

Usage: uv run python scripts/convert_sova.py [test_results]
Expects the tar extracted: test_results/<shard>/<shard>/<uuid>.txt + .wav pairs.
"""

from __future__ import annotations

import csv
import pathlib
import sys

root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "test_results")
txts = sorted(p for p in root.glob("*/*/*.txt") if p.with_suffix(".wav").exists())
print(f"pairs found: {len(txts)}")

rows = 0
out = root / "sova_ru_devices_metadata.csv"
with out.open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["audio", "text", "speaker"])
    for txt in txts:
        text = txt.read_text(encoding="utf-8", errors="replace").strip()
        if text:
            w.writerow([txt.with_suffix(".wav").relative_to(root).as_posix(), text, "unknown"])
            rows += 1
print(f"wrote {rows} rows to {out}")
