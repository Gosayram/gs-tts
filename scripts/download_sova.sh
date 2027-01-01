#!/usr/bin/env bash
# Download SOVA dataset subsets (CC-BY-4.0) from Yandex Disk into test_results/.
# Usage: ./scripts/download_sova.sh [RuDevices|RuDevicesAudiobooks|all]
#
# Subsets (from the official sova-dataset README):
#   RuDevices.tar          ~10.4 GB   101 h live speech, manual annotation, 98%
#   RuDevicesAudiobooks.tar ~30.2 GB  298 h audiobooks, manual annotation, 99%  <- best for TTS
#
# Disk note: keep ~2x the tar size free for extraction.
set -euo pipefail

KEY="https://disk.yandex.ru/d/jz3k7pnzTpnTgw"
DEST="${2:-test_results}"

fetch() {
  local name="$1"
  local href
  href=$(curl -s --get "https://cloud-api.yandex.net/v1/disk/public/resources/download" \
      --data-urlencode "public_key=$KEY" \
      --data-urlencode "path=/$name" |
    python3 -c "import json,sys;print(json.load(sys.stdin)['href'])")
  echo "downloading $name …"
  curl -L "$href" -o "$DEST/$name"
  echo "$name done: $(du -h "$DEST/$name" | cut -f1)"
}

case "${1:-all}" in
  RuDevices) fetch "RuDevices.tar" ;;
  RuDevicesAudiobooks) fetch "RuDevicesAudiobooks.tar" ;;
  all) fetch "RuDevices.tar"; fetch "RuDevicesAudiobooks.tar" ;;
  *) echo "usage: $0 [RuDevices|RuDevicesAudiobooks|all] [dest]" ; exit 1 ;;
esac

echo "extract with: tar -xf $DEST/<name>.tar -C $DEST"
