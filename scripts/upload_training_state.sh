#!/usr/bin/env bash
# Upload the locally prepared training state so the GitHub Actions chunks can
# resume from it. Run AFTER scripts/prepare_and_speedtest.sh has succeeded.
# Requires: gh auth login with repo scope.
set -euo pipefail

test -f work/prepared/train.jsonl || {
  echo "no work/prepared — run scripts/prepare_and_speedtest.sh first"
  exit 1
}

echo "packing prepared features (xz) …"
tar -cJf prepared.tar.zst -C work prepared

SIZE_MB=$(du -m prepared.tar.zst | cut -f1)
if [ "$SIZE_MB" -gt 1900 ]; then
  echo "prepared.tar.zst is ${SIZE_MB} MB — over the 2 GiB release-asset limit. Split or prune."
  exit 1
fi

gh release create training-state --prerelease --title "Training state" \
  --notes "Prepared dataset + latest checkpoint for the chunked trainer" 2>/dev/null || true

echo "uploading prepared.tar.zst …"
gh release upload training-state prepared.tar.zst --clobber

if [ -f work/speedtest/last.pt ]; then
  echo "uploading last.pt (20-step warm start) …"
  gh release upload training-state work/speedtest/last.pt --clobber || true
fi

rm -f prepared.tar.zst
echo "training-state is ready — dispatch the train-and-release workflow"
