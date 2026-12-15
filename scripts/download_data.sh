#!/usr/bin/env bash
# Download MAVE labels (public, Git LFS media) and check for the Amazon 2018 metadata.
# Usage: bash scripts/download_data.sh [--samples-only]
set -euo pipefail
cd "$(dirname "$0")/.."
RAW=data/raw
mkdir -p "$RAW"
BASE=https://media.githubusercontent.com/media/google-research-datasets/MAVE/main/labels

fetch() {  # fetch <file>
  local f=$1
  if [[ -s "$RAW/$f" ]]; then echo "[skip] $f exists"; return; fi
  echo "[get ] $f"
  curl -fL --retry 3 -C - -o "$RAW/$f.part" "$BASE/$f"
  mv "$RAW/$f.part" "$RAW/$f"
}

fetch mave_positives_labels_sample.jsonl
fetch mave_negatives_labels_sample.jsonl
if [[ "${1:-}" != "--samples-only" ]]; then
  fetch mave_positives_labels.jsonl   # ~745 MB
  fetch mave_negatives_labels.jsonl
fi
( cd "$RAW" && sha256sum mave_*.jsonl > ../manifests/raw_labels.sha256 )
echo "[ok  ] label hashes -> data/manifests/raw_labels.sha256"

SOURCE=$(python -c "import yaml;print(yaml.safe_load(open('configs/data.yaml'))['source'])" 2>/dev/null || echo amazon2023)
if [[ $SOURCE == amazon2023 ]]; then
  echo "[ok  ] source=amazon2023: product text is streamed later by 'python -m src.align2023' (public, no form)"
  exit 0
fi
META="$RAW/All_Amazon_Meta.json"
if [[ -s "$META" || -s "$META.gz" ]]; then
  echo "[ok  ] Amazon 2018 metadata found"
else
  cat <<MSG
[MISSING] $META   (source=amazon2018)
  Request access at https://nijianmo.github.io/amazon/index.html (Google Form),
  download All_Amazon_Meta.json(.gz) and place it at $META (or .gz),
  or set 'source: amazon2023' in configs/data.yaml to use the public 2023 text.
MSG
  exit 2
fi
