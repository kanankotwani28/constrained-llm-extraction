#!/usr/bin/env bash
# Join MAVE candidate labels with the filtered Amazon 2018 metadata using MAVE's OFFICIAL Apache Beam
# cleaner (keeps evidence offsets valid). Runs in an isolated venv so apache-beam never touches the
# training environment.  Usage: bash scripts/reproduce_mave.sh
set -euo pipefail
cd "$(dirname "$0")/.."
RAW=data/raw
CAND=$RAW/candidates
[[ -s $CAND/candidate_meta.json ]] || { echo "run: python -m src.preprocessing filter-meta"; exit 2; }
MAVE_DIR=${MAVE_DIR:-$RAW/MAVE}
if [[ ! -d $MAVE_DIR ]]; then
  GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 https://github.com/google-research-datasets/MAVE.git "$MAVE_DIR"
fi
BEAM_ENV=${BEAM_ENV:-$RAW/.beam_env}
if [[ ! -x $BEAM_ENV/bin/python ]]; then
  python -m venv "$BEAM_ENV"
  "$BEAM_ENV/bin/pip" install -q -r "$MAVE_DIR/requirements.txt"
fi
mkdir -p "$RAW/reproduce"
for kind in positives negatives; do
  out=$RAW/reproduce/mave_${kind}.jsonl
  if [[ -s $out ]]; then echo "[skip] $out"; continue; fi
  "$BEAM_ENV/bin/python" "$MAVE_DIR/clean_amazon_product_metadata_main.py" \
    --input_amazon_product_metadata_json_filename="$CAND/candidate_meta.json" \
    --input_attribute_labels_json_lines_filename="$CAND/candidate_${kind}_labels.jsonl" \
    --output_json_lines_filename="$out" \
    --output_json_lines_stat_filename="$RAW/reproduce/mave_${kind}_counts"   # cleaner writes unsharded files
done
wc -l $RAW/reproduce/*.jsonl
