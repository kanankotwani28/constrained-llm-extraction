#!/usr/bin/env bash
# End-to-end pipeline. Each stage is resumable; GPU stages are meant for Colab (see notebooks/).
# Usage: bash scripts/run_pipeline.sh <stage>   stages: data | baseline | train | ablation | decode | analysis | final | report
set -euo pipefail
cd "$(dirname "$0")/.."
ADAPTER=${ADAPTER:-checkpoints/qlora_final/adapter_best}
ADAPTER_ATTN=${ADAPTER_ATTN:-checkpoints/qlora_attn/adapter_best}
case "${1:-}" in
  data)
    bash scripts/download_data.sh
    python -m src.preprocessing select-candidates
    SOURCE=$(python -c "import yaml;print(yaml.safe_load(open('configs/data.yaml'))['source'])")
    if [[ $SOURCE == amazon2023 ]]; then          # public text, evidence re-located (default)
      python -m src.align2023 locate-categories
      python -m src.align2023 fetch-meta
      python -m src.align2023 align
    else                                          # canonical MAVE: needs Amazon 2018 metadata
      python -m src.preprocessing filter-meta
      bash scripts/reproduce_mave.sh
    fi
    python -m src.preprocessing build
    python -m src.schema_builder
    python -m src.eda ;;
  baseline)
    python experiments/run_baseline.py --split validation --select-prompt --limit 500
    python experiments/run_constrained.py --config configs/baseline.yaml --name base --split validation ;;
  train)
    python -m src.train --config configs/qlora.yaml --set output_dir=checkpoints/qlora_final ;;
  ablation)
    for s in 1 2 3; do python experiments/run_ablation.py --stage $s; done ;;
  decode)
    python experiments/run_constrained.py --name ft --adapter "$ADAPTER" --split validation
    python experiments/run_constrained.py --name ft_attn --adapter "$ADAPTER_ATTN" --split validation --modes freeform
    python experiments/run_beam_search.py --name ft --adapter "$ADAPTER" --widths 1,2,4,8 ;;
  analysis)
    python experiments/error_analysis.py --name ft --adapter "$ADAPTER" --compare-fp16 ;;
  final)
    python experiments/run_final.py --set-adapter CHECKPOINT_ATTN_R16="$ADAPTER_ATTN" \
      --set-adapter CHECKPOINT_ATTN_MLP_R16="$ADAPTER" --confirm-final
    python experiments/compare_logits.py
    python experiments/compare_logits.py --adapter "$ADAPTER" --tag ft ;;
  report)
    python experiments/make_report.py ;;
  *) echo "usage: $0 data|baseline|train|ablation|decode|analysis|final|report"; exit 1 ;;
esac
