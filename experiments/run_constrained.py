"""Phase 4: isolate the effect of grammar constraints. Same weights, same examples, same prompt, same
max_new_tokens and batching; only the logit mask differs. Paired bootstrap of (constrained - freeform).

  python experiments/run_constrained.py --name base --split validation
  python experiments/run_constrained.py --name ft_attn_gate_up --adapter <adapter_dir> --split validation
"""
import argparse
import json

from _common import compare
from src.inference import run_and_evaluate
from src.model_loader import load_model
from src.utils import REPO_ROOT, load_config, set_seed

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--config", default="configs/qlora.yaml")
ap.add_argument("--name", required=True)
ap.add_argument("--adapter")
ap.add_argument("--split", default="validation", choices=["validation", "test"])
ap.add_argument("--limit", type=int)
ap.add_argument("--modes", default="freeform,constrained")
args = ap.parse_args()

cfg = load_config(REPO_ROOT / args.config)
set_seed(cfg["seed"])
model, tok, prov = load_model(cfg["model"], adapter_path=args.adapter)
summary = {}
for mode in args.modes.split(","):
    m = run_and_evaluate(model, tok, prov, cfg, args.split, mode, f"{args.name}_{mode}", limit=args.limit)
    summary[mode] = {k: m[k] for k in ["schema_validity", "field_accuracy", "micro_f1", "truncated_rate"]}
if {"freeform", "constrained"} <= set(summary):
    summary["paired"] = compare(f"{args.name}_freeform__{args.split}", f"{args.name}_constrained__{args.split}",
                                f"{args.name}_constrained_vs_freeform__{args.split}")
print(json.dumps(summary, indent=2))
