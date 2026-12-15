"""Phase 8: constrained beam search, width sweep on VALIDATION (accuracy / latency / memory trade-off).

  python experiments/run_beam_search.py --name ft_attn_gate_up --adapter <dir> --widths 1,2,4,8
Width 1 is run through the beam code path and must equal constrained greedy (checked here).
"""
import argparse
import json

from _common import compare, eval_rows
from src.inference import run_and_evaluate
from src.model_loader import load_model
from src.utils import REPO_ROOT, load_config, set_seed

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--config", default="configs/qlora.yaml")
ap.add_argument("--name", required=True)
ap.add_argument("--adapter")
ap.add_argument("--split", default="validation", choices=["validation", "test"])
ap.add_argument("--widths", default="1,2,4,8")
ap.add_argument("--limit", type=int)
args = ap.parse_args()

cfg = load_config(REPO_ROOT / args.config)
set_seed(cfg["seed"])
model, tok, prov = load_model(cfg["model"], adapter_path=args.adapter)
rows = []
for w in [int(x) for x in args.widths.split(",")]:
    m = run_and_evaluate(model, tok, prov, cfg, args.split, "constrained_beam", f"{args.name}_constrained_beam_w{w}",
                         limit=args.limit, beam_width=w)
    rows.append({"beam_width": w, "field_accuracy": m["field_accuracy"], "field_accuracy_ci95": m["field_accuracy_ci95"],
                 "schema_validity": m["schema_validity"], "micro_f1": m["micro_f1"],
                 "latency_mean_s": m.get("latency_s", {}).get("mean"), "latency_p90_s": m.get("latency_s", {}).get("p90"),
                 "tokens_per_second": m.get("tokens_per_second"), "peak_gpu_memory_gb": m.get("peak_gpu_memory_gb")})
greedy_tag = f"{args.name}_constrained__{args.split}"
if (REPO_ROOT / "results" / "predictions" / f"{greedy_tag}.eval.jsonl").exists():
    for r in rows:
        tag = f"{args.name}_constrained_beam_w{r['beam_width']}__{args.split}"
        r["vs_constrained_greedy"] = compare(greedy_tag, tag, f"{args.name}_beam_w{r['beam_width']}_vs_greedy__{args.split}")["field_accuracy"]
        if r["beam_width"] == 1:
            g = {x["id"]: x["parsed"] for x in eval_rows(greedy_tag)}
            b = {x["id"]: x["parsed"] for x in eval_rows(tag)}
            r["width1_equals_greedy"] = all(g[i] == b[i] for i in b)
out = REPO_ROOT / "results" / "metrics" / f"{args.name}_beam_sweep__{args.split}.json"
out.write_text(json.dumps(rows, indent=2))
print(json.dumps(rows, indent=2))
