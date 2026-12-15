"""Zero-shot baseline: base Qwen2.5-1.5B-Instruct (4-bit NF4), free-form greedy decoding.

  python -m src.baseline --split validation                      # frozen prompt, full val
  python -m src.baseline --split validation --select-prompt --limit 500
  SCE_FINAL_EVAL=1 python -m src.baseline --split test            # only after the prompt is frozen
  python -m src.baseline --split validation --mode constrained    # base model + XGrammar
"""

from __future__ import annotations

import argparse
import json

from src.inference import run_and_evaluate
from src.model_loader import load_model
from src.utils import REPO_ROOT, load_config, set_seed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/baseline.yaml")
    ap.add_argument("--split", default="validation", choices=["validation", "test"])
    ap.add_argument("--mode", default="freeform", choices=["freeform", "constrained", "constrained_beam"])
    ap.add_argument("--beam-width", type=int, default=4)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--select-prompt", action="store_true", help="compare prompt.candidates on validation")
    ap.add_argument("--run-name")
    args = ap.parse_args()

    cfg = load_config(REPO_ROOT / args.config)
    set_seed(cfg["seed"])
    model, tok, prov = load_model(cfg["model"])

    if args.select_prompt:
        if args.split != "validation":
            raise SystemExit("prompt selection is validation-only")
        scores = {}
        for v in cfg["prompt"]["candidates"]:
            cfg["prompt"]["version"] = v
            m = run_and_evaluate(model, tok, prov, cfg, "validation", args.mode,
                                 f"promptsel_{v}_{args.mode}", limit=args.limit)
            scores[v] = {"schema_validity": m["schema_validity"], "field_accuracy": m["field_accuracy"]}
        best = max(scores, key=lambda v: (scores[v]["field_accuracy"], scores[v]["schema_validity"]))
        out = {"criterion": "max validation field_accuracy, tie-break validity", "scores": scores,
               "selected": best, "limit": args.limit}
        (REPO_ROOT / "results" / "metrics" / "prompt_selection.json").write_text(json.dumps(out, indent=2))
        print(json.dumps(out, indent=2))
        print(f"Freeze it: set prompt.version: {best} in configs/baseline.yaml before any test run.")
        return

    width = args.beam_width if args.mode == "constrained_beam" else 1
    name = args.run_name or f"base_{args.mode}" + (f"_w{width}" if width > 1 else "")
    m = run_and_evaluate(model, tok, prov, cfg, args.split, args.mode, name, limit=args.limit, beam_width=width)
    print(json.dumps({k: m[k] for k in ["run", "schema_validity", "field_accuracy", "micro_f1"]}, indent=2))


if __name__ == "__main__":
    main()
