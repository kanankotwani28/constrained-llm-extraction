"""Phase 11: frozen held-out benchmark on the 5,000-listing test split.

  python experiments/run_final.py --set-adapter CHECKPOINT_ATTN_R16=<dir> --set-adapter CHECKPOINT_ATTN_MLP_R16=<dir> --confirm-final

Safeguards: requires --confirm-final; checks the frozen prompt and the split manifest hash; records a
hash of the full resolved plan; refuses to evaluate a run name that already has test results under a
different plan hash. Resumable (predictions are appended per example).
"""
import argparse
import json
import os

from _common import ROOT, compare
from src.inference import run_and_evaluate
from src.model_loader import load_model
from src.utils import load_config, set_seed, sha256_file, sha256_json

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--config", default="configs/final.yaml")
ap.add_argument("--set-adapter", action="append", default=[], help="PLACEHOLDER=path")
ap.add_argument("--confirm-final", action="store_true")
ap.add_argument("--only", help="comma-separated run names to (re)run")
args = ap.parse_args()
if not args.confirm_final:
    raise SystemExit("refusing: this evaluates the held-out test set; pass --confirm-final")

cfg = load_config(ROOT / args.config)
subs = dict(s.split("=", 1) for s in args.set_adapter)
for r in cfg["runs"]:
    if r["adapter"] in subs:
        r["adapter"] = subs[r["adapter"]]
    if r["adapter"] and r["adapter"].startswith("CHECKPOINT_"):
        raise SystemExit(f"adapter placeholder {r['adapter']} not set")
    if r["adapter"]:
        r["adapter_sha256"] = sha256_file(os.path.join(r["adapter"], "adapter_model.safetensors"))

manifest_path = ROOT / "results" / "metrics" / "final_manifest.json"
manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"runs": {}}
split_manifest = json.loads((ROOT / "data" / "manifests" / "split_test.json").read_text())
assert split_manifest["n"] == 5000, "test split must contain exactly 5,000 listings"

os.environ["SCE_FINAL_EVAL"] = "1"
set_seed(cfg["seed"])
for r in cfg["runs"]:
    if args.only and r["name"] not in args.only.split(","):
        continue
    plan = {"run": r, "prompt_version": cfg["prompt"]["version"], "generation": cfg["generation"],
            "decoding": cfg["decoding"], "beam_width": cfg["beam_width"], "data": cfg["data"],
            "test_ids_sha256": split_manifest["ids_sha256"]}
    h = sha256_json(plan)
    prev = manifest["runs"].get(r["name"])
    if prev and prev["plan_sha256"] != h:
        raise SystemExit(f"{r['name']} already evaluated on test under a different plan; not re-tuning on test")
    manifest["runs"][r["name"]] = {"plan_sha256": h, "plan": plan}
    manifest_path.write_text(json.dumps(manifest, indent=2))
    model, tok, prov = load_model(cfg["model"], adapter_path=r["adapter"])
    for mode in r["modes"]:
        w = cfg["beam_width"] if mode == "constrained_beam" else 1
        name = f"{r['name']}_{mode}" + (f"_w{w}" if w > 1 else "")
        run_and_evaluate(model, tok, prov, cfg, "test", mode, name, beam_width=w, purpose="final")
    del model
    import torch
    torch.cuda.empty_cache()

results = {}
for a, b in cfg["comparisons"]:
    ta, tb = f"{a}__test", f"{b}__test"
    if (ROOT / "results" / "predictions" / f"{ta}.eval.jsonl").exists() and (ROOT / "results" / "predictions" / f"{tb}.eval.jsonl").exists():
        results[f"{b} - {a}"] = compare(ta, tb, f"paired_{a}__vs__{b}__test")
(ROOT / "results" / "metrics" / "final_paired_comparisons.json").write_text(json.dumps(results, indent=2))
print(json.dumps({k: v["field_accuracy"] for k, v in results.items()}, indent=2))
