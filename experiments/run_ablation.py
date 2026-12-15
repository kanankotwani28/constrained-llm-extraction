"""Phase 6: staged, one-factor-at-a-time LoRA ablation (configs/ablation.yaml). VALIDATION only.

  python experiments/run_ablation.py --stage 1 --ckpt-root /content/drive/MyDrive/sce/ablation
  python experiments/run_ablation.py --stage 2 --ckpt-root ...
  python experiments/run_ablation.py --stage 3 --ckpt-root ...     # extra seeds, attn vs attn+MLP
  python experiments/run_ablation.py --table                         # rebuild tables from saved runs

Every arm shares: training subset (fixed sample, seed 42), steps budget, seed, prompt, eval subset,
decoding. Each arm trains in a subprocess (clean GPU memory) and is skipped/resumed if present.
"""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

from _common import ROOT
from src.lora_math import QWEN25_15B, lora_param_count, trainable_fraction
from src.utils import load_config

CFG_PATH = "configs/ablation.yaml"


def arm_name(a: dict, seed: int) -> str:
    return f"r{a['rank']}_a{a['alpha']}_{a['modules']}_s{seed}"


def train_and_eval(a: dict, stage: str, root: str, seed: int, train_subset, epochs, val_limit, cfg) -> dict:
    name = arm_name(a, seed)
    out = Path(root) / stage / name
    out = out if out.is_absolute() else ROOT / out
    mods = cfg["module_sets"][a["modules"]]
    sets = [f"lora.r={a['rank']}", f"lora.lora_alpha={a['alpha']}", f"lora.target_modules={json.dumps(mods)}",
            f"training.num_train_epochs={epochs}", f"seed={seed}", f"output_dir={out.as_posix()}",
            f"training.train_subset={train_subset if train_subset else 'null'}"]
    if not (out / "train_summary.json").exists():  # train (auto-resumes from checkpoints in `out`)
        cmd = [sys.executable, "-m", "src.train", "--config", CFG_PATH] + sum([["--set", x] for x in sets], [])
        subprocess.run(cmd, check=True, cwd=ROOT)
    ts = json.loads((out / "train_summary.json").read_text())
    run = f"abl_{stage}_{name}"
    mpath = ROOT / "results" / "metrics" / f"{run}_freeform__validation.json"
    if not mpath.exists():  # generation-based validation evaluation (resumable)
        cmd = [sys.executable, "experiments/run_constrained.py", "--config", CFG_PATH, "--name", run,
               "--adapter", ts["adapter_dir"], "--split", "validation", "--modes", "freeform"]
        if val_limit:
            cmd += ["--limit", str(val_limit)]
        subprocess.run(cmd, check=True, cwd=ROOT)
    m = json.loads(mpath.read_text())
    n = lora_param_count(QWEN25_15B, a["rank"], mods)
    return {"stage": stage, "arm": name, "rank": a["rank"], "alpha": a["alpha"], "alpha_over_rank": a["alpha"] / a["rank"],
            "modules": a["modules"], "target_modules": "+".join(mods), "seed": seed,
            "trainable_params": ts["trainable_params"], "trainable_params_closed_form": n,
            "trainable_pct": round(100 * trainable_fraction(QWEN25_15B, n), 4),
            "val_field_accuracy": m["field_accuracy"], "val_field_accuracy_ci95": m["field_accuracy_ci95"],
            "val_micro_f1": m["micro_f1"], "val_macro_f1": m["macro_f1"], "val_schema_validity": m["schema_validity"],
            "val_n_examples": m["n_examples"], "train_time_s": ts.get("train_time_s_total"),
            "peak_vram_gb": ts.get("peak_vram_gb"), "final_train_loss": ts.get("final_train_loss_logged"),
            "final_val_loss": ts.get("final_val_loss"), "train_examples": ts["train_stats"]["kept"]}


def write_table(rows, stage):
    out = ROOT / "results" / "metrics" / f"ablation_{stage}"
    out.with_suffix(".json").write_text(json.dumps(rows, indent=2))
    if rows:
        with out.with_suffix(".csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(json.dumps(rows, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", type=int, choices=[1, 2, 3])
    ap.add_argument("--ckpt-root", default="checkpoints/ablation")
    ap.add_argument("--table", action="store_true")
    args = ap.parse_args()
    cfg = load_config(ROOT / CFG_PATH)
    seed = cfg["seed"]
    s1 = cfg["stage1_screen"]
    if args.stage == 1:
        rows = [train_and_eval(a, "stage1", args.ckpt_root, seed, s1["train_subset"], s1["epochs"], s1["val_subset"], cfg)
                for a in s1["arms"]]
        write_table(rows, "stage1")
    elif args.stage in (2, 3):
        st1 = json.loads((ROOT / "results" / "metrics" / "ablation_stage1.json").read_text())
        anchor = {"rank": 16, "alpha": 32, "modules": "attn_gate_up"}
        attn = {"rank": 16, "alpha": 32, "modules": "attn"}
        fixed = {arm_name(anchor, seed), arm_name(attn, seed)}
        others = sorted((r for r in st1 if r["arm"] not in fixed), key=lambda r: (-r["val_field_accuracy"], r["arm"]))
        arms = [anchor, attn] + ([{"rank": others[0]["rank"], "alpha": others[0]["alpha"], "modules": others[0]["modules"]}]
                                 if others else [])
        epochs = cfg["stage2_full"]["epochs"]
        if args.stage == 2:
            rows = [train_and_eval(a, "stage2", args.ckpt_root, seed, None, epochs, None, cfg) for a in arms]
            write_table(rows, "stage2")
        else:
            # seed 42 already trained in stage 2 (same budget); add the remaining seeds
            rows = [train_and_eval(a, "stage2" if s == seed else "stage3", args.ckpt_root, s, None, epochs, None, cfg)
                    for s in cfg["stage3_seeds"] for a in (anchor, attn)]
            by = {}
            for r in rows:
                by.setdefault(r["modules"], []).append(r["val_field_accuracy"])
            import numpy as np
            agg = {k: {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)) if len(v) > 1 else None, "n_seeds": len(v)}
                   for k, v in by.items()}
            if {"attn", "attn_gate_up"} <= set(agg):
                agg["attn_gate_up_minus_attn_mean"] = agg["attn_gate_up"]["mean"] - agg["attn"]["mean"]
            (ROOT / "results" / "metrics" / "ablation_stage3_seed_summary.json").write_text(json.dumps(agg, indent=2))
            write_table(rows, "stage3")
    elif not args.table:
        ap.error("give --stage or --table")


if __name__ == "__main__":
    main()
