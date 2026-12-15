"""Publication plots, generated ONLY from saved result files. A plot whose inputs do not exist yet is
skipped (and reported as pending) - nothing is ever drawn from placeholder numbers.

  python -m src.plots            # writes results/plots/*.png and results/plots/plot_index.json
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.utils import REPO_ROOT, read_jsonl  # noqa: E402

M = REPO_ROOT / "results" / "metrics"
P = REPO_ROOT / "results" / "predictions"
OUT = REPO_ROOT / "results" / "plots"
EA = REPO_ROOT / "results" / "error_analysis"

# reference palette (dataviz skill): fixed slot order, text inks, recessive grid
S1, S2, S3 = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 200, "font.size": 9, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
                     "grid.color": GRID, "axes.grid.axis": "y", "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
                     "legend.frameon": False, "axes.titlesize": 10, "axes.titleweight": "bold"})


def _load(name: str):
    p = M / name
    return json.loads(p.read_text()) if p.exists() else None


def _bars(ax, labels, values, color=S1, fmt="{:.1%}", errs=None):
    x = np.arange(len(labels))
    bars = ax.bar(x, values, width=0.6, color=color, edgecolor="white", linewidth=2,
                  yerr=errs, error_kw={"ecolor": INK2, "elinewidth": 1, "capsize": 3})
    ax.set_xticks(x, labels, rotation=0)
    tops = np.asarray(values, float) + (np.asarray(errs)[1] if errs is not None and np.ndim(errs) == 2
                                        else (np.asarray(errs) if errs is not None else 0))
    for b, v, top in zip(bars, values, tops):
        ax.annotate(fmt.format(v), (b.get_x() + b.get_width() / 2, top), ha="center",
                    va="bottom", xytext=(0, 3), textcoords="offset points", color=INK, fontsize=8)
    return bars


def _ci_err(metrics_list, key="field_accuracy"):
    lo = [m[key] - m[f"{key}_ci95"][0] for m in metrics_list]
    hi = [m[f"{key}_ci95"][1] - m[key] for m in metrics_list]
    return np.array([lo, hi])


def _save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT / name)
    plt.close(fig)
    return name


def _final_or_val(prefix_test: str, prefix_val: str):
    return _load(f"{prefix_test}__test.json") or _load(f"{prefix_val}__validation.json")


# ----------------------------------------------------------------------------------------- plots
def plot_baseline_vs_finetuned():
    runs = [("Base\nfree-form", "final_base_freeform", "base_freeform"),
            ("QLoRA attn\nfree-form", "final_qlora_attn_freeform", "ft_attn_freeform"),
            ("QLoRA attn+MLP\nfree-form", "final_qlora_attn_mlp_freeform", "ft_freeform")]
    ms = [(lab, _final_or_val(t, v)) for lab, t, v in runs]
    ms = [(lab, m) for lab, m in ms if m]
    if len(ms) < 2:
        return None
    fig, ax = plt.subplots(figsize=(5, 3.2))
    _bars(ax, [l for l, _ in ms], [m["field_accuracy"] for _, m in ms], errs=_ci_err([m for _, m in ms]))
    ax.set_ylabel("Field-level accuracy")
    ax.set_ylim(0, 1)
    ax.set_title(f"Extraction accuracy ({ms[0][1]['split']}, n={ms[0][1]['n_examples']})")
    return _save(fig, "accuracy_baseline_vs_finetuned.png")


def plot_validity():
    pairs = [("Base", "final_base", "base"), ("QLoRA", "final_qlora_attn_mlp", "ft")]
    rows = []
    for lab, t, v in pairs:
        ff, cg = _final_or_val(f"{t}_freeform", f"{v}_freeform"), _final_or_val(f"{t}_constrained", f"{v}_constrained")
        if ff and cg:
            rows.append((lab, ff, cg))
    if not rows:
        return None
    fig, ax = plt.subplots(figsize=(5, 3.2))
    x = np.arange(len(rows))
    for off, idx, col, name in [(-0.17, 1, S1, "Free-form"), (0.17, 2, S2, "Grammar-constrained")]:
        vals = [r[idx]["schema_validity"] for r in rows]
        bars = ax.bar(x + off, vals, 0.32, color=col, edgecolor="white", linewidth=2, label=name)
        for b, r in zip(bars, rows):
            ax.annotate(f"{r[idx]['schema_valid_count']}/{r[idx]['n_examples']}", (b.get_x() + b.get_width() / 2, b.get_height()),
                        ha="center", va="bottom", xytext=(0, 3), textcoords="offset points", fontsize=7, color=INK)
    ax.set_xticks(x, [r[0] for r in rows])
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("JSON schema validity")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    ax.set_title("Schema validity: free-form vs constrained", pad=24)
    return _save(fig, "validity_freeform_vs_constrained.png")


def _stage1():
    return _load("ablation_stage1.json")


def plot_rank():
    rows = _stage1()
    if not rows:
        return None
    sel = sorted([r for r in rows if r["modules"] == "attn_gate_up" and r["alpha_over_rank"] == 2], key=lambda r: r["rank"])
    if len(sel) < 2:
        return None
    fig, ax = plt.subplots(figsize=(4.2, 3))
    ax.plot([r["rank"] for r in sel], [r["val_field_accuracy"] for r in sel], color=S1, marker="o", markersize=7)
    for r in sel:
        ax.annotate(f"{r['val_field_accuracy']:.1%}", (r["rank"], r["val_field_accuracy"]), xytext=(0, 6),
                    textcoords="offset points", ha="center", fontsize=8, color=INK)
    ax.set_xscale("log", base=2)
    ax.set_xticks([r["rank"] for r in sel], [str(r["rank"]) for r in sel])
    ax.set_xlabel("LoRA rank (alpha = 2r, attn + gate + up)")
    ax.set_ylabel("Val field accuracy (screen)")
    ax.set_title("Accuracy vs LoRA rank")
    return _save(fig, "ablation_accuracy_vs_rank.png")


def plot_params():
    rows = _stage1()
    if not rows:
        return None
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    groups = [("attn", S1, "Attention only"), ("attn_gate_up", S2, "Attn + gate + up"), ("attn_mlp_all", S3, "Attn + all MLP")]
    for mod, col, lab in groups:
        rr = [r for r in rows if r["modules"] == mod]
        if rr:
            ax.scatter([r["trainable_params"] / 1e6 for r in rr], [r["val_field_accuracy"] for r in rr], s=40,
                       color=col, edgecolor="white", linewidth=1.5, label=lab, zorder=3)
    ax.set_xlabel("Trainable parameters (millions)")
    ax.set_ylabel("Val field accuracy (screen)")
    ax.legend()
    ax.set_title("Accuracy vs trainable parameters")
    return _save(fig, "ablation_accuracy_vs_params.png")


def plot_modules():
    seeds = _load("ablation_stage3.json") or _load("ablation_stage2.json")
    if not seeds:
        return None
    by: dict[str, list[float]] = {}
    for r in seeds:
        if r["rank"] == 16 and r["modules"] in ("attn", "attn_gate_up", "attn_mlp_all"):
            by.setdefault(r["modules"], []).append(r["val_field_accuracy"])
    if len(by) < 2:
        return None
    names = {"attn": "Attention\nonly", "attn_gate_up": "Attn + gate\n+ up", "attn_mlp_all": "Attn + all\nMLP"}
    keys = [k for k in ("attn", "attn_gate_up", "attn_mlp_all") if k in by]
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    means = [float(np.mean(by[k])) for k in keys]
    errs = [float(np.std(by[k], ddof=1)) if len(by[k]) > 1 else 0 for k in keys]
    _bars(ax, [names[k] for k in keys], means, errs=errs)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Val field accuracy" + (" (mean ± sd over seeds)" if max(len(by[k]) for k in keys) > 1 else ""))
    ax.set_title("Target modules at rank 16")
    return _save(fig, "ablation_attn_vs_attn_mlp.png")


def plot_loss(train_log: str | None = None):
    candidates = [Path(train_log)] if train_log else sorted(REPO_ROOT.glob("checkpoints/**/train_log.jsonl"))
    candidates = [c for c in candidates if c.exists()]
    if not candidates:
        return None
    rows = list(read_jsonl(candidates[0]))
    tr = [(r["step"], r["loss"]) for r in rows if "loss" in r]
    ev = [(r["step"], r["eval_loss"]) for r in rows if "eval_loss" in r]
    if not tr:
        return None
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.plot(*zip(*tr), color=S1, label="Train loss")
    if ev:
        ax.plot(*zip(*ev), color=S2, marker="o", markersize=5, label="Validation loss")
    ax.set_xlabel("Optimizer step")
    ax.set_ylabel("Cross-entropy (target tokens)")
    ax.legend()
    ax.set_title(f"Training curves ({candidates[0].parent.name})")
    return _save(fig, "loss_curves.png")


def _beam_rows():
    for name in sorted(M.glob("*_beam_sweep__validation.json")):
        return json.loads(name.read_text())
    return None


def plot_beam_accuracy():
    rows = _beam_rows()
    if not rows:
        return None
    fig, ax = plt.subplots(figsize=(4.2, 3))
    w = [r["beam_width"] for r in rows]
    a = [r["field_accuracy"] for r in rows]
    lo = [r["field_accuracy"] - r["field_accuracy_ci95"][0] for r in rows]
    hi = [r["field_accuracy_ci95"][1] - r["field_accuracy"] for r in rows]
    ax.errorbar(w, a, yerr=[lo, hi], color=S1, marker="o", markersize=7, capsize=3, ecolor=INK2, elinewidth=1)
    ax.set_xscale("log", base=2)
    ax.set_xticks(w, [str(x) for x in w])
    ax.set_xlabel("Beam width (constrained)")
    ax.set_ylabel("Val field accuracy")
    ax.set_title("Beam width vs accuracy")
    return _save(fig, "beam_width_vs_accuracy.png")


def plot_beam_latency():
    rows = _beam_rows()
    if not rows or rows[0].get("latency_mean_s") is None:
        return None
    fig, ax = plt.subplots(figsize=(4.2, 3))
    w = [r["beam_width"] for r in rows]
    ax.plot(w, [r["latency_mean_s"] for r in rows], color=S1, marker="o", markersize=7)
    ax.set_xscale("log", base=2)
    ax.set_xticks(w, [str(x) for x in w])
    ax.set_xlabel("Beam width (constrained)")
    ax.set_ylabel("Amortised latency per listing (s)")
    ax.set_title("Beam width vs latency")
    return _save(fig, "beam_width_vs_latency.png")


def _best_metrics():
    for name in ["final_qlora_attn_mlp_constrained_beam_w4__test.json", "final_qlora_attn_mlp_freeform__test.json",
                 "ft_freeform__validation.json", "base_freeform__validation.json"]:
        m = _load(name)
        if m:
            return name, m
    return None, None


def plot_categories(top: int = 15):
    name, m = _best_metrics()
    if not m:
        return None
    cats = sorted(m["per_category_accuracy"].items(), key=lambda kv: -kv[1]["n"])[:top]
    fig, ax = plt.subplots(figsize=(6, 4))
    y = np.arange(len(cats))[::-1]
    ax.barh(y, [c[1]["acc"] for c in cats], color=S1, height=0.6, edgecolor="white", linewidth=2)
    ax.set_yticks(y, [f"{c[0]} (n={c[1]['n']})" for c in cats], fontsize=7)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Field accuracy")
    ax.set_title(f"Per-category accuracy, top {top} by fields ({name.split('__')[0]})")
    return _save(fig, "category_accuracy.png")


def plot_attribute_errors(top: int = 12):
    name, m = _best_metrics()
    if not m:
        return None
    ev = P / name.replace(".json", ".eval.jsonl")
    if not ev.exists():
        return None
    from collections import Counter, defaultdict
    err: dict[str, Counter] = defaultdict(Counter)
    tot: Counter = Counter()
    for r in read_jsonl(ev):
        for f in r["fields"]:
            tot[f["key"]] += 1
            if not f["correct"]:
                kind = ("wrong value" if f["pred_type"] == "values" and f["gold_type"] == "positive" else
                        "hallucinated" if f["pred_type"] == "values" else "missed / invalid")
                err[f["key"]][kind] += 1
    keys = [k for k, _ in tot.most_common(top)]
    kinds = [("wrong value", S1), ("missed / invalid", S2), ("hallucinated", S3)]
    fig, ax = plt.subplots(figsize=(6, 3.8))
    y = np.arange(len(keys))[::-1]
    left = np.zeros(len(keys))
    for kind, col in kinds:
        vals = np.array([err[k][kind] / tot[k] for k in keys])
        ax.barh(y, vals, left=left, color=col, height=0.6, edgecolor="white", linewidth=2, label=kind)
        left += vals
    ax.set_yticks(y, [f"{k} (n={tot[k]})" for k in keys], fontsize=7)
    ax.set_xlabel("Error rate (share of fields)")
    ax.legend(loc="lower right")
    ax.set_title("Error composition by attribute")
    return _save(fig, "attribute_error_distribution.png")


def plot_taxonomy():
    files = sorted(EA.glob("*_summary.json"))
    if not files:
        return None
    s = json.loads(files[0].read_text())
    items = [(k, v) for k, v in s["taxonomy"].items() if v]
    if not items:
        return None
    items.sort(key=lambda kv: kv[1])
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    y = np.arange(len(items))
    ax.barh(y, [v for _, v in items], color=S1, height=0.6, edgecolor="white", linewidth=2)
    for yy, (_, v) in zip(y, items):
        ax.annotate(str(v), (v, yy), xytext=(3, 0), textcoords="offset points", va="center", fontsize=8, color=INK)
    ax.set_yticks(y, [k.replace("_", " ") for k, _ in items], fontsize=8)
    ax.set_xlabel("Regressed fields (free-form correct, constrained wrong)")
    ax.set_title(f"Constrained-decoding error taxonomy (n={s['n_analysed']})")
    return _save(fig, "constrained_error_taxonomy.png")


def plot_token_probs():
    files = sorted(EA.glob("*_token_probs.json"))
    if not files:
        return None
    d = json.loads(files[0].read_text())
    if not d["all_steps"]:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3), sharey=False)
    bins = np.linspace(0, 1, 21)
    for ax, key, title in [(axes[0], "all_steps", "All constrained steps"), (axes[1], "divergence_steps", "Divergence steps")]:
        rows = d[key]
        if not rows:
            ax.set_visible(False)
            continue
        # step outlines, not translucent fills: overlapping alpha blends invent a third colour
        ax.hist([r["raw"] for r in rows], bins=bins, histtype="step", linewidth=2, color=S1, label="before mask (raw p)")
        ax.hist([r["masked"] for r in rows], bins=bins, histtype="step", linewidth=2, color=S2, label="after mask (renormalised)")
        ax.set_title(f"{title} (n={len(rows)})")
        ax.set_xlabel("Probability of the selected token")
    axes[0].set_ylabel("Steps")
    axes[0].legend(fontsize=7)
    return _save(fig, "token_probs_before_after_mask.png")


def plot_decoder_error():
    rep = _load("decoder_parity_base.json")
    samples = {impl: M / f"decoder_parity_base_absdiff_sample_{impl}.npy" for impl in ("eager", "sdpa")}
    if not rep or not any(p.exists() for p in samples.values()):
        return None
    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    notes = []
    for (impl, p), col in zip(samples.items(), (S1, S2)):
        if not p.exists():
            continue
        d = np.load(p)
        nz = d[d > 0]
        if nz.size == 0:  # nothing to histogram: say so instead of drawing an empty axis
            notes.append(f"{impl}: all {d.size:,} sampled logits bit-identical (diff = 0)")
            continue
        ax.hist(np.log10(nz), bins=60, histtype="step", linewidth=2, color=col)
        notes.append(f"{impl}: {nz.size:,} of {d.size:,} sampled logits differ (histogram)")
    ax.axvline(-4, color=INK2, linestyle="--", linewidth=1)
    ax.annotate("1e-4 target", (-4, 0.92), xycoords=("data", "axes fraction"), xytext=(4, 0),
                textcoords="offset points", fontsize=8, color=INK2)
    if notes:  # one plotted series at most -> plain text note instead of a legend
        ax.annotate("\n".join(notes), (0.02, 0.97), xycoords="axes fraction", va="top", fontsize=8, color=INK)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.25)  # headroom so the note never sits on the bars
    ax.set_xlabel("log10 |logit difference| (custom vs HF, FP32)")
    ax.set_ylabel("Logit entries (sample)")
    ax.set_title(f"Custom decoder parity, Qwen2.5-1.5B (max {rep['overall_max_abs']:.2e})")
    return _save(fig, "decoder_logit_error.png")


ALL = [plot_baseline_vs_finetuned, plot_validity, plot_rank, plot_params, plot_modules, plot_loss,
       plot_beam_accuracy, plot_beam_latency, plot_categories, plot_attribute_errors, plot_taxonomy,
       plot_token_probs, plot_decoder_error]


def main() -> dict:
    index = {}
    for fn in ALL:
        out = fn()
        index[fn.__name__] = out or "pending (input results not available yet)"
        print(f"{fn.__name__:<28} {index[fn.__name__]}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "plot_index.json").write_text(json.dumps(index, indent=2))
    return index


if __name__ == "__main__":
    main()
