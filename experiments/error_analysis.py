"""Phase 7: why does constrained greedy lose fields that free-form gets right? (VALIDATION split)

Prerequisite: the same fine-tuned checkpoint evaluated on validation in three modes, e.g.
  python experiments/run_constrained.py --adapter <dir> --name ft --split validation   (freeform + constrained)
  python experiments/run_beam_search.py --adapter <dir> --name ft --widths 4
Then:
  python experiments/error_analysis.py --adapter <dir> --name ft [--max-cases 200] [--compare-fp16]
Outputs results/error_analysis/<name>_{cases.jsonl,summary.json,examples.md,token_probs.json}.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.constrained_decoder import GrammarCache, Tracer, generate_batch  # noqa: E402
from src.dataset import encode_prompt, load_split  # noqa: E402
from src.error_analysis import analyse_case, field_transitions, summarise  # noqa: E402
from src.evaluation import evaluate_example  # noqa: E402
from src.inference import build_examples  # noqa: E402
from src.model_loader import load_model  # noqa: E402
from src.prompts import render_paragraphs  # noqa: E402
from src.utils import REPO_ROOT, load_config, read_jsonl, set_seed, write_jsonl  # noqa: E402


def load_run(tag: str):
    base = REPO_ROOT / "results" / "predictions" / tag
    return ({r["id"]: r for r in read_jsonl(f"{base}.jsonl")}, list(read_jsonl(f"{base}.eval.jsonl")))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/qlora.yaml")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--name", required=True, help="run-name prefix used for the prediction files")
    ap.add_argument("--split", default="validation")
    ap.add_argument("--beam-width", type=int, default=4)
    ap.add_argument("--max-cases", type=int, default=200)
    ap.add_argument("--compare-fp16", action="store_true", help="re-decode cases with the non-quantised model")
    args = ap.parse_args()
    if args.split == "test":
        raise SystemExit("error analysis drives decisions: validation only")
    cfg = load_config(REPO_ROOT / args.config)
    set_seed(cfg["seed"])
    out_dir = REPO_ROOT / "results" / "error_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    ff_pred, ff_ev = load_run(f"{args.name}_freeform__{args.split}")
    cg_pred, cg_ev = load_run(f"{args.name}_constrained__{args.split}")
    beam_tag = f"{args.name}_constrained_beam_w{args.beam_width}__{args.split}"
    beam = load_run(beam_tag) if (REPO_ROOT / "results" / "predictions" / f"{beam_tag}.jsonl").exists() else None

    trans = {"freeform->constrained": field_transitions(ff_ev, cg_ev)}
    if beam:
        trans["constrained->beam"] = field_transitions(cg_ev, beam[1])
    trans_json = {k: {f"{a}->{b}": n for (a, b), n in v.items()} for k, v in trans.items()}

    ff_f = {(r["id"], f["key"]): f for r in ff_ev for f in r["fields"]}
    cg_f = {(r["id"], f["key"]): f for r in cg_ev for f in r["fields"]}
    regressions = sorted(k for k in ff_f if ff_f[k]["correct"] and not cg_f[k]["correct"])
    recoveries = set()
    if beam:
        b_f = {(r["id"], f["key"]): f for r in beam[1] for f in r["fields"]}
        recoveries = {k for k in regressions if b_f[k]["correct"]}

    model, tok, prov = load_model(cfg["model"], adapter_path=args.adapter)
    grammar = GrammarCache(tok, prov["vocab_size"])
    examples = {e["id"]: e for e in build_examples(args.split, cfg, tok)}
    texts = {r["id"]: render_paragraphs(r["paragraphs"]) for r in load_split(args.split, cfg["data"]["processed_dir"])}
    cases = []
    for (eid, key) in regressions[: args.max_cases]:
        ex = examples[eid]
        c = analyse_case(model, tok, grammar, ex, encode_prompt(tok, ex["messages"]), ff_pred[eid], cg_pred[eid],
                         key, texts[eid], cfg["generation"]["max_new_tokens"])
        c["beam_recovers"] = (eid, key) in recoveries
        cases.append(c)

    if args.compare_fp16 and cases:  # quantisation attribution
        import torch
        del model
        torch.cuda.empty_cache()
        m16, tok16, _ = load_model(cfg["model"], adapter_path=args.adapter, quantize=False)
        for c in cases:
            ex = examples[c["id"]]
            o = generate_batch(m16, tok16, [encode_prompt(tok16, ex["messages"])], [ex["schema"]], grammar,
                               cfg["generation"]["max_new_tokens"])[0]
            fr = next(f for f in evaluate_example(ex, o["raw_output"])["fields"] if f["key"] == c["field"])
            c["fp16_constrained_correct"] = fr["correct"]
            if fr["correct"] and c["category"] not in ("premature_commitment",):
                c["category_before_fp16_check"] = c["category"]
                c["category"] = "quantization"
        model = m16

    # token probability distributions: divergence steps vs a sample of ordinary constrained steps
    all_steps = []
    sample_ids = sorted(examples)[:50]
    for i in range(0, len(sample_ids), 10):
        batch = [examples[j] for j in sample_ids[i:i + 10]]
        tracer = Tracer(tok, top_k=5)
        generate_batch(model, tok, [encode_prompt(tok, e["messages"]) for e in batch], [e["schema"] for e in batch],
                       grammar, cfg["generation"]["max_new_tokens"], tracer=tracer)
        all_steps += [{"raw": s.selected_raw_prob, "masked": s.selected_masked_prob, "legal_mass": s.legal_mass}
                      for steps in tracer.traces.values() for s in steps]
    token_probs = {
        "all_steps": all_steps,
        "divergence_steps": [{"raw": c["at_divergence"]["constrained_token_raw_prob"],
                              "masked": c["at_divergence"]["constrained_token_masked_prob"],
                              "legal_mass": c["at_divergence"]["legal_mass"]}
                             for c in cases if "at_divergence" in c]}

    summary = {"split": args.split, "adapter": args.adapter, "n_regression_fields": len(regressions),
               "n_analysed": len(cases), "beam_recovered_regressions": len(recoveries),
               "transitions": trans_json, **summarise(cases),
               "beam_recovery_by_category": dict(Counter(c["category"] for c in cases if c["beam_recovers"]))}
    write_jsonl(out_dir / f"{args.name}_cases.jsonl", cases)
    (out_dir / f"{args.name}_summary.json").write_text(json.dumps(summary, indent=2))
    (out_dir / f"{args.name}_token_probs.json").write_text(json.dumps(token_probs))
    lines = [f"# Constrained-decoding error examples ({args.name}, {args.split})\n",
             "Real validation cases, auto-selected (first 3 per category by product id).\n"]
    by_cat: dict[str, list[dict]] = {}
    for c in cases:
        by_cat.setdefault(c["category"], []).append(c)
    for cat, cs in sorted(by_cat.items()):
        lines.append(f"\n## {cat} ({len(cs)})\n")
        for c in cs[:3]:
            d = c.get("at_divergence", {})
            lines.append(f"- **{c['id']} / {c['field']}** gold={c['gold']}\n"
                         f"  - free-form: `{c['freeform_output'][:200]}`\n"
                         f"  - constrained: `{c['constrained_output'][:200]}`\n"
                         f"  - divergence step {c['divergence_step']}: free-form token `{d.get('freeform_token')}` "
                         f"(p={d.get('freeform_token_raw_prob')}) illegal; chose `{d.get('constrained_token')}` "
                         f"(raw p={d.get('constrained_token_raw_prob')}, legal mass={d.get('legal_mass')})\n"
                         f"  - log p(correct legal answer)={c.get('logprob_canonical_correct')} vs "
                         f"log p(greedy)={c.get('logprob_constrained_greedy')}; forced-prefix recovers: "
                         f"{(c.get('forced_prefix') or {}).get('field_correct')}; beam recovers: {c['beam_recovers']}\n")
    (out_dir / f"{args.name}_examples.md").write_text("".join(lines), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
