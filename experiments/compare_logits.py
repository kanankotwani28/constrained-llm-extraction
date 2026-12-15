"""Phase 10: numerical parity of the from-scratch decoder against the official HF Qwen2 model.

  python experiments/compare_logits.py                          # base model, FP32, eager + sdpa
  python experiments/compare_logits.py --adapter <dir> --tag ft # fine-tuned: LoRA merged into FP32 base

Both models use identical FP32 weights (shared storage), identical token ids, position ids and masks,
eval mode, TF32 disabled. Never compares against a 4-bit model (quantisation error is not an
implementation error). Writes results/metrics/decoder_parity[_<tag>].json and the raw |diff| sample
used for the error-distribution plot.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import GenerationConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from decoder import load_from_hf_model  # noqa: E402
from src.utils import REPO_ROOT, set_seed  # noqa: E402

PROMPTS = [
    "Navy",
    "Extract the color: Nike Air Zoom Pegasus 39 Men's Running Shoes, Navy Blue/White, Size 10.",
    ("Title: D'Addario EJ26 Phosphor Bronze Acoustic Guitar Strings, Custom Light, 11-52\n"
     "Description: .011-.052 Custom Light Gauge Acoustic Guitar Strings, Phosphor Bronze. ") * 6,
    ("Feature: Rod pocket curtain panels in ivory linen blend, 52 x 84 inches, set of two. "
     "Machine washable; light filtering; fits rods up to 1.5 inch diameter. ") * 14,
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--adapter")
    ap.add_argument("--tag", default="base")
    ap.add_argument("--gen-tokens", type=int, default=32)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    set_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tok = AutoTokenizer.from_pretrained(args.model)
    t0 = time.perf_counter()
    hf = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32, attn_implementation="eager")
    if args.adapter:
        from peft import PeftModel

        hf = PeftModel.from_pretrained(hf, args.adapter).merge_and_unload()
    hf = hf.to(args.device).eval()
    ours = load_from_hf_model(hf, share=True)
    load_s = time.perf_counter() - t0

    report = {"model": args.model, "adapter": args.adapter, "dtype": "float32", "device": args.device,
              "torch": torch.__version__, "cases": [], "load_s": load_s}
    diffs_sample = {"eager": [], "sdpa": []}
    for impl in ["eager", "sdpa"]:
        hf.config._attn_implementation = impl
        for text in PROMPTS:
            msgs = [{"role": "user", "content": text}]
            ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt",
                                          return_dict=True)["input_ids"].to(args.device)
            with torch.no_grad():
                ref = hf(input_ids=ids, output_hidden_states=True)
                mine, hidden = ours(ids, return_hidden=True)
            d = (ref.logits - mine).abs()
            layer_max = [float((a - b).abs().max()) for a, b in zip(ref.hidden_states[:-1], hidden[:-1])]
            case = {"attn_impl": impl, "seq_len": ids.shape[1], "max_abs": float(d.max()),
                    "mean_abs": float(d.mean()), "logit_scale_max": float(ref.logits.abs().max()),
                    "argmax_agreement": float((ref.logits.argmax(-1) == mine.argmax(-1)).float().mean()),
                    "per_layer_hidden_max_abs": layer_max}
            diffs_sample[impl].append(d.flatten()[torch.randperm(d.numel())[:20000]].cpu().numpy())
            if impl == "eager":
                # incremental (KV-cached) greedy decoding vs HF generate
                # Explicit clean config: the checkpoint's generation_config.json ships repetition_penalty=1.1
                # (plus top_k/top_p/temperature), and HF applies repetition_penalty even with do_sample=False,
                # which would make the "greedy" reference not greedy at all.
                pure_greedy = GenerationConfig(do_sample=False, num_beams=1, repetition_penalty=1.0, max_new_tokens=args.gen_tokens,
                                               eos_token_id=None, pad_token_id=tok.pad_token_id)
                ref_gen = hf.generate(ids, attention_mask=torch.ones_like(ids), generation_config=pure_greedy)
                ref_gen = ref_gen[0, ids.shape[1]:].tolist()
                our_gen = ours.generate_greedy(ids, args.gen_tokens)
                # HF restores the checkpoint's eos ids even when eos_token_id=None is passed, so apply the
                # same stop rule (cut after the first stop token) to our output before comparing.
                stops = {tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")}
                cut = next((i + 1 for i, t in enumerate(our_gen) if t in stops), len(our_gen))
                our_gen = our_gen[:cut]
                case["generated_len_ref"], case["generated_len_ours"] = len(ref_gen), len(our_gen)
                case["generated_token_agreement"] = float(np.mean([a == b for a, b in zip(ref_gen, our_gen)]))
                case["generated_identical"] = ref_gen == our_gen
                # cached vs uncached inside our implementation
                cache = ours.new_cache()
                with torch.no_grad():
                    split = ids.shape[1] // 2
                    a = ours(ids[:, :split], cache=cache)
                    b = ours(ids[:, split:], cache=cache)
                case["cached_vs_uncached_max_abs"] = float((torch.cat([a, b], 1) - mine).abs().max())
            report["cases"].append(case)
            print(json.dumps({k: v for k, v in case.items() if k != "per_layer_hidden_max_abs"}))
    report["overall_max_abs"] = max(c["max_abs"] for c in report["cases"])
    report["overall_max_abs_eager"] = max(c["max_abs"] for c in report["cases"] if c["attn_impl"] == "eager")
    report["meets_1e-4"] = report["overall_max_abs"] <= 1e-4
    report["all_generations_identical"] = all(c.get("generated_identical", True) for c in report["cases"])
    out = REPO_ROOT / "results" / "metrics" / (f"decoder_parity_{args.tag}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    for impl, parts in diffs_sample.items():
        np.save(REPO_ROOT / "results" / "metrics" / f"decoder_parity_{args.tag}_absdiff_sample_{impl}.npy", np.concatenate(parts))
    print(f"overall max |diff| = {report['overall_max_abs']:.3e}  (meets 1e-4: {report['meets_1e-4']})")


if __name__ == "__main__":
    main()
