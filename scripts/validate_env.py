"""Environment validation for every project phase.

    python scripts/validate_env.py               # CPU-safe checks (versions, xgrammar + tokenizer, LoRA math)
    python scripts/validate_env.py --gpu         # + CUDA, 4-bit NF4 load, PEFT count on the quantized model
    python scripts/validate_env.py --gpu --train-step   # + one QLoRA optimizer step (memory probe)

Writes results/env_report.json (versions, hardware, check outcomes) for run provenance.
"""

from __future__ import annotations

import argparse
import importlib
import json
import platform
import shutil
import sys
import time
import traceback
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
CHECKS: list[dict] = []


def check(name: str, required: bool = True):
    def deco(fn):
        def run(*a, **kw):
            t0 = time.perf_counter()
            try:
                detail = fn(*a, **kw)
                status = "PASS"
            except Exception as e:  # noqa: BLE001 - we report every failure
                detail = f"{type(e).__name__}: {e}"
                status = "FAIL" if required else "WARN"
                if "--verbose" in sys.argv:
                    traceback.print_exc()
            CHECKS.append({"check": name, "status": status, "detail": detail,
                           "seconds": round(time.perf_counter() - t0, 2)})
            print(f"[{status}] {name}: {detail}")
            return status == "PASS"
        return run
    return deco


def pinned_requirements() -> dict[str, str]:
    pins = {}
    for line in (ROOT / "requirements.txt").read_text().splitlines():
        line = line.split("#")[0].strip()
        if "==" in line and ";" not in line:
            name, ver = line.split("==")
            pins[name.strip().lower()] = ver.strip()
    return pins


@check("python version")
def check_python():
    v = sys.version_info
    if v < (3, 11):
        raise RuntimeError(f"Python {platform.python_version()} < 3.11 (transformers 5 requires >=3.11)")
    return platform.python_version()


@check("pinned package versions")
def check_versions():
    mismatches, found = [], {}
    for name, want in pinned_requirements().items():
        try:
            have = metadata.version(name)
        except metadata.PackageNotFoundError:
            if name == "bitsandbytes":
                found[name] = "not installed (GPU-only)"
                continue
            raise
        found[name] = have
        if have.split("+")[0] != want:
            mismatches.append(f"{name} {have} != {want}")
    if mismatches:
        raise RuntimeError("; ".join(mismatches))
    return found


@check("closed-form LoRA count == PEFT (meta device, full Qwen2.5-1.5B shape)")
def check_lora_math():
    import torch
    import transformers
    from peft import LoraConfig, get_peft_model

    from src.lora_math import ALL_MODULES, QWEN25_15B, base_param_count, lora_param_count

    cfg = transformers.AutoConfig.from_pretrained(MODEL_ID)
    with torch.device("meta"):
        model = transformers.AutoModelForCausalLM.from_config(cfg)
    pm = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, target_modules=list(ALL_MODULES),
                                          task_type="CAUSAL_LM"))
    trainable, total = pm.get_nb_trainable_parameters()
    assert total - trainable == base_param_count(QWEN25_15B), (total - trainable)
    assert trainable == lora_param_count(QWEN25_15B, 16, ALL_MODULES), trainable
    return f"r16 all-modules trainable={trainable:,} ({100 * trainable / total:.3f}%)"


@check("xgrammar: compile schema, mask, accept, fork, EOS")
def check_xgrammar():
    import torch
    import xgrammar as xgr
    from transformers import AutoConfig, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    vocab = AutoConfig.from_pretrained(MODEL_ID).vocab_size  # 151936 > len(tok)=151665: pad rows masked
    info = xgr.TokenizerInfo.from_huggingface(tok, vocab_size=vocab)
    schema = {"type": "object", "properties": {"Color": {"type": ["string", "null"]}},
              "required": ["Color"], "additionalProperties": False}
    compiled = xgr.GrammarCompiler(info).compile_json_schema(json.dumps(schema), any_whitespace=False)
    matcher = xgr.GrammarMatcher(compiled)
    bitmask = xgr.allocate_token_bitmask(1, info.vocab_size)
    target = tok.encode('{"Color": "Navy Blue"}', add_special_tokens=False) + [tok.eos_token_id]
    for step, token in enumerate(target):
        matcher.fill_next_token_bitmask(bitmask)
        logits = torch.zeros(1, vocab)
        xgr.apply_token_bitmask_inplace(logits, bitmask)
        assert torch.isfinite(logits[0, token]), f"legal token masked at step {step}"
        if step == 1:
            fork = matcher.fork()
        assert matcher.accept_token(token), f"rejected token at step {step}"
    assert matcher.is_terminated()
    assert not fork.is_terminated(), "fork shares state"
    bad = xgr.GrammarMatcher(compiled)
    assert not all(bad.accept_token(t) for t in tok.encode('{"Colour"', add_special_tokens=False))
    return f"vocab_type={info.vocab_type.name}, stop_ids={info.stop_token_ids}, padded_vocab={vocab}"


@check("disk space >= 40 GB free", required=False)
def check_disk():
    free = shutil.disk_usage(ROOT).free / 2**30
    if free < 40:
        raise RuntimeError(f"{free:.1f} GB free (raw Amazon meta ~12 GB + checkpoints)")
    return f"{free:.0f} GB free"


@check("Google Drive mounted (Colab)", required=False)
def check_drive():
    try:
        importlib.import_module("google.colab")
    except ImportError:
        return "not on Colab (skipped)"
    if not Path("/content/drive/MyDrive").exists():
        raise RuntimeError("mount Drive: from google.colab import drive; drive.mount('/content/drive')")
    return "/content/drive/MyDrive"


@check("CUDA GPU")
def check_cuda():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("torch.cuda.is_available() is False")
    p = torch.cuda.get_device_properties(0)
    bf16 = torch.cuda.is_bf16_supported()
    return {"name": p.name, "vram_gb": round(p.total_memory / 2**30, 2),
            "capability": f"{p.major}.{p.minor}", "bf16": bf16,
            "cuda": torch.version.cuda, "note": "use fp16 compute" if not bf16 else "bf16 ok"}


@check("4-bit NF4 load + forward + PEFT count on quantized model")
def check_4bit(train_step: bool):
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    from src.lora_math import QWEN25_15B, lora_param_count

    torch.cuda.reset_peak_memory_stats()
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=bnb, device_map={"": 0},
                                                 dtype=torch.float16)
    load_gb = torch.cuda.max_memory_allocated() / 2**30
    msgs = [{"role": "user", "content": "Reply with the JSON {\"ok\": true}."}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True).to(0)
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=12, do_sample=False)
    text = tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)

    mods = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj"]
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    pm = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                                          target_modules=mods, task_type="CAUSAL_LM"))
    trainable, total = pm.get_nb_trainable_parameters()
    expect = lora_param_count(QWEN25_15B, 16, mods)
    assert trainable == expect, f"PEFT trainable {trainable} != closed form {expect}"
    result = {"weights_gb": round(load_gb, 2), "greedy_sample": text, "trainable": trainable,
              "pct_peft": round(100 * trainable / total, 4)}

    if train_step:
        import bitsandbytes as bnb_lib

        opt = bnb_lib.optim.PagedAdamW8bit([p for p in pm.parameters() if p.requires_grad], lr=2e-4)
        batch = torch.randint(0, 150000, (4, 1024), device=0)
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.float16):
            loss = pm(input_ids=batch, labels=batch).loss
        loss.backward()
        opt.step()
        torch.cuda.synchronize()
        result["train_step_mb4_seq1024"] = {"peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                                            "seconds": round(time.perf_counter() - t0, 2)}
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--train-step", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    check_python()
    check_versions()
    check_lora_math()
    check_xgrammar()
    check_disk()
    check_drive()
    if args.gpu and check_cuda():
        check_4bit(args.train_step)

    report = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "platform": platform.platform(),
              "python": platform.python_version(), "checks": CHECKS}
    out = ROOT / "results" / "env_report.json"
    out.write_text(json.dumps(report, indent=2, default=str))
    failed = [c["check"] for c in CHECKS if c["status"] == "FAIL"]
    print(f"\n{len(CHECKS) - len(failed)}/{len(CHECKS)} checks passed -> {out.relative_to(ROOT)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
