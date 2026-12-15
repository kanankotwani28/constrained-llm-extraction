"""QLoRA supervised fine-tuning (PEFT + bitsandbytes 4-bit NF4), resumable and config-driven.

  python -m src.train --config configs/qlora.yaml
  python -m src.train --config configs/qlora.yaml --set lora.r=8 --set lora.lora_alpha=16 \
        --set output_dir=/content/drive/MyDrive/sce/ckpt/r8   # resumes automatically if checkpoints exist

Loss covers only the assistant JSON + <|im_end|> (prompt tokens are -100; src/dataset.encode_sft).
Model selection: lowest validation loss (load_best_model_at_end), optionally re-ranked by
generation-based validation field accuracy over saved checkpoints (--select-by-generation).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import yaml

from src.dataset import SFTCollator, build_example, encode_sft, load_registry, load_split
from src.lora_math import Qwen2Dims, lora_param_count
from src.utils import REPO_ROOT, get_logger, load_config, set_seed

log = get_logger("train")


def apply_overrides(cfg: dict, sets: list[str]) -> dict:
    for s in sets or []:
        key, val = s.split("=", 1)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(val)
    return cfg


def build_sft_dataset(split: str, cfg: dict, tokenizer, limit: int | None, drop_lost: bool, seed: int):
    from datasets import Dataset

    reg = load_registry(cfg["data"]["schema_dir"])
    recs = load_split(split, cfg["data"]["processed_dir"], purpose="train")
    if limit and limit < len(recs):
        recs = random.Random(seed).sample(recs, limit)  # fixed subset for staged ablation
    rows, stats = [], {"total": len(recs), "dropped_evidence_lost": 0, "dropped_too_long": 0}
    max_len = cfg["training"]["max_seq_length"]
    for r in recs:
        ex = build_example(r, reg, tokenizer, cfg["data"]["max_input_tokens"], cfg["prompt"]["version"])
        if drop_lost and ex.evidence_lost:
            stats["dropped_evidence_lost"] += 1
            continue
        enc = encode_sft(tokenizer, ex)
        if len(enc["input_ids"]) > max_len:  # never silently cut the target: drop and count instead
            stats["dropped_too_long"] += 1
            continue
        rows.append({**enc, "length": len(enc["input_ids"]), "id": ex.id})
    stats["kept"] = len(rows)
    return Dataset.from_list(rows), stats


class JsonlLogger:
    """TrainerCallback writing every log event (+ GPU memory) to <output_dir>/train_log.jsonl."""

    def __new__(cls, path: Path):
        from transformers import TrainerCallback

        class _CB(TrainerCallback):
            def on_log(self, args, state, control, logs=None, **kw):
                row = {"step": state.global_step, "epoch": state.epoch, **(logs or {})}
                if torch.cuda.is_available():
                    row["gpu_mem_alloc_gb"] = torch.cuda.memory_allocated() / 2**30
                    row["gpu_mem_peak_gb"] = torch.cuda.max_memory_allocated() / 2**30
                with path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")

        return _CB()


def load_base_for_training(cfg: dict, tiny_model: str | None):
    from transformers import AutoModelForCausalLM

    from src.model_loader import bnb_config, load_tokenizer

    tok = load_tokenizer(cfg["model"]["name"], cfg["model"].get("revision"))
    if tiny_model:  # CPU smoke tests: small randomly initialised Qwen2 saved with save_pretrained
        model = AutoModelForCausalLM.from_pretrained(tiny_model, dtype=torch.float32)
        return model, tok
    from peft import prepare_model_for_kbit_training

    model = AutoModelForCausalLM.from_pretrained(
        cfg["model"]["name"], revision=cfg["model"].get("revision"),
        quantization_config=bnb_config(cfg["model"]["quantization"]), device_map={"": 0}, dtype=torch.float16)
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=cfg["training"]["gradient_checkpointing"],
                                            gradient_checkpointing_kwargs={"use_reentrant": False})
    return model, tok


def train(cfg: dict, tiny_model: str | None = None) -> dict:
    from peft import LoraConfig, get_peft_model
    from transformers import EarlyStoppingCallback, Trainer, TrainingArguments
    from transformers.trainer_utils import get_last_checkpoint

    t_cfg, l_cfg = cfg["training"], cfg["lora"]
    seed = cfg["seed"]
    set_seed(seed)
    out = Path(cfg["output_dir"])
    out = out if out.is_absolute() else REPO_ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    (out / "resolved_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    model, tok = load_base_for_training(cfg, tiny_model)
    lcfg = LoraConfig(r=l_cfg["r"], lora_alpha=l_cfg["lora_alpha"], lora_dropout=l_cfg["lora_dropout"],
                      bias=l_cfg.get("bias", "none"), target_modules=list(l_cfg["target_modules"]),
                      layers_to_transform=l_cfg.get("layers_to_transform"), task_type="CAUSAL_LM")
    model = get_peft_model(model, lcfg)
    trainable, total = model.get_nb_trainable_parameters()
    dims = Qwen2Dims.from_config(model.base_model.model.config.to_dict())
    expected = lora_param_count(dims, l_cfg["r"], l_cfg["target_modules"], l_cfg.get("layers_to_transform"))
    if trainable != expected:
        raise AssertionError(f"PEFT trainable {trainable} != closed form {expected}")
    log.info("trainable params %d / %d (%.4f%%)", trainable, total, 100 * trainable / total)

    train_ds, train_stats = build_sft_dataset("train", cfg, tok, t_cfg.get("train_subset"),
                                              t_cfg.get("drop_evidence_lost", True), seed)
    val_ds, val_stats = build_sft_dataset("validation", cfg, tok, t_cfg.get("eval_subset"), False, seed)
    log.info("train %s | val %s", train_stats, val_stats)

    cuda = torch.cuda.is_available() and not tiny_model
    args = TrainingArguments(
        output_dir=str(out), seed=seed, data_seed=seed,
        num_train_epochs=t_cfg["num_train_epochs"], max_steps=t_cfg.get("max_steps", -1),
        per_device_train_batch_size=t_cfg["per_device_train_batch_size"],
        per_device_eval_batch_size=t_cfg.get("per_device_eval_batch_size", t_cfg["per_device_train_batch_size"]),
        gradient_accumulation_steps=t_cfg["gradient_accumulation_steps"],
        learning_rate=t_cfg["learning_rate"], lr_scheduler_type=t_cfg["lr_scheduler_type"],
        warmup_steps=t_cfg["warmup_ratio"], max_grad_norm=t_cfg["max_grad_norm"],
        optim=t_cfg["optim"] if cuda else "adamw_torch", fp16=t_cfg["fp16"] and cuda, bf16=t_cfg["bf16"] and cuda,
        activation_checkpointing=t_cfg["gradient_checkpointing"] and cuda,
        activation_checkpointing_kwargs={"use_reentrant": False},
        eval_strategy="steps", eval_steps=t_cfg["eval_steps"], save_strategy="steps",
        save_steps=t_cfg["save_steps"], save_total_limit=t_cfg["save_total_limit"],
        load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
        logging_steps=t_cfg.get("logging_steps", 10), report_to=t_cfg.get("report_to", "none"),
        train_sampling_strategy=t_cfg.get("train_sampling_strategy", "group_by_length"),
        length_column_name="length", remove_unused_columns=False, label_names=["labels"],
        dataloader_num_workers=t_cfg.get("dataloader_num_workers", 2) if cuda else 0,
    )
    callbacks = [JsonlLogger(out / "train_log.jsonl")]
    if t_cfg.get("early_stopping_patience"):
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=t_cfg["early_stopping_patience"]))
    trainer = Trainer(model=model, args=args, train_dataset=train_ds.remove_columns(["id"]),
                      eval_dataset=val_ds.remove_columns(["id"]),
                      data_collator=SFTCollator(tok.pad_token_id), callbacks=callbacks)

    last = get_last_checkpoint(str(out)) if any(out.glob("checkpoint-*")) else None
    if last:
        log.info("resuming from %s", last)
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    result = trainer.train(resume_from_checkpoint=last)
    train_time = time.perf_counter() - t0
    final_eval = trainer.evaluate()
    adapter_dir = out / "adapter_best"
    trainer.model.save_pretrained(str(adapter_dir))
    tok.save_pretrained(str(adapter_dir))

    ledger = out / "train_time_ledger.jsonl"  # wall time summed across resumed Colab sessions
    with ledger.open("a") as f:
        f.write(json.dumps({"session_s": train_time, "resumed_from": last}) + "\n")
    total_time = sum(json.loads(l)["session_s"] for l in ledger.read_text().splitlines() if l.strip())
    history = trainer.state.log_history
    train_losses = [h["loss"] for h in history if "loss" in h]
    summary = {
        "output_dir": str(out), "adapter_dir": str(adapter_dir),
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "lora": {**l_cfg, "alpha_over_rank": l_cfg["lora_alpha"] / l_cfg["r"]},
        "trainable_params": trainable, "total_params": total, "trainable_pct": 100 * trainable / total,
        "train_stats": train_stats, "val_stats": val_stats,
        "train_time_s_this_session": train_time, "train_time_s_total": total_time,
        "global_step": trainer.state.global_step,
        "final_train_loss_logged": train_losses[-1] if train_losses else None,
        "train_loss_mean": result.training_loss,
        "final_val_loss": final_eval["eval_loss"],
        "peak_vram_gb": torch.cuda.max_memory_allocated() / 2**30 if cuda else None,
        "seed": seed, "resumed_from": last,
    }
    (out / "train_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


def select_checkpoint_by_generation(cfg: dict, n: int) -> dict:
    """Re-rank saved checkpoints by generation-based field accuracy on a validation subset."""
    from src.inference import run_and_evaluate
    from src.model_loader import load_model

    out = Path(cfg["output_dir"])
    out = out if out.is_absolute() else REPO_ROOT / out
    scores = {}
    for ck in sorted(out.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1])):
        model, tok, prov = load_model(cfg["model"], adapter_path=ck)
        m = run_and_evaluate(model, tok, prov, cfg, "validation", "freeform", f"ckptsel_{out.name}_{ck.name}", limit=n)
        scores[ck.name] = m["field_accuracy"]
        del model
        torch.cuda.empty_cache()
    best = max(scores, key=scores.get)
    res = {"criterion": f"validation field_accuracy on first {n}", "scores": scores, "selected": best}
    (out / "checkpoint_selection.json").write_text(json.dumps(res, indent=2))
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/qlora.yaml")
    ap.add_argument("--set", action="append", default=[], help="override, e.g. lora.r=8")
    ap.add_argument("--tiny-model", help="path to a small local model for CPU smoke tests")
    ap.add_argument("--select-by-generation", type=int, metavar="N")
    args = ap.parse_args()
    cfg = apply_overrides(load_config(REPO_ROOT / args.config), args.set)
    if args.select_by_generation:
        print(json.dumps(select_checkpoint_by_generation(cfg, args.select_by_generation), indent=2))
    else:
        print(json.dumps(train(cfg, args.tiny_model), indent=2, default=str))


if __name__ == "__main__":
    main()
