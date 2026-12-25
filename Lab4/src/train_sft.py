"""Part I: QLoRA Supervised Fine-Tuning (SFT) of Qwen2-1.5B-Instruct on Python code.

Key properties verified for torch 2.11 / transformers 5.16.1 / peft 0.22.0 / trl 1.20.0:
- Uses integer `warmup_steps` (since `warmup_ratio` was removed from SFTConfig).
- Uses `completion_only_loss=True` with pre-formatted `prompt`/`completion` string
  columns and verifies `-100` prompt masking directly on the first dataloader batch.
- Routes TensorBoard logs via `TENSORBOARD_LOGGING_DIR` and W&B logs via `WANDB_DIR`
  (falling back to `WANDB_MODE=offline` automatically when `WANDB_API_KEY` is absent).
- After training, merges the LoRA adapter into a bf16/fp16 copy of the base model on
  CPU (`checkpoints/sft_merged/`) so Part II DPO starts from the exact SFT policy
  without double-quantization artifacts.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
from pathlib import Path
from typing import Any

# Ensure `src` imports cleanly whether executed as `python src/train_sft.py` or `-m src.train_sft`
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    DEFAULT_SEED,
    LOGS_DIR,
    MODEL_ID,
    SFT_ADAPTER_DIR,
    SFT_DATA_DIR,
    SFT_DEFAULTS,
    SFT_MERGED_DIR,
    build_bnb_config,
    build_lora_config,
    configure_logging_env,
    ensure_dirs,
    get_compute_dtype,
    set_global_seed,
)


def _load_sft_splits(max_train_samples: int | None = None, max_val_samples: int | None = None):
    from datasets import load_from_disk

    train_path = SFT_DATA_DIR / "train"
    val_path = SFT_DATA_DIR / "val"
    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError(
            f"Prepared SFT dataset not found in {SFT_DATA_DIR}. Run `python src/data_prep.py` first."
        )
    train_ds = load_from_disk(str(train_path))
    val_ds = load_from_disk(str(val_path))

    # Keep strictly the prompt/completion text columns expected by SFTTrainer
    keep_cols = {"prompt", "completion"}
    train_drop = [c for c in train_ds.column_names if c not in keep_cols]
    val_drop = [c for c in val_ds.column_names if c not in keep_cols]
    if train_drop:
        train_ds = train_ds.remove_columns(train_drop)
    if val_drop:
        val_ds = val_ds.remove_columns(val_drop)

    if max_train_samples is not None:
        train_ds = train_ds.select(range(min(max_train_samples, len(train_ds))))
    if max_val_samples is not None:
        val_ds = val_ds.select(range(min(max_val_samples, len(val_ds))))
    return train_ds, val_ds


def verify_completion_only_masking(trainer: Any, tokenizer: Any, save_path: Path | None = None) -> dict[str, Any]:
    """Inspect the first batch from `trainer.get_train_dataloader()` and assert masking."""
    dataloader = trainer.get_train_dataloader()
    batch = next(iter(dataloader))

    if "labels" not in batch or "input_ids" not in batch:
        raise AssertionError(f"Expected 'input_ids' and 'labels' in batch, found keys: {list(batch.keys())}")

    input_ids = batch["input_ids"][0].detach().cpu().tolist()
    labels = batch["labels"][0].detach().cpu().tolist()
    attn_mask = (
        batch["attention_mask"][0].detach().cpu().tolist()
        if "attention_mask" in batch
        else [1] * len(input_ids)
    )

    valid_positions = [i for i, m in enumerate(attn_mask) if m == 1]
    masked_positions = [i for i in valid_positions if labels[i] == -100]
    unmasked_positions = [i for i in valid_positions if labels[i] != -100]

    assert len(masked_positions) > 0, "Prompt masking failed: zero tokens masked with -100!"
    assert len(unmasked_positions) > 0, "Completion loss failed: all tokens are masked with -100!"
    assert labels[valid_positions[0]] == -100, (
        "Expected the first valid (prompt) token to be masked with -100, "
        f"got {labels[valid_positions[0]]}."
    )

    first_unmasked = unmasked_positions[0]
    prompt_prefix_ids = [input_ids[i] for i in valid_positions if i < first_unmasked]
    completion_ids = [input_ids[i] for i in unmasked_positions]

    # Ensure no non-padding token after the completion start is unexpectedly masked
    trailing_masked_after_start = [i for i in valid_positions if i >= first_unmasked and labels[i] == -100]
    assert not trailing_masked_after_start, (
        f"Found unexpected -100 labels inside completion region at indices {trailing_masked_after_start[:10]}"
    )

    prompt_decoded = tokenizer.decode(prompt_prefix_ids, skip_special_tokens=False)
    completion_decoded = tokenizer.decode(completion_ids, skip_special_tokens=False)
    assert "<|im_start|>assistant" in prompt_decoded, (
        f"Expected '<|im_start|>assistant' inside masked prompt prefix, got tail: {prompt_decoded[-120:]!r}"
    )

    report = {
        "batch_size": int(batch["input_ids"].shape[0]),
        "seq_len": len(input_ids),
        "valid_tokens": len(valid_positions),
        "prompt_masked_tokens": len(masked_positions),
        "completion_unmasked_tokens": len(unmasked_positions),
        "masked_fraction": round(len(masked_positions) / max(1, len(valid_positions)), 4),
        "prompt_tail_preview": prompt_decoded[-120:],
        "completion_head_preview": completion_decoded[:160],
        "completion_tail_preview": completion_decoded[-80:],
        "ends_with_eos": completion_ids[-1] == tokenizer.eos_token_id,
    }
    print(
        "[SFT Mask Check PASSED] "
        f"valid={report['valid_tokens']} | masked_prompt={report['prompt_masked_tokens']} "
        f"| unmasked_completion={report['completion_unmasked_tokens']} "
        f"| ends_with_eos={report['ends_with_eos']}"
    )
    print(f"  prompt tail     : {report['prompt_tail_preview']!r}")
    print(f"  completion head : {report['completion_head_preview']!r}")

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def merge_sft_adapter_on_cpu(
    base_model_id: str = MODEL_ID,
    adapter_dir: Path = SFT_ADAPTER_DIR,
    merged_dir: Path = SFT_MERGED_DIR,
    dtype: Any | None = None,
) -> None:
    """Merge the trained SFT LoRA adapter into a clean bf16/fp16 base copy on CPU."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if dtype is None:
        dtype = torch.bfloat16

    print(f"[Merge] Loading base model {base_model_id} on CPU ({dtype})...")
    tokenizer = AutoTokenizer.from_pretrained(base_model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_cpu = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        dtype=dtype,
        device_map="cpu",
        low_cpu_mem_usage=True,
    )
    print(f"[Merge] Applying adapter from {adapter_dir}...")
    peft_model = PeftModel.from_pretrained(base_cpu, str(adapter_dir))
    merged_model = peft_model.merge_and_unload()

    merged_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Merge] Saving clean merged SFT policy to {merged_dir}...")
    merged_model.save_pretrained(str(merged_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(merged_dir))

    del merged_model, peft_model, base_cpu
    gc.collect()
    print("[Merge] Complete.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Part I: QLoRA SFT training on Python code.")
    parser.add_argument("--epochs", type=int, default=SFT_DEFAULTS.num_train_epochs)
    parser.add_argument("--lr", type=float, default=SFT_DEFAULTS.learning_rate)
    parser.add_argument("--max-length", type=int, default=SFT_DEFAULTS.max_length)
    parser.add_argument("--batch-size", type=int, default=SFT_DEFAULTS.per_device_train_batch_size)
    parser.add_argument("--grad-accum", type=int, default=SFT_DEFAULTS.gradient_accumulation_steps)
    parser.add_argument("--lora-r", type=int, default=SFT_DEFAULTS.lora_r)
    parser.add_argument("--lora-alpha", type=int, default=SFT_DEFAULTS.lora_alpha)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--skip-merge", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--run-name", type=str, default="sft_qwen2_1.5b_python")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_dirs()

    if args.skip_existing and (SFT_ADAPTER_DIR / "adapter_config.json").exists() and (
        args.skip_merge or (SFT_MERGED_DIR / "config.json").exists()
    ):
        print(f"[SFT] Existing checkpoint found at {SFT_ADAPTER_DIR} (skipping).")
        return

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is required for QLoRA SFT training (`bitsandbytes` 4-bit NF4). "
            "No CUDA device was detected."
        )

    set_global_seed(args.seed)
    log_env = configure_logging_env(args.run_name)
    print(f"[SFT] Logging configured: {log_env}")

    compute_dtype, use_bf16, use_fp16 = get_compute_dtype()
    print(f"[SFT] Precision: dtype={compute_dtype}, bf16={use_bf16}, fp16={use_fp16}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    train_ds, val_ds = _load_sft_splits(
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
    )
    print(f"[SFT] Loaded datasets: train={len(train_ds)}, val={len(val_ds)}")

    steps_per_epoch = math.ceil(len(train_ds) / (args.batch_size * args.grad_accum))
    total_steps = args.max_steps if args.max_steps > 0 else steps_per_epoch * args.epochs
    warmup_steps = max(1, round(total_steps * SFT_DEFAULTS.warmup_fraction))
    eval_steps = max(1, min(SFT_DEFAULTS.eval_steps, max(1, total_steps // 4)))
    save_steps = max(1, min(SFT_DEFAULTS.save_steps, total_steps))
    logging_steps = max(1, min(SFT_DEFAULTS.logging_steps, max(1, total_steps // 10)))

    print(
        f"[SFT] Schedule: total_steps={total_steps}, warmup_steps={warmup_steps}, "
        f"eval_steps={eval_steps}, logging_steps={logging_steps}"
    )

    bnb_config = build_bnb_config()
    lora_config = build_lora_config(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=SFT_DEFAULTS.lora_dropout,
        target_modules=SFT_DEFAULTS.target_modules,
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        dtype=compute_dtype,
        attn_implementation="sdpa",
        device_map={"": 0},
    )
    model.config.use_cache = False
    model.config.pad_token_id = tokenizer.pad_token_id

    sft_config = SFTConfig(
        output_dir=str(SFT_ADAPTER_DIR / "_trainer_ckpts"),
        run_name=args.run_name,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=SFT_DEFAULTS.per_device_eval_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        weight_decay=SFT_DEFAULTS.weight_decay,
        max_grad_norm=SFT_DEFAULTS.max_grad_norm,
        optim=SFT_DEFAULTS.optim,
        lr_scheduler_type=SFT_DEFAULTS.lr_scheduler_type,
        warmup_steps=warmup_steps,
        max_length=args.max_length,
        completion_only_loss=True,
        packing=False,
        bf16=use_bf16,
        fp16=use_fp16,
        gradient_checkpointing=SFT_DEFAULTS.gradient_checkpointing,
        logging_strategy="steps",
        logging_steps=logging_steps,
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=save_steps,
        save_total_limit=SFT_DEFAULTS.save_total_limit,
        report_to=["tensorboard", "wandb"],
        seed=args.seed,
        data_seed=args.seed,
        remove_unused_columns=True,
        eos_token=tokenizer.eos_token,
        dataloader_pin_memory=True,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        peft_config=lora_config,
    )

    # Mandatory runtime audit: verify prompt tokens are masked with -100
    verify_completion_only_masking(
        trainer=trainer,
        tokenizer=tokenizer,
        save_path=LOGS_DIR / "sft_mask_check.json",
    )

    print("[SFT] Starting training...")
    train_result = trainer.train()

    SFT_ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(SFT_ADAPTER_DIR))
    tokenizer.save_pretrained(str(SFT_ADAPTER_DIR))

    history_payload = {
        "run_name": args.run_name,
        "model_id": MODEL_ID,
        "n_train": len(train_ds),
        "n_val": len(val_ds),
        "config": {
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "lora_dropout": SFT_DEFAULTS.lora_dropout,
            "target_modules": SFT_DEFAULTS.target_modules,
            "epochs": args.epochs,
            "learning_rate": args.lr,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "max_length": args.max_length,
            "optim": SFT_DEFAULTS.optim,
            "lr_scheduler_type": SFT_DEFAULTS.lr_scheduler_type,
            "warmup_steps": warmup_steps,
            "total_steps": total_steps,
            "completion_only_loss": True,
            "dtype": str(compute_dtype),
        },
        "train_metrics": train_result.metrics,
        "log_history": trainer.state.log_history,
    }
    history_path = LOGS_DIR / "sft_history.json"
    history_path.write_text(json.dumps(history_payload, indent=2), encoding="utf-8")
    print(f"[SFT] Saved adapter to {SFT_ADAPTER_DIR} and history to {history_path}")

    # Cleanly finalize W&B run
    try:
        import wandb

        if wandb.run is not None:
            wandb.finish()
    except Exception as exc:
        print(f"[SFT] Warning: wandb.finish() raised {exc}")

    # Free GPU memory before CPU merge
    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()

    if not args.skip_merge:
        merge_sft_adapter_on_cpu(
            base_model_id=MODEL_ID,
            adapter_dir=SFT_ADAPTER_DIR,
            merged_dir=SFT_MERGED_DIR,
            dtype=compute_dtype if compute_dtype in (torch.bfloat16, torch.float16) else torch.bfloat16,
        )


if __name__ == "__main__":
    main()
