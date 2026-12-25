"""Part II: Direct Preference Optimization (DPO) beta sweep starting from `sft_merged`.

Key properties verified for torch 2.11 / transformers 5.16.1 / peft 0.22.0 / trl 1.20.0:
- Loads the clean merged SFT policy (`checkpoints/sft_merged/`) in 4-bit NF4 so each
  beta run starts from exact pi_SFT without double-quantization artifacts.
- Uses `ref_model=None` + fresh LoRA adapter + `precompute_ref_log_probs=True`
  (`precompute_ref_batch_size=4`) for memory-safe, fast DPO on a single GPU.
- Uses integer `warmup_steps` and `max_length=896` with `truncation_mode="keep_end"`
  (prompts <= 512 and completions <= 384 are already enforced in `data_prep.py`).
- Leaves `gradient_checkpointing_kwargs` unset so TRL 1.20.0 sets `use_reentrant=True`
  automatically for PEFT + gradient checkpointing.
- Logs each beta run to its own TensorBoard directory and offline/online W&B run.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    DEFAULT_SEED,
    DPO_DATA_DIR,
    DPO_DEFAULTS,
    LOGS_DIR,
    SFT_MERGED_DIR,
    build_bnb_config,
    build_lora_config,
    configure_logging_env,
    dpo_adapter_dir,
    ensure_dirs,
    format_beta,
    get_compute_dtype,
    set_global_seed,
)


def _load_dpo_splits(dpo_train_samples: int | None = None, dpo_val_samples: int | None = None):
    from datasets import load_from_disk

    train_path = DPO_DATA_DIR / "train"
    val_path = DPO_DATA_DIR / "val"
    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError(
            f"Prepared DPO dataset not found in {DPO_DATA_DIR}. Run `python src/data_prep.py` first."
        )
    train_ds = load_from_disk(str(train_path))
    val_ds = load_from_disk(str(val_path))

    keep_cols = {"prompt", "chosen", "rejected"}
    train_drop = [c for c in train_ds.column_names if c not in keep_cols]
    val_drop = [c for c in val_ds.column_names if c not in keep_cols]
    if train_drop:
        train_ds = train_ds.remove_columns(train_drop)
    if val_drop:
        val_ds = val_ds.remove_columns(val_drop)

    if dpo_train_samples is not None:
        train_ds = train_ds.select(range(min(dpo_train_samples, len(train_ds))))
    if dpo_val_samples is not None:
        val_ds = val_ds.select(range(min(dpo_val_samples, len(val_ds))))
    return train_ds, val_ds


def train_single_beta(beta: float, args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import DPOConfig, DPOTrainer

    beta_str = format_beta(beta)
    out_dir = dpo_adapter_dir(beta)
    history_path = LOGS_DIR / f"dpo_beta_{beta_str}_history.json"
    run_name = f"dpo_beta_{beta_str}"

    if args.skip_existing and (out_dir / "adapter_config.json").exists() and history_path.exists():
        print(f"[DPO beta={beta_str}] Existing checkpoint and log found at {out_dir} (skipping).")
        return

    if not (SFT_MERGED_DIR / "config.json").exists():
        raise FileNotFoundError(
            f"Merged SFT model not found at {SFT_MERGED_DIR}. Run `python src/train_sft.py` first."
        )

    set_global_seed(args.seed)
    log_env = configure_logging_env(run_name)
    compute_dtype, use_bf16, use_fp16 = get_compute_dtype()

    print("\n" + "=" * 72)
    print(f"[DPO beta={beta_str}] Starting run | logging={log_env}")
    print(f"[DPO beta={beta_str}] dtype={compute_dtype}, bf16={use_bf16}, fp16={use_fp16}")
    print("=" * 72)

    tokenizer = AutoTokenizer.from_pretrained(str(SFT_MERGED_DIR))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    train_ds, val_ds = _load_dpo_splits(
        dpo_train_samples=args.dpo_train_samples,
        dpo_val_samples=args.dpo_val_samples,
    )
    print(f"[DPO beta={beta_str}] Dataset: train={len(train_ds)}, val={len(val_ds)}")

    steps_per_epoch = math.ceil(len(train_ds) / (args.batch_size * args.grad_accum))
    total_steps = args.max_dpo_steps if args.max_dpo_steps > 0 else steps_per_epoch * args.epochs
    warmup_steps = max(1, round(total_steps * DPO_DEFAULTS.warmup_fraction))
    eval_steps = max(1, min(DPO_DEFAULTS.eval_steps, max(1, total_steps // 6)))
    logging_steps = max(1, min(DPO_DEFAULTS.logging_steps, max(1, total_steps // 20)))

    print(
        f"[DPO beta={beta_str}] Schedule: total_steps={total_steps}, warmup_steps={warmup_steps}, "
        f"eval_steps={eval_steps}, logging_steps={logging_steps}"
    )

    bnb_config = build_bnb_config()
    lora_config = build_lora_config(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=DPO_DEFAULTS.lora_dropout,
        target_modules=DPO_DEFAULTS.target_modules,
    )

    model = AutoModelForCausalLM.from_pretrained(
        str(SFT_MERGED_DIR),
        quantization_config=bnb_config,
        dtype=compute_dtype,
        attn_implementation="sdpa",
        device_map={"": 0},
    )
    model.config.use_cache = False
    model.config.pad_token_id = tokenizer.pad_token_id

    use_precompute = not args.no_precompute
    dpo_config = DPOConfig(
        output_dir=str(out_dir / "_trainer_ckpts"),
        run_name=run_name,
        beta=float(beta),
        loss_type=DPO_DEFAULTS.loss_type,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=DPO_DEFAULTS.per_device_eval_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        max_steps=args.max_dpo_steps,
        learning_rate=args.lr,
        weight_decay=DPO_DEFAULTS.weight_decay,
        max_grad_norm=DPO_DEFAULTS.max_grad_norm,
        optim=DPO_DEFAULTS.optim,
        lr_scheduler_type=DPO_DEFAULTS.lr_scheduler_type,
        warmup_steps=warmup_steps,
        max_length=args.max_length,
        truncation_mode=DPO_DEFAULTS.truncation_mode,
        gradient_checkpointing=DPO_DEFAULTS.gradient_checkpointing,
        precompute_ref_log_probs=use_precompute,
        precompute_ref_batch_size=args.precompute_batch_size if use_precompute else None,
        disable_dropout=DPO_DEFAULTS.disable_dropout,
        bf16=use_bf16,
        fp16=use_fp16,
        logging_strategy="steps",
        logging_steps=logging_steps,
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy=DPO_DEFAULTS.save_strategy,
        save_total_limit=DPO_DEFAULTS.save_total_limit,
        report_to=["tensorboard", "wandb"],
        seed=args.seed,
        data_seed=args.seed,
        remove_unused_columns=False,
        dataloader_pin_memory=True,
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=dpo_config,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        peft_config=lora_config,
    )

    ckpt_root = out_dir / "_trainer_ckpts"
    existing_ckpts = sorted(
        ckpt_root.glob("checkpoint-*"),
        key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1,
    ) if ckpt_root.exists() else []
    resume_ckpt = str(existing_ckpts[-1]) if existing_ckpts else None
    if resume_ckpt:
        print(f"[DPO beta={beta_str}] Resuming from saved checkpoint: {resume_ckpt}")
    train_result = trainer.train(resume_from_checkpoint=resume_ckpt)

    out_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    history_payload = {
        "run_name": run_name,
        "beta": float(beta),
        "base_policy": str(SFT_MERGED_DIR),
        "n_train": len(train_ds),
        "n_val": len(val_ds),
        "config": {
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "lora_dropout": DPO_DEFAULTS.lora_dropout,
            "target_modules": DPO_DEFAULTS.target_modules,
            "beta": float(beta),
            "loss_type": DPO_DEFAULTS.loss_type,
            "epochs": args.epochs,
            "learning_rate": args.lr,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "max_prompt_length": DPO_DEFAULTS.max_prompt_length,
            "max_completion_length": DPO_DEFAULTS.max_completion_length,
            "max_length": args.max_length,
            "truncation_mode": DPO_DEFAULTS.truncation_mode,
            "gradient_checkpointing": DPO_DEFAULTS.gradient_checkpointing,
            "precompute_ref_log_probs": use_precompute,
            "precompute_ref_batch_size": args.precompute_batch_size,
            "optim": DPO_DEFAULTS.optim,
            "lr_scheduler_type": DPO_DEFAULTS.lr_scheduler_type,
            "warmup_steps": warmup_steps,
            "total_steps": total_steps,
            "dtype": str(compute_dtype),
        },
        "train_metrics": train_result.metrics,
        "log_history": trainer.state.log_history,
    }
    history_path.write_text(json.dumps(history_payload, indent=2), encoding="utf-8")
    print(f"[DPO beta={beta_str}] Saved adapter to {out_dir} and log to {history_path}")

    # Close W&B cleanly so the next beta starts a separate run
    try:
        import wandb

        if wandb.run is not None:
            wandb.finish()
    except Exception as exc:
        print(f"[DPO beta={beta_str}] Warning: wandb.finish() raised {exc}")

    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Part II: DPO beta sweep from merged SFT policy.")
    parser.add_argument("--betas", type=float, nargs="+", default=list(DPO_DEFAULTS.betas))
    parser.add_argument("--epochs", type=int, default=DPO_DEFAULTS.num_train_epochs)
    parser.add_argument("--lr", type=float, default=DPO_DEFAULTS.learning_rate)
    parser.add_argument("--batch-size", type=int, default=DPO_DEFAULTS.per_device_train_batch_size)
    parser.add_argument("--grad-accum", type=int, default=DPO_DEFAULTS.gradient_accumulation_steps)
    parser.add_argument("--lora-r", type=int, default=DPO_DEFAULTS.lora_r)
    parser.add_argument("--lora-alpha", type=int, default=DPO_DEFAULTS.lora_alpha)
    parser.add_argument("--max-length", type=int, default=DPO_DEFAULTS.max_length)
    parser.add_argument("--precompute-batch-size", type=int, default=DPO_DEFAULTS.precompute_ref_batch_size)
    parser.add_argument("--no-precompute", action="store_true")
    parser.add_argument("--dpo-train-samples", type=int, default=None)
    parser.add_argument("--dpo-val-samples", type=int, default=None)
    parser.add_argument("--max-dpo-steps", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--skip-existing", action="store_true")
    return parser.parse_args()


def main() -> None:
    import torch

    args = parse_args()
    ensure_dirs()

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is required for QLoRA DPO training (`bitsandbytes` 4-bit NF4). "
            "No CUDA device was detected."
        )

    print(f"[DPO] Running beta sweep: {args.betas}")
    for beta in args.betas:
        train_single_beta(beta, args)
    print("\n[DPO] All requested beta runs completed.")


if __name__ == "__main__":
    main()
