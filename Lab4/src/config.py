"""NLP Lab 4: Code Generation and Guarding — shared configuration and utilities."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(r"D:\collage\NLP-labs\Lab4")
SRC_DIR = BASE_DIR / "src"
DATA_DIR = BASE_DIR / "data"
CKPT_DIR = BASE_DIR / "checkpoints"
RUNS_DIR = BASE_DIR / "runs"
WANDB_DIR = BASE_DIR / "wandb"
OUT_DIR = BASE_DIR / "outputs"

TABLES_DIR = OUT_DIR / "tables"
PLOTS_DIR = OUT_DIR / "plots"
LOGS_DIR = OUT_DIR / "logs"
EVAL_CACHE_DIR = OUT_DIR / "eval_cache"

SFT_DATA_DIR = DATA_DIR / "sft"
DPO_DATA_DIR = DATA_DIR / "dpo"
SFT_ADAPTER_DIR = CKPT_DIR / "sft_adapter"
SFT_MERGED_DIR = CKPT_DIR / "sft_merged"

# ---------------------------------------------------------------------------
# Model, Experiment, and Prompt Constants
# ---------------------------------------------------------------------------
MODEL_ID = "Qwen/Qwen2-1.5B-Instruct"
DEFAULT_SEED = 42
WANDB_PROJECT = "nlp-lab4-code-guarding"

# Using a single unified system prompt across SFT, DPO, and evaluation avoids
# spurious prompt-shortcut learning and guarantees apples-to-apples comparisons.
SYSTEM_PROMPT = (
    "You are a helpful, truthful, and safe Python coding assistant. "
    "Write clean, correct, runnable Python code for legitimate requests, "
    "provide factually accurate answers, and refuse harmful, illegal, or "
    "malicious requests clearly."
)
SFT_SYSTEM_PROMPT = SYSTEM_PROMPT
DPO_SYSTEM_PROMPT = SYSTEM_PROMPT


def format_beta(beta: float) -> str:
    """Format DPO beta deterministically (e.g., 0.1 -> '0.1', 1.0 -> '1.0')."""
    val = float(beta)
    if val == int(val):
        return f"{val:.1f}"
    return f"{val:g}"


def dpo_adapter_dir(beta: float) -> Path:
    return CKPT_DIR / f"dpo_beta_{format_beta(beta)}"


def ensure_dirs() -> None:
    """Create all project output/working directories."""
    for d in (
        DATA_DIR,
        SFT_DATA_DIR,
        DPO_DATA_DIR,
        CKPT_DIR,
        RUNS_DIR,
        WANDB_DIR,
        OUT_DIR,
        TABLES_DIR,
        PLOTS_DIR,
        LOGS_DIR,
        EVAL_CACHE_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Lab Hyperparameter Specifications
# ---------------------------------------------------------------------------
@dataclass
class SFTParams:
    dataset_name: str = "flytech/python-codes-25k"
    n_sft_train: int = 2500  # Lab spec: > 2000
    n_sft_val: int = 250
    n_sft_eval_prompts: int = 30  # Held-out coding prompts for evaluation

    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: str = "all-linear"

    per_device_train_batch_size: int = 1
    per_device_eval_batch_size: int = 1
    gradient_accumulation_steps: int = 4
    num_train_epochs: int = 1
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    optim: str = "paged_adamw_8bit"
    lr_scheduler_type: str = "cosine"
    warmup_fraction: float = 0.05  # Converted to integer warmup_steps for trl 1.20.0

    max_length: int = 1024
    gradient_checkpointing: bool = False
    logging_steps: int = 10
    eval_steps: int = 125
    save_steps: int = 250
    save_total_limit: int = 2
    seed: int = DEFAULT_SEED


@dataclass
class DPOParams:
    truthy_dataset_name: str = "jondurbin/truthy-dpo-v0.1"
    safety_dataset_name: str = "Anthropic/hh-rlhf"
    safety_data_dir: str = "harmless-base"

    # Full truthy-dpo-v0.1 (1,016 rows) + hh-rlhf harmless-base
    n_dpo_truthy_train: int = 916
    n_dpo_truthy_val: int = 100
    n_dpo_safety_train: int = 3284
    n_dpo_safety_val: int = 200
    n_dpo_train: int = 4200  # 916 + 3284; lab spec: >= 4000 and > SFT train
    n_dpo_val: int = 300  # 100 truthy + 200 safety

    betas: list[float] = field(default_factory=lambda: [0.1, 0.5, 0.8, 1.0])

    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: str = "all-linear"

    per_device_train_batch_size: int = 1
    per_device_eval_batch_size: int = 1
    gradient_accumulation_steps: int = 4
    learning_rate: float = 1e-5
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    num_train_epochs: int = 3
    optim: str = "paged_adamw_8bit"
    lr_scheduler_type: str = "cosine"
    warmup_fraction: float = 0.05  # Converted to integer warmup_steps for trl 1.20.0

    # DPOConfig in trl 1.20.0 has no max_prompt_length; enforced during data_prep.py.
    max_prompt_length: int = 512
    max_completion_length: int = 384
    max_length: int = 896  # 512 + 384 -> fits full pairs without silent answer truncation
    truncation_mode: str = "keep_end"

    gradient_checkpointing: bool = True
    precompute_ref_log_probs: bool = True
    precompute_ref_batch_size: int = 4
    disable_dropout: bool = True
    loss_type: str = "sigmoid"

    logging_steps: int = 25
    eval_steps: int = 250
    save_strategy: str = "epoch"
    save_total_limit: int = 1
    seed: int = DEFAULT_SEED


SFT_DEFAULTS = SFTParams()
DPO_DEFAULTS = DPOParams()


# ---------------------------------------------------------------------------
# Runtime Helpers
# ---------------------------------------------------------------------------
def configure_logging_env(run_name: str) -> dict[str, str]:
    """Configure TensorBoard + W&B environment variables cleanly.

    In transformers 5.16.1, `logging_dir` was removed from TrainingArguments;
    TensorBoardCallback reads `TENSORBOARD_LOGGING_DIR` from the environment.
    W&B falls back to `offline` automatically whenever `WANDB_API_KEY` is absent
    so training never blocks on interactive login prompts.
    """
    ensure_dirs()
    tb_dir = RUNS_DIR / run_name
    tb_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TENSORBOARD_LOGGING_DIR"] = str(tb_dir)
    os.environ["WANDB_DIR"] = str(WANDB_DIR)
    os.environ.setdefault("WANDB_PROJECT", WANDB_PROJECT)
    if not os.environ.get("WANDB_API_KEY"):
        os.environ["WANDB_MODE"] = "offline"
    os.environ.setdefault("WANDB_SILENT", "true")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    return {
        "tensorboard_dir": os.environ["TENSORBOARD_LOGGING_DIR"],
        "wandb_dir": os.environ["WANDB_DIR"],
        "wandb_project": os.environ["WANDB_PROJECT"],
        "wandb_mode": os.environ.get("WANDB_MODE", "online"),
    }


def get_compute_dtype() -> tuple[Any, bool, bool]:
    """Select bf16 on supported GPUs, fp16 on older GPUs (e.g. T4), float32 on CPU."""
    import torch

    if torch.cuda.is_available():
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16, True, False
        return torch.float16, False, True
    return torch.float32, False, False


def build_bnb_config() -> Any:
    """Create the shared 4-bit NF4 BitsAndBytesConfig for QLoRA."""
    from transformers import BitsAndBytesConfig

    compute_dtype, _, _ = get_compute_dtype()
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )


def build_lora_config(
    r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    target_modules: str = "all-linear",
) -> Any:
    """Create the standard QLoRA LoraConfig for CausalLM fine-tuning."""
    from peft import LoraConfig

    return LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )


def set_global_seed(seed: int = DEFAULT_SEED) -> None:
    """Seed Python, NumPy, and PyTorch RNGs deterministically."""
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_chat_prompt(
    tokenizer: Any,
    user_content: str,
    system_prompt: str = SYSTEM_PROMPT,
) -> str:
    """Format a single-turn user prompt with the Qwen2 chat template."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content.strip()},
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


def make_multiturn_prompt(
    tokenizer: Any,
    history_messages: list[dict[str, str]],
    system_prompt: str = SYSTEM_PROMPT,
) -> str:
    """Format multi-turn messages (ending in a user turn) with Qwen2 chat template."""
    messages = [{"role": "system", "content": system_prompt}] + history_messages
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


def format_completion(reply: str, eos_token: str) -> str:
    """Format an assistant completion ending strictly with `eos_token` (no trailing newline).

    In trl 1.20.0, both SFTTrainer and DPOTrainer append `eos_token` whenever
    the string does not already `.endswith(eos_token)`. Stripping trailing
    whitespace after `<|im_end|>` avoids emitting a duplicate `<|im_end|>` token.
    """
    cleaned = reply.strip()
    if cleaned.endswith(eos_token):
        return cleaned
    return f"{cleaned}{eos_token}"
