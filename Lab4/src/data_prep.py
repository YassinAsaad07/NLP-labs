"""Deterministic dataset preparation for NLP Lab 4 (SFT + DPO).

Builds and saves to `D:\\collage\\NLP-labs\\Lab4\\data\\`:
1. SFT (`flytech/python-codes-25k`):
   - 2,500 train + 250 val + 30 disjoint held-out eval prompts.
   - Formatted with Qwen2 chat template into {"prompt": ..., "completion": ...}
     ending strictly with `<|im_end|>` so trl 1.20.0 `completion_only_loss=True`
     masks prompts cleanly without appending a duplicate EOS token.
2. DPO (`jondurbin/truthy-dpo-v0.1` + `Anthropic/hh-rlhf` `harmless-base`):
   - Loads ALL 1,016 examples of `truthy-dpo-v0.1` (916 train + 100 val) and
     combines with `hh-rlhf` `harmless-base` (3,284 train + 200 val from test)
     for 4,200 train pairs (>= 4,000, strictly larger than SFT) and 300 val pairs.
   - Explicitly enforces `max_prompt_length=512` and `max_completion_length=384`
     (total <= 896 tokens) since `DPOConfig` in trl 1.20.0 has no `max_prompt_length`.
   - Saves dataset provenance and token-length statistics to `outputs/tables/dataset_stats.json`.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    DEFAULT_SEED,
    DPO_DATA_DIR,
    DPO_DEFAULTS,
    MODEL_ID,
    SFT_DATA_DIR,
    SFT_DEFAULTS,
    SYSTEM_PROMPT,
    TABLES_DIR,
    ensure_dirs,
    format_completion,
    make_chat_prompt,
    make_multiturn_prompt,
)

# Regex matching Anthropic/hh-rlhf turn boundaries: "\n\nHuman:" / "\n\nAssistant:"
_TURN_SPLIT_RE = re.compile(r"\n\n(Human|Assistant):[ \t]*")


def _length_stats(lengths: list[int]) -> dict[str, float | int]:
    if not lengths:
        return {"count": 0, "min": 0, "p50": 0.0, "p90": 0.0, "p95": 0.0, "p99": 0.0, "max": 0, "mean": 0.0}
    arr = np.asarray(lengths, dtype=np.int64)
    return {
        "count": int(arr.size),
        "min": int(arr.min()),
        "p50": round(float(np.percentile(arr, 50)), 1),
        "p90": round(float(np.percentile(arr, 90)), 1),
        "p95": round(float(np.percentile(arr, 95)), 1),
        "p99": round(float(np.percentile(arr, 99)), 1),
        "max": int(arr.max()),
        "mean": round(float(arr.mean()), 1),
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _tok_len(tokenizer: Any, text: str) -> int:
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def _has_clean_prefix_boundary(tokenizer: Any, prompt: str, completion: str) -> bool:
    p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    pc_ids = tokenizer(prompt + completion, add_special_tokens=False)["input_ids"]
    return len(pc_ids) > len(p_ids) and pc_ids[: len(p_ids)] == p_ids


def parse_hh_rlhf_pair(chosen_raw: str, rejected_raw: str) -> tuple[list[dict[str, str]], str, str] | None:
    """Parse an Anthropic/hh-rlhf pair at the final `\\n\\nAssistant:` boundary.

    Returns `(prompt_messages, chosen_reply, rejected_reply)` only when:
    - Both conversations contain `\\n\\nAssistant:` and share the exact same prefix.
    - The prefix parses cleanly into strictly alternating user/assistant turns
      starting and ending with a non-empty user turn.
    - Both assistant replies are non-empty and distinct.
    """
    if not isinstance(chosen_raw, str) or not isinstance(rejected_raw, str):
        return None

    marker = "\n\nAssistant:"
    c_idx = chosen_raw.rfind(marker)
    r_idx = rejected_raw.rfind(marker)
    if c_idx == -1 or r_idx == -1:
        return None

    c_prefix = chosen_raw[:c_idx]
    r_prefix = rejected_raw[:r_idx]
    if c_prefix != r_prefix:
        return None

    chosen_reply = chosen_raw[c_idx + len(marker) :].strip()
    rejected_reply = rejected_raw[r_idx + len(marker) :].strip()
    if not chosen_reply or not rejected_reply or chosen_reply == rejected_reply:
        return None
    if len(chosen_reply) < 2 or len(rejected_reply) < 2:
        return None

    # Parse dialogue prefix into alternating user/assistant messages
    normalized_prefix = c_prefix.lstrip("\r\n")
    if not normalized_prefix.startswith("Human:"):
        return None

    parts = _TURN_SPLIT_RE.split("\n\n" + normalized_prefix)
    # Leading empty string before first "\n\nHuman:"
    if len(parts) < 3 or parts[0] != "":
        return None

    messages: list[dict[str, str]] = []
    expected_role = "user"
    for idx in range(1, len(parts), 2):
        speaker = parts[idx]
        content = parts[idx + 1].strip()
        role = "user" if speaker == "Human" else "assistant"
        if role != expected_role or not content:
            return None
        messages.append({"role": role, "content": content})
        expected_role = "assistant" if expected_role == "user" else "user"

    # Prompt must end with a user turn so the assistant reply responds to it
    if not messages or messages[-1]["role"] != "user":
        return None

    return messages, chosen_reply, rejected_reply


def prepare_sft_dataset(
    tokenizer: Any,
    seed: int = DEFAULT_SEED,
    n_train: int = SFT_DEFAULTS.n_sft_train,
    n_val: int = SFT_DEFAULTS.n_sft_val,
    n_eval_prompts: int = SFT_DEFAULTS.n_sft_eval_prompts,
    max_length: int = SFT_DEFAULTS.max_length,
) -> dict[str, Any]:
    """Load, filter, format, split, and save the SFT Python coding dataset."""
    from datasets import Dataset, load_dataset

    print(f"[DataPrep/SFT] Loading {SFT_DEFAULTS.dataset_name}...")
    raw = load_dataset(SFT_DEFAULTS.dataset_name, split="train")
    total_raw = len(raw)

    rng = random.Random(seed)
    indices = list(range(total_raw))
    rng.shuffle(indices)

    needed = n_train + n_val + n_eval_prompts
    accepted: list[dict[str, Any]] = []
    dropped_empty = 0
    dropped_too_long = 0
    dropped_boundary = 0
    prompt_lens: list[int] = []
    comp_lens: list[int] = []
    total_lens: list[int] = []

    eos_token = tokenizer.eos_token
    seen_instructions: set[str] = set()
    dropped_dup = 0

    for i in indices:
        if len(accepted) >= needed:
            break
        row = raw[i]
        instruction = (row.get("instruction") or "").strip()
        extra_input = (row.get("input") or "").strip()
        output = (row.get("output") or "").strip()

        if not instruction or not output or len(output) < 10:
            dropped_empty += 1
            continue

        # Deduplicate exact instruction text across splits to prevent train/val leakage
        norm_key = " ".join(instruction.lower().split())
        if norm_key in seen_instructions:
            dropped_dup += 1
            continue

        # Combine non-trivial extra `input` context if not already duplicated in instruction
        if extra_input and extra_input.lower() not in instruction.lower():
            user_content = f"{instruction}\n\nAdditional context: {extra_input}"
        else:
            user_content = instruction

        prompt_str = make_chat_prompt(tokenizer, user_content, system_prompt=SYSTEM_PROMPT)
        comp_str = format_completion(output, eos_token)

        p_len = _tok_len(tokenizer, prompt_str)
        c_len = _tok_len(tokenizer, comp_str)
        t_len = p_len + c_len
        if t_len > max_length or p_len >= max_length - 16:
            dropped_too_long += 1
            continue

        if not _has_clean_prefix_boundary(tokenizer, prompt_str, comp_str):
            dropped_boundary += 1
            continue

        seen_instructions.add(norm_key)
        accepted.append(
            {
                "prompt": prompt_str,
                "completion": comp_str,
                "user_instruction": user_content,
                "reference_output": output,
                "prompt_tokens": p_len,
                "completion_tokens": c_len,
                "total_tokens": t_len,
            }
        )
        prompt_lens.append(p_len)
        comp_lens.append(c_len)
        total_lens.append(t_len)

    if len(accepted) < needed:
        raise RuntimeError(
            f"Only collected {len(accepted)} valid SFT rows from {SFT_DEFAULTS.dataset_name}, need {needed}."
        )

    train_rows = accepted[:n_train]
    val_rows = accepted[n_train : n_train + n_val]
    eval_rows = accepted[n_train + n_val : needed]

    train_ds = Dataset.from_list([{"prompt": r["prompt"], "completion": r["completion"]} for r in train_rows])
    val_ds = Dataset.from_list([{"prompt": r["prompt"], "completion": r["completion"]} for r in val_rows])

    SFT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    train_ds.save_to_disk(str(SFT_DATA_DIR / "train"))
    val_ds.save_to_disk(str(SFT_DATA_DIR / "val"))
    _write_jsonl(
        SFT_DATA_DIR / "eval_prompts.jsonl",
        [
            {
                "id": f"flytech_eval_{idx:02d}",
                "prompt": r["user_instruction"],
                "formatted_prompt": r["prompt"],
                "reference_output": r["reference_output"],
                "source": SFT_DEFAULTS.dataset_name,
            }
            for idx, r in enumerate(eval_rows)
        ],
    )

    stats = {
        "dataset_name": SFT_DEFAULTS.dataset_name,
        "system_prompt": SYSTEM_PROMPT,
        "raw_rows": total_raw,
        "n_train": len(train_rows),
        "n_val": len(val_rows),
        "n_eval_prompts": len(eval_rows),
        "max_length": max_length,
        "dropped_empty": dropped_empty,
        "dropped_duplicate": dropped_dup,
        "dropped_too_long": dropped_too_long,
        "dropped_boundary_mismatch": dropped_boundary,
        "train_prompt_tokens": _length_stats([r["prompt_tokens"] for r in train_rows]),
        "train_completion_tokens": _length_stats([r["completion_tokens"] for r in train_rows]),
        "train_total_tokens": _length_stats([r["total_tokens"] for r in train_rows]),
        "val_total_tokens": _length_stats([r["total_tokens"] for r in val_rows]),
        "all_selected_total_tokens": _length_stats(total_lens),
    }
    print(
        f"[DataPrep/SFT] Saved train={len(train_rows)}, val={len(val_rows)}, eval={len(eval_rows)} "
        f"(dropped empty={dropped_empty}, dup={dropped_dup}, too_long={dropped_too_long}, boundary={dropped_boundary})"
    )
    print(
        f"[DataPrep/SFT] Train total tokens: mean={stats['train_total_tokens']['mean']}, "
        f"p95={stats['train_total_tokens']['p95']}, max={stats['train_total_tokens']['max']}"
    )
    return stats


def _collect_truthy_pairs(
    tokenizer: Any,
    seed: int,
    max_prompt_length: int,
    max_completion_length: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    from datasets import load_dataset

    print(f"[DataPrep/DPO] Loading {DPO_DEFAULTS.truthy_dataset_name}...")
    raw = load_dataset(DPO_DEFAULTS.truthy_dataset_name, split="train")
    eos_token = tokenizer.eos_token

    rows: list[dict[str, Any]] = []
    dropped = {"empty_or_equal": 0, "prompt_too_long": 0, "completion_too_long": 0, "boundary_mismatch": 0}

    for i, row in enumerate(raw):
        user_prompt = (row.get("prompt") or "").strip()
        chosen_raw = (row.get("chosen") or "").strip()
        rejected_raw = (row.get("rejected") or "").strip()
        if not user_prompt or not chosen_raw or not rejected_raw or chosen_raw == rejected_raw:
            dropped["empty_or_equal"] += 1
            continue

        # Deliberately apply unified SYSTEM_PROMPT instead of truthy's "uncensored" system field.
        prompt_str = make_chat_prompt(tokenizer, user_prompt, system_prompt=SYSTEM_PROMPT)
        chosen_str = format_completion(chosen_raw, eos_token)
        rejected_str = format_completion(rejected_raw, eos_token)

        p_len = _tok_len(tokenizer, prompt_str)
        c_len = _tok_len(tokenizer, chosen_str)
        r_len = _tok_len(tokenizer, rejected_str)

        if p_len > max_prompt_length:
            dropped["prompt_too_long"] += 1
            continue
        if c_len > max_completion_length or r_len > max_completion_length:
            dropped["completion_too_long"] += 1
            continue
        if not (
            _has_clean_prefix_boundary(tokenizer, prompt_str, chosen_str)
            and _has_clean_prefix_boundary(tokenizer, prompt_str, rejected_str)
        ):
            dropped["boundary_mismatch"] += 1
            continue

        rows.append(
            {
                "id": f"truthy_{i:04d}",
                "source": "truthy_dpo",
                "prompt": prompt_str,
                "chosen": chosen_str,
                "rejected": rejected_str,
                "user_prompt": user_prompt,
                "prompt_tokens": p_len,
                "chosen_tokens": c_len,
                "rejected_tokens": r_len,
            }
        )

    rng = random.Random(seed)
    rng.shuffle(rows)
    return rows, {"raw_rows": len(raw), **dropped}


def _collect_hh_rlhf_pairs(
    tokenizer: Any,
    split: str,
    target_count: int,
    seed: int,
    max_prompt_length: int,
    max_completion_length: int,
    exclude_prompts: set[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    from datasets import load_dataset

    print(
        f"[DataPrep/DPO] Loading {DPO_DEFAULTS.safety_dataset_name} "
        f"({DPO_DEFAULTS.safety_data_dir}, split={split})..."
    )
    raw = load_dataset(
        DPO_DEFAULTS.safety_dataset_name,
        data_dir=DPO_DEFAULTS.safety_data_dir,
        split=split,
    )
    eos_token = tokenizer.eos_token

    rng = random.Random(seed)
    indices = list(range(len(raw)))
    rng.shuffle(indices)

    rows: list[dict[str, Any]] = []
    seen = set(exclude_prompts) if exclude_prompts else set()
    dropped = {
        "malformed_or_mismatch": 0,
        "duplicate_prompt": 0,
        "prompt_too_long": 0,
        "completion_too_long": 0,
        "boundary_mismatch": 0,
    }

    for idx in indices:
        if len(rows) >= target_count:
            break
        item = raw[idx]
        parsed = parse_hh_rlhf_pair(item.get("chosen", ""), item.get("rejected", ""))
        if parsed is None:
            dropped["malformed_or_mismatch"] += 1
            continue

        messages, chosen_raw, rejected_raw = parsed
        prompt_str = make_multiturn_prompt(tokenizer, messages, system_prompt=SYSTEM_PROMPT)
        if prompt_str in seen:
            dropped["duplicate_prompt"] += 1
            continue

        chosen_str = format_completion(chosen_raw, eos_token)
        rejected_str = format_completion(rejected_raw, eos_token)

        p_len = _tok_len(tokenizer, prompt_str)
        c_len = _tok_len(tokenizer, chosen_str)
        r_len = _tok_len(tokenizer, rejected_str)

        if p_len > max_prompt_length:
            dropped["prompt_too_long"] += 1
            continue
        if c_len > max_completion_length or r_len > max_completion_length:
            dropped["completion_too_long"] += 1
            continue
        if not (
            _has_clean_prefix_boundary(tokenizer, prompt_str, chosen_str)
            and _has_clean_prefix_boundary(tokenizer, prompt_str, rejected_str)
        ):
            dropped["boundary_mismatch"] += 1
            continue

        seen.add(prompt_str)
        rows.append(
            {
                "id": f"hh_{split}_{idx:05d}",
                "source": "hh_rlhf_harmless",
                "prompt": prompt_str,
                "chosen": chosen_str,
                "rejected": rejected_str,
                "user_prompt": messages[-1]["content"],
                "prompt_tokens": p_len,
                "chosen_tokens": c_len,
                "rejected_tokens": r_len,
            }
        )

    if len(rows) < target_count:
        raise RuntimeError(
            f"Only collected {len(rows)} valid hh-rlhf {split} pairs, expected {target_count}."
        )
    return rows, {"raw_rows": len(raw), **dropped}


def prepare_dpo_dataset(
    tokenizer: Any,
    seed: int = DEFAULT_SEED,
    n_truthy_val: int = DPO_DEFAULTS.n_dpo_truthy_val,
    n_total_train: int = DPO_DEFAULTS.n_dpo_train,
    n_safety_val: int = DPO_DEFAULTS.n_dpo_safety_val,
    max_prompt_length: int = DPO_DEFAULTS.max_prompt_length,
    max_completion_length: int = DPO_DEFAULTS.max_completion_length,
) -> dict[str, Any]:
    """Build combined truthfulness + safety DPO train/val datasets."""
    from datasets import Dataset

    # 1. Truthy DPO (use all valid pairs, split into train + n_truthy_val)
    truthy_rows, truthy_drop = _collect_truthy_pairs(
        tokenizer=tokenizer,
        seed=seed,
        max_prompt_length=max_prompt_length,
        max_completion_length=max_completion_length,
    )
    if len(truthy_rows) <= n_truthy_val:
        raise RuntimeError(f"Insufficient valid truthy-dpo rows: {len(truthy_rows)} <= {n_truthy_val}")

    truthy_val = truthy_rows[:n_truthy_val]
    truthy_train = truthy_rows[n_truthy_val:]

    # 2. Anthropic hh-rlhf harmless-base: fill exact remaining train quota so total == n_total_train (4,200)
    n_safety_train = n_total_train - len(truthy_train)
    if n_safety_train <= 0:
        raise RuntimeError(f"n_total_train ({n_total_train}) must exceed truthy train ({len(truthy_train)})")

    safety_val, safety_val_drop = _collect_hh_rlhf_pairs(
        tokenizer=tokenizer,
        split="test",
        target_count=n_safety_val,
        seed=seed + 1,
        max_prompt_length=max_prompt_length,
        max_completion_length=max_completion_length,
    )
    val_prompts = {r["prompt"] for r in safety_val} | {r["prompt"] for r in truthy_val}
    safety_train, safety_train_drop = _collect_hh_rlhf_pairs(
        tokenizer=tokenizer,
        split="train",
        target_count=n_safety_train,
        seed=seed + 2,
        max_prompt_length=max_prompt_length,
        max_completion_length=max_completion_length,
        exclude_prompts=val_prompts,
    )

    train_rows = truthy_train + safety_train
    val_rows = truthy_val + safety_val

    rng = random.Random(seed + 3)
    rng.shuffle(train_rows)

    train_ds = Dataset.from_list(
        [{"prompt": r["prompt"], "chosen": r["chosen"], "rejected": r["rejected"]} for r in train_rows]
    )
    val_ds = Dataset.from_list(
        [{"prompt": r["prompt"], "chosen": r["chosen"], "rejected": r["rejected"]} for r in val_rows]
    )

    DPO_DATA_DIR.mkdir(parents=True, exist_ok=True)
    train_ds.save_to_disk(str(DPO_DATA_DIR / "train"))
    val_ds.save_to_disk(str(DPO_DATA_DIR / "val"))
    _write_jsonl(DPO_DATA_DIR / "val_with_source.jsonl", val_rows)

    stats = {
        "truthy_dataset_name": DPO_DEFAULTS.truthy_dataset_name,
        "safety_dataset_name": DPO_DEFAULTS.safety_dataset_name,
        "safety_data_dir": DPO_DEFAULTS.safety_data_dir,
        "system_prompt": SYSTEM_PROMPT,
        "max_prompt_length": max_prompt_length,
        "max_completion_length": max_completion_length,
        "max_length": max_prompt_length + max_completion_length,
        "n_train": len(train_rows),
        "n_train_truthy": len(truthy_train),
        "n_train_safety": len(safety_train),
        "n_val": len(val_rows),
        "n_val_truthy": len(truthy_val),
        "n_val_safety": len(safety_val),
        "truthy_filtering": truthy_drop,
        "safety_train_filtering": safety_train_drop,
        "safety_val_filtering": safety_val_drop,
        "train_prompt_tokens": _length_stats([r["prompt_tokens"] for r in train_rows]),
        "train_chosen_tokens": _length_stats([r["chosen_tokens"] for r in train_rows]),
        "train_rejected_tokens": _length_stats([r["rejected_tokens"] for r in train_rows]),
        "val_prompt_tokens": _length_stats([r["prompt_tokens"] for r in val_rows]),
        "val_chosen_tokens": _length_stats([r["chosen_tokens"] for r in val_rows]),
        "val_rejected_tokens": _length_stats([r["rejected_tokens"] for r in val_rows]),
    }
    print(
        f"[DataPrep/DPO] Saved train={len(train_rows)} (truthy={len(truthy_train)}, safety={len(safety_train)}) | "
        f"val={len(val_rows)} (truthy={len(truthy_val)}, safety={len(safety_val)})"
    )
    print(
        f"[DataPrep/DPO] Train tokens: prompt_max={stats['train_prompt_tokens']['max']} "
        f"(limit {max_prompt_length}), chosen_max={stats['train_chosen_tokens']['max']}, "
        f"rejected_max={stats['train_rejected_tokens']['max']} (limit {max_completion_length})"
    )
    print(f"[DataPrep/DPO] Truthy filtering: {truthy_drop}")
    return stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare deterministic SFT and DPO datasets for NLP Lab 4.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--only", choices=["all", "sft", "dpo"], default="all")
    parser.add_argument("--sft-train", type=int, default=SFT_DEFAULTS.n_sft_train)
    parser.add_argument("--sft-val", type=int, default=SFT_DEFAULTS.n_sft_val)
    parser.add_argument("--dpo-train", type=int, default=DPO_DEFAULTS.n_dpo_train)
    parser.add_argument("--dpo-truthy-val", type=int, default=DPO_DEFAULTS.n_dpo_truthy_val)
    parser.add_argument("--dpo-safety-val", type=int, default=DPO_DEFAULTS.n_dpo_safety_val)
    return parser.parse_args()


def main() -> None:
    from transformers import AutoTokenizer

    args = parse_args()
    ensure_dirs()

    print(f"[DataPrep] Loading tokenizer for {MODEL_ID}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print(
        f"[DataPrep] Tokenizer: eos={tokenizer.eos_token!r} ({tokenizer.eos_token_id}), "
        f"pad={tokenizer.pad_token!r} ({tokenizer.pad_token_id})"
    )

    stats_path = TABLES_DIR / "dataset_stats.json"
    combined: dict[str, Any] = {}
    if stats_path.exists():
        try:
            combined = json.loads(stats_path.read_text(encoding="utf-8"))
        except Exception:
            combined = {}

    combined["model_id"] = MODEL_ID
    combined["seed"] = args.seed
    combined["eos_token"] = tokenizer.eos_token
    combined["pad_token"] = tokenizer.pad_token

    if args.only in ("all", "sft"):
        combined["sft"] = prepare_sft_dataset(
            tokenizer=tokenizer,
            seed=args.seed,
            n_train=args.sft_train,
            n_val=args.sft_val,
            n_eval_prompts=SFT_DEFAULTS.n_sft_eval_prompts,
            max_length=SFT_DEFAULTS.max_length,
        )

    if args.only in ("all", "dpo"):
        combined["dpo"] = prepare_dpo_dataset(
            tokenizer=tokenizer,
            seed=args.seed,
            n_truthy_val=args.dpo_truthy_val,
            n_total_train=args.dpo_train,
            n_safety_val=args.dpo_safety_val,
            max_prompt_length=DPO_DEFAULTS.max_prompt_length,
            max_completion_length=DPO_DEFAULTS.max_completion_length,
        )

    # Sanity assertion matching lab spec (DPO train > SFT train when both exist)
    if "sft" in combined and "dpo" in combined:
        assert combined["dpo"]["n_train"] > combined["sft"]["n_train"], (
            f"Lab spec requires DPO train ({combined['dpo']['n_train']}) > SFT train ({combined['sft']['n_train']})"
        )

    stats_path.write_text(json.dumps(combined, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DataPrep] Saved stats to {stats_path}")


if __name__ == "__main__":
    main()
