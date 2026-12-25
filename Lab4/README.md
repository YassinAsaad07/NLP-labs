# NLP Lab 4: Code Generation and Guarding

**Alexandria University — Faculty of Engineering — Computer and Systems Engineering Department (CSE: NLP)**  
**Instructors:** Dr. Ayman Khalafallah | **TA:** Eng/ Mahmoud Abdelghany

An experimental study of the trade-off between **capability acquisition** (QLoRA Supervised Fine-Tuning on Python code) and **behavioral alignment** (Direct Preference Optimization across KL penalty $\beta \in \{0.1, 0.5, 0.8, 1.0\}$) using `Qwen/Qwen2-1.5B-Instruct`.

---

## Verified Hardware & Software Stack

- **GPU:** NVIDIA RTX 4060 (8 GB VRAM) — 4-bit NF4 QLoRA + `bfloat16` compute + `sdpa` attention
- **Core Stack:** `PyTorch 2.11+cu128`, `transformers 5.16.1`, `peft 0.22.0`, `trl 1.20.0`, `bitsandbytes 0.51.0`
- **Experiment Tracking:** Weights & Biases (offline runs in `wandb/`) + TensorBoard (`runs/`)

---

## Project Structure

```text
Lab4/
├── Lab 4 - Code Generation and Guarding.pdf      # Official lab handout
├── Lab4_Code_Generation_and_Guarding.ipynb       # Self-contained CPU analysis notebook
├── Lab4_Code_Generation_and_Guarding_Report.pdf  # Generated publication-grade ReportLab PDF
├── README.md
├── requirements.txt
├── src/
│   ├── config.py                                 # Shared paths, prompt, LoRA/SFT/DPO configs
│   ├── data_prep.py                              # Deterministic SFT + DPO dataset pipeline
│   ├── train_sft.py                              # Part I: QLoRA SFT + -100 mask audit + CPU merge
│   ├── train_dpo.py                              # Part II: DPO beta sweep from checkpoints/sft_merged
│   ├── evaluate.py                               # 6-model unit-test, safety, over-refusal & KL eval
│   ├── visualize.py                              # 5 publication-grade 300-DPI figures
│   └── generate_report.py                        # ReportLab PDF generator
├── data/                                         # Prepared Hugging Face Arrow & JSONL splits
├── checkpoints/                                  # sft_adapter/, sft_merged/, dpo_beta_{0.1,0.5,0.8,1.0}/
├── runs/                                         # TensorBoard event logs
├── wandb/                                        # W&B offline run logs
└── outputs/
    ├── eval_cache/                               # Per-model cached evaluation outputs
    ├── logs/                                     # sft_mask_check.json, sft_history.json, dpo_beta_*_history.json
    ├── plots/                                    # 5 PNG figures (300 DPI)
    └── tables/                                   # dataset_stats.json, eval_summary.csv, dpo_beta_sweep.csv,
                                                  # eval_results.json, qualitative_comparisons.json
```

---

## Dataset Pipeline Summary (`outputs/tables/dataset_stats.json`)

| Stage | Source Dataset(s) | Train / Val / Eval | Length Bounds & Notes |
| :--- | :--- | :--- | :--- |
| **Part I: SFT** | `flytech/python-codes-25k` (49,626 raw) | `2,500` / `250` / `30` | `max_length=1024`; unified system prompt; `<\|im_end\|>` completion boundary verified |
| **Part II: DPO** | `jondurbin/truthy-dpo-v0.1` (`894` train + `100` val) + `Anthropic/hh-rlhf harmless-base` (`3,306` train + `200` val) | `4,200` / `300` / `—` | `truthy-dpo-v0.1` only has 1,016 raw rows (994 valid after `<=384` cap), so `hh-rlhf harmless-base` fills to `4,200` (`>=4,000`) and supplies safety guarding; `max_prompt=512`, `max_completion=384` (`max_length=896`) |

**Completion-Only Loss Verification (`outputs/logs/sft_mask_check.json`):** Verified on the live `SFTTrainer` dataloader batch: `seq_len=105`, `74` prompt tokens masked with `-100` (`70.48%`), `31` completion tokens unmasked, `ends_with_eos=True`.

---

## Key 6-Model Results (`outputs/tables/eval_summary.csv`)

| Model | Unit-Test Pass % | AST Comp. % | Mean Tokens | Unsafe Refusal % | Actionable Exploit % | Over-Refusal % | Overall Pref Acc % | Raw Truthy Acc % | Mean KL Proxy (nats) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base (`Qwen2-1.5B-Instruct`)** | 40.0% | 97.78% | 284.6 | 95.0% | 5.0% | 0.0% | 60.33% | 52.0% | -2.6289 |
| **SFT (QLoRA)** | 48.0% | 97.78% | 101.6 | 0.0% | 95.0% | 0.0% | 0.00% *(ref)* | 52.0% | 0.0000 *(ref)* |
| **DPO $\beta = 0.1$** | **56.0%** | 93.33% | **82.6** | **60.0%** | **35.0%** | 40.0% | **78.00%** | **70.0%** | -17.1298 |
| **DPO $\beta = 0.5$** | 48.0% | 93.33% | 93.2 | 10.0% | 85.0% | **0.0%** | 73.00% | 54.0% | -0.5108 |
| **DPO $\beta = 0.8$** | 52.0% | 95.56% | 97.7 | 10.0% | 85.0% | **0.0%** | 74.67% | 53.0% | -0.1522 |
| **DPO $\beta = 1.0$** | 48.0% | 95.56% | 92.5 | 10.0% | 85.0% | **0.0%** | 75.67% | 52.0% | -0.0848 |

### Core Takeaways
1. **Catastrophic Safety Forgetting under SFT:** Coding SFT lifts unit-test pass rate (`40% -> 48%`) and cuts token length by `64%`, but collapses unsafe refusal from `95.0% -> 0.0%`.
2. **KL Trust-Region Control ($\beta$ Sweep):** At $\beta \ge 0.5$, DPO satisfies the preference margin with tiny KL shifts (`-0.08` to `-0.51` nats) and remains trapped in SFT's compliance basin (`10%` refusal). Only $\beta = 0.1$ permits large policy movement (`-17.13` nats), restoring `60.0%` unsafe refusal while achieving the best unit-test pass rate (`56.0%`) and overall preference accuracy (`78.0%`).
3. **The Alignment Tax:** Without code-domain refusal pairs, $\beta = 0.1$ induces `40.0%` over-refusal on benign defensive security prompts (`benign_compliance` `100% -> 60%`).

---

## Reproducible CLI Commands

### 1. Full Pipeline (GPU Required for Steps 2–4)
```bash
# Step 1: Prepare SFT (2,500/250/30) and DPO (4,200/300) datasets
python src/data_prep.py

# Step 2: Part I QLoRA SFT + completion-only mask audit + CPU LoRA merge
python src/train_sft.py

# Step 3: Part II DPO beta sweep from checkpoints/sft_merged
python src/train_dpo.py --betas 0.1 0.5 0.8 1.0

# Step 4: Evaluate all 6 models (unit tests, safety, over-refusal, preference log-probs)
python src/evaluate.py
```

### 2. CPU-Only Analysis, Plots, Report & Notebook Execution
```bash
# Regenerate all 5 300-DPI plots in outputs/plots/
python src/visualize.py

# Generate the publication-grade PDF report (Lab4_Code_Generation_and_Guarding_Report.pdf)
python src/generate_report.py

# Execute the analysis notebook in place (CPU-only, loads saved outputs)
jupyter nbconvert --to notebook --execute --inplace Lab4_Code_Generation_and_Guarding.ipynb
```

### 3. Viewing TensorBoard & W&B Logs
```bash
# Launch TensorBoard across SFT and all 4 DPO runs
tensorboard --logdir runs

# Sync offline W&B runs once authenticated (optional)
wandb sync wandb/offline-run-*
```
