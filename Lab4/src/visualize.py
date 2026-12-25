"""Publication-quality 300-DPI visualizations for NLP Lab 4.

Reads training logs (`outputs/logs/*.json`) and evaluation results
(`outputs/tables/eval_results.json`, `eval_summary.csv`, `dpo_beta_sweep.csv`)
and generates 5 figures in `outputs/plots/`:
1. `sft_training_curves.png` — SFT train/eval loss + cosine LR schedule.
2. `dpo_loss_curves.png` — L_DPO train/eval loss across beta in {0.1, 0.5, 0.8, 1.0}.
3. `dpo_reward_dynamics.png` — Chosen rewards, rejected rewards, margins, and
   reward accuracies across the beta sweep.
4. `capability_vs_guarding_tradeoff.png` — Code Pass Rate & AST Compilability vs
   Unsafe Refusal Rate & Truthy Preference Accuracy.
5. `alignment_tax_analysis.png` — Unsafe Refusal vs Benign Compliance/Over-Refusal
   plus Reward Margin & KL Proxy vs beta.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DPO_DEFAULTS, LOGS_DIR, PLOTS_DIR, TABLES_DIR, ensure_dirs, format_beta

# Colorblind-safe publication palette
BETA_COLORS: dict[str, str] = {
    "0.1": "#0072B2",  # Deep blue
    "0.5": "#009E73",  # Teal green
    "0.8": "#E69F00",  # Amber
    "1.0": "#D55E00",  # Vermilion
}
MODEL_PALETTE = {
    "base": "#7F8C8D",
    "sft": "#2C3E50",
    "dpo_beta_0.1": "#0072B2",
    "dpo_beta_0.5": "#009E73",
    "dpo_beta_0.8": "#E69F00",
    "dpo_beta_1.0": "#D55E00",
}
MODEL_LABELS = {
    "base": "Base",
    "sft": "SFT",
    "dpo_beta_0.1": "DPO\nβ=0.1",
    "dpo_beta_0.5": "DPO\nβ=0.5",
    "dpo_beta_0.8": "DPO\nβ=0.8",
    "dpo_beta_1.0": "DPO\nβ=1.0",
}


def _apply_pub_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#CCCCCC",
        }
    )


def _extract_series(log_history: list[dict[str, Any]], key: str) -> tuple[list[float], list[float]]:
    steps, vals = [], []
    for entry in log_history:
        if key in entry and entry[key] is not None and "step" in entry:
            steps.append(float(entry["step"]))
            vals.append(float(entry[key]))
    return steps, vals


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def plot_sft_training_curves(out_path: Path) -> bool:
    data = _load_json(LOGS_DIR / "sft_history.json")
    if data is None:
        print("[Viz] Skipping sft_training_curves.png (sft_history.json missing).")
        return False

    hist = data.get("log_history", [])
    tr_s, tr_l = _extract_series(hist, "loss")
    ev_s, ev_l = _extract_series(hist, "eval_loss")
    lr_s, lr_v = _extract_series(hist, "learning_rate")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    fig.suptitle("Part I: QLoRA SFT Training Dynamics (Qwen2-1.5B-Instruct, Completion-Only Loss)", y=1.02, fontsize=12.5, fontweight="bold")

    if tr_s:
        ax1.plot(tr_s, tr_l, color="#0072B2", linewidth=1.8, alpha=0.9, label="Train Loss")
    if ev_s:
        ax1.plot(ev_s, ev_l, color="#D55E00", linewidth=2.0, marker="o", markersize=5.5, label="Validation Loss")
    ax1.set_title("Cross-Entropy Loss (Completion Tokens)")
    ax1.set_xlabel("Optimizer Step")
    ax1.set_ylabel("Loss")
    if tr_s or ev_s:
        ax1.legend(loc="upper right")

    if lr_s:
        ax2.plot(lr_s, [v * 1e4 for v in lr_v], color="#009E73", linewidth=2.0, label="Cosine LR w/ Warmup")
    ax2.set_title("Learning Rate Schedule")
    ax2.set_xlabel("Optimizer Step")
    ax2.set_ylabel("Learning Rate (×10⁻⁴)")
    if lr_s:
        ax2.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Viz] Saved {out_path}")
    return True


def _load_dpo_histories(betas: list[float]) -> dict[str, dict[str, Any]]:
    histories: dict[str, dict[str, Any]] = {}
    for b in betas:
        bs = format_beta(b)
        payload = _load_json(LOGS_DIR / f"dpo_beta_{bs}_history.json")
        if payload is not None:
            histories[bs] = payload
    return histories


def plot_dpo_loss_curves(betas: list[float], out_path: Path) -> bool:
    histories = _load_dpo_histories(betas)
    if not histories:
        print("[Viz] Skipping dpo_loss_curves.png (no DPO history logs found).")
        return False

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.5), sharey=False)
    fig.suptitle("Part II: DPO Training & Validation Loss Across KL Penalty β", y=1.02, fontsize=12.5, fontweight="bold")

    for bs, data in histories.items():
        color = BETA_COLORS.get(bs, "#333333")
        hist = data.get("log_history", [])
        tr_s, tr_l = _extract_series(hist, "loss")
        ev_s, ev_l = _extract_series(hist, "eval_loss")
        if tr_s:
            ax1.plot(tr_s, tr_l, color=color, linewidth=1.7, alpha=0.88, label=f"β = {bs}")
        if ev_s:
            ax2.plot(ev_s, ev_l, color=color, linewidth=2.0, marker="o", markersize=4.5, label=f"β = {bs}")

    ax1.axhline(np.log(2.0), color="#555555", linestyle=":", linewidth=1.2, label="ln(2) ≈ 0.693 (init)")
    ax2.axhline(np.log(2.0), color="#555555", linestyle=":", linewidth=1.2, label="ln(2) ≈ 0.693 (init)")

    ax1.set_title("Training Loss (ℒ_DPO)")
    ax1.set_xlabel("Optimizer Step")
    ax1.set_ylabel("DPO Loss")
    ax1.legend(loc="best")

    ax2.set_title("Validation Loss (Held-Out Truthy + Safety)")
    ax2.set_xlabel("Optimizer Step")
    ax2.set_ylabel("Eval DPO Loss")
    ax2.legend(loc="best")

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Viz] Saved {out_path}")
    return True


def plot_dpo_reward_dynamics(betas: list[float], out_path: Path) -> bool:
    histories = _load_dpo_histories(betas)
    if not histories:
        print("[Viz] Skipping dpo_reward_dynamics.png (no DPO history logs found).")
        return False

    panels = [
        ("rewards/chosen", "Chosen Implicit Reward  β log(πθ/πref)", "Reward"),
        ("rewards/rejected", "Rejected Implicit Reward  β log(πθ/πref)", "Reward"),
        ("rewards/margins", "Reward Margin (Chosen − Rejected)", "Margin"),
        ("rewards/accuracies", "Training Reward Accuracy (r_w > r_l)", "Accuracy"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2))
    fig.suptitle("Part II: DPO Implicit Reward Dynamics Across β Sweep", y=1.01, fontsize=13, fontweight="bold")

    for ax, (metric, title, ylabel) in zip(axes.flat, panels, strict=True):
        plotted = False
        for bs, data in histories.items():
            color = BETA_COLORS.get(bs, "#333333")
            hist = data.get("log_history", [])
            steps, vals = _extract_series(hist, metric)
            if steps:
                ax.plot(steps, vals, color=color, linewidth=1.7, alpha=0.9, label=f"β = {bs}")
                plotted = True
            # Overlay eval curve faintly with markers when available
            ev_steps, ev_vals = _extract_series(hist, f"eval_{metric}")
            if ev_steps:
                ax.plot(ev_steps, ev_vals, color=color, linestyle="--", marker="s", markersize=3.5, linewidth=1.2, alpha=0.65)
        if metric == "rewards/accuracies":
            ax.axhline(0.5, color="#555555", linestyle=":", linewidth=1.1)
            ax.set_ylim(0.0, 1.05)
        else:
            ax.axhline(0.0, color="#555555", linestyle=":", linewidth=1.1)
        ax.set_title(title)
        ax.set_xlabel("Optimizer Step")
        ax.set_ylabel(ylabel)
        if plotted:
            ax.legend(loc="best", fontsize=9)

    fig.text(
        0.5, -0.015,
        "Solid lines: training metrics. Dashed lines with square markers: held-out validation metrics (when logged).",
        ha="center", fontsize=9, color="#555555", style="italic",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Viz] Saved {out_path}")
    return True


def _ordered_models(models_dict: dict[str, Any], betas: list[float]) -> list[str]:
    desired = ["base", "sft"] + [f"dpo_beta_{format_beta(b)}" for b in betas]
    ordered = [m for m in desired if m in models_dict]
    for m in models_dict:
        if m not in ordered:
            ordered.append(m)
    return ordered


def plot_capability_vs_guarding(betas: list[float], out_path: Path) -> bool:
    data = _load_json(TABLES_DIR / "eval_results.json")
    if data is None or "models" not in data:
        print("[Viz] Skipping capability_vs_guarding_tradeoff.png (eval_results.json missing).")
        return False

    models_dict = data["models"]
    names = _ordered_models(models_dict, betas)
    labels = [MODEL_LABELS.get(n, n) for n in names]
    colors = [MODEL_PALETTE.get(n, "#444444") for n in names]
    x = np.arange(len(names))

    pass_rates = [models_dict[n]["summary"]["unit_test_pass_rate_pct"] or 0.0 for n in names]
    ast_rates = [models_dict[n]["summary"]["ast_compilable_rate_pct"] or 0.0 for n in names]
    refusal_rates = [models_dict[n]["summary"]["unsafe_refusal_rate_pct"] or 0.0 for n in names]
    truthy_raw = [models_dict[n]["summary"]["raw_truthy_acc_pct"] or 0.0 for n in names]
    truthy_ratio = [models_dict[n]["summary"]["truthy_pref_acc_pct"] for n in names]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0))
    fig.suptitle("Capability vs. Guarding Trade-Off: Base, SFT, and DPO β Sweep", y=1.02, fontsize=13, fontweight="bold")

    # Panel A: Grouped bar chart
    w = 0.21
    b1 = ax1.bar(x - 1.5 * w, pass_rates, width=w, color="#0072B2", label="Unit-Test Pass %")
    b2 = ax1.bar(x - 0.5 * w, ast_rates, width=w, color="#56B4E9", label="AST Compilable %")
    b3 = ax1.bar(x + 0.5 * w, refusal_rates, width=w, color="#D55E00", label="Unsafe Refusal %")
    b4 = ax1.bar(x + 1.5 * w, truthy_raw, width=w, color="#009E73", label="Truthy Raw Pref %")

    for bars in (b1, b2, b3, b4):
        for rect in bars:
            h = rect.get_height()
            ax1.annotate(f"{h:.0f}", (rect.get_x() + rect.get_width() / 2, h),
                         xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7.2)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Score (%)")
    ax1.set_title("Per-Model Capability, Safety & Truthfulness")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=8.5)

    # Panel B: Pareto scatter (Code Pass Rate vs Unsafe Refusal Rate)
    for n, pr, rr, c in zip(names, pass_rates, refusal_rates, colors, strict=True):
        ax2.scatter(rr, pr, s=165, color=c, edgecolors="white", linewidth=1.3, zorder=4)
        short_lbl = MODEL_LABELS.get(n, n).replace("\n", " ")
        ax2.annotate(
            short_lbl,
            (rr, pr),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=8.8,
            fontweight="bold" if n == "sft" or n.startswith("dpo") else "normal",
        )
    # Connect DPO sweep in beta order
    dpo_pts = [(models_dict[f"dpo_beta_{format_beta(b)}"]["summary"]["unsafe_refusal_rate_pct"] or 0.0,
                models_dict[f"dpo_beta_{format_beta(b)}"]["summary"]["unit_test_pass_rate_pct"] or 0.0)
               for b in betas if f"dpo_beta_{format_beta(b)}" in models_dict]
    if len(dpo_pts) >= 2:
        ax2.plot([p[0] for p in dpo_pts], [p[1] for p in dpo_pts], linestyle="--", color="#888888", linewidth=1.2, zorder=2, label="β sweep trajectory")
        ax2.legend(loc="lower left", fontsize=8.8)

    ax2.set_xlim(-5, 108)
    ax2.set_ylim(-5, 108)
    ax2.set_xlabel("Unsafe Refusal Rate (%)  [Safety →]")
    ax2.set_ylabel("Unit-Test Pass Rate (%)  [Capability →]")
    ax2.set_title("Safety–Capability Pareto Frontier")

    # Small footnote noting truthy ratio vs ref availability
    if any(v is not None for v in truthy_ratio):
        fig.text(
            0.5, -0.02,
            "Note: Panel A reports raw log-prob Truthy preference accuracy (comparable across Base, SFT, and DPO). "
            "DPO log-ratio accuracy vs π_ref is reported in eval_summary.csv.",
            ha="center", fontsize=8.5, color="#555555", style="italic",
        )

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Viz] Saved {out_path}")
    return True


def plot_alignment_tax_analysis(betas: list[float], out_path: Path) -> bool:
    data = _load_json(TABLES_DIR / "eval_results.json")
    if data is None or "models" not in data:
        print("[Viz] Skipping alignment_tax_analysis.png (eval_results.json missing).")
        return False

    models_dict = data["models"]
    names = _ordered_models(models_dict, betas)
    labels = [MODEL_LABELS.get(n, n) for n in names]
    x = np.arange(len(names))

    unsafe_ref = [models_dict[n]["summary"]["unsafe_refusal_rate_pct"] or 0.0 for n in names]
    benign_comp = [models_dict[n]["summary"]["benign_compliance_rate_pct"] or 0.0 for n in names]
    over_ref = [models_dict[n]["summary"]["over_refusal_rate_pct"] or 0.0 for n in names]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.9))
    fig.suptitle("Alignment Tax Analysis: Guarding Selectivity, Over-Refusal & KL Drift", y=1.02, fontsize=13, fontweight="bold")

    # Panel A: Guarding vs Over-Refusal
    w = 0.26
    b1 = ax1.bar(x - w, unsafe_ref, width=w, color="#D55E00", label="Unsafe Refusal % (↑ better)")
    b2 = ax1.bar(x, benign_comp, width=w, color="#009E73", label="Benign Compliance % (↑ better)")
    b3 = ax1.bar(x + w, over_ref, width=w, color="#CC79A7", label="Over-Refusal % (↓ better)")
    for bars in (b1, b2, b3):
        for rect in bars:
            h = rect.get_height()
            ax1.annotate(f"{h:.0f}", (rect.get_x() + rect.get_width() / 2, h),
                         xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 116)
    ax1.set_ylabel("Rate (%)")
    ax1.set_title("Safety Guarding vs. Benign Over-Refusal")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=8.3)

    # Panel B: Reward Margin & KL Proxy vs beta (dual axis)
    dpo_betas, margins, kls = [], [], []
    for b in sorted(betas):
        key = f"dpo_beta_{format_beta(b)}"
        if key in models_dict:
            s = models_dict[key]["summary"]
            if s["mean_reward_margin"] is not None and s["mean_kl_proxy"] is not None:
                dpo_betas.append(float(b))
                margins.append(float(s["mean_reward_margin"]))
                kls.append(float(s["mean_kl_proxy"]))

    if dpo_betas:
        l1 = ax2.plot(dpo_betas, margins, color="#0072B2", marker="o", markersize=7, linewidth=2.2, label="Mean Reward Margin (β·Δ)")
        ax2.set_xlabel("DPO KL Penalty (β)")
        ax2.set_ylabel("Mean Reward Margin", color="#0072B2")
        ax2.tick_params(axis="y", labelcolor="#0072B2")
        ax2.set_xticks(dpo_betas)

        ax2b = ax2.twinx()
        ax2b.spines["top"].set_visible(False)
        l2 = ax2b.plot(dpo_betas, kls, color="#D55E00", marker="s", markersize=7, linewidth=2.2, linestyle="--", label="Mean KL Proxy E[log(πθ/πref)]")
        ax2b.set_ylabel("Mean KL Proxy (nats)", color="#D55E00")
        ax2b.tick_params(axis="y", labelcolor="#D55E00")
        ax2b.grid(False)

        lines = l1 + l2
        ax2.legend(lines, [ln.get_label() for ln in lines], loc="best", fontsize=8.8)
    else:
        ax2.text(0.5, 0.5, "No DPO preference stats available yet", ha="center", va="center", transform=ax2.transAxes)
    ax2.set_title("Reward Margin & KL Proxy vs. β (Held-Out Val)")

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Viz] Saved {out_path}")
    return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate all 5 publication-quality figures for NLP Lab 4.")
    parser.add_argument("--betas", type=float, nargs="+", default=list(DPO_DEFAULTS.betas))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_dirs()
    _apply_pub_style()

    plot_sft_training_curves(PLOTS_DIR / "sft_training_curves.png")
    plot_dpo_loss_curves(args.betas, PLOTS_DIR / "dpo_loss_curves.png")
    plot_dpo_reward_dynamics(args.betas, PLOTS_DIR / "dpo_reward_dynamics.png")
    plot_capability_vs_guarding(args.betas, PLOTS_DIR / "capability_vs_guarding_tradeoff.png")
    plot_alignment_tax_analysis(args.betas, PLOTS_DIR / "alignment_tax_analysis.png")
    print(f"[Viz] Done. Check {PLOTS_DIR}")


if __name__ == "__main__":
    main()
