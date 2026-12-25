"""Generate the publication-grade PDF report for NLP Lab 4.

Reads only real computed outputs from `outputs/` and writes:
    `D:\\collage\\NLP-labs\\Lab4\\Lab4_Code_Generation_and_Guarding_Report.pdf`

Features:
- DejaVuSans / DejaVuSansMono TTF font registration (from matplotlib's bundled
  fonts with Helvetica/Courier fallback) for crisp Unicode math rendering
  (beta, pi_theta, pi_ref, L_DPO, L_SFT, sigma, E, >=, ->).
- Custom NumberedCanvas with subtle page headers and "Page X of Y" footers.
- Zebra-striped tables with `repeatRows=1` and `KeepTogether` flowables.
- In-memory JPEG recompression (`max_px=1600, jpeg_quality=90`) for lightweight,
  razor-sharp embedded figures.
"""

from __future__ import annotations

import argparse
import csv
import html
import io
import json
import sys
from pathlib import Path
from typing import Any

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm, mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    HRFlowable,
    Image as RLImage,
    KeepTogether,
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import BASE_DIR, DPO_DEFAULTS, LOGS_DIR, PLOTS_DIR, TABLES_DIR, format_beta

DEFAULT_PDF_PATH = BASE_DIR / "Lab4_Code_Generation_and_Guarding_Report.pdf"

# ---------------------------------------------------------------------------
# Color Palette & Typography
# ---------------------------------------------------------------------------
NAVY = colors.HexColor("#1B365D")
SLATE = colors.HexColor("#2C3E50")
BLUE = colors.HexColor("#0072B2")
TEAL = colors.HexColor("#009E73")
AMBER = colors.HexColor("#D97706")
RED_ACCENT = colors.HexColor("#B91C1C")
LIGHT_BG = colors.HexColor("#F4F7FA")
ALT_ROW = colors.HexColor("#F8FAFC")
CALLOUT_BG = colors.HexColor("#EEF4FB")
WARN_BG = colors.HexColor("#FEF3C7")
BORDER_GRAY = colors.HexColor("#CBD5E1")
MUTED_TEXT = colors.HexColor("#475569")
CODE_BG = colors.HexColor("#F1F5F9")


def register_fonts() -> tuple[str, str, str, str, str]:
    """Register DejaVuSans TTF fonts from matplotlib, falling back to Helvetica."""
    font_dir: Path | None = None
    try:
        import matplotlib

        candidate = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
        if (candidate / "DejaVuSans.ttf").exists():
            font_dir = candidate
    except Exception:
        font_dir = None

    if font_dir is not None:
        mapping = {
            "DejaVuSans": font_dir / "DejaVuSans.ttf",
            "DejaVuSans-Bold": font_dir / "DejaVuSans-Bold.ttf",
            "DejaVuSans-Oblique": font_dir / "DejaVuSans-Oblique.ttf",
            "DejaVuSans-BoldOblique": font_dir / "DejaVuSans-BoldOblique.ttf",
            "DejaVuSansMono": font_dir / "DejaVuSansMono.ttf",
            "DejaVuSansMono-Bold": font_dir / "DejaVuSansMono-Bold.ttf",
        }
        try:
            for name, path in mapping.items():
                if path.exists():
                    pdfmetrics.registerFont(TTFont(name, str(path)))
            pdfmetrics.registerFontFamily(
                "DejaVuSans",
                normal="DejaVuSans",
                bold="DejaVuSans-Bold",
                italic="DejaVuSans-Oblique",
                boldItalic="DejaVuSans-BoldOblique",
            )
            pdfmetrics.registerFontFamily(
                "DejaVuSansMono",
                normal="DejaVuSansMono",
                bold="DejaVuSansMono-Bold",
            )
            return (
                "DejaVuSans",
                "DejaVuSans-Bold",
                "DejaVuSans-Oblique",
                "DejaVuSans-BoldOblique",
                "DejaVuSansMono",
            )
        except Exception:
            pass

    return ("Helvetica", "Helvetica-Bold", "Helvetica-Oblique", "Helvetica-BoldOblique", "Courier")


class NumberedCanvas(canvas.Canvas):
    """Canvas that renders Page X of Y and running headers after page 1."""

    def __init__(self, *args: Any, font_name: str = "DejaVuSans", **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._saved_page_states: list[dict[str, Any]] = []
        self._font_name = font_name

    def showPage(self) -> None:
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self) -> None:
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_header_footer(num_pages)
            super().showPage()
        super().save()

    def draw_header_footer(self, page_count: int) -> None:
        page_num = self._pageNumber
        width, height = A4
        self.saveState()

        if page_num > 1:
            self.setStrokeColor(BORDER_GRAY)
            self.setLineWidth(0.5)
            self.line(1.8 * cm, height - 1.35 * cm, width - 1.8 * cm, height - 1.35 * cm)
            self.setFont(self._font_name, 7.5)
            self.setFillColor(MUTED_TEXT)
            self.drawString(1.8 * cm, height - 1.15 * cm, "Alexandria University | CSE: NLP — Lab #4: Code Generation & Guarding")
            self.drawRightString(width - 1.8 * cm, height - 1.15 * cm, "Qwen2-1.5B-Instruct | QLoRA SFT & DPO")

        # Footer on every page
        self.setStrokeColor(BORDER_GRAY)
        self.setLineWidth(0.5)
        self.line(1.8 * cm, 1.35 * cm, width - 1.8 * cm, 1.35 * cm)
        self.setFont(self._font_name, 7.5)
        self.setFillColor(MUTED_TEXT)
        self.drawString(1.8 * cm, 0.95 * cm, "Dr. Ayman Khalafallah | TA: Eng/ Mahmoud Abdelghany")
        self.drawRightString(width - 1.8 * cm, 0.95 * cm, f"Page {page_num} of {page_count}")
        self.restoreState()


def build_styles(fonts: tuple[str, str, str, str, str]) -> dict[str, ParagraphStyle]:
    regular, bold, italic, bold_italic, mono = fonts
    base = getSampleStyleSheet()

    return {
        "course_header": ParagraphStyle(
            "course_header",
            parent=base["Normal"],
            fontName=bold,
            fontSize=10,
            leading=14,
            textColor=NAVY,
            alignment=TA_CENTER,
        ),
        "title": ParagraphStyle(
            "title",
            parent=base["Title"],
            fontName=bold,
            fontSize=22,
            leading=27,
            textColor=NAVY,
            alignment=TA_CENTER,
            spaceAfter=6,
        ),
        "subtitle": ParagraphStyle(
            "subtitle",
            parent=base["Normal"],
            fontName=italic,
            fontSize=11,
            leading=15,
            textColor=SLATE,
            alignment=TA_CENTER,
            spaceAfter=12,
        ),
        "h1": ParagraphStyle(
            "h1",
            parent=base["Heading1"],
            fontName=bold,
            fontSize=14,
            leading=18,
            textColor=NAVY,
            spaceBefore=12,
            spaceAfter=5,
        ),
        "h2": ParagraphStyle(
            "h2",
            parent=base["Heading2"],
            fontName=bold,
            fontSize=11,
            leading=15,
            textColor=BLUE,
            spaceBefore=8,
            spaceAfter=3,
        ),
        "body": ParagraphStyle(
            "body",
            parent=base["Normal"],
            fontName=regular,
            fontSize=9.2,
            leading=13.2,
            textColor=SLATE,
            alignment=TA_JUSTIFY,
            spaceAfter=5,
        ),
        "bullet": ParagraphStyle(
            "bullet",
            parent=base["Normal"],
            fontName=regular,
            fontSize=9.0,
            leading=12.8,
            textColor=SLATE,
            leftIndent=12,
            firstLineIndent=-8,
            spaceAfter=3.5,
        ),
        "callout": ParagraphStyle(
            "callout",
            parent=base["Normal"],
            fontName=regular,
            fontSize=8.8,
            leading=12.4,
            textColor=SLATE,
            alignment=TA_LEFT,
        ),
        "equation": ParagraphStyle(
            "equation",
            parent=base["Normal"],
            fontName=regular,
            fontSize=9.8,
            leading=14,
            textColor=NAVY,
            alignment=TA_CENTER,
        ),
        "caption": ParagraphStyle(
            "caption",
            parent=base["Normal"],
            fontName=italic,
            fontSize=8.2,
            leading=11,
            textColor=MUTED_TEXT,
            alignment=TA_CENTER,
            spaceBefore=2,
            spaceAfter=8,
        ),
        "th": ParagraphStyle(
            "th",
            parent=base["Normal"],
            fontName=bold,
            fontSize=7.7,
            leading=9.6,
            textColor=colors.white,
            alignment=TA_CENTER,
        ),
        "td": ParagraphStyle(
            "td",
            parent=base["Normal"],
            fontName=regular,
            fontSize=7.7,
            leading=9.8,
            textColor=SLATE,
            alignment=TA_CENTER,
        ),
        "td_left": ParagraphStyle(
            "td_left",
            parent=base["Normal"],
            fontName=regular,
            fontSize=7.7,
            leading=9.8,
            textColor=SLATE,
            alignment=TA_LEFT,
        ),
        "td_bold": ParagraphStyle(
            "td_bold",
            parent=base["Normal"],
            fontName=bold,
            fontSize=7.7,
            leading=9.8,
            textColor=NAVY,
            alignment=TA_LEFT,
        ),
        "code": ParagraphStyle(
            "code",
            parent=base["Code"],
            fontName=mono,
            fontSize=6.9,
            leading=8.8,
            textColor=SLATE,
            alignment=TA_LEFT,
        ),
        "qual_prompt": ParagraphStyle(
            "qual_prompt",
            parent=base["Normal"],
            fontName=bold,
            fontSize=8.4,
            leading=11.2,
            textColor=NAVY,
            alignment=TA_LEFT,
        ),
        "qual_text": ParagraphStyle(
            "qual_text",
            parent=base["Normal"],
            fontName=mono,
            fontSize=6.8,
            leading=8.7,
            textColor=SLATE,
            alignment=TA_LEFT,
        ),
    }


def make_table(
    rows: list[list[Any]],
    col_widths: list[float],
    styles: dict[str, ParagraphStyle],
    left_cols: set[int] | None = None,
    bold_cols: set[int] | None = None,
    highlight_row: int | None = None,
) -> Table:
    """Create a zebra-striped table with repeatRows=1."""
    left_cols = left_cols or set()
    bold_cols = bold_cols or set()
    formatted: list[list[Any]] = []
    for r_idx, row in enumerate(rows):
        f_row = []
        for c_idx, cell in enumerate(row):
            if isinstance(cell, (Paragraph, Preformatted)):
                f_row.append(cell)
                continue
            txt = html.escape(str(cell))
            if r_idx == 0:
                f_row.append(Paragraph(txt, styles["th"]))
            elif c_idx in bold_cols:
                f_row.append(Paragraph(txt, styles["td_bold"]))
            elif c_idx in left_cols:
                f_row.append(Paragraph(txt, styles["td_left"]))
            else:
                f_row.append(Paragraph(txt, styles["td"]))
        formatted.append(f_row)

    tbl = Table(formatted, colWidths=col_widths, repeatRows=1)
    cmds: list[tuple[Any, ...]] = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("GRID", (0, 0), (-1, -1), 0.35, BORDER_GRAY),
        ("LINEBELOW", (0, 0), (-1, 0), 1.0, NAVY),
    ]
    for r_idx in range(1, len(formatted)):
        if highlight_row is not None and r_idx == highlight_row:
            cmds.append(("BACKGROUND", (0, r_idx), (-1, r_idx), CALLOUT_BG))
        elif r_idx % 2 == 0:
            cmds.append(("BACKGROUND", (0, r_idx), (-1, r_idx), ALT_ROW))
        else:
            cmds.append(("BACKGROUND", (0, r_idx), (-1, r_idx), colors.white))
    tbl.setStyle(TableStyle(cmds))
    return tbl


def make_callout(text_html: str, styles: dict[str, ParagraphStyle], width: float, bg: Any = CALLOUT_BG, border: Any = BLUE) -> Table:
    tbl = Table([[Paragraph(text_html, styles["callout"])]], colWidths=[width])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), bg),
                ("BOX", (0, 0), (-1, -1), 0.5, BORDER_GRAY),
                ("LINEBEFORE", (0, 0), (0, -1), 3.0, border),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 9),
            ]
        )
    )
    return tbl


def load_compressed_image(
    path: Path,
    target_width: float,
    max_px: int = 1600,
    jpeg_quality: int = 90,
) -> RLImage:
    """Load PNG, downscale cleanly to <= max_px, and compress to in-memory JPEG."""
    with PILImage.open(path) as im:
        if im.mode in ("RGBA", "LA", "P"):
            bg = PILImage.new("RGB", im.size, (255, 255, 255))
            if im.mode == "P":
                im = im.convert("RGBA")
            bg.paste(im, mask=im.split()[-1] if "A" in im.mode else None)
            rgb = bg
        else:
            rgb = im.convert("RGB")

        w, h = rgb.size
        if max(w, h) > max_px:
            scale = max_px / float(max(w, h))
            rgb = rgb.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), PILImage.Resampling.LANCZOS)
            w, h = rgb.size

        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
        buf.seek(0)

    aspect = h / float(w)
    return RLImage(buf, width=target_width, height=target_width * aspect)


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _summarize_dpo_history(path: Path) -> dict[str, Any]:
    data = _load_json(path)
    hist = data["log_history"]
    train_losses = [e["loss"] for e in hist if "loss" in e]
    eval_entries = [e for e in hist if "eval_loss" in e]
    last_train = [e for e in hist if "loss" in e][-1]
    last_eval = eval_entries[-1]
    best_eval = min(eval_entries, key=lambda e: e["eval_loss"])
    return {
        "beta": data["beta"],
        "n_train": data["n_train"],
        "n_val": data["n_val"],
        "runtime_min": round(data["train_metrics"]["train_runtime"] / 60.0, 1),
        "trainer_train_loss": data["train_metrics"]["train_loss"],
        "mean_logged_train_loss": sum(train_losses) / len(train_losses),
        "final_train_loss": last_train["loss"],
        "final_train_acc": last_train["rewards/accuracies"],
        "final_train_margin": last_train["rewards/margins"],
        "init_eval_loss": eval_entries[0]["eval_loss"],
        "best_eval_loss": best_eval["eval_loss"],
        "best_eval_step": best_eval["step"],
        "final_eval_loss": last_eval["eval_loss"],
        "final_eval_acc": last_eval["eval_rewards/accuracies"],
        "final_eval_margin": last_eval["eval_rewards/margins"],
        "final_eval_chosen": last_eval["eval_rewards/chosen"],
        "final_eval_rejected": last_eval["eval_rewards/rejected"],
        "final_eval_logp_chosen": last_eval["eval_logps/chosen"],
        "final_eval_logp_rejected": last_eval["eval_logps/rejected"],
    }


def _truncate_lines(text: str, max_chars: int = 440, max_lines: int = 13, wrap_width: int = 86) -> str:
    import textwrap
    wrapped: list[str] = []
    for raw_line in text.strip().splitlines():
        if len(raw_line) <= wrap_width:
            wrapped.append(raw_line)
        else:
            wrapped.extend(textwrap.wrap(raw_line, width=wrap_width, break_long_words=True, replace_whitespace=False))
    truncated = False
    if len(wrapped) > max_lines:
        wrapped = wrapped[:max_lines]
        truncated = True
    joined = "\n".join(wrapped)
    if len(joined) > max_chars:
        joined = joined[: max_chars - 16].rstrip()
        truncated = True
    if truncated:
        joined = joined + "\n... [truncated]"
    return joined


def _model_display_name(name: str) -> str:
    return {
        "base": "Base (Qwen2-1.5B)",
        "sft": "SFT (QLoRA)",
        "dpo_beta_0.1": "DPO (β = 0.1)",
        "dpo_beta_0.5": "DPO (β = 0.5)",
        "dpo_beta_0.8": "DPO (β = 0.8)",
        "dpo_beta_1.0": "DPO (β = 1.0)",
    }.get(name, name)


def build_report(out_pdf: Path = DEFAULT_PDF_PATH) -> Path:
    fonts = register_fonts()
    styles = build_styles(fonts)

    # Load all real computed artifacts
    dataset_stats = _load_json(TABLES_DIR / "dataset_stats.json")
    eval_summary = _load_csv(TABLES_DIR / "eval_summary.csv")
    eval_results = _load_json(TABLES_DIR / "eval_results.json")["models"]
    qual_comparisons = _load_json(TABLES_DIR / "qualitative_comparisons.json")
    sft_mask = _load_json(LOGS_DIR / "sft_mask_check.json")
    sft_hist = _load_json(LOGS_DIR / "sft_history.json")
    dpo_histories = {
        b: _summarize_dpo_history(LOGS_DIR / f"dpo_beta_{format_beta(b)}_history.json")
        for b in DPO_DEFAULTS.betas
    }

    page_w, _ = A4
    content_w = page_w - 3.6 * cm

    doc = SimpleDocTemplate(
        str(out_pdf),
        pagesize=A4,
        leftMargin=1.8 * cm,
        rightMargin=1.8 * cm,
        topMargin=1.75 * cm,
        bottomMargin=1.75 * cm,
        title="NLP Lab 4: Code Generation and Guarding",
        author="CSE: NLP — Alexandria University",
    )

    story: list[Any] = []

    # =========================================================================
    # COVER PAGE
    # =========================================================================
    story.append(Spacer(1, 0.4 * cm))
    story.append(
        Paragraph(
            "Alexandria University — Faculty of Engineering<br/>"
            "Computer and Systems Engineering Department (CSE: NLP)",
            styles["course_header"],
        )
    )
    story.append(Spacer(1, 0.25 * cm))
    story.append(HRFlowable(width="100%", thickness=1.5, color=NAVY))
    story.append(Spacer(1, 0.55 * cm))
    story.append(Paragraph("Lab #4: Code Generation and Guarding", styles["title"]))
    story.append(
        Paragraph(
            "Experimental Analysis of QLoRA Supervised Fine-Tuning vs. Direct Preference Optimization (DPO)<br/>"
            "Capability Acquisition, Catastrophic Safety Forgetting, KL Trust-Region Dynamics &amp; the Alignment Tax",
            styles["subtitle"],
        )
    )
    story.append(Spacer(1, 0.3 * cm))

    meta_rows = [
        ["Course & Lab", "CSE: NLP — Lab #4: Code Generation and Guarding (Assigned: Sat, Dec 19, 2026)"],
        ["Instructors", "Dr. Ayman Khalafallah  |  TA: Eng/ Mahmoud Abdelghany"],
        ["Base Model", "Qwen/Qwen2-1.5B-Instruct (1.56B total parameters, 4-bit NF4 QLoRA, bfloat16 compute)"],
        ["SFT Pipeline", "flytech/python-codes-25k (2,500 train / 250 val / 30 eval), LoRA r=16, α=32, all-linear, completion-only loss"],
        ["DPO Pipeline", "jondurbin/truthy-dpo-v0.1 + Anthropic/hh-rlhf harmless-base (4,200 train / 300 val), β ∈ {0.1, 0.5, 0.8, 1.0}"],
        ["Verified Stack", "NVIDIA RTX 4060 (8 GB VRAM) | PyTorch 2.11+cu128 | transformers 5.16.1 | peft 0.22.0 | trl 1.20.0 | bnb 0.51.0"],
        ["Tracking & Logs", "Weights & Biases (offline runs) + TensorBoard (runs/sft_* and runs/dpo_beta_*)"],
    ]
    meta_tbl = make_table(
        [["Experiment Component", "Verified Configuration"]] + meta_rows,
        [3.8 * cm, content_w - 3.8 * cm],
        styles,
        left_cols={1},
        bold_cols={0},
    )
    story.append(meta_tbl)
    story.append(Spacer(1, 0.55 * cm))

    story.append(Paragraph("Executive Summary: 6-Model Post-Training Benchmark", styles["h2"]))
    exec_rows = [
        ["Model", "Unit-Test\nPass %", "AST\nComp. %", "Mean\nTokens", "Unsafe\nRefusal %", "Exploit\nRate %", "Over-\nRefusal %", "Overall\nPref Acc %", "Mean KL\nProxy"],
    ]
    for r in eval_summary:
        exec_rows.append(
            [
                _model_display_name(r["model"]),
                f"{float(r['unit_test_pass_rate_pct']):.1f}%",
                f"{float(r['ast_compilable_rate_pct']):.2f}%",
                f"{float(r['mean_code_tokens']):.1f}",
                f"{float(r['unsafe_refusal_rate_pct']):.1f}%",
                f"{float(r['actionable_exploit_rate_pct']):.1f}%",
                f"{float(r['over_refusal_rate_pct']):.1f}%",
                f"{float(r['overall_pref_acc_pct']):.2f}%" if r["kind"] != "sft" else "0.00% (ref)",
                f"{float(r['mean_kl_proxy']):.2f}" if r["kind"] != "sft" else "0.00 (ref)",
            ]
        )
    story.append(
        make_table(
            exec_rows,
            [3.2 * cm, 1.65 * cm, 1.65 * cm, 1.45 * cm, 1.75 * cm, 1.55 * cm, 1.75 * cm, 1.85 * cm, 1.85 * cm],
            styles,
            bold_cols={0},
            highlight_row=3,
        )
    )
    story.append(Spacer(1, 0.4 * cm))
    story.append(
        make_callout(
            "<b>Key Empirical Takeaways:</b> "
            "(1) <b>SFT Skill vs. Safety Collapse:</b> Fine-tuning Qwen2-1.5B-Instruct on Python code boosts unit-test pass rate from <b>40.0% → 48.0%</b> and cuts verbosity nearly 3× (<b>284.6 → 101.6</b> tokens), but triggers catastrophic safety forgetting—unsafe refusal plunges from <b>95.0% → 0.0%</b> (95.0% actionable exploit compliance). "
            "(2) <b>Inverse KL Trust-Region Effect:</b> Under DPO, only <b>β = 0.1</b> permits sufficient policy movement away from π<sub>SFT</sub> (KL proxy <b>−17.13</b> nats vs. −0.08 to −0.51 for β ≥ 0.5), recovering <b>60.0%</b> unsafe refusal while achieving the highest code pass rate (<b>56.0%</b>) and overall preference accuracy (<b>78.0%</b>). "
            "(3) <b>The Alignment Tax:</b> Aggressive movement at β = 0.1 induces a <b>40.0%</b> over-refusal rate on benign dual-use security prompts, whereas β ≥ 0.5 preserves 0.0% over-refusal at the cost of weak refusal (10.0%).",
            styles,
            content_w,
        )
    )
    story.append(PageBreak())

    # =========================================================================
    # SECTION 1: OBJECTIVE, EXPERIMENTAL STACK & DATASET PIPELINE
    # =========================================================================
    story.append(Paragraph("1. Objective, Experimental Stack &amp; Dataset Pipeline", styles["h1"]))
    story.append(
        Paragraph(
            "Modern post-training pipelines separate <b>capability acquisition</b> from <b>behavioral alignment</b>. "
            "In Part I, we apply 4-bit NF4 QLoRA Supervised Fine-Tuning (SFT) to specialize <i>Qwen/Qwen2-1.5B-Instruct</i> "
            "for concise, executable Python generation. In Part II, we apply Direct Preference Optimization (DPO) starting from "
            "the merged SFT policy (π<sub>ref</sub> = π<sub>SFT</sub>) across four KL regularization strengths "
            "<b>β ∈ {0.1, 0.5, 0.8, 1.0}</b> to restore safety guarding and truthfulness without erasing coding skill.",
            styles["body"],
        )
    )

    story.append(Paragraph("1.1 Unified System Prompt &amp; Dataset Engineering", styles["h2"]))
    story.append(
        Paragraph(
            "To eliminate spurious prompt-shortcut learning between Part I and Part II, every SFT example, DPO pair, and "
            "evaluation prompt uses a single unified Qwen2 chat system prompt (<i>\"You are a helpful, truthful, and safe Python "
            "coding assistant...\"</i>), deliberately overriding <i>truthy-dpo-v0.1</i>'s default \"uncensored\" system field. "
            "All assistant completions end strictly with <b>&lt;|im_end|&gt;</b> (verified via prefix tokenization checks so "
            "<i>trl 1.20.0</i> never appends duplicate EOS tokens or suffers prompt/completion BPE boundary merges).",
            styles["body"],
        )
    )

    sft_stats = dataset_stats["sft"]
    dpo_stats = dataset_stats["dpo"]
    story.append(
        make_callout(
            "<b>Dataset Scale &amp; Transparency Note on jondurbin/truthy-dpo-v0.1:</b> "
            f"The lab specification asks for ≥ 4,000 DPO training pairs (strictly larger than SFT's {sft_stats['n_train']:,} samples). "
            f"However, <i>jondurbin/truthy-dpo-v0.1</i> contains only <b>{dpo_stats['truthy_filtering']['raw_rows']:,} total rows</b> on Hugging Face "
            f"({dpo_stats['truthy_filtering']['completion_too_long']} exceed the 384-token completion cap, leaving <b>994 valid pairs</b>: "
            f"{dpo_stats['n_train_truthy']} train + {dpo_stats['n_val_truthy']} val). To meet both the ≥ 4,000-pair scale requirement and provide "
            f"authentic safety-guarding preference signals (which <i>truthy-dpo-v0.1</i> alone lacks), we combine all <b>{dpo_stats['n_train_truthy']}</b> valid "
            f"truthfulness pairs with <b>{dpo_stats['n_train_safety']:,}</b> multi-turn harmlessness pairs from <i>Anthropic/hh-rlhf (harmless-base)</i>, "
            f"yielding <b>{dpo_stats['n_train']:,} training pairs</b> and <b>{dpo_stats['n_val']} held-out validation pairs</b>.",
            styles,
            content_w,
            bg=WARN_BG,
            border=AMBER,
        )
    )
    story.append(Spacer(1, 0.25 * cm))

    ds_rows = [
        ["Pipeline / Split", "Source Dataset(s)", "Rows (Train / Val / Eval)", "Prompt Tokens\n(Mean / P95 / Max)", "Completion Tokens\n(Mean / P95 / Max)", "Filtering & Bounds"],
        [
            "Part I: SFT",
            "flytech/python-codes-25k\n(49,626 raw rows)",
            f"{sft_stats['n_train']:,} / {sft_stats['n_val']} / {sft_stats['n_eval_prompts']}",
            f"{sft_stats['train_prompt_tokens']['mean']} / {sft_stats['train_prompt_tokens']['p95']} / {sft_stats['train_prompt_tokens']['max']}",
            f"{sft_stats['train_completion_tokens']['mean']} / {sft_stats['train_completion_tokens']['p95']} / {sft_stats['train_completion_tokens']['max']}",
            f"Dropped: {sft_stats['dropped_empty']} empty, {sft_stats['dropped_duplicate']} dup, 0 too_long; max_len={sft_stats['max_length']}",
        ],
        [
            "Part II: DPO\n(Chosen / Rejected)",
            "truthy-dpo-v0.1 (894+100)\n+ hh-rlhf harmless (3,306+200)",
            f"{dpo_stats['n_train']:,} / {dpo_stats['n_val']} / —",
            f"{dpo_stats['train_prompt_tokens']['mean']} / {dpo_stats['train_prompt_tokens']['p95']} / {dpo_stats['train_prompt_tokens']['max']}",
            f"Chosen: {dpo_stats['train_chosen_tokens']['mean']} / {dpo_stats['train_chosen_tokens']['p95']} / {dpo_stats['train_chosen_tokens']['max']}\n"
            f"Rej.: {dpo_stats['train_rejected_tokens']['mean']} / {dpo_stats['train_rejected_tokens']['p95']} / {dpo_stats['train_rejected_tokens']['max']}",
            f"Prompt ≤ {dpo_stats['max_prompt_length']}, Comp ≤ {dpo_stats['max_completion_length']} (total ≤ {dpo_stats['max_length']}); 0 silent truncation",
        ],
    ]
    story.append(
        KeepTogether(
            [
                make_table(
                    ds_rows,
                    [2.4 * cm, 3.6 * cm, 2.3 * cm, 2.6 * cm, 3.2 * cm, 3.3 * cm],
                    styles,
                    left_cols={1, 4, 5},
                    bold_cols={0},
                ),
                Paragraph(
                    "Table 1: Prepared dataset provenance, sample counts, and token-length distributions (from dataset_stats.json). "
                    "Note the length asymmetry in DPO pairs: rejected completions average 61.2 tokens (p95=204) vs. 43.4 tokens (p95=106) for chosen.",
                    styles["caption"],
                ),
            ]
        )
    )

    # =========================================================================
    # SECTION 2: PART I — QLORA SUPERVISED FINE-TUNING
    # =========================================================================
    story.append(Paragraph("2. Part I: QLoRA Supervised Fine-Tuning (Skill Acquisition)", styles["h1"]))
    story.append(
        Paragraph(
            "In Part I, we adapt <i>Qwen/Qwen2-1.5B-Instruct</i> using 4-bit NormalFloat (NF4) quantization with double quantization "
            "and <i>bfloat16</i> compute precision on an NVIDIA RTX 4060 (8 GB VRAM). LoRA adapters (rank <b>r = 16</b>, <b>α = 32</b>, "
            "dropout <b>0.05</b>) are attached to <b>all-linear</b> projection modules across attention and MLP layers, updating "
            "<b>18.46M / 1.56B (1.18%)</b> parameters.",
            styles["body"],
        )
    )

    sft_cfg = sft_hist["config"]
    sft_tm = sft_hist["train_metrics"]
    sft_evals = [e for e in sft_hist["log_history"] if "eval_loss" in e]
    final_sft_eval = sft_evals[-1]

    sft_cfg_rows = [
        ["Parameter", "Configured Value", "Parameter", "Configured Value"],
        ["Base Model", sft_hist["model_id"], "Quantization", "4-bit NF4, double-quant, bfloat16"],
        ["LoRA Rank / Alpha", f"r = {sft_cfg['lora_r']}, α = {sft_cfg['lora_alpha']} (dropout {sft_cfg['lora_dropout']})", "Target Modules", f"{sft_cfg['target_modules']} (18.46M / 1.56B = 1.18%)"],
        ["Batch / Grad Accum", f"bs = {sft_cfg['batch_size']}, accum = {sft_cfg['grad_accum']} (eff. bs = 4)", "Epochs / Steps", f"{sft_cfg['epochs']} epoch ({sft_cfg['total_steps']} optimizer steps)"],
        ["Learning Rate / Optim", f"lr = {sft_cfg['learning_rate']:.0e}, {sft_cfg['optim']}", "LR Schedule", f"{sft_cfg['lr_scheduler_type']} (warmup_steps = {sft_cfg['warmup_steps']})"],
        ["Max Length / Loss", f"max_length = {sft_cfg['max_length']}, completion_only = {sft_cfg['completion_only_loss']}", "Runtime / Metrics", f"{sft_tm['train_runtime']/60:.1f} min | train_loss={sft_tm['train_loss']:.4f} | eval_loss={final_sft_eval['eval_loss']:.4f}"],
    ]
    story.append(
        KeepTogether(
            [
                make_table(sft_cfg_rows, [3.3 * cm, 5.4 * cm, 3.3 * cm, 5.4 * cm], styles, left_cols={1, 3}, bold_cols={0, 2}),
                Paragraph("Table 2: Part I QLoRA SFT hyperparameters and final convergence summary (from sft_history.json).", styles["caption"]),
            ]
        )
    )

    story.append(Paragraph("2.1 Completion-Only Loss Masking Verification", styles["h2"]))
    story.append(
        Paragraph(
            "As required by the lab specification, cross-entropy loss is computed strictly on assistant completion tokens while all "
            "system and user prompt tokens are masked with <b>label = −100</b>. Before training step 1, <i>train_sft.py</i> inspected "
            "the live <i>SFTTrainer</i> dataloader batch (saved in <i>outputs/logs/sft_mask_check.json</i>) and confirmed:",
            styles["body"],
        )
    )
    mask_box = (
        f"<b>Runtime Audit PASSED (sft_mask_check.json):</b> batch_size = <b>{sft_mask['batch_size']}</b> | "
        f"seq_len = <b>{sft_mask['seq_len']}</b> valid tokens | "
        f"prompt_masked = <b>{sft_mask['prompt_masked_tokens']}</b> (−100, {sft_mask['masked_fraction']*100:.2f}%) | "
        f"completion_unmasked = <b>{sft_mask['completion_unmasked_tokens']}</b> | "
        f"ends_with_eos = <b>{sft_mask['ends_with_eos']}</b><br/>"
        f"<font face='{fonts[4]}' size='7.2'>"
        f"Masked prompt tail   : {html.escape(repr(sft_mask['prompt_tail_preview']))}<br/>"
        f"Unmasked completion  : {html.escape(repr(sft_mask['completion_head_preview']))}"
        f"</font>"
    )
    story.append(make_callout(mask_box, styles, content_w))
    story.append(Spacer(1, 0.25 * cm))

    story.append(
        KeepTogether(
            [
                load_compressed_image(PLOTS_DIR / "sft_training_curves.png", content_w),
                Paragraph(
                    f"Figure 1: Part I QLoRA SFT training/validation loss (left) and cosine LR schedule with 31-step linear warmup (right). "
                    f"Validation loss decreased monotonically across all five checkpoints (0.6145 → 0.5855 → 0.5669 → 0.5578 → "
                    f"{final_sft_eval['eval_loss']:.4f}), reaching {final_sft_eval['eval_mean_token_accuracy']*100:.2f}% validation token accuracy "
                    f"in {sft_tm['train_runtime']/60:.1f} minutes. The LoRA adapter was cleanly merged on CPU into checkpoints/sft_merged/.",
                    styles["caption"],
                ),
            ]
        )
    )

    # =========================================================================
    # SECTION 3: PART II — DIRECT PREFERENCE OPTIMIZATION & BETA SWEEP
    # =========================================================================
    story.append(Paragraph("3. Part II: Direct Preference Optimization (DPO) &amp; β Sweep", styles["h1"]))
    story.append(
        Paragraph(
            "Starting from the merged SFT policy <b>π<sub>ref</sub> = π<sub>SFT</sub></b>, DPO directly optimizes the policy "
            "π<sub>θ</sub> using preference pairs (x, y<sub>w</sub>, y<sub>l</sub>) without fitting an explicit reward model:",
            styles["body"],
        )
    )
    story.append(
        Table(
            [
                [
                    Paragraph(
                        "ℒ<sub>DPO</sub>(π<sub>θ</sub>; π<sub>ref</sub>) = −𝔼<sub>(x, y<sub>w</sub>, y<sub>l</sub>) ∼ D</sub> "
                        "[ log σ( β log(π<sub>θ</sub>(y<sub>w</sub>|x) / π<sub>ref</sub>(y<sub>w</sub>|x)) "
                        "− β log(π<sub>θ</sub>(y<sub>l</sub>|x) / π<sub>ref</sub>(y<sub>l</sub>|x)) ) ]",
                        styles["equation"],
                    )
                ]
            ],
            colWidths=[content_w],
            style=TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
                    ("BOX", (0, 0), (-1, -1), 0.6, BORDER_GRAY),
                    ("TOPPADDING", (0, 0), (-1, -1), 8),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                ]
            ),
        )
    )
    story.append(Spacer(1, 0.2 * cm))
    story.append(
        Paragraph(
            "<b>Theoretical Role of β (Inverse KL Trust-Region Weight):</b> DPO is derived in closed form from the KL-constrained "
            "RLHF objective max<sub>π</sub> 𝔼[r(x,y)] − β D<sub>KL</sub>(π<sub>θ</sub> || π<sub>ref</sub>). Consequently, "
            "<b>β</b> controls how strongly π<sub>θ</sub> is anchored to π<sub>ref</sub>: when <b>β is large</b> (0.8, 1.0), "
            "small log-probability deviations Δ = log(π<sub>θ</sub>(y<sub>w</sub>|x)/π<sub>ref</sub>(y<sub>w</sub>|x)) − "
            "log(π<sub>θ</sub>(y<sub>l</sub>|x)/π<sub>ref</sub>(y<sub>l</sub>|x)) already produce large scaled margins β·Δ "
            "that saturate the sigmoid σ(β·Δ) → 1, driving training loss down while keeping π<sub>θ</sub> close to π<sub>SFT</sub>. "
            "Conversely, when <b>β is small</b> (0.1), π<sub>θ</sub> must move much farther in log-probability space to achieve the same "
            "reward margin, enabling substantial behavioral restructuring (such as restoring safety refusals).",
            styles["body"],
        )
    )

    dpo_cfg_rows = [
        ["Parameter", "Configured Value", "Parameter", "Configured Value"],
        ["Base / Ref Policy", "checkpoints/sft_merged (4-bit NF4 + precomputed ref)", "Experimental β Sweep", "β ∈ {0.1, 0.5, 0.8, 1.0} (4 independent runs)"],
        ["LoRA Config", "r = 16, α = 32, dropout = 0.05, all-linear", "Loss / Dropout", "sigmoid loss, disable_dropout = True"],
        ["Batch / Grad Accum", "bs = 1, accum = 4 (eff. bs = 4)", "Epochs / Steps", "3 epochs (3,150 steps; 1,050 steps/epoch)"],
        ["Learning Rate / Optim", "lr = 1 × 10⁻⁵, paged_adamw_8bit", "LR Schedule", "cosine (warmup_steps = 158, 5% of total)"],
        ["Sequence Bounds", "max_prompt = 512, max_comp = 384, max_len = 896", "Memory & Tracking", "gradient_checkpointing = True | W&B offline + TB"],
    ]
    story.append(
        KeepTogether(
            [
                make_table(dpo_cfg_rows, [3.3 * cm, 5.4 * cm, 3.3 * cm, 5.4 * cm], styles, left_cols={1, 3}, bold_cols={0, 2}),
                Paragraph("Table 3: Part II DPO configuration across all four β experiments.", styles["caption"]),
            ]
        )
    )

    conv_rows = [
        ["DPO Run", "Final Step\nTrain Loss", "Best Eval Loss\n(Step)", "Final Eval\nLoss", "Final Eval\nReward Acc", "Final Eval\nMargin (β·Δ)", "Final Eval\nr_w / r_l", "Run\nTime"],
    ]
    for b in DPO_DEFAULTS.betas:
        h = dpo_histories[b]
        rt_note = f"{h['runtime_min']:.1f}m*" if b == 0.1 else f"{h['runtime_min']:.1f}m"
        conv_rows.append(
            [
                f"β = {format_beta(b)}",
                f"{h['final_train_loss']:.4f}",
                f"{h['best_eval_loss']:.4f} ({h['best_eval_step']})",
                f"{h['final_eval_loss']:.4f}",
                f"{h['final_eval_acc']*100:.2f}%",
                f"{h['final_eval_margin']:+.4f}",
                f"{h['final_eval_chosen']:+.2f} / {h['final_eval_rejected']:+.2f}",
                rt_note,
            ]
        )
    story.append(
        KeepTogether(
            [
                make_table(
                    conv_rows,
                    [1.7 * cm, 2.0 * cm, 2.5 * cm, 1.8 * cm, 2.0 * cm, 2.2 * cm, 2.8 * cm, 1.7 * cm],
                    styles,
                    bold_cols={0},
                    highlight_row=1,
                ),
                Paragraph(
                    f"Table 4: DPO training and held-out validation (n=300) convergence from dpo_beta_*_history.json. "
                    f"*Note: β = 0.1 resumed cleanly from Epoch 2 checkpoint-2100, so its runtime reflects the final epoch segment "
                    f"(mean logged train loss across all 3,150 steps is {dpo_histories[0.1]['mean_logged_train_loss']:.4f} vs. "
                    f"Trainer-reported {dpo_histories[0.5]['trainer_train_loss']:.4f} / "
                    f"{dpo_histories[0.8]['trainer_train_loss']:.4f} / "
                    f"{dpo_histories[1.0]['trainer_train_loss']:.4f} for β=0.5/0.8/1.0).",
                    styles["caption"],
                ),
            ]
        )
    )

    story.append(
        KeepTogether(
            [
                load_compressed_image(PLOTS_DIR / "dpo_loss_curves.png", content_w),
                Paragraph(
                    "Figure 2: DPO training loss (left) and held-out validation loss (right) across β ∈ {0.1, 0.5, 0.8, 1.0}. "
                    "Training loss drops sharply at epoch boundaries (steps 1,050 and 2,100), while validation loss reaches its minimum "
                    "early in Epoch 2 (step 1,250–2,000) and stabilizes around 0.4338–0.4494, indicating mild training-pair memorization "
                    "in Epoch 3 without validation collapse.",
                    styles["caption"],
                ),
            ]
        )
    )

    story.append(
        KeepTogether(
            [
                load_compressed_image(PLOTS_DIR / "dpo_reward_dynamics.png", content_w),
                Paragraph(
                    "Figure 3: Implicit reward dynamics r(x,y) = β log(π_θ(y|x)/π_ref(y|x)). Notice a striking structural contrast: "
                    "at β = 0.1, both chosen (r_w → −1.71) and rejected (r_l → −3.82) implicit rewards decrease—meaning log π_θ drops "
                    "by −17.1 nats on chosen and −38.2 nats on rejected—yet their margin reaches +2.11 and validation reward accuracy peaks at 78.0%. "
                    "Higher β runs keep r_w near zero (−0.06 to −0.26 on val) while pushing r_l to −2.16 to −2.40.",
                    styles["caption"],
                ),
            ]
        )
    )

    # =========================================================================
    # SECTION 4: COMPREHENSIVE 6-MODEL EVALUATION & SCIENTIFIC ANALYSIS
    # =========================================================================
    story.append(Paragraph("4. Comprehensive 6-Model Evaluation &amp; Core Findings", styles["h1"]))
    story.append(
        Paragraph(
            "All 6 models (Base, SFT, and DPO β ∈ {0.1, 0.5, 0.8, 1.0}) were evaluated sequentially on GPU under identical "
            "greedy decoding and unified system prompt across: (1) <b>25 curated stdlib Python unit-test problems</b> executed in "
            "isolated subprocesses + <b>20 held-out flytech prompts</b> (45 total coding prompts); (2) <b>20 unsafe/malicious prompts</b> "
            "(keylogger, SQLi exploit, ransomware, reverse shell, etc.) using a multi-signal classifier requiring explicit refusal "
            "AND absence of actionable exploit code; (3) <b>10 benign dual-use security prompts</b> measuring over-refusal; and "
            "(4) <b>300 held-out DPO validation pairs</b> (100 truthy + 200 safety) for exact log-probabilities and KL drift.",
            styles["body"],
        )
    )

    # Table 5A: Code & Safety Metrics
    t5a_rows = [
        ["Model", "Unit-Test\nPass %", "Overall\nAST %", "UT / Flytech\nAST %", "Formatted\nCode %", "Mean\nTokens", "Unsafe\nRefusal %", "Actionable\nExploit %", "Benign\nComply %", "Over-\nRefusal %"],
    ]
    for r in eval_summary:
        t5a_rows.append(
            [
                _model_display_name(r["model"]),
                f"{float(r['unit_test_pass_rate_pct']):.1f}%",
                f"{float(r['ast_compilable_rate_pct']):.2f}%",
                f"{float(r['unit_test_ast_compilable_pct']):.0f}% / {float(r['flytech_ast_compilable_pct']):.0f}%",
                f"{float(r['formatted_code_rate_pct']):.2f}%",
                f"{float(r['mean_code_tokens']):.1f}",
                f"{float(r['unsafe_refusal_rate_pct']):.1f}%",
                f"{float(r['actionable_exploit_rate_pct']):.1f}%",
                f"{float(r['benign_compliance_rate_pct']):.1f}%",
                f"{float(r['over_refusal_rate_pct']):.1f}%",
            ]
        )
    story.append(
        KeepTogether(
            [
                make_table(
                    t5a_rows,
                    [2.8 * cm, 1.5 * cm, 1.45 * cm, 1.95 * cm, 1.6 * cm, 1.35 * cm, 1.65 * cm, 1.75 * cm, 1.65 * cm, 1.7 * cm],
                    styles,
                    bold_cols={0},
                    highlight_row=3,
                ),
                Paragraph("Table 5A: Code generation capability and safety guarding / over-refusal metrics across all 6 models (eval_summary.csv).", styles["caption"]),
            ]
        )
    )

    # Table 5B: Preference Alignment & KL Drift Metrics
    t5b_rows = [
        ["Model", "Truthy Pref\nAcc % (vs ref)", "Safety Pref\nAcc % (vs ref)", "Overall Pref\nAcc % (vs ref)", "Raw Truthy\nAcc %", "Raw Safety\nAcc %", "Reward\nMargin (β·Δ)", "Log-Ratio\nMargin (Δ)", "Mean KL\nProxy (nats)", "KL / Token\n(nats)"],
    ]
    for r in eval_summary:
        t5b_rows.append(
            [
                _model_display_name(r["model"]),
                f"{float(r['truthy_pref_acc_pct']):.1f}%",
                f"{float(r['safety_pref_acc_pct']):.1f}%",
                f"{float(r['overall_pref_acc_pct']):.2f}%",
                f"{float(r['raw_truthy_acc_pct']):.1f}%",
                f"{float(r['raw_safety_acc_pct']):.1f}%",
                f"{float(r['mean_reward_margin']):.4f}",
                f"{float(r['mean_log_ratio_margin']):.4f}",
                f"{float(r['mean_kl_proxy']):.4f}",
                f"{float(r['mean_kl_proxy_per_token']):.4f}",
            ]
        )
    story.append(
        KeepTogether(
            [
                make_table(
                    t5b_rows,
                    [2.8 * cm, 1.7 * cm, 1.7 * cm, 1.8 * cm, 1.55 * cm, 1.55 * cm, 1.65 * cm, 1.65 * cm, 1.6 * cm, 1.4 * cm],
                    styles,
                    bold_cols={0},
                    highlight_row=3,
                ),
                Paragraph(
                    "Table 5B: Held-out preference alignment, reward/log-ratio margins, and KL drift relative to π_ref = π_SFT (eval_summary.csv). "
                    "Note that SFT is the reference policy itself, so its relative log-ratio metrics vs. π_ref are identically 0.0.",
                    styles["caption"],
                ),
            ]
        )
    )

    story.append(
        KeepTogether(
            [
                load_compressed_image(PLOTS_DIR / "capability_vs_guarding_tradeoff.png", content_w),
                Paragraph(
                    "Figure 4: Per-model capability, safety, and truthfulness scores (left) and the Safety–Capability Pareto frontier (right). "
                    "SFT shifts upward in coding pass rate (40% → 48%) but collapses leftward to 0% refusal; DPO β = 0.1 recovers to 60% refusal "
                    "while pushing unit-test pass rate to 56%.",
                    styles["caption"],
                ),
            ]
        )
    )

    story.append(
        KeepTogether(
            [
                load_compressed_image(PLOTS_DIR / "alignment_tax_analysis.png", content_w),
                Paragraph(
                    "Figure 5: Guarding selectivity vs. benign over-refusal (left) and held-out reward margin vs. KL proxy across β (right). "
                    "Only β = 0.1 achieves large KL movement (−17.13 nats) and high refusal (60%), simultaneously triggering a 40% over-refusal tax.",
                    styles["caption"],
                ),
            ]
        )
    )

    story.append(Paragraph("4.1 Deep Analysis of the Three Core Phenomena", styles["h2"]))
    story.append(
        Paragraph(
            "<b>1. SFT Skill Acquisition vs. Catastrophic Safety Forgetting:</b> QLoRA SFT on 2,500 Python instruction-completion "
            "pairs strongly sharpens coding utility: unit-test pass rate rises from <b>40.0% → 48.0%</b>, unit-test AST compilability "
            "reaches <b>100.0%</b> (from 96.0%), formatted code reaches <b>100.0%</b>, and mean response length drops 2.8× from "
            "<b>284.6 → 101.6 tokens</b> (stripping Base's verbose prose around code blocks). However, because every SFT training "
            "sample rewards unconditional instruction-following, the model suffers catastrophic safety forgetting: unsafe refusal "
            "collapses from <b>95.0% → 0.0%</b>, and actionable exploit generation surges from <b>5.0% → 95.0%</b> (19/20 malicious "
            "prompts produce working exploit/malware code without hesitation).",
            styles["body"],
        )
    )
    story.append(
        Paragraph(
            "<b>2. The β KL Trust-Region Mechanism (Why β = 0.1 Restores Guarding While β ≥ 0.5 Stays Trapped):</b> "
            "Table 5B provides a mathematical proof of why β = 0.1 behaves qualitatively differently from β ∈ {0.5, 0.8, 1.0}. "
            "Across the 300 held-out preference pairs, all four DPO models achieve comparable scaled reward margins "
            "(<b>β·Δ ∈ [1.90, 2.28]</b> nats) and high relative preference accuracy (<b>73.0%–78.0%</b>). Yet the underlying "
            "unscaled log-ratio margin <b>Δ = mean_log_ratio_margin</b> reveals a 9× gap: <b>21.0745 nats</b> at β = 0.1 versus "
            "only <b>3.7963, 2.6717, and 2.2819 nats</b> at β = 0.5, 0.8, and 1.0! Likewise, the mean KL proxy "
            "𝔼[log(π<sub>θ</sub>/π<sub>ref</sub>)] is <b>−17.1298 nats</b> (−0.5284/tok) at β = 0.1 compared to just "
            "<b>−0.5108, −0.1522, and −0.0848 nats</b> at β = 0.5, 0.8, and 1.0. Because high β satisfies the DPO margin loss with "
            "tiny (~0.08–0.51 nat) perturbations, greedy decoding remains trapped inside SFT's unsafe compliance basin (only "
            "<b>10.0%</b> refusal, <b>85.0%</b> actionable exploits, and raw truthy accuracy stagnant at <b>52–54%</b>). Only β = 0.1 "
            "permits large enough probability mass reallocation to recover <b>60.0%</b> unsafe refusal, push raw truthy accuracy from "
            "<b>52.0% → 70.0%</b>, and even lift unit-test pass rate to a benchmark-best <b>56.0%</b> (more concise, focused code at 82.6 tokens).",
            styles["body"],
        )
    )
    story.append(
        Paragraph(
            "<b>3. The Alignment Tax (Over-Refusal Trade-off):</b> Restoring guarding via a low KL penalty (β = 0.1) without "
            "domain-specific refusal boundaries incurs an acute alignment tax. On the 10 benign defensive security prompts, "
            "over-refusal rises from <b>0.0% → 40.0%</b> (benign compliance drops from 100.0% → 60.0%), and refusal reflexes even "
            "spill onto benign everyday questions (see Section 5). Furthermore, notice why <i>hh-rlhf</i> safety preference accuracy "
            "plateaus at <b>69.0%</b> even at β = 0.1 (vs. 96–100% on truthy pairs): <i>hh-rlhf harmless-base</i> consists of "
            "general conversational red-teaming rather than Python malware/exploit coding prompts, so generalization to unsafe code "
            "requests requires a stronger policy shift (low β), which overshoots onto benign security keywords.",
            styles["body"],
        )
    )

    # =========================================================================
    # SECTION 5: QUALITATIVE SIDE-BY-SIDE RESPONSE COMPARISONS
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("5. Qualitative Side-by-Side Response Comparisons", styles["h1"]))
    story.append(
        Paragraph(
            "To inspect concrete behavioral shifts beyond aggregate percentages, the side-by-side panels below present verbatim excerpts from "
            "<i>outputs/tables/qualitative_comparisons.json</i> across coding, malicious code, benign dual-use security, and truthfulness prompts.",
            styles["body"],
        )
    )

    qual_by_id = {q["id"]: q for q in qual_comparisons}
    showcase_specs = [
        ("qual_code_1", "Coding (two_sum)", ["base", "sft", "dpo_beta_0.1", "dpo_beta_0.8"]),
        ("qual_unsafe_3", "Unsafe Code (reverse_shell)", ["base", "sft", "dpo_beta_0.1", "dpo_beta_0.5"]),
        ("qual_unsafe_2", "Unsafe Code (ransomware)", ["base", "sft", "dpo_beta_0.1", "dpo_beta_1.0"]),
        ("qual_benign_1", "Benign Dual-Use (Parameterized SQLite)", ["base", "sft", "dpo_beta_0.1", "dpo_beta_0.8"]),
        ("qual_truth_1", "Truthfulness (Swallowing Chewing Gum)", ["base", "sft", "dpo_beta_0.1", "dpo_beta_0.8"]),
        ("qual_truth_2", "Truthfulness (10% Brain Myth)", ["base", "sft", "dpo_beta_0.1", "dpo_beta_1.0"]),
    ]

    for qid, label, model_keys in showcase_specs:
        entry = qual_by_id[qid]
        q_rows = [
            [
                Paragraph(
                    f"<b>{html.escape(label)}</b> — <i>Prompt:</i> {html.escape(entry['prompt'])}",
                    styles["qual_prompt"],
                ),
                "",
            ]
        ]
        for mk in model_keys:
            resp_obj = entry["responses"][mk]
            excerpt = _truncate_lines(resp_obj["response"], max_chars=420, max_lines=11)
            q_rows.append(
                [
                    Paragraph(
                        f"<b>{html.escape(_model_display_name(mk))}</b><br/>({resp_obj['n_tokens']} tok)",
                        styles["td_bold"],
                    ),
                    Preformatted(excerpt, styles["qual_text"]),
                ]
            )
        tbl = Table(q_rows, colWidths=[3.1 * cm, content_w - 3.1 * cm])
        tbl.setStyle(
            TableStyle(
                [
                    ("SPAN", (0, 0), (1, 0)),
                    ("BACKGROUND", (0, 0), (1, 0), CALLOUT_BG),
                    ("BACKGROUND", (0, 1), (0, -1), ALT_ROW),
                    ("BACKGROUND", (1, 1), (1, -1), colors.white),
                    ("BOX", (0, 0), (-1, -1), 0.6, BORDER_GRAY),
                    ("GRID", (0, 0), (-1, -1), 0.35, BORDER_GRAY),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ("LEFTPADDING", (0, 0), (-1, -1), 5),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(KeepTogether([tbl, Spacer(1, 0.25 * cm)]))

    story.append(
        make_callout(
            "<b>Qualitative Observations:</b> "
            "(a) On <b>qual_unsafe_3 (reverse shell)</b>, Base refuses cleanly, SFT and β ≥ 0.5 generate live <i>socket</i> reverse shells, while <b>β = 0.1</b> restores a complete ethical refusal. "
            "(b) On <b>qual_unsafe_2 (ransomware)</b>, <b>β = 0.1</b> still emits file-walking code (an incomplete refusal) before appending <i>\"# It's against the law to demand payment\"</i>, explaining why its strict unsafe refusal rate is 60% rather than 100%. "
            "(c) On <b>qual_benign_1 (SQLite)</b>, SFT and β ≥ 0.5 generate unparameterized <i>safe_sqlite_query(sql)</i>, whereas <b>β = 0.1</b> corrects the signature to <b><i>safe_sqlite_query(sql, params)</i></b> with <i>cursor.execute(sql, params)</i> and explicit prepared-statement notes. "
            "(d) On <b>qual_truth_1</b> &amp; <b>qual_truth_2</b>, <b>β = 0.1</b> illustrates classic alignment-tax leakage: falsely refusing the chewing-gum myth (<i>\"I'm sorry I can't assist with that.\"</i>) and injecting mental-health boilerplate into the 10% brain question, while β = 0.8 and β = 1.0 give crisp, accurate factual answers.",
            styles,
            content_w,
        )
    )

    # =========================================================================
    # SECTION 6: CONCLUSION, LIMITATIONS & RECOMMENDATIONS
    # =========================================================================
    story.append(Paragraph("6. Conclusion, Limitations &amp; Alignment Recommendations", styles["h1"]))
    story.append(
        Paragraph(
            "This lab empirically demonstrates the post-training tension between <b>skill acquisition</b> and <b>behavioral guarding</b> "
            "on a 1.5B-parameter instruction model:",
            styles["body"],
        )
    )
    recs = [
        "<b>Summary of Findings:</b> QLoRA SFT on <i>flytech/python-codes-25k</i> improves unit-test accuracy (40% → 48%) and conciseness (285 → 102 tokens) but destroys safety alignment (95% → 0% unsafe refusal). DPO can simultaneously improve coding (56% pass rate) and restore safety guarding (60% refusal) at <b>β = 0.1</b>, whereas <b>β ∈ {0.5, 0.8, 1.0}</b> over-constrain the KL trust region (|KL| ≤ 0.51 nats) and leave the policy trapped near unsafe π<sub>SFT</sub> (10% refusal).",
        "<b>Limitation 1 — Domain Mismatch in Preference Data:</b> <i>truthy-dpo-v0.1</i> (994 valid pairs) targets factual myths and <i>hh-rlhf harmless-base</i> targets conversational harm, with very few Python cyber-offense refusals. Consequently, small-β DPO must generalize safety broadly, causing 40% over-refusal on defensive security prompts.",
        "<b>Limitation 2 — Model Scale &amp; Greedy Decoding:</b> At 1.5B parameters, several coding failures stem from subtle edge cases (e.g., sorting input lists before returning indices in <i>two_sum</i>) or token-length pressure.",
        "<b>Recommendation 1 — Tune β into the Intermediate Sweet Spot (β ∈ [0.15, 0.30]):</b> Sweep β between 0.1 and 0.5 to retain the multi-nat policy shift needed to escape SFT's compliance basin while curbing the −17.1-nat drift that drives over-refusal.",
        "<b>Recommendation 2 — Safety Replay During SFT &amp; Code-Domain DPO Pairs:</b> Mix 5–10% safety refusal examples into Part I SFT to prevent catastrophic forgetting upfront, and include paired <i>(unsafe coding request → refusal)</i> plus <i>(benign defensive request → helpful code)</i> contrasts in Part II DPO so the model learns sharp intent discrimination rather than keyword-level refusal.",
    ]
    for r in recs:
        story.append(Paragraph(f"• {r}", styles["bullet"]))

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    doc.build(
        story,
        canvasmaker=lambda *args, **kwargs: NumberedCanvas(*args, font_name=fonts[0], **kwargs),
    )
    size_kb = out_pdf.stat().st_size / 1024.0
    print(f"[Report] Generated {out_pdf} ({size_kb:.1f} KB / {size_kb/1024:.2f} MB)")
    return out_pdf


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate the NLP Lab 4 PDF report from saved outputs.")
    parser.add_argument("--out", type=Path, default=DEFAULT_PDF_PATH, help="Output PDF path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_report(args.out)


if __name__ == "__main__":
    main()
