#!/usr/bin/env python3
"""Render paper-ready figures from the evaluate.py analysis CSVs.

Reads the CSVs written by evaluate.py (default: asr_results/eval_out/, or pass --in-dir) and
produces publication-quality figures (PNG at 300 dpi + vector PDF) into a
``figures/`` subfolder.

Figures:
  fig1_overall            - WER & CER per model (overall)
  fig1_by_split           - WER & CER per model, grouped by split
  fig1_by_recording_type  - WER & CER per model, grouped by recording_type
  fig2_literal_vs_corrected - literal-retention rate + literal WER/CER per model
  fig3_error_word_cer     - mean error-word CER per model
  fig4_by_length          - WER & CER per model across response-length buckets
  fig5_by_answer_type     - WER & CER per model across answer types
  fig6_by_region          - WER & CER per model across geographic regions
  fig7_context_overall    - baseline vs context WER per model; WER delta
  fig7_context_by_*       - WER delta from context, by answer type / accent / correctness
  fig8_by_accent          - WER per model across accentedness buckets
  fig9_by_region_and_accent - WER by region and accent (side-by-side, shared legend)
  fig10_region_rank_consensus - regional WER heatmap (color = per-model rank)
  fig11_context_impact_combined - WER delta by answer type (incl. all), accent, correctness (shared legend)
  fig12_context_impact_heatmap - context WER heatmap (baseline / context per cell; color = relative improvement %)
  fig13_incorrect_vs_corrected_delta - CER/WER vs incorrect vs corrected refs; deltas per model
  fig14_error_word_alignment - error-word classification rates (incorrect / corrected / other) per model
  fig15_context_error_word_alignment - same classification rates from context inference (baseline vs context)
  fig16_context_incorrect_vs_corrected_delta - CER/WER vs incorrect vs corrected refs from context inference (baseline vs context)

Example:
    python scripts/plot_results.py
    python scripts/plot_results.py --in-dir asr_results/eval_out --fmt png pdf
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.ticker import FuncFormatter

_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))
from evaluate import ACCENT_ORDER, DEFAULT_MODELS

BENCHMARK_DIR = Path(__file__).resolve().parent.parent
DEFAULT_IN_DIR = BENCHMARK_DIR / "asr_results" / "eval_out"

MODEL_PREFERRED_ORDER = DEFAULT_MODELS + ["nemo"]
MODEL_LABELS = {
    "nvidia_parakeet_rnnt_1.1b": "Parakeet RNNT 1.1B",
    "nvidia_parakeet_ctc_1.1b": "Parakeet CTC 1.1B",
    "nvidia_parakeet_tdt_1.1b": "Parakeet TDT 1.1B",
    "nvidia_parakeet_tdt_0.6b": "Parakeet TDT 0.6B",
    "nvidia_canary": "Canary",
    "wav2vec2": "Wav2Vec2",
    "wav2vec2_self": "Wav2Vec2 (self)",
    "whisper": "Whisper",
    "nemo": "NeMo",
}
PALETTE = [
    "#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3",
    "#937860", "#DA8BC3", "#8C8C8C", "#CCB974", "#64B5CD",
]
_BASE_COLORS = {m: PALETTE[i % len(PALETTE)] for i, m in enumerate(MODEL_PREFERRED_ORDER)}
LENGTH_ORDER = ["1", "2-3", "4-6", "7-10", "11+"]
ANSWER_TYPE_ORDER = ["word", "phrase", "sentence", "number"]
CONTEXT_IMPACT_ANSWER_TYPE_ORDER = ["word", "phrase", "sentence"]
ACCENT_LABELS = {"native": "Native", "light": "Light accent", "medium": "Medium accent", "heavy": "Heavy accent"}
CORRECTNESS_ORDER = ["correct", "incorrect"]
CONTEXT_IMPROVEMENT_CMAP = LinearSegmentedColormap.from_list(
    "red_white_green",
    ["#d7191c", "#ffffff", "#1a9641"],
)


def discover_models(rows: list[dict[str, Any]], key: str = "model") -> list[str]:
    present = {r.get(key) for r in rows if r.get(key)}
    ordered = [m for m in MODEL_PREFERRED_ORDER if m in present]
    extra = sorted(present - set(ordered))
    return ordered + extra


def model_label(model: str) -> str:
    return MODEL_LABELS.get(model, model)


def colors_for(models: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    extra_i = 0
    for m in models:
        if m in _BASE_COLORS:
            out[m] = _BASE_COLORS[m]
        else:
            out[m] = PALETTE[(len(MODEL_PREFERRED_ORDER) + extra_i) % len(PALETTE)]
            extra_i += 1
    return out


def label_colors(models: list[str]) -> dict[str, str]:
    raw = colors_for(models)
    return {model_label(m): raw[m] for m in models}


def add_figure_legend(
    fig: plt.Figure,
    axes: list[plt.Axes],
    *,
    source_ax: plt.Axes | None = None,
    title: str | None = None,
    ncol: int | None = None,
) -> None:
    """Centered figure-level legend matching fig1_by_split style."""
    for ax in axes:
        leg = ax.get_legend()
        if leg:
            leg.remove()
    src = source_ax or axes[0]
    handles, labels = src.get_legend_handles_labels()
    if not handles:
        return
    fig.legend(
        handles,
        labels,
        title=title,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=ncol if ncol is not None else len(labels),
    )


# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------


def apply_paper_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "font.family": "serif",
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "grid.alpha": 0.3,
            "grid.linewidth": 0.6,
            "legend.frameon": False,
            "legend.fontsize": 10,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
        }
    )


# ---------------------------------------------------------------------------
# IO
# ---------------------------------------------------------------------------


def read_csv(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        print(f"[skip] missing {path.name}")
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def to_float(value: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def save(fig: plt.Figure, out_dir: Path, name: str, fmts: list[str]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for fmt in fmts:
        path = out_dir / f"{name}.{fmt}"
        fig.savefig(path)
        print(f"[write] {path}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Generic grouped bar
# ---------------------------------------------------------------------------


def grouped_bar(
    ax: plt.Axes,
    categories: list[str],
    series: dict[str, list[float]],
    *,
    ylabel: str,
    colors: dict[str, str] | None = None,
    ymax: float | None = None,
    annotate: bool = True,
    rotation: float = 0.0,
) -> None:
    """Draw grouped bars. ``series`` maps a label -> per-category values.

    Bars exceeding ``ymax`` are clipped and labelled with their true value so a
    single outlier (e.g. spelled-out numbers) does not flatten the chart.
    """
    n_groups = len(series)
    total_width = 0.8
    bar_width = total_width / max(n_groups, 1)
    x = list(range(len(categories)))

    for i, (label, values) in enumerate(series.items()):
        offset = -total_width / 2 + bar_width * (i + 0.5)
        positions = [xi + offset for xi in x]
        color = (colors or {}).get(label)
        drawn = [min(v, ymax) if (ymax is not None and v == v) else v for v in values]
        bars = ax.bar(positions, drawn, width=bar_width, label=label, color=color)
        if annotate:
            for rect, real in zip(bars, values):
                if real != real:  # nan
                    continue
                clipped = ymax is not None and real > ymax
                ax.annotate(
                    f"{real:.2f}",
                    xy=(rect.get_x() + rect.get_width() / 2, rect.get_height()),
                    xytext=(0, 2),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    fontweight="bold" if clipped else "normal",
                )

    ax.grid(True, axis="y", alpha=0.3, linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, rotation=rotation, ha="right" if rotation else "center")
    ax.set_ylabel(ylabel)
    if ymax is not None:
        ax.set_ylim(0, ymax * 1.12)


def grouped_bar_delta(
    ax: plt.Axes,
    categories: list[str],
    series: dict[str, list[float]],
    *,
    ylabel: str,
    colors: dict[str, str] | None = None,
    annotate: bool = True,
    rotation: float = 0.0,
) -> None:
    """Grouped bars for signed deltas (negative = improvement when metric is error)."""
    grouped_bar(
        ax,
        categories,
        series,
        ylabel=ylabel,
        colors=colors,
        ymax=None,
        annotate=annotate,
        rotation=rotation,
    )
    vals = [v for values in series.values() for v in values if v == v]
    if vals:
        lo, hi = min(vals), max(vals)
        pad = max((hi - lo) * 0.15, 0.03)
        ax.set_ylim(min(0.0, lo) - pad, max(0.0, hi) + pad)
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--", zorder=1)


def _series_by_model(rows: list[dict[str, Any]], cat_key: str, cat_order: list[str], metric: str) -> tuple[list[str], dict[str, list[float]]]:
    """Pivot long rows into {model: [value per category]} keyed by ``cat_key``."""
    cats = [c for c in cat_order if any(r.get(cat_key) == c for r in rows)]
    extra = sorted({r.get(cat_key) for r in rows if r.get(cat_key) not in cat_order})
    cats = cats + [c for c in extra if c is not None]
    lookup = {(r.get(cat_key), r.get("model")): to_float(r.get(metric, "")) for r in rows}
    models = discover_models(rows)
    series = {
        model_label(m): [lookup.get((c, m), float("nan")) for c in cats]
        for m in models
    }
    return cats, series


def sort_models_by_weighted_avg(
    rows: list[dict[str, Any]],
    models: list[str],
    metric: str = "wer",
) -> list[str]:
    totals: dict[str, tuple[float, float]] = {}
    for r in rows:
        m = r.get("model")
        if not m:
            continue
        v = to_float(r.get(metric, ""))
        n = to_float(r.get("n", "0"))
        if v != v or n <= 0:
            continue
        w_sum, w_n = totals.get(m, (0.0, 0.0))
        totals[m] = (w_sum + v * n, w_n + n)
    avg = {m: s / n if n else float("inf") for m, (s, n) in totals.items()}
    return sorted(models, key=lambda m: (avg.get(m, float("inf")), m))


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def fig_overall(rows: list[dict[str, Any]], out_dir: Path, fmts: list[str]) -> None:
    overall = [r for r in rows if r.get("scope") == "overall"]
    if not overall:
        return
    models = discover_models(overall)
    labels = [model_label(m) for m in models]
    wer = [to_float(next(r["wer"] for r in overall if r["model"] == m)) for m in models]
    cer = [to_float(next(r["cer"] for r in overall if r["model"] == m)) for m in models]
    rotation = 30.0 if len(models) > 3 else 0.0

    fig, axes = plt.subplots(1, 2, figsize=(max(9, 1.4 * len(models) + 4), 3.8))
    grouped_bar(axes[0], labels, {"WER": wer}, ylabel="WER",
                colors={"WER": "#4C72B0"}, rotation=rotation)
    grouped_bar(axes[1], labels, {"CER": cer}, ylabel="CER",
                colors={"CER": "#55A868"}, rotation=rotation)
    for ax in axes:
        ax.legend().remove() if ax.get_legend() else None
    fig.tight_layout()
    save(fig, out_dir, "fig1_overall", fmts)


def _fig_scope(rows: list[dict[str, Any]], scope: str, cat_order: list[str], name: str, out_dir: Path, fmts: list[str]) -> None:
    sub = [r for r in rows if r.get("scope") == scope]
    if not sub:
        return
    colors = label_colors(discover_models(sub))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric, ml in zip(axes, ("wer", "cer"), ("WER", "CER")):
        cats, series = _series_by_model(sub, "group", cat_order, metric)
        grouped_bar(ax, cats, series, ylabel=ml, colors=colors)

    add_figure_legend(fig, list(axes))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, out_dir, name, fmts)


def fig_literal_vs_corrected(rows: list[dict[str, Any]], out_dir: Path, fmts: list[str]) -> None:
    if not rows:
        return
    models = discover_models(rows)
    labels = [model_label(m) for m in models]
    by_model = {r["model"]: r for r in rows}
    retention = [to_float(by_model[m].get("literal_kept_rate", "")) for m in models]
    wer_lit = [to_float(by_model[m].get("wer_literal", "")) for m in models]
    cer_lit = [to_float(by_model[m].get("cer_literal", "")) for m in models]
    rotation = 30.0 if len(models) > 3 else 0.0

    fig, axes = plt.subplots(1, 2, figsize=(max(10, 1.5 * len(models) + 4), 4.0))
    grouped_bar(axes[0], labels, {"literal-kept rate": retention},
                ylabel="rate",
                colors={"literal-kept rate": "#C44E52"}, ymax=1.0, rotation=rotation)
    grouped_bar(axes[1], labels, {"WER (literal)": wer_lit, "CER (literal)": cer_lit},
                ylabel="error rate",
                colors={"WER (literal)": "#4C72B0", "CER (literal)": "#55A868"}, rotation=rotation)
    add_figure_legend(fig, list(axes), source_ax=axes[1], title=None)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, out_dir, "fig2_literal_vs_corrected", fmts)


def fig_error_word_cer(rows: list[dict[str, Any]], out_dir: Path, fmts: list[str]) -> None:
    if not rows:
        return
    models = discover_models(rows)
    labels = [model_label(m) for m in models]
    values = [to_float(next(r["mean_error_word_cer"] for r in rows if r["model"] == m)) for m in models]
    rotation = 30.0 if len(models) > 3 else 0.0
    fig, ax = plt.subplots(figsize=(max(5, 1.4 * len(models) + 2), 4.0))
    grouped_bar(ax, labels, {"mean error-word CER": values},
                ylabel="CER", colors={"mean error-word CER": "#8172B3"}, rotation=rotation)
    fig.tight_layout()
    save(fig, out_dir, "fig3_error_word_cer", fmts)


def fig_incorrect_vs_corrected_delta(rows: list[dict[str, Any]], out_dir: Path, fmts: list[str]) -> None:
    if not rows:
        return
    models = discover_models(rows)
    labels = [model_label(m) for m in models]
    by_model = {r["model"]: r for r in rows}
    cer_incorrect = [to_float(by_model[m].get("cer_incorrect", "")) for m in models]
    cer_corrected = [to_float(by_model[m].get("cer_corrected", "")) for m in models]
    cer_delta = [to_float(by_model[m].get("cer_delta", "")) for m in models]
    wer_incorrect = [to_float(by_model[m].get("wer_incorrect", "")) for m in models]
    wer_corrected = [to_float(by_model[m].get("wer_corrected", "")) for m in models]
    wer_delta = [to_float(by_model[m].get("wer_delta", "")) for m in models]
    rotation = 30.0 if len(models) > 3 else 0.0
    ref_colors = {"incorrect": "#4C72B0", "corrected": "#DD8452"}
    delta_color = {"CER Δ": "#8172B3", "WER Δ": "#8172B3"}

    fig, axes = plt.subplots(2, 2, figsize=(max(10, 1.5 * len(models) + 4), 7.5))
    grouped_bar(
        axes[0, 0],
        labels,
        {"incorrect": cer_incorrect, "corrected": cer_corrected},
        ylabel="CER",
        colors=ref_colors,
        rotation=rotation,
    )
    grouped_bar_delta(
        axes[0, 1],
        labels,
        {"CER Δ": cer_delta},
        ylabel="CER Δ (incorrect − corrected)",
        colors=delta_color,
        rotation=rotation,
    )
    grouped_bar(
        axes[1, 0],
        labels,
        {"incorrect": wer_incorrect, "corrected": wer_corrected},
        ylabel="WER",
        colors=ref_colors,
        rotation=rotation,
    )
    grouped_bar_delta(
        axes[1, 1],
        labels,
        {"WER Δ": wer_delta},
        ylabel="WER Δ (incorrect − corrected)",
        colors=delta_color,
        rotation=rotation,
    )
    add_figure_legend(fig, list(axes.flat), source_ax=axes[0, 0], title=None)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, out_dir, "fig13_incorrect_vs_corrected_delta", fmts)


def _fig_incorrect_vs_corrected_delta_panels(
    axes: list[list[plt.Axes]],
    models: list[str],
    by_model_hyp: dict[tuple[str, str], dict[str, Any]],
    hyp_type: str,
    *,
    rotation: float,
    ref_colors: dict[str, str],
    delta_color: dict[str, str],
) -> None:
    """Fill a 2×2 block (CER, CER Δ, WER, WER Δ) for one hyp_type."""
    labels = [model_label(m) for m in models]
    row = by_model_hyp.get
    cer_incorrect = [to_float(row((m, hyp_type), {}).get("cer_incorrect", "")) for m in models]
    cer_corrected = [to_float(row((m, hyp_type), {}).get("cer_corrected", "")) for m in models]
    cer_delta = [to_float(row((m, hyp_type), {}).get("cer_delta", "")) for m in models]
    wer_incorrect = [to_float(row((m, hyp_type), {}).get("wer_incorrect", "")) for m in models]
    wer_corrected = [to_float(row((m, hyp_type), {}).get("wer_corrected", "")) for m in models]
    wer_delta = [to_float(row((m, hyp_type), {}).get("wer_delta", "")) for m in models]

    grouped_bar(
        axes[0][0],
        labels,
        {"incorrect": cer_incorrect, "corrected": cer_corrected},
        ylabel="CER",
        colors=ref_colors,
        rotation=rotation,
    )
    grouped_bar_delta(
        axes[0][1],
        labels,
        {"CER Δ": cer_delta},
        ylabel="CER Δ (incorrect − corrected)",
        colors=delta_color,
        rotation=rotation,
    )
    grouped_bar(
        axes[1][0],
        labels,
        {"incorrect": wer_incorrect, "corrected": wer_corrected},
        ylabel="WER",
        colors=ref_colors,
        rotation=rotation,
    )
    grouped_bar_delta(
        axes[1][1],
        labels,
        {"WER Δ": wer_delta},
        ylabel="WER Δ (incorrect − corrected)",
        colors=delta_color,
        rotation=rotation,
    )


def fig_context_incorrect_vs_corrected_delta(
    rows: list[dict[str, Any]], out_dir: Path, fmts: list[str]
) -> None:
    """CER/WER vs incorrect vs corrected refs from context inference (baseline vs context)."""
    if not rows:
        return
    models = discover_models(rows)
    by_model_hyp = {(r["model"], r["hyp_type"]): r for r in rows}
    rotation = 30.0 if len(models) > 3 else 0.0
    ref_colors = {"incorrect": "#4C72B0", "corrected": "#DD8452"}
    delta_color = {"CER Δ": "#8172B3", "WER Δ": "#8172B3"}

    fig, axes = plt.subplots(2, 4, figsize=(max(16, 3 * len(models) + 8), 7.5))
    baseline_axes = [[axes[0, 0], axes[0, 1]], [axes[1, 0], axes[1, 1]]]
    context_axes = [[axes[0, 2], axes[0, 3]], [axes[1, 2], axes[1, 3]]]

    _fig_incorrect_vs_corrected_delta_panels(
        baseline_axes,
        models,
        by_model_hyp,
        "baseline",
        rotation=rotation,
        ref_colors=ref_colors,
        delta_color=delta_color,
    )
    _fig_incorrect_vs_corrected_delta_panels(
        context_axes,
        models,
        by_model_hyp,
        "context",
        rotation=rotation,
        ref_colors=ref_colors,
        delta_color=delta_color,
    )

    axes[0, 0].set_title("baseline (answer only)")
    axes[0, 2].set_title("with context")
    add_figure_legend(fig, list(axes.flat), source_ax=axes[0, 0], title=None)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, out_dir, "fig16_context_incorrect_vs_corrected_delta", fmts)


def fig_error_word_alignment(rows: list[dict[str, Any]], out_dir: Path, fmts: list[str]) -> None:
    if not rows:
        return
    models = discover_models(rows)
    labels = [model_label(m) for m in models]
    by_model = {r["model"]: r for r in rows}
    incorrect = [to_float(by_model[m].get("incorrect_rate", "")) for m in models]
    corrected = [to_float(by_model[m].get("corrected_rate", "")) for m in models]
    other = [to_float(by_model[m].get("other_rate", "")) for m in models]
    rotation = 30.0 if len(models) > 3 else 0.0
    segment_colors = {
        "incorrect": "#C44E52",
        "corrected": "#55A868",
        "other": "#8C8C8C",
    }

    fig, ax = plt.subplots(figsize=(max(10, 1.6 * len(models) + 4), 4.5))
    grouped_bar(
        ax,
        labels,
        {"incorrect": incorrect, "corrected": corrected, "other": other},
        ylabel="rate",
        colors=segment_colors,
        ymax=1.0,
        annotate=False,
        rotation=rotation,
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=3, frameon=False)
    fig.tight_layout()
    save(fig, out_dir, "fig14_error_word_alignment", fmts)


def fig_context_error_word_alignment(rows: list[dict[str, Any]], out_dir: Path, fmts: list[str]) -> None:
    """Error-word classification rates from context inference, baseline vs context."""
    if not rows:
        return
    models = discover_models(rows)
    labels = [model_label(m) for m in models]
    by_model_hyp: dict[tuple[str, str], dict[str, Any]] = {
        (r["model"], r["hyp_type"]): r for r in rows
    }
    segment_colors = {
        "incorrect": "#C44E52",
        "corrected": "#55A868",
        "other": "#8C8C8C",
    }
    rotation = 30.0 if len(models) > 3 else 0.0

    fig, axes = plt.subplots(1, 2, figsize=(max(12, 1.6 * len(models) + 6), 4.5))
    for ax, hyp_type, title in zip(
        axes,
        ("baseline", "context"),
        ("baseline (answer only)", "with context"),
    ):
        incorrect = [
            to_float(by_model_hyp.get((m, hyp_type), {}).get("incorrect_rate", ""))
            for m in models
        ]
        corrected = [
            to_float(by_model_hyp.get((m, hyp_type), {}).get("corrected_rate", ""))
            for m in models
        ]
        other = [
            to_float(by_model_hyp.get((m, hyp_type), {}).get("other_rate", ""))
            for m in models
        ]
        grouped_bar(
            ax,
            labels,
            {"incorrect": incorrect, "corrected": corrected, "other": other},
            ylabel="rate",
            colors=segment_colors,
            ymax=1.0,
            annotate=False,
            rotation=rotation,
        )
        ax.set_title(title)

    add_figure_legend(fig, list(axes), source_ax=axes[0], title=None, ncol=3)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, out_dir, "fig15_context_error_word_alignment", fmts)


def fig_by_length(rows: list[dict[str, Any]], out_dir: Path, fmts: list[str]) -> None:
    if not rows:
        return
    colors = label_colors(discover_models(rows))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric, ml in zip(axes, ("wer", "cer"), ("WER", "CER")):
        cats, series = _series_by_model(rows, "length_bucket", LENGTH_ORDER, metric)
        grouped_bar(ax, cats, series, ylabel=ml, colors=colors, annotate=False)
        ax.set_xlabel("reference length (words)")
    add_figure_legend(fig, list(axes))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, out_dir, "fig4_by_length", fmts)


def fig_by_answer_type(rows: list[dict[str, Any]], out_dir: Path, fmts: list[str]) -> None:
    if not rows:
        return
    colors = label_colors(discover_models(rows))
    # "number" is a digit-vs-spelled-out outlier; clip WER axis and label it.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    cats, wer = _series_by_model(rows, "answer_type", [], "wer")
    _, cer = _series_by_model(rows, "answer_type", [], "cer")
    wer_max = max((v for s in wer.values() for v in s if v == v), default=1.0)
    grouped_bar(axes[0], cats, wer, ylabel="WER", colors=colors,
                ymax=1.0 if wer_max > 1.5 else None, annotate=False)
    grouped_bar(axes[1], cats, cer, ylabel="CER", colors=colors,
                ymax=1.0 if max((v for s in cer.values() for v in s if v == v), default=1.0) > 1.5 else None,
                annotate=False)
    add_figure_legend(fig, list(axes))
    for ax in axes:
        ax.set_xlabel("answer type")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, out_dir, "fig5_by_answer_type", fmts)


def fig_by_category(
    rows: list[dict[str, Any]],
    out_dir: Path,
    fmts: list[str],
    *,
    cat_key: str,
    cat_order: list[str],
    name: str,
    xlabel: str,
    label_map: dict[str, str] | None = None,
    rotation: float = 0.0,
    figsize: tuple[float, float] = (12, 4.2),
) -> None:
    """WER/CER grouped bars with models as series and ``cat_key`` on the x-axis."""
    if not rows:
        return
    colors = label_colors(discover_models(rows))
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    for ax, metric, ml in zip(axes, ("wer", "cer"), ("WER", "CER")):
        cats, series = _series_by_model(rows, cat_key, cat_order, metric)
        if label_map:
            cats = [label_map.get(c, c) for c in cats]
        wer_max = max((v for s in series.values() for v in s if v == v), default=1.0)
        grouped_bar(
            ax,
            cats,
            series,
            ylabel=ml,
            colors=colors,
            ymax=1.0 if metric == "wer" and wer_max > 1.5 else None,
            annotate=False,
            rotation=rotation,
        )
        ax.set_xlabel(xlabel)
    add_figure_legend(fig, list(axes))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, out_dir, name, fmts)


def fig_by_region(rows: list[dict[str, Any]], out_dir: Path, fmts: list[str]) -> None:
    fig_by_category(
        rows,
        out_dir,
        fmts,
        cat_key="region",
        cat_order=[],
        name="fig6_by_region",
        xlabel="region",
        rotation=35.0,
        figsize=(14, 4.5),
    )


def _rank_regions_by_wer(
    rows: list[dict[str, Any]],
) -> tuple[list[str], list[str], dict[str, dict[str, int]], dict[str, float], dict[tuple[str, str], dict[str, Any]]]:
    """Return models, regions, rank[model][region], mean_rank[region], row lookup."""
    models = discover_models(rows)
    regions = sorted({r["region"] for r in rows if r.get("region")})
    wer: dict[str, dict[str, float]] = defaultdict(dict)
    lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for r in rows:
        model = r["model"]
        region = r["region"]
        wer[model][region] = to_float(r["wer"])
        lookup[(model, region)] = r

    ranks: dict[str, dict[str, int]] = {}
    for m in models:
        ordered = sorted(regions, key=lambda reg: (wer[m].get(reg, float("inf")), reg))
        ranks[m] = {reg: i + 1 for i, reg in enumerate(ordered)}

    mean_rank = {
        reg: sum(ranks[m][reg] for m in models) / len(models)
        for reg in regions
    }
    return models, regions, ranks, mean_rank, lookup


def write_region_rankings_csv(rows: list[dict[str, Any]], out_path: Path) -> None:
    """Export per-model regional WER ranks to analysis6b_region_rankings.csv."""
    if not rows:
        return
    models, regions, ranks, _, lookup = _rank_regions_by_wer(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["region", "model", "n", "wer", "rank"])
        writer.writeheader()
        for m in models:
            for reg in regions:
                row = lookup.get((m, reg), {})
                writer.writerow(
                    {
                        "region": reg,
                        "model": m,
                        "n": row.get("n", ""),
                        "wer": row.get("wer", ""),
                        "rank": ranks[m][reg],
                    }
                )
    print(f"[write] {out_path}")


def fig_region_rank_consensus(rows: list[dict[str, Any]], out_dir: Path, fmts: list[str]) -> None:
    """Regional WER heatmap; cell color encodes per-model rank (1 = lowest WER)."""
    if not rows:
        return
    models, regions, ranks, mean_rank, lookup = _rank_regions_by_wer(rows)
    regions_sorted = sorted(regions, key=lambda r: (mean_rank[r], r))
    matrix = [[ranks[m][r] for r in regions_sorted] for m in models]
    y_labels = [model_label(m) for m in models]
    n_regions = len(regions_sorted)

    fig, ax = plt.subplots(figsize=(7, 4.5))

    cmap = plt.cm.YlOrRd
    im = ax.imshow(matrix, aspect="auto", vmin=1, vmax=n_regions, cmap=cmap)
    rank_span = max(n_regions - 1, 1)
    for i, m in enumerate(models):
        for j, region in enumerate(regions_sorted):
            wer = to_float(lookup.get((m, region), {}).get("wer", float("nan")))
            if wer != wer:
                continue
            rank = ranks[m][region]
            norm_rank = (rank - 1) / rank_span
            r, g, b, _ = cmap(norm_rank)
            luminance = 0.299 * r + 0.587 * g + 0.114 * b
            text_color = "black" if luminance > 0.55 else "white"
            ax.text(
                j,
                i,
                f"{wer * 100:.1f}",
                ha="center",
                va="center",
                fontsize=8,
                color=text_color,
            )
    ax.set_xticks(range(n_regions))
    ax.set_xticklabels(regions_sorted, rotation=35, ha="right")
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels(y_labels)
    ax.set_xlabel("region")
    fig.colorbar(im, ax=ax, label="rank (1 = lowest WER)")

    fig.tight_layout()
    save(fig, out_dir, "fig10_region_rank_consensus", fmts)


def fig_by_accent(rows: list[dict[str, Any]], out_dir: Path, fmts: list[str]) -> None:
    if not rows:
        return
    models = discover_models(rows)
    models_sorted = sort_models_by_weighted_avg(rows, models, metric="wer")
    colors = label_colors(models)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    cats, series = _series_by_model(rows, "accent", list(ACCENT_ORDER), "wer")
    series = {model_label(m): series[model_label(m)] for m in models_sorted}
    cats = [ACCENT_LABELS.get(c, c) for c in cats]
    wer_max = max((v for s in series.values() for v in s if v == v), default=1.0)
    grouped_bar(
        ax,
        cats,
        series,
        ylabel="WER",
        colors=colors,
        ymax=1.0 if wer_max > 1.5 else None,
        annotate=False,
    )
    # ax.set_xlabel("accent")
    add_figure_legend(fig, [ax], ncol=(len(models) + 1) // 2)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    save(fig, out_dir, "fig8_by_accent", fmts)


def fig_by_region_and_accent_wer(
    region_rows: list[dict[str, Any]],
    accent_rows: list[dict[str, Any]],
    out_dir: Path,
    fmts: list[str],
) -> None:
    """WER-only side-by-side: geographic region (left) and accent tier (right)."""
    if not region_rows and not accent_rows:
        return
    models = discover_models(region_rows or accent_rows)
    colors = label_colors(models)
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.5))

    if region_rows:
        cats, series = _series_by_model(region_rows, "region", [], "wer")
        wer_max = max((v for s in series.values() for v in s if v == v), default=1.0)
        grouped_bar(
            axes[0],
            cats,
            series,
            ylabel="WER",
            colors=colors,
            ymax=1.0 if wer_max > 1.5 else None,
            annotate=False,
            rotation=35.0,
        )
        axes[0].set_xlabel("")

    if accent_rows:
        cats, series = _series_by_model(accent_rows, "accent", list(ACCENT_ORDER), "wer")
        cats = [ACCENT_LABELS.get(c, c) for c in cats]
        grouped_bar(
            axes[1],
            cats,
            series,
            ylabel="WER",
            colors=colors,
            annotate=False,
        )
        axes[1].set_xlabel("")

    add_figure_legend(fig, list(axes))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, out_dir, "fig9_by_region_and_accent", fmts)


def fig_context_overall(rows: list[dict[str, Any]], out_dir: Path, fmts: list[str]) -> None:
    overall = [r for r in rows if r.get("scope") == "overall"]
    if not overall:
        return
    models = discover_models(overall)
    labels = [model_label(m) for m in models]
    by_model = {r["model"]: r for r in overall}
    wer_base = [to_float(by_model[m].get("wer_baseline", "")) for m in models]
    wer_ctx = [to_float(by_model[m].get("wer_context", "")) for m in models]
    wer_delta = [to_float(by_model[m].get("wer_delta", "")) for m in models]
    rotation = 30.0 if len(models) > 3 else 0.0

    fig, axes = plt.subplots(1, 2, figsize=(max(10, 1.5 * len(models) + 4), 4.0))
    grouped_bar(
        axes[0],
        labels,
        {"baseline": wer_base, "with context": wer_ctx},
        ylabel="WER",
        colors={"baseline": "#4C72B0", "with context": "#DD8452"},
        rotation=rotation,
    )
    grouped_bar_delta(
        axes[1],
        labels,
        {"WER Δ": wer_delta},
        ylabel="WER Δ (context − baseline)",
        colors={"WER Δ": "#8172B3"},
        rotation=rotation,
    )
    add_figure_legend(fig, list(axes), source_ax=axes[0], title=None)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, out_dir, "fig7_context_overall", fmts)


def fig_context_breakdown(
    rows: list[dict[str, Any]],
    out_dir: Path,
    fmts: list[str],
    *,
    cat_key: str,
    cat_order: list[str],
    name: str,
    xlabel: str,
    label_map: dict[str, str] | None = None,
) -> None:
    """WER delta from context concatenation, broken down by ``cat_key``."""
    if not rows:
        return
    colors = label_colors(discover_models(rows))
    cats, series = _series_by_model(rows, cat_key, cat_order, "wer_delta")
    if label_map:
        cats = [label_map.get(c, c) for c in cats]
    fig, ax = plt.subplots(figsize=(max(8, 1.2 * len(cats) + 4), 4.0))
    grouped_bar_delta(
        ax,
        cats,
        series,
        ylabel="WER Δ (context − baseline)",
        colors=colors,
        annotate=False,
    )
    ax.set_xlabel(xlabel)
    add_figure_legend(fig, [ax])
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, out_dir, name, fmts)


def fig_context_by_answer_type(rows: list[dict[str, Any]], out_dir: Path, fmts: list[str]) -> None:
    fig_context_breakdown(
        rows,
        out_dir,
        fmts,
        cat_key="answer_type",
        cat_order=ANSWER_TYPE_ORDER,
        name="fig7_context_by_answer_type",
        xlabel="answer type",
    )


def fig_context_by_accent(rows: list[dict[str, Any]], out_dir: Path, fmts: list[str]) -> None:
    fig_context_breakdown(
        rows,
        out_dir,
        fmts,
        cat_key="accent",
        cat_order=list(ACCENT_ORDER),
        name="fig7_context_by_accent",
        xlabel="accent",
        label_map=ACCENT_LABELS,
    )


def fig_context_by_correctness(rows: list[dict[str, Any]], out_dir: Path, fmts: list[str]) -> None:
    fig_context_breakdown(
        rows,
        out_dir,
        fmts,
        cat_key="baseline_correct",
        cat_order=CORRECTNESS_ORDER,
        name="fig7_context_by_correctness",
        xlabel="baseline ASR result",
        label_map={"correct": "Correct", "incorrect": "Incorrect"},
    )


def fig_context_impact_combined(
    overall_rows: list[dict[str, Any]],
    answer_type_rows: list[dict[str, Any]],
    accent_rows: list[dict[str, Any]],
    correctness_rows: list[dict[str, Any]],
    out_dir: Path,
    fmts: list[str],
) -> None:
    """Three-panel WER delta breakdown with overall included as ``all`` in answer-type panel."""
    if not any([overall_rows, answer_type_rows, accent_rows, correctness_rows]):
        return
    all_rows = answer_type_rows or accent_rows or correctness_rows
    models = discover_models(all_rows)
    colors = label_colors(models)
    delta_ylabel = "WER Δ (context − baseline)"

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    if answer_type_rows and overall_rows:
        filtered_answer_rows = [
            r for r in answer_type_rows if r.get("answer_type") != "number"
        ]
        cats1, series1 = _series_by_model(
            filtered_answer_rows, "answer_type", CONTEXT_IMPACT_ANSWER_TYPE_ORDER, "wer_delta"
        )
        by_model = {
            r["model"]: to_float(r["wer_delta"])
            for r in overall_rows
            if r.get("scope") == "overall"
        }
        cats1 = ["all"] + cats1
        series1 = {
            model_label(m): [by_model.get(m, float("nan"))] + series1[model_label(m)]
            for m in models
        }
        grouped_bar_delta(axes[0], cats1, series1, ylabel=delta_ylabel, colors=colors, annotate=False)
        axes[0].set_xlabel("Response Type")

    if accent_rows:
        cats2, series2 = _series_by_model(accent_rows, "accent", list(ACCENT_ORDER), "wer_delta")
        cats2 = [ACCENT_LABELS.get(c, c) for c in cats2]
        grouped_bar_delta(axes[1], cats2, series2, ylabel="", colors=colors, annotate=False)
        axes[1].set_xlabel("Degree of Accentedness")

    if correctness_rows:
        cats3, series3 = _series_by_model(
            correctness_rows, "baseline_correct", CORRECTNESS_ORDER, "wer_delta"
        )
        cats3 = ["Correct" if c == "correct" else "Incorrect" for c in cats3]
        grouped_bar_delta(axes[2], cats3, series3, ylabel="", colors=colors, annotate=False)
        axes[2].set_xlabel("Response Correctness")

    add_figure_legend(fig, list(axes))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, out_dir, "fig11_context_impact_combined", fmts)


_BASELINE_EPS = 1e-9


def _context_heatmap_color(wer_baseline: float, wer_delta: float) -> float:
    """Relative WER improvement (%) for heatmap coloring; positive = improvement (green)."""
    if wer_baseline > _BASELINE_EPS:
        wer_context = wer_baseline + wer_delta
        return (wer_baseline - wer_context) / wer_baseline * 100
    return -wer_delta * 100


def _context_heatmap_text_color(cmap: Any, value: float, norm: TwoSlopeNorm) -> str:
    norm_val = float(norm(value))
    r, g, b, _ = cmap(norm_val)
    luminance = 0.299 * r + 0.587 * g + 0.114 * b
    return "black" if luminance > 0.55 else "white"


def fig_context_impact_heatmap(
    overall_rows: list[dict[str, Any]],
    answer_type_rows: list[dict[str, Any]],
    accent_rows: list[dict[str, Any]],
    correctness_rows: list[dict[str, Any]],
    out_dir: Path,
    fmts: list[str],
) -> None:
    """Compact heatmap: rows = dataset subsets, columns = models, cell = baseline / context WER."""
    if not any([overall_rows, answer_type_rows, accent_rows, correctness_rows]):
        return

    row_specs: list[tuple[str, list[dict[str, Any]], str, str]] = [
        ("All", overall_rows, "scope", "overall"),
        ("Word", answer_type_rows, "answer_type", "word"),
        ("Phrase", answer_type_rows, "answer_type", "phrase"),
        ("Sentence", answer_type_rows, "answer_type", "sentence"),
        ("Correct", correctness_rows, "baseline_correct", "correct"),
        ("Incorrect", correctness_rows, "baseline_correct", "incorrect"),
        ("Native", accent_rows, "accent", "native"),
        ("Light", accent_rows, "accent", "light"),
        ("Medium", accent_rows, "accent", "medium"),
        ("Heavy", accent_rows, "accent", "heavy"),
    ]

    all_rows = overall_rows or answer_type_rows or accent_rows or correctness_rows
    models = discover_models(all_rows)
    row_labels = [label for label, _, _, _ in row_specs]

    lookup: dict[tuple[str, str], dict[str, float]] = {}
    color_values: list[float] = []
    for row_key, rows, cat_key, cat_value in row_specs:
        if not rows:
            continue
        for r in rows:
            if r.get(cat_key) != cat_value:
                continue
            model = r["model"]
            wer_baseline = to_float(r.get("wer_baseline", float("nan")))
            wer_context = to_float(r.get("wer_context", float("nan")))
            wer_delta = to_float(r.get("wer_delta", float("nan")))
            if wer_baseline != wer_baseline or wer_context != wer_context:
                continue
            lookup[(row_key, model)] = {
                "wer_baseline": wer_baseline,
                "wer_context": wer_context,
                "wer_delta": wer_delta,
            }
            if wer_delta == wer_delta:
                color_values.append(_context_heatmap_color(wer_baseline, wer_delta))

    if not lookup:
        return

    max_abs = max((abs(v) for v in color_values), default=5.0)
    max_abs = max(max_abs, 5.0)
    norm = TwoSlopeNorm(vmin=-max_abs, vcenter=0.0, vmax=max_abs)

    matrix = []
    for row_key, _, _, _ in row_specs:
        matrix.append(
            [
                _context_heatmap_color(
                    lookup[(row_key, m)]["wer_baseline"],
                    lookup[(row_key, m)]["wer_delta"],
                )
                if (row_key, m) in lookup
                else float("nan")
                for m in models
            ]
        )

    fig, ax = plt.subplots(figsize=(9, 5.5))
    cmap = CONTEXT_IMPROVEMENT_CMAP
    im = ax.imshow(matrix, aspect="auto", cmap=cmap, norm=norm)

    for i, row_key in enumerate(row_labels):
        for j, m in enumerate(models):
            cell = lookup.get((row_key, m))
            if not cell:
                continue
            baseline = cell["wer_baseline"] * 100
            context = cell["wer_context"] * 100
            color_val = matrix[i][j]
            text_color = _context_heatmap_text_color(cmap, color_val, norm)
            ax.text(
                j,
                i,
                f"{baseline:.1f} / {context:.1f}",
                ha="center",
                va="center",
                fontsize=12,
                color=text_color,
            )

    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([model_label(m) for m in models], rotation=35, ha="right", fontsize=12)
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=12)
    cbar = fig.colorbar(
        im,
        ax=ax,
        label="Relative improvement (%)",
    )
    cbar.ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.0f}%"))

    fig.tight_layout()
    save(fig, out_dir, "fig12_context_impact_heatmap", fmts)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--in-dir", type=Path, default=DEFAULT_IN_DIR, help="Directory with analysis CSVs")
    parser.add_argument("--out-dir", type=Path, default=None, help="Figure output dir (default: <in-dir>/figures)")
    parser.add_argument("--fmt", nargs="+", default=["png", "pdf"], help="Output formats")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    in_dir = args.in_dir
    out_dir = args.out_dir or in_dir / "figures"
    apply_paper_style()

    overall = read_csv(in_dir / "analysis1_overall.csv")
    fig_overall(overall, out_dir, args.fmt)
    _fig_scope(overall, "split", ["Train", "Dev", "Test"], "fig1_by_split", out_dir, args.fmt)
    _fig_scope(overall, "recording_type", ["answer", "context"], "fig1_by_recording_type", out_dir, args.fmt)

    fig_literal_vs_corrected(read_csv(in_dir / "analysis2_literal_vs_corrected.csv"), out_dir, args.fmt)
    fig_incorrect_vs_corrected_delta(
        read_csv(in_dir / "analysis2b_incorrect_vs_corrected_delta.csv"), out_dir, args.fmt
    )
    fig_context_incorrect_vs_corrected_delta(
        read_csv(in_dir / "analysis12_context_incorrect_vs_corrected_delta.csv"), out_dir, args.fmt
    )
    fig_error_word_alignment(
        read_csv(in_dir / "analysis10_error_word_alignment.csv"), out_dir, args.fmt
    )
    fig_context_error_word_alignment(
        read_csv(in_dir / "analysis11_context_error_word_alignment.csv"), out_dir, args.fmt
    )
    fig_error_word_cer(read_csv(in_dir / "analysis3_error_word_cer_summary.csv"), out_dir, args.fmt)
    fig_by_length(read_csv(in_dir / "analysis4_by_length.csv"), out_dir, args.fmt)
    fig_by_answer_type(read_csv(in_dir / "analysis5_by_answer_type.csv"), out_dir, args.fmt)
    region_rows = read_csv(in_dir / "analysis6_by_region.csv")
    fig_by_region(region_rows, out_dir, args.fmt)
    write_region_rankings_csv(region_rows, in_dir / "analysis6b_region_rankings.csv")
    fig_region_rank_consensus(region_rows, out_dir, args.fmt)
    fig_by_accent(read_csv(in_dir / "analysis8_by_accent.csv"), out_dir, args.fmt)
    fig_by_region_and_accent_wer(
        read_csv(in_dir / "analysis6_by_region.csv"),
        read_csv(in_dir / "analysis8_by_accent.csv"),
        out_dir,
        args.fmt,
    )

    fig_context_overall(read_csv(in_dir / "analysis7_context_overall.csv"), out_dir, args.fmt)
    fig_context_by_answer_type(read_csv(in_dir / "analysis7_context_by_answer_type.csv"), out_dir, args.fmt)
    fig_context_by_accent(read_csv(in_dir / "analysis7_context_by_accent.csv"), out_dir, args.fmt)
    fig_context_by_correctness(read_csv(in_dir / "analysis7_context_by_correctness.csv"), out_dir, args.fmt)
    fig_context_impact_combined(
        read_csv(in_dir / "analysis7_context_overall.csv"),
        read_csv(in_dir / "analysis7_context_by_answer_type.csv"),
        read_csv(in_dir / "analysis7_context_by_accent.csv"),
        read_csv(in_dir / "analysis7_context_by_correctness.csv"),
        out_dir,
        args.fmt,
    )
    fig_context_impact_heatmap(
        read_csv(in_dir / "analysis7_context_overall.csv"),
        read_csv(in_dir / "analysis7_context_by_answer_type.csv"),
        read_csv(in_dir / "analysis7_context_by_accent.csv"),
        read_csv(in_dir / "analysis7_context_by_correctness.csv"),
        out_dir,
        args.fmt,
    )

    print(f"\nDone. Figures in {out_dir}")


if __name__ == "__main__":
    main()
