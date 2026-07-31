#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch


MODELS = ("CBraMod", "EEG-I-JEPA", "EEG-JEPA")
MODEL_COLORS = {
    "CBraMod": "#2878B5",
    "EEG-I-JEPA": "#D09A29",
    "EEG-JEPA": "#D95545",
}
MODEL_MARKERS = {
    "CBraMod": "s",
    "EEG-I-JEPA": "D",
    "EEG-JEPA": "o",
}
MODEL_LABELS = {
    "CBraMod": "CBraMod (MAE)",
    "EEG-I-JEPA": "EEG-I-JEPA (control)",
    "EEG-JEPA": "EEG-JEPA (Ours)",
}
FAMILY_ORDER = ("C", "F", "T", "TF", "X", "R")
FAMILY_LABELS = {
    "C": "Complexity",
    "F": "Spectral",
    "T": "Time\nmorphology",
    "TF": "Time-\nfrequency",
    "X": "Cross-\nfrequency",
    "R": "Cross-\nchannel",
}
TIERS = (
    ("Signal statistics", ("C", "F", "T"), "#EEF4F8"),
    ("Within-signal interactions", ("TF", "X"), "#FFF5E2"),
    ("Cross-channel relations", ("R",), "#FBEDEA"),
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--output-root", required=True)
    return parser.parse_args()


def configure_plotting():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 12.5,
            "axes.labelsize": 10.5,
            "axes.titleweight": "bold",
            "axes.edgecolor": "#AEB8C0",
            "axes.linewidth": 0.8,
            "grid.color": "#E2E7EB",
            "grid.linewidth": 0.7,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def add_family_bands(ax, *, horizontal: bool):
    family_index = {family: index for index, family in enumerate(FAMILY_ORDER)}
    for _, families, color in TIERS:
        start = family_index[families[0]] - 0.5
        end = family_index[families[-1]] + 0.5
        if horizontal:
            ax.axhspan(start, end, color=color, alpha=0.72, zorder=0)
        else:
            ax.axvspan(start, end, color=color, alpha=0.72, zorder=0)


def add_tier_labels_inside_bar_panel(ax):
    family_index = {family: index for index, family in enumerate(FAMILY_ORDER)}
    for label, families, _ in TIERS:
        center = np.mean([family_index[family] for family in families])
        wrapped = {
            "Signal statistics": "Signal\nstatistics",
            "Within-signal interactions": "Within-signal\ninteractions",
            "Cross-channel relations": "Cross-channel\nrelations",
        }[label]
        ax.text(
            center,
            68.2,
            wrapped,
            ha="center",
            va="top",
            fontsize=7.8,
            fontweight="bold",
            color="#4E5D68",
            linespacing=0.9,
            zorder=5,
        )
    for boundary in (2.5, 4.5):
        ax.axvline(boundary, color="#B8C1C8", linewidth=0.9, zorder=1)


def add_tier_labels_inside_peak_panel(ax, x_position: float = 12.15):
    family_index = {family: index for index, family in enumerate(FAMILY_ORDER)}
    for label, families, _ in TIERS:
        start = family_index[families[0]]
        wrapped = {
            "Signal statistics": "Signal statistics",
            "Within-signal interactions": "Within-signal\ninteractions",
            "Cross-channel relations": "Cross-channel\nrelations",
        }[label]
        ax.text(
            x_position,
            start - 0.34,
            wrapped,
            ha="right",
            va="top",
            fontsize=7.8,
            fontweight="bold",
            color="#4E5D68",
            linespacing=0.9,
            zorder=5,
        )
    for boundary in (2.5, 4.5):
        ax.axhline(boundary, color="#B8C1C8", linewidth=0.9, zorder=1)


def family_summary(selected: pd.DataFrame):
    return (
        selected.assign(late=selected["layer"] >= 9)
        .groupby(["model", "family"])
        .agg(
            matched=("feature_id", "size"),
            median_peak_layer=("layer", "median"),
            mean_peak_layer=("layer", "mean"),
            late_rate=("late", "mean"),
        )
        .reset_index()
    )


def tier_summary(selected: pd.DataFrame):
    family_to_tier = {
        family: tier
        for tier, families, _ in TIERS
        for family in families
    }
    scoped = selected.assign(
        semantic_tier=selected["family"].map(family_to_tier),
        late=selected["layer"] >= 9,
    )
    return (
        scoped.groupby(["model", "semantic_tier"])
        .agg(
            matched=("feature_id", "size"),
            median_peak_layer=("layer", "median"),
            mean_peak_layer=("layer", "mean"),
            late_rate=("late", "mean"),
        )
        .reset_index()
    )


def draw_peak_panel(ax, summary: pd.DataFrame, matched_count: int):
    add_family_bands(ax, horizontal=True)
    y = np.arange(len(FAMILY_ORDER))
    values_by_model = {}
    for model in MODELS:
        model_rows = summary[summary["model"] == model].set_index("family")
        values = np.asarray(
            [model_rows.loc[family, "median_peak_layer"] for family in FAMILY_ORDER],
            dtype=float,
        )
        values_by_model[model] = values
        ax.plot(
            values,
            y,
            color=MODEL_COLORS[model],
            linewidth=2.15,
            alpha=0.72,
            zorder=2,
        )

    marker_order = ("EEG-JEPA", "EEG-I-JEPA", "CBraMod")
    for model in marker_order:
        values = values_by_model[model]
        filled = model == "EEG-JEPA"
        ax.scatter(
            values,
            y,
            s=82 if filled else 92,
            marker=MODEL_MARKERS[model],
            facecolor=MODEL_COLORS[model] if filled else "none",
            edgecolor="white" if filled else MODEL_COLORS[model],
            linewidth=1.0 if filled else 2.0,
            label=model,
            zorder=3 if filled else 4,
        )

    add_tier_labels_inside_peak_panel(ax)
    ax.set_yticks(y)
    ax.set_yticklabels([FAMILY_LABELS[family] for family in FAMILY_ORDER])
    ax.set_ylim(-0.5, len(FAMILY_ORDER) - 0.5)
    ax.invert_yaxis()
    ax.set_xlim(0.5, 12.5)
    ax.set_xticks(range(1, 13))
    ax.set_xlabel("Validation-selected peak layer")
    ax.set_title("(a) Depth ordering of matched descriptors")
    ax.text(
        0.015,
        0.985,
        f"{matched_count} shared task-descriptor pairs",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.3,
        color="#607080",
    )
    ax.grid(axis="y", visible=False)
    handles, labels = ax.get_legend_handles_labels()
    order = [labels.index(model) for model in MODELS]
    ax.legend(
        [handles[index] for index in order],
        [labels[index] for index in order],
        loc="upper right",
        bbox_to_anchor=(0.995, 0.93),
        fontsize=8.5,
    )


def draw_late_panel(ax, summary: pd.DataFrame):
    add_family_bands(ax, horizontal=False)
    x = np.arange(len(FAMILY_ORDER))
    width = 0.24
    for model_index, model in enumerate(MODELS):
        model_rows = summary[summary["model"] == model].set_index("family")
        values = np.asarray(
            [100 * model_rows.loc[family, "late_rate"] for family in FAMILY_ORDER],
            dtype=float,
        )
        bars = ax.bar(
            x + (model_index - 1) * width,
            values,
            width,
            color=MODEL_COLORS[model],
            label=model,
            zorder=2,
        )
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 1.0,
                f"{value:.0f}%",
                ha="center",
                va="bottom",
                fontsize=7.0,
                color="#202428",
            )

    add_tier_labels_inside_bar_panel(ax)
    ax.set_xticks(x)
    ax.set_xticklabels([FAMILY_LABELS[family] for family in FAMILY_ORDER])
    for label in ax.get_xticklabels():
        label.set_rotation(12)
        label.set_rotation_mode("anchor")
        label.set_ha("right")
    ax.set_xlim(-0.55, len(FAMILY_ORDER) - 0.45)
    ax.set_ylim(0, 70)
    ax.set_ylabel("Descriptors peaking in L9-L12 (%)")
    ax.set_title("(b) Late-depth enrichment")
    ax.grid(axis="x", visible=False)


def draw_late_panel_single_column(ax, summary: pd.DataFrame):
    add_family_bands(ax, horizontal=True)
    y = np.arange(len(FAMILY_ORDER))
    height = 0.23
    for model_index, model in enumerate(MODELS):
        model_rows = summary[summary["model"] == model].set_index("family")
        values = np.asarray(
            [100 * model_rows.loc[family, "late_rate"] for family in FAMILY_ORDER],
            dtype=float,
        )
        bars = ax.barh(
            y + (model_index - 1) * height,
            values,
            height,
            color=MODEL_COLORS[model],
            label=model,
            zorder=2,
        )
        for bar, value in zip(bars, values):
            ax.text(
                value + 0.8,
                bar.get_y() + bar.get_height() / 2,
                f"{value:.0f}%",
                ha="left",
                va="center",
                fontsize=6.5,
                color="#202428",
            )

    ax.set_yticks(y)
    ax.set_yticklabels([FAMILY_LABELS[family] for family in FAMILY_ORDER])
    ax.set_ylim(-0.5, len(FAMILY_ORDER) - 0.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 70)
    ax.set_xticks(np.arange(0, 71, 10))
    ax.set_xlabel("Descriptors peaking in L9-L12 (%)")
    ax.set_title("(b) Late-depth enrichment")
    ax.grid(axis="y", visible=False)


def save_single_column_figure(
    summary: pd.DataFrame,
    output_root: Path,
    matched_count: int,
):
    plt.rcParams.update(
        {
            "font.size": 8.3,
            "axes.titlesize": 9.6,
            "axes.labelsize": 8.5,
        }
    )
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(3.45, 6.35),
        gridspec_kw={"height_ratios": [1.0, 1.0], "hspace": 0.34},
    )
    draw_peak_panel(axes[0], summary, matched_count)
    axes[0].set_title("(a) Descriptor peak depth")
    for tier_label in axes[0].texts[:3]:
        tier_label.set_visible(False)
    axes[0].texts[-1].set_fontsize(6.7)
    legend = axes[0].get_legend()
    if legend is not None:
        legend.set_bbox_to_anchor((0.995, 0.96))
        for text in legend.get_texts():
            text.set_fontsize(6.7)

    draw_late_panel_single_column(axes[1], summary)
    fig.subplots_adjust(left=0.25, right=0.985, top=0.965, bottom=0.07)

    stem = "concept_hierarchy_three_models_matched_semantic_tiers_single_column"
    for suffix in ("png", "pdf"):
        fig.savefig(
            output_root / f"{stem}.{suffix}",
            dpi=360 if suffix == "png" else None,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(fig)


def draw_peak_panel_single_row(ax, summary: pd.DataFrame):
    add_family_bands(ax, horizontal=True)
    y = np.arange(len(FAMILY_ORDER))
    values_by_model = {}
    for model in MODELS:
        model_rows = summary[summary["model"] == model].set_index("family")
        values = np.asarray(
            [model_rows.loc[family, "median_peak_layer"] for family in FAMILY_ORDER],
            dtype=float,
        )
        values_by_model[model] = values
        ax.plot(
            values,
            y,
            color=MODEL_COLORS[model],
            linewidth=1.25,
            alpha=0.76,
            zorder=2,
        )

    for model in ("EEG-JEPA", "EEG-I-JEPA", "CBraMod"):
        values = values_by_model[model]
        filled = model == "EEG-JEPA"
        ax.scatter(
            values,
            y,
            s=24 if filled else 30,
            marker=MODEL_MARKERS[model],
            facecolor=MODEL_COLORS[model] if filled else "none",
            edgecolor="white" if filled else MODEL_COLORS[model],
            linewidth=0.65 if filled else 1.2,
            label=MODEL_LABELS[model],
            zorder=3 if filled else 4,
        )

    for boundary in (2.5, 4.5):
        ax.axhline(boundary, color="#B8C1C8", linewidth=0.65, zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels(
        (
            "Complexity",
            "Spectral",
            "Time\nmorphology",
            "Time-\nfrequency",
            "Cross-\nfrequency",
            "Cross-\nchannel",
        )
    )
    for label in ax.get_yticklabels():
        label.set_rotation(24)
        label.set_rotation_mode("anchor")
        label.set_ha("right")
        label.set_va("center")
        label.set_linespacing(0.84)
    ax.set_ylim(-0.5, len(FAMILY_ORDER) - 0.5)
    ax.invert_yaxis()
    ax.set_xlim(0.5, 12.5)
    ax.set_xticks((1, 4, 8, 12))
    ax.set_xlabel("Peak layer")
    ax.set_title("(a) Descriptor depth")
    ax.grid(axis="y", visible=False)


def draw_late_panel_single_row(ax, summary: pd.DataFrame):
    add_family_bands(ax, horizontal=True)
    y = np.arange(len(FAMILY_ORDER))
    height = 0.23
    for model_index, model in enumerate(MODELS):
        model_rows = summary[summary["model"] == model].set_index("family")
        values = np.asarray(
            [100 * model_rows.loc[family, "late_rate"] for family in FAMILY_ORDER],
            dtype=float,
        )
        bars = ax.barh(
            y + (model_index - 1) * height,
            values,
            height,
            color=MODEL_COLORS[model],
            zorder=2,
        )
        for bar, value in zip(bars, values):
            ax.text(
                value + 0.7,
                bar.get_y() + bar.get_height() / 2,
                f"{value:.0f}",
                ha="left",
                va="center",
                fontsize=4.8,
                color="#202428",
            )

    for boundary in (2.5, 4.5):
        ax.axhline(boundary, color="#B8C1C8", linewidth=0.65, zorder=1)
    ax.set_ylim(-0.5, len(FAMILY_ORDER) - 0.5)
    ax.invert_yaxis()
    ax.tick_params(axis="y", which="both", left=False, labelleft=False)
    ax.set_xlim(0, 63)
    ax.set_xticks((0, 30, 60))
    ax.set_xlabel("Peak in L9-L12 (%)")
    ax.set_title("(b) Late-depth enrichment")
    ax.grid(axis="y", visible=False)


def save_single_column_row_figure(
    summary: pd.DataFrame,
    output_root: Path,
):
    plt.rcParams.update(
        {
            "font.size": 6.2,
            "axes.titlesize": 6.5,
            "axes.labelsize": 6.3,
            "xtick.labelsize": 5.8,
            "ytick.labelsize": 5.8,
        }
    )
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(3.45, 2.6),
        sharey=True,
        gridspec_kw={"width_ratios": [1.08, 1.0], "wspace": 0.08},
    )
    draw_peak_panel_single_row(axes[0], summary)
    draw_late_panel_single_row(axes[1], summary)
    handles, labels = axes[0].get_legend_handles_labels()
    order = [labels.index(MODEL_LABELS[model]) for model in MODELS]
    fig.legend(
        [handles[index] for index in order],
        [labels[index] for index in order],
        loc="upper left",
        bbox_to_anchor=(0.18, 0.915, 0.75, 0.05),
        mode="expand",
        ncol=3,
        fontsize=4.55,
        handletextpad=0.25,
        columnspacing=0.48,
        borderaxespad=0,
    )
    tier_labels = {
        "Signal statistics": "Signal\nstatistics",
        "Within-signal interactions": "Within-signal\ninteractions",
        "Cross-channel relations": "Cross-channel\nrelations",
    }
    tier_handles = [
        Patch(
            facecolor=color,
            edgecolor="#B8C1C8",
            linewidth=0.45,
            label=tier_labels[label],
        )
        for label, _, color in TIERS
    ]
    fig.legend(
        handles=tier_handles,
        loc="upper left",
        bbox_to_anchor=(0.18, 0.855, 0.75, 0.05),
        mode="expand",
        ncol=3,
        fontsize=4.45,
        handlelength=1.75,
        handleheight=1.75,
        handletextpad=0.34,
        columnspacing=0.62,
        borderaxespad=0,
    )
    fig.subplots_adjust(left=0.17, right=0.997, top=0.755, bottom=0.17)

    stem = "concept_hierarchy_three_models_matched_semantic_tiers_single_column_row"
    for suffix in ("png", "pdf"):
        fig.savefig(
            output_root / f"{stem}.{suffix}",
            dpi=400 if suffix == "png" else None,
            bbox_inches="tight",
            pad_inches=0.015,
            facecolor="white",
        )
    plt.close(fig)


def main():
    args = parse_args()
    input_csv = Path(args.input_csv)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    selected = pd.read_csv(input_csv)
    observed_models = set(selected["model"])
    missing_models = set(MODELS) - observed_models
    if missing_models:
        raise RuntimeError(f"Missing models: {sorted(missing_models)}")

    shared_counts = selected.groupby(["dataset", "feature_id"])["model"].nunique()
    matched_count = int((shared_counts == len(MODELS)).sum())
    summary = family_summary(selected)
    tiers = tier_summary(selected)
    summary.to_csv(
        output_root / "family_peak_summary_three_models_matched_semantic_tiers.csv",
        index=False,
    )
    tiers.to_csv(
        output_root / "semantic_tier_summary_three_models_matched.csv",
        index=False,
    )

    configure_plotting()
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(11.4, 5.15),
        gridspec_kw={"width_ratios": [1.06, 1.0], "wspace": 0.24},
    )
    draw_peak_panel(axes[0], summary, matched_count)
    draw_late_panel(axes[1], summary)
    fig.subplots_adjust(left=0.145, right=0.995, top=0.86, bottom=0.16)

    stem = "concept_hierarchy_three_models_matched_semantic_tiers"
    for suffix in ("png", "pdf"):
        fig.savefig(
            output_root / f"{stem}.{suffix}",
            dpi=320 if suffix == "png" else None,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(fig)
    save_single_column_figure(summary, output_root, matched_count)
    save_single_column_row_figure(summary, output_root)
    print(summary.to_string(index=False))
    print()
    print(tiers.to_string(index=False))
    print(f"[done] {output_root / stem}")


if __name__ == "__main__":
    main()
