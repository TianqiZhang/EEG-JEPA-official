#!/usr/bin/env python3
"""Plot three layerwise CKA matrices and cumulative representation change."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import Normalize


MODEL_ORDER = ("EEG-JEPA", "CBraMod", "EEG-I-JEPA")
MODEL_COLORS = {
    "CBraMod": "#2878B5",
    "EEG-I-JEPA": "#D09A29",
    "EEG-JEPA": "#D95545",
}
MODEL_LABELS = {
    "CBraMod": "CBraMod (MAE)",
    "EEG-I-JEPA": "EEG-I-JEPA (control)",
    "EEG-JEPA": "EEG-JEPA (Ours)",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--stem", default="layerwise_cka_three_models")
    parser.add_argument("--cka-vmin", type=float, default=0.4)
    return parser.parse_args()


def configure_plotting() -> None:
    sns.set_theme(style="whitegrid")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 13,
            "axes.labelsize": 10,
            "axes.titleweight": "bold",
            "axes.edgecolor": "#B7C1C9",
            "grid.color": "#E5EAEE",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def validate_table(table: pd.DataFrame) -> None:
    required = {"model", "dataset", "layer_i", "layer_j", "cka"}
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    missing_models = set(MODEL_ORDER) - set(table["model"])
    if missing_models:
        raise ValueError(f"Missing models: {sorted(missing_models)}")


def mean_matrix(table: pd.DataFrame, model: str) -> np.ndarray:
    matrix = (
        table[table["model"] == model]
        .groupby(["layer_i", "layer_j"])["cka"]
        .mean()
        .unstack()
        .sort_index()
        .sort_index(axis=1)
        .to_numpy()
    )
    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"{model}: non-square CKA matrix {matrix.shape}")
    return matrix


def build_trajectories(table: pd.DataFrame) -> pd.DataFrame:
    first_layer = int(table["layer_i"].min())
    subset = table[table["layer_i"] == first_layer].copy()
    subset["distance"] = 1.0 - subset["cka"]
    return subset.rename(columns={"layer_j": "layer"})[
        ["model", "dataset", "layer", "distance"]
    ]


def main() -> None:
    args = parse_args()
    table = pd.read_csv(args.input_csv)
    validate_table(table)
    configure_plotting()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    trajectories = build_trajectories(table)

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(7.8, 8.2),
        gridspec_kw={"hspace": 0.34, "wspace": 0.07},
    )
    fig.subplots_adjust(left=0.065, right=0.94, bottom=0.055, top=0.91)
    matrix_axes = (axes[0, 0], axes[0, 1], axes[1, 0])
    norm = Normalize(vmin=args.cka_vmin, vmax=1.0)

    summary_rows = []
    for index, (axis, model) in enumerate(zip(matrix_axes, MODEL_ORDER)):
        matrix = mean_matrix(table, model)
        sns.heatmap(
            matrix,
            ax=axis,
            cmap="mako",
            norm=norm,
            square=True,
            cbar=False,
            xticklabels=False,
            yticklabels=False,
        )
        num_layers = matrix.shape[0]
        shown = sorted({1, min(4, num_layers), min(8, num_layers), num_layers})
        positions = np.asarray(shown, dtype=float) - 0.5
        axis.set_xticks(positions)
        axis.set_xticklabels([str(item) for item in shown])
        axis.set_yticks(positions)
        axis.set_yticklabels([str(item) for item in shown])
        axis.tick_params(axis="both", labelsize=11, pad=2)
        if index == 1:
            axis.tick_params(axis="y", left=False, labelleft=False)

        endpoint = float(matrix[0, -1])
        adjacent = float(np.diag(matrix, k=1).mean())
        summary_rows.append(
            {
                "model": model,
                "first_to_last_layer_cka": endpoint,
                "mean_adjacent_layer_cka": adjacent,
            }
        )
        axis.text(
            0.5,
            1.125,
            MODEL_LABELS[model],
            transform=axis.transAxes,
            ha="center",
            va="bottom",
            color=MODEL_COLORS[model],
            fontsize=14,
            fontweight="bold",
        )
        axis.text(
            0.5,
            1.015,
            (
                f"First-to-last layer CKA: {endpoint:.2f}\n"
                f"Mean adjacent-layer CKA: {adjacent:.3f}"
            ),
            transform=axis.transAxes,
            ha="center",
            va="bottom",
            color=MODEL_COLORS[model],
            fontsize=8.5,
            fontweight="bold",
            linespacing=1.1,
        )
        axis.set_xlabel("" if index < 2 else "Layer", fontsize=11)
        axis.set_ylabel("Layer" if index in (0, 2) else "", fontsize=11)
        axis.set_anchor("E" if index in (0, 2) else "W")

    right_position = matrix_axes[1].get_position()
    matrix_axes[1].set_position(
        [
            right_position.x0 + 0.025,
            right_position.y0,
            right_position.width,
            right_position.height,
        ]
    )
    right_position = matrix_axes[1].get_position()
    colorbar_axis = fig.add_axes(
        [
            right_position.x1 + 0.012,
            right_position.y0 + 0.12 * right_position.height,
            0.015,
            0.70 * right_position.height,
        ]
    )
    colorbar = fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap="mako"),
        cax=colorbar_axis,
    )
    colorbar.ax.set_title("Linear\nCKA", fontsize=9, pad=6, loc="left")
    colorbar.ax.tick_params(labelsize=9)

    trajectory_axis = axes[1, 1]
    position = trajectory_axis.get_position()
    left = position.x0 + 0.055
    trajectory_axis.set_position(
        [left, position.y0, 0.985 - left, position.height]
    )
    for model in MODEL_ORDER:
        pivot = trajectories[trajectories["model"] == model].pivot(
            index="dataset",
            columns="layer",
            values="distance",
        )
        mean = pivot.mean(axis=0)
        std = pivot.std(axis=0)
        layers = mean.index.to_numpy()
        trajectory_axis.plot(
            layers,
            mean,
            marker="o",
            markersize=4.2,
            linewidth=2.2,
            color=MODEL_COLORS[model],
            label=MODEL_LABELS[model],
        )
        trajectory_axis.fill_between(
            layers,
            np.maximum(0, mean.to_numpy() - std.to_numpy()),
            mean.to_numpy() + std.to_numpy(),
            color=MODEL_COLORS[model],
            alpha=0.12,
            linewidth=0,
        )

    max_layer = int(trajectories["layer"].max())
    trajectory_axis.set_xticks(
        sorted({1, min(4, max_layer), min(8, max_layer), max_layer})
    )
    trajectory_axis.set_xlim(1, max_layer)
    trajectory_axis.set_ylim(bottom=0)
    trajectory_axis.set_xlabel("Layer")
    trajectory_axis.set_ylabel("1 - CKA(L1, Lk)")
    trajectory_axis.set_title("Cumulative representation change")
    trajectory_axis.legend(loc="upper left", frameon=False, fontsize=7.5)
    trajectory_axis.grid(axis="y", alpha=0.55)

    for suffix in ("png", "pdf"):
        fig.savefig(
            output_dir / f"{args.stem}.{suffix}",
            dpi=320 if suffix == "png" else None,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(fig)
    pd.DataFrame(summary_rows).to_csv(
        output_dir / f"{args.stem}_summary.csv",
        index=False,
    )
    print(f"[done] {output_dir / args.stem}", flush=True)


if __name__ == "__main__":
    main()
