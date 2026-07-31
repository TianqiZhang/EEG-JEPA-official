#!/usr/bin/env python3
"""Compute layer-by-layer linear CKA from cached encoder embeddings."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_MODELS = (
    "CBraMod=cbramod",
    "EEG-I-JEPA=eeg_i_jepa",
    "EEG-JEPA=eeg_jepa",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--embedding-root",
        required=True,
        help="Root containing one subdirectory per model.",
    )
    parser.add_argument(
        "--output-csv",
        required=True,
        help="Destination for the long-form CKA table.",
    )
    parser.add_argument(
        "--model",
        action="append",
        dest="models",
        metavar="LABEL=SUBDIR",
        help="Model label and embedding subdirectory; may be repeated.",
    )
    parser.add_argument(
        "--split",
        default="train",
        help="NPZ split suffix, as in <dataset>_<split>.npz.",
    )
    parser.add_argument(
        "--datasets",
        default="",
        help="Optional comma-separated dataset names; otherwise auto-discovered.",
    )
    parser.add_argument("--max-samples", type=int, default=2000)
    return parser.parse_args()


def parse_models(values: list[str] | None) -> dict[str, str]:
    parsed = {}
    for item in values or DEFAULT_MODELS:
        if "=" not in item:
            raise ValueError(f"Expected LABEL=SUBDIR, received {item!r}")
        label, subdir = item.split("=", 1)
        parsed[label.strip()] = subdir.strip()
    return parsed


def discover_datasets(
    root: Path,
    model_dirs: dict[str, str],
    split: str,
) -> list[str]:
    suffix = f"_{split}.npz"
    per_model = []
    for subdir in model_dirs.values():
        names = {
            path.name[: -len(suffix)]
            for path in (root / subdir).glob(f"*{suffix}")
        }
        per_model.append(names)
    common = set.intersection(*per_model) if per_model else set()
    if not common:
        raise FileNotFoundError(
            f"No common '*_{split}.npz' datasets under {root}"
        )
    return sorted(common)


def linear_cka(left: np.ndarray, right: np.ndarray) -> float:
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    left -= left.mean(axis=0, keepdims=True)
    right -= right.mean(axis=0, keepdims=True)
    cross = left.T @ right
    left_gram = left.T @ left
    right_gram = right.T @ right
    denominator = np.sqrt(
        np.sum(left_gram * left_gram) * np.sum(right_gram * right_gram)
    )
    return float(np.sum(cross * cross) / max(denominator, 1e-18))


def load_embeddings(path: Path, max_samples: int) -> np.ndarray:
    with np.load(path) as payload:
        embeddings = np.asarray(payload["embeddings"])
    if embeddings.ndim != 3:
        raise ValueError(
            f"{path}: expected embeddings with shape [samples, layers, dim], "
            f"received {embeddings.shape}"
        )
    if max_samples > 0 and len(embeddings) > max_samples:
        indices = np.linspace(
            0,
            len(embeddings) - 1,
            max_samples,
            dtype=int,
        )
        embeddings = embeddings[indices]
    return embeddings


def main() -> None:
    args = parse_args()
    root = Path(args.embedding_root)
    models = parse_models(args.models)
    datasets = (
        [item.strip() for item in args.datasets.split(",") if item.strip()]
        if args.datasets
        else discover_datasets(root, models, args.split)
    )

    rows = []
    expected_layers = None
    for model, subdir in models.items():
        for dataset in datasets:
            path = root / subdir / f"{dataset}_{args.split}.npz"
            embeddings = load_embeddings(path, args.max_samples)
            num_layers = embeddings.shape[1]
            if expected_layers is None:
                expected_layers = num_layers
            elif num_layers != expected_layers:
                raise ValueError(
                    f"{path}: found {num_layers} layers; expected "
                    f"{expected_layers}"
                )
            for layer_i in range(num_layers):
                for layer_j in range(num_layers):
                    rows.append(
                        {
                            "model": model,
                            "dataset": dataset,
                            "layer_i": layer_i + 1,
                            "layer_j": layer_j + 1,
                            "cka": linear_cka(
                                embeddings[:, layer_i],
                                embeddings[:, layer_j],
                            ),
                        }
                    )
            print(f"[cka] {model}: {dataset}", flush=True)

    output = Path(args.output_csv)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)
    print(f"[done] {output}", flush=True)


if __name__ == "__main__":
    main()
