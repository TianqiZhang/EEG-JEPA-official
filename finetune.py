#!/usr/bin/env python3
"""CBraMod-protocol full-parameter fine-tuning for EEG-JEPA encoders."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import pickle
import random
import sys
import time
from pathlib import Path
from typing import Any

import lmdb
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.eeg_jepa import EEGJEPAEncoder


SETTING = "cbramod_protocol_full_finetuning"

DATASET_REGISTRY: dict[str, dict[str, Any]] = {
    "TUAB": {"task": "binary", "num_classes": 2, "slug": "tuab"},
    "TUEV": {"task": "multiclass", "num_classes": 6, "slug": "tuev"},
    "ISRUC": {"task": "multiclass", "num_classes": 5, "slug": "isruc"},
    "BCI-2a": {"task": "multiclass", "num_classes": 4, "slug": "bciciv2a"},
    "BCI20-3": {"task": "multiclass", "num_classes": 5, "slug": "bcic2020_3"},
    "CHB-MIT": {"task": "binary", "num_classes": 2, "slug": "chbmit"},
    "FACED": {"task": "multiclass", "num_classes": 9, "slug": "faced"},
    "MAT": {"task": "binary", "num_classes": 2, "slug": "mental_arithmetic"},
    "Mumtaz": {"task": "binary", "num_classes": 2, "slug": "mumtaz2016"},
    "SEED-VIG": {"task": "binary", "num_classes": 2, "slug": "seedvig"},
    "SEED-V": {"task": "multiclass", "num_classes": 5, "slug": "seedv"},
    "PhysioMI": {"task": "multiclass", "num_classes": 4, "slug": "physionet_mi"},
}

DATASET_ALIASES = {
    "BCIC-IV-2a": "BCI-2a",
    "BCIC2020-3": "BCI20-3",
    "MentalArithmetic": "MAT",
    "Mumtaz2016": "Mumtaz",
    "PhysioNet-MI": "PhysioMI",
}

PAPER_DATASETS = (
    "TUAB",
    "TUEV",
    "PhysioMI",
    "BCI-2a",
    "FACED",
    "ISRUC",
    "Mumtaz",
    "MAT",
    "BCI20-3",
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_hidden_dims(value: str) -> list[int]:
    text = str(value).strip()
    if text.lower() in {"", "none", "linear", "0"}:
        return []
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def checkpoint_state_dict(payload):
    if not isinstance(payload, dict):
        return payload
    for key in ("state_dict", "context_encoder", "encoder", "model"):
        state = payload.get(key)
        if isinstance(state, dict):
            nested = state.get("state_dict")
            return nested if isinstance(nested, dict) else state
    return payload


def checkpoint_params(payload) -> dict[str, Any]:
    if not isinstance(payload, dict):
        return {}
    params = payload.get("params")
    return params if isinstance(params, dict) else payload


def checkpoint_meta(payload, name: str, default):
    params = checkpoint_params(payload)
    if name in params and params[name] not in (None, ""):
        return params[name]
    if isinstance(payload, dict) and name in payload and payload[name] not in (None, ""):
        return payload[name]
    return default


def parse_target_depths(payload) -> tuple[int, ...]:
    params = checkpoint_params(payload)
    raw_depths = params.get("target_depths") if isinstance(params, dict) else None
    if raw_depths not in (None, ""):
        if isinstance(raw_depths, (list, tuple)):
            return tuple(int(x) for x in raw_depths)
        return tuple(int(x) for x in str(raw_depths).split(",") if str(x).strip())
    raw = params.get("extract_layers", "2,5,8") if isinstance(params, dict) else "2,5,8"
    if isinstance(raw, (list, tuple)):
        return tuple(int(x) + 1 for x in raw)
    return tuple(int(x) + 1 for x in str(raw).split(",") if str(x).strip())


def is_anylayout_state(payload) -> bool:
    state = checkpoint_state_dict(payload)
    if not isinstance(state, dict):
        return False
    return any(str(key).startswith("channel_embedding.") for key in state.keys())


def strip_module_prefix(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    if not state:
        return state
    if all(str(key).startswith("module.") for key in state.keys()):
        return {str(key)[7:]: value for key, value in state.items()}
    return state


def load_encoder_trainable(checkpoint: str, dropout: float, device: torch.device):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if is_anylayout_state(payload):
        raise RuntimeError("This LMDB finetune runner currently expects the fixed-layout CBraMod encoder.")
    state = strip_module_prefix(checkpoint_state_dict(payload))
    in_dim = int(checkpoint_meta(payload, "in_dim", 200))
    d_model = int(checkpoint_meta(payload, "d_model", 200))
    dim_feedforward = int(checkpoint_meta(payload, "dim_feedforward", 800))
    seq_len = int(checkpoint_meta(payload, "seq_len", 30))
    n_layer = int(checkpoint_meta(payload, "n_layer", 12))
    nhead = int(checkpoint_meta(payload, "nhead", 8))
    target_depths = parse_target_depths(payload)
    encoder = EEGJEPAEncoder(
        in_dim=in_dim,
        out_dim=in_dim,
        d_model=d_model,
        dim_feedforward=dim_feedforward,
        seq_len=seq_len,
        n_layer=n_layer,
        nhead=nhead,
        dropout=float(dropout),
        target_depths=target_depths,
    )
    encoder.load_state_dict(state, strict=True)
    encoder.to(device)
    for param in encoder.parameters():
        param.requires_grad = True
    return encoder, {
        "kind": "fixed",
        "d_model": d_model,
        "seq_len": seq_len,
        "n_layer": n_layer,
        "nhead": nhead,
        "target_depths": list(target_depths),
    }


class LMDBSplitDataset(Dataset):
    def __init__(self, data_dir: str, split: str, input_scale_divisor: float):
        self.data_dir = str(data_dir)
        self.split = str(split)
        self.input_scale_divisor = float(input_scale_divisor)
        self._env = None
        env = lmdb.open(self.data_dir, readonly=True, lock=False, readahead=True, meminit=False, max_readers=2048)
        try:
            with env.begin(write=False) as txn:
                keys_blob = txn.get(b"__keys__")
                if keys_blob is None:
                    raise RuntimeError(f"{self.data_dir} does not contain __keys__")
                self.keys = pickle.loads(keys_blob)[self.split]
        finally:
            env.close()

    def __len__(self) -> int:
        return len(self.keys)

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_env"] = None
        return state

    def env(self):
        if self._env is None:
            self._env = lmdb.open(self.data_dir, readonly=True, lock=False, readahead=True, meminit=False, max_readers=2048)
        return self._env

    def __getitem__(self, idx: int):
        key = self.keys[idx]
        key_b = key if isinstance(key, bytes) else str(key).encode()
        with self.env().begin(write=False) as txn:
            blob = txn.get(key_b)
        if blob is None:
            raise KeyError(key)
        pair = pickle.loads(blob)
        sample = pair.get("sample", pair.get("data"))
        if sample is None:
            raise KeyError(f"{key} has neither sample nor data")
        x = np.asarray(sample, dtype=np.float32)
        if x.ndim == 2:
            x = x[:, None, :]
        y = int(pair["label"])
        return torch.from_numpy(x / self.input_scale_divisor), torch.tensor(y, dtype=torch.long)


def read_labels(data_dir: str, split: str) -> np.ndarray:
    env = lmdb.open(str(data_dir), readonly=True, lock=False, readahead=True, meminit=False, max_readers=2048)
    labels = []
    try:
        with env.begin(write=False) as txn:
            keys = pickle.loads(txn.get(b"__keys__"))[split]
            for key in keys:
                key_b = key if isinstance(key, bytes) else str(key).encode()
                pair = pickle.loads(txn.get(key_b))
                labels.append(int(pair["label"]))
    finally:
        env.close()
    return np.asarray(labels, dtype=np.int64)


def class_weights(labels, num_classes: int, mode: str) -> np.ndarray:
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=num_classes).astype(np.float64)
    if mode == "none":
        weights = np.ones_like(counts)
    elif mode == "sqrt":
        weights = np.sqrt(counts.sum() / np.maximum(counts, 1.0))
    elif mode == "inverse":
        weights = counts.sum() / np.maximum(counts, 1.0)
    else:
        raise ValueError(mode)
    return (weights / np.maximum(weights.mean(), 1e-12)).astype(np.float32)


def sample_weights(labels, num_classes: int, mode: str):
    if mode == "none":
        return None
    weights = class_weights(labels, num_classes, mode)
    return weights[np.asarray(labels, dtype=np.int64)].astype(np.float64)


def softmax_np(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


def metrics_for(num_classes: int, y, logits) -> dict[str, Any]:
    y = np.asarray(y, dtype=np.int64)
    logits = np.asarray(logits, dtype=np.float64)
    pred = logits.argmax(axis=1)
    ba = float(balanced_accuracy_score(y, pred))
    result: dict[str, Any] = {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": ba,
        "balanced_acc": ba,
        "acc": float(accuracy_score(y, pred)),
        "confusion_matrix": confusion_matrix(y, pred).tolist(),
    }
    if num_classes == 2:
        prob = softmax_np(logits)[:, 1]
        result["f1"] = float(f1_score(y, pred))
        try:
            result["roc_auc"] = float(roc_auc_score(y, prob))
            result["auroc"] = result["roc_auc"]
        except ValueError:
            result["roc_auc"] = result["auroc"] = float("nan")
        try:
            result["pr_auc"] = float(average_precision_score(y, prob))
            result["auc_pr"] = result["pr_auc"]
        except ValueError:
            result["pr_auc"] = result["auc_pr"] = float("nan")
    else:
        result["kappa"] = float(cohen_kappa_score(y, pred))
        result["cohen_kappa"] = result["kappa"]
        result["weighted_f1"] = float(f1_score(y, pred, average="weighted"))
        result["f1"] = result["weighted_f1"]
        result["macro_f1"] = float(f1_score(y, pred, average="macro"))
    return result


class AdditiveAttentionPool(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, gated: bool = False):
        super().__init__()
        self.gated = bool(gated)
        self.value = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.Tanh())
        if self.gated:
            self.gate = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.Sigmoid())
        self.score = nn.Sequential(nn.Dropout(float(dropout)), nn.Linear(d_model, 1))

    def forward(self, tokens: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        hidden = self.value(tokens)
        if self.gated:
            hidden = hidden * self.gate(tokens)
        scores = self.score(hidden).squeeze(-1)
        scores = scores.masked_fill(~valid_mask, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=1).unsqueeze(-1).to(dtype=tokens.dtype)
        return (weights * tokens).sum(dim=1)


class QueryAttentionPool(nn.Module):
    def __init__(self, d_model: int, num_queries: int = 4, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(int(num_queries), int(d_model)) * 0.02)
        self.norm = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=int(d_model),
            num_heads=int(num_heads),
            dropout=float(dropout),
            batch_first=True,
        )

    def forward(self, tokens: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        batch = int(tokens.shape[0])
        query = self.queries.unsqueeze(0).expand(batch, -1, -1)
        normed = self.norm(tokens)
        pooled, _ = self.attn(query, normed, normed, key_padding_mask=~valid_mask, need_weights=False)
        return pooled.reshape(batch, -1)


class AttentiveStatsPool(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.pool = AdditiveAttentionPool(d_model, dropout=dropout, gated=True)

    def forward(self, tokens: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        pooled = self.pool(tokens, valid_mask)
        scores = torch.sum(tokens * pooled.unsqueeze(1), dim=-1) / math.sqrt(tokens.shape[-1])
        scores = scores.masked_fill(~valid_mask, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=1).unsqueeze(-1).to(dtype=tokens.dtype)
        mean = (weights * tokens).sum(dim=1)
        var = (weights * (tokens - mean.unsqueeze(1)).square()).sum(dim=1)
        std = torch.sqrt(var.clamp_min(1e-6))
        return torch.cat([mean, std], dim=-1)


def masked_mean_std_max(tokens: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    weights = valid_mask.to(dtype=tokens.dtype)
    denom = weights.sum(dim=1, keepdim=True).clamp_min(1.0)
    mean = (tokens * weights.unsqueeze(-1)).sum(dim=1) / denom
    var = ((tokens - mean.unsqueeze(1)).square() * weights.unsqueeze(-1)).sum(dim=1) / denom
    std = torch.sqrt(var.clamp_min(1e-6))
    masked = tokens.masked_fill(~valid_mask.unsqueeze(-1), torch.finfo(tokens.dtype).min)
    maxv = masked.max(dim=1).values
    maxv = torch.where(torch.isfinite(maxv), maxv, torch.zeros_like(maxv))
    return torch.cat([mean, std, maxv], dim=-1)


class TokenStatsPool(nn.Module):
    def forward(self, tokens: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        return masked_mean_std_max(tokens, valid_mask)


class QueryAttentionMLPPool(nn.Module):
    def __init__(self, d_model: int, num_queries: int = 4, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.query_pool = QueryAttentionPool(d_model, num_queries=num_queries, num_heads=num_heads, dropout=dropout)
        self.stats_pool = TokenStatsPool()

    def forward(self, tokens: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.query_pool(tokens, valid_mask), self.stats_pool(tokens, valid_mask)], dim=-1)


class FactorizedAttentionPool(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, include_stats: bool = False):
        super().__init__()
        self.channel_pool = AdditiveAttentionPool(d_model, dropout=dropout, gated=True)
        self.time_pool = AdditiveAttentionPool(d_model, dropout=dropout, gated=True)
        self.global_pool = AdditiveAttentionPool(d_model, dropout=dropout, gated=True)
        self.include_stats = bool(include_stats)

    def forward(self, tokens: torch.Tensor, valid_mask: torch.Tensor, grid_shape: tuple[int, int] | None = None) -> torch.Tensor:
        if grid_shape is None:
            base = self.global_pool(tokens, valid_mask)
            if self.include_stats:
                return torch.cat([base, masked_mean_std_max(tokens, valid_mask)], dim=-1)
            return base
        channels, windows = int(grid_shape[0]), int(grid_shape[1])
        if channels * windows != int(tokens.shape[1]):
            base = self.global_pool(tokens, valid_mask)
            if self.include_stats:
                return torch.cat([base, masked_mean_std_max(tokens, valid_mask)], dim=-1)
            return base
        batch, _, dim = tokens.shape
        grid = tokens.reshape(batch, channels, windows, dim)
        mask_grid = valid_mask.reshape(batch, channels, windows)

        chan_tokens = []
        chan_masks = []
        for channel_idx in range(channels):
            m = mask_grid[:, channel_idx, :]
            chan_tokens.append(self.time_pool(grid[:, channel_idx, :, :], m))
            chan_masks.append(m.any(dim=1))
        channel_summary = torch.stack(chan_tokens, dim=1)
        channel_mask = torch.stack(chan_masks, dim=1)

        time_tokens = []
        time_masks = []
        for window_idx in range(windows):
            m = mask_grid[:, :, window_idx]
            time_tokens.append(self.channel_pool(grid[:, :, window_idx, :], m))
            time_masks.append(m.any(dim=1))
        time_summary = torch.stack(time_tokens, dim=1)
        time_mask = torch.stack(time_masks, dim=1)

        channel_pooled = self.channel_pool(channel_summary, channel_mask)
        time_pooled = self.time_pool(time_summary, time_mask)
        global_pooled = self.global_pool(tokens, valid_mask)
        pieces = [global_pooled, channel_pooled, time_pooled]
        if self.include_stats:
            pieces.append(masked_mean_std_max(tokens, valid_mask))
        return torch.cat(pieces, dim=-1)


class ClassQueryAttentionHead(nn.Module):
    def __init__(self, d_model: int, num_classes: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.class_queries = nn.Parameter(torch.randn(int(num_classes), int(d_model)) * 0.02)
        self.norm = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=int(d_model),
            num_heads=int(num_heads),
            dropout=float(dropout),
            batch_first=True,
        )
        self.score = nn.Sequential(nn.LayerNorm(d_model), nn.Dropout(float(dropout)), nn.Linear(d_model, 1))

    def forward(self, tokens: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        batch = int(tokens.shape[0])
        query = self.class_queries.unsqueeze(0).expand(batch, -1, -1)
        normed = self.norm(tokens)
        class_tokens, _ = self.attn(query, normed, normed, key_padding_mask=~valid_mask, need_weights=False)
        return self.score(class_tokens).squeeze(-1)


class AttentionClassifier(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_classes: int,
        head: str,
        hidden_dims: list[int],
        dropout: float,
        attn_queries: int,
        attn_heads: int,
    ):
        super().__init__()
        self.head = str(head)
        self.direct_logits = False
        if head == "mean_pool":
            self.pooler = None
            pooled_dim = d_model
        elif head == "attn_pool":
            self.pooler = AdditiveAttentionPool(d_model, dropout=dropout, gated=False)
            pooled_dim = d_model
        elif head == "gated_attn_pool":
            self.pooler = AdditiveAttentionPool(d_model, dropout=dropout, gated=True)
            pooled_dim = d_model
        elif head == "attn_stats_pool":
            self.pooler = AttentiveStatsPool(d_model, dropout=dropout)
            pooled_dim = 2 * d_model
        elif head == "query_attn_pool":
            self.pooler = QueryAttentionPool(d_model, num_queries=attn_queries, num_heads=attn_heads, dropout=dropout)
            pooled_dim = d_model * int(attn_queries)
        elif head == "all_patch_mlp":
            self.pooler = TokenStatsPool()
            pooled_dim = 3 * d_model
        elif head == "query_attn_mlp":
            self.pooler = QueryAttentionMLPPool(d_model, num_queries=attn_queries, num_heads=attn_heads, dropout=dropout)
            pooled_dim = d_model * int(attn_queries) + 3 * d_model
        elif head == "factorized_attn_pool":
            self.pooler = FactorizedAttentionPool(d_model, dropout=dropout, include_stats=False)
            pooled_dim = 3 * d_model
        elif head == "factorized_attn_mlp":
            self.pooler = FactorizedAttentionPool(d_model, dropout=dropout, include_stats=True)
            pooled_dim = 6 * d_model
        elif head == "class_query_attn":
            self.pooler = ClassQueryAttentionHead(d_model, num_classes, num_heads=attn_heads, dropout=dropout)
            pooled_dim = num_classes
            self.direct_logits = True
        else:
            raise ValueError(f"unknown head={head}")

        if self.direct_logits:
            self.classifier = nn.Identity()
        else:
            layers: list[nn.Module] = [nn.LayerNorm(pooled_dim)]
            dim = int(pooled_dim)
            for hidden in hidden_dims:
                layers.extend([nn.Linear(dim, int(hidden)), nn.ELU(), nn.Dropout(float(dropout))])
                dim = int(hidden)
            layers.append(nn.Linear(dim, int(num_classes)))
            self.classifier = nn.Sequential(*layers)

    def forward(self, tokens: torch.Tensor, valid_mask: torch.Tensor, grid_shape: tuple[int, int] | None = None) -> torch.Tensor:
        if self.pooler is None:
            weights = valid_mask.to(dtype=tokens.dtype)
            pooled = (tokens * weights.unsqueeze(-1)).sum(dim=1) / weights.sum(dim=1, keepdim=True).clamp_min(1.0)
        elif isinstance(self.pooler, FactorizedAttentionPool):
            pooled = self.pooler(tokens, valid_mask, grid_shape)
        else:
            pooled = self.pooler(tokens, valid_mask)
        return self.classifier(pooled)


class FullFinetuneModel(nn.Module):
    def __init__(
        self,
        checkpoint: str,
        num_classes: int,
        head: str,
        hidden_dims: list[int],
        dropout: float,
        encoder_dropout: float,
        attn_queries: int,
        attn_heads: int,
        device: torch.device,
    ):
        super().__init__()
        self.encoder, self.encoder_meta = load_encoder_trainable(checkpoint, encoder_dropout, device)
        self.head = AttentionClassifier(
            d_model=int(self.encoder_meta["d_model"]),
            num_classes=int(num_classes),
            head=head,
            hidden_dims=hidden_dims,
            dropout=dropout,
            attn_queries=attn_queries,
            attn_heads=attn_heads,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        levels = self.encoder(x.float(), mask=None)
        tokens = levels[-1]
        valid_mask = torch.ones(tokens.shape[:2], dtype=torch.bool, device=tokens.device)
        grid_shape = (int(x.shape[1]), int(x.shape[2])) if x.ndim >= 4 else None
        return self.head(tokens, valid_mask, grid_shape)


def make_loaders(args, train_labels, num_classes: int, device: torch.device):
    train_set = LMDBSplitDataset(args.datasets_dir, "train", args.input_scale_divisor)
    val_set = LMDBSplitDataset(args.datasets_dir, "val", args.input_scale_divisor)
    test_set = LMDBSplitDataset(args.datasets_dir, "test", args.input_scale_divisor)
    sampler = None
    sample_w = sample_weights(train_labels, num_classes, args.sampler_mode)
    if sample_w is not None:
        num_samples = len(sample_w)
        if args.epoch_sample_ratio > 0:
            num_samples = max(args.batch_size, int(round(len(sample_w) * args.epoch_sample_ratio)))
        sampler = WeightedRandomSampler(
            torch.as_tensor(sample_w, dtype=torch.double),
            num_samples=int(num_samples),
            replacement=True,
            generator=torch.Generator().manual_seed(args.seed),
        )
    common = {
        "num_workers": int(args.num_workers),
        "pin_memory": device.type == "cuda",
        "persistent_workers": int(args.num_workers) > 0,
    }
    if int(args.num_workers) > 0:
        common["prefetch_factor"] = int(args.prefetch_factor)
    train_loader = DataLoader(
        train_set,
        batch_size=int(args.batch_size),
        shuffle=sampler is None,
        sampler=sampler,
        drop_last=False,
        generator=torch.Generator().manual_seed(args.seed),
        **common,
    )
    eval_loaders = {
        "val": DataLoader(val_set, batch_size=int(args.eval_batch_size), shuffle=False, drop_last=False, **common),
        "test": DataLoader(test_set, batch_size=int(args.eval_batch_size), shuffle=False, drop_last=False, **common),
    }
    return train_loader, eval_loaders, {"train": len(train_set), "val": len(val_set), "test": len(test_set)}


@torch.inference_mode()
def predict(model, loader, device: torch.device, amp: bool, max_batches: int = 0):
    model.eval()
    logits = []
    labels = []
    for batch_idx, (x, y) in enumerate(loader, start=1):
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp and device.type == "cuda"):
            out = model(x)
        logits.append(out.detach().cpu().float().numpy())
        labels.append(y.numpy())
        if max_batches > 0 and batch_idx >= int(max_batches):
            break
    return np.concatenate(labels), np.concatenate(logits)


def train_one(args) -> dict[str, Any]:
    seed_everything(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    done = output_dir / "metrics.json"
    if done.exists() and not args.force:
        print(f"[train/{args.downstream_dataset}] exists {done}", flush=True)
        return json.loads(done.read_text())

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    info = DATASET_REGISTRY[args.downstream_dataset]
    num_classes = int(info["num_classes"])
    train_labels = read_labels(args.datasets_dir, "train")
    train_loader, eval_loaders, sample_counts = make_loaders(args, train_labels, num_classes, device)
    print(
        f"[data/{args.downstream_dataset}] train={sample_counts['train']} val={sample_counts['val']} "
        f"test={sample_counts['test']} classes={num_classes} head={args.head}",
        flush=True,
    )

    model = FullFinetuneModel(
        checkpoint=args.checkpoint,
        num_classes=num_classes,
        head=args.head,
        hidden_dims=parse_hidden_dims(args.hidden_dims),
        dropout=args.dropout,
        encoder_dropout=args.encoder_dropout,
        attn_queries=args.attn_queries,
        attn_heads=args.attn_heads,
        device=device,
    ).to(device)
    weights = torch.tensor(class_weights(train_labels, num_classes, args.class_weight_mode), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=float(args.label_smoothing))
    encoder_params = [p for p in model.encoder.parameters() if p.requires_grad]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("encoder.")]
    optimizer = torch.optim.AdamW(
        [
            {"params": encoder_params, "lr": float(args.encoder_lr)},
            {"params": head_params, "lr": float(args.head_lr)},
        ],
        weight_decay=float(args.weight_decay),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(args.epochs), eta_min=float(args.min_lr))
    scaler = torch.cuda.amp.GradScaler(enabled=bool(args.amp) and device.type == "cuda")
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[train/{args.downstream_dataset}] device={device} trainable={trainable:,}", flush=True)

    best = -float("inf")
    best_epoch = 0
    best_state = None
    stale = 0
    history = []
    amp = bool(args.amp)
    for epoch in range(1, int(args.epochs) + 1):
        model.train()
        losses = []
        started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        stepped = False
        for step, (x, y) in enumerate(train_loader, start=1):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp and device.type == "cuda"):
                logits = model(x)
                loss = criterion(logits, y) / max(1, int(args.grad_accum_steps))
            scaler.scale(loss).backward()
            if step % int(args.grad_accum_steps) == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.max_grad_norm))
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                stepped = True
            losses.append(float(loss.detach().cpu()) * max(1, int(args.grad_accum_steps)))
            if args.max_steps_per_epoch > 0 and step >= int(args.max_steps_per_epoch):
                break
            if args.train_log_steps > 0 and (step == 1 or step % int(args.train_log_steps) == 0):
                print(
                    f"[train/{args.downstream_dataset}] epoch={epoch}/{args.epochs} step={step}/{len(train_loader)} "
                    f"loss={np.mean(losses):.5f} elapsed={time.perf_counter() - started:.1f}s",
                    flush=True,
                )
        if len(losses) and (step % int(args.grad_accum_steps) != 0 or not stepped):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.max_grad_norm))
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
        scheduler.step()

        val_y, val_logits = predict(model, eval_loaders["val"], device, amp, args.max_eval_batches)
        val_metrics = metrics_for(num_classes, val_y, val_logits)
        score = float(val_metrics["balanced_accuracy"])
        history.append(
            {
                "epoch": epoch,
                "loss": float(np.mean(losses)) if losses else float("nan"),
                "val": val_metrics,
                "val_balanced_accuracy": score,
                "elapsed": time.perf_counter() - started,
                "encoder_lr": optimizer.param_groups[0]["lr"],
                "head_lr": optimizer.param_groups[1]["lr"],
            }
        )
        if score > best:
            best = score
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if args.save_best:
                torch.save(best_state, output_dir / "best_model.pt")
            stale = 0
        else:
            stale += 1
        if epoch == 1 or epoch % int(args.log_every) == 0 or stale == 0:
            print(
                f"[train/{args.downstream_dataset}] epoch={epoch}/{args.epochs} loss={np.mean(losses):.5f} "
                f"val_ba={score:.5f} best={best:.5f}@{best_epoch} elapsed={history[-1]['elapsed']:.1f}s",
                flush=True,
            )
        (output_dir / "history.json").write_text(json.dumps(history, indent=2))
        if args.early_patience > 0 and stale >= int(args.early_patience):
            print(f"[train/{args.downstream_dataset}] early stop epoch={epoch}", flush=True)
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    val_y, val_logits = predict(model, eval_loaders["val"], device, amp, args.max_eval_batches)
    test_y, test_logits = predict(model, eval_loaders["test"], device, amp, args.max_eval_batches)
    result = {
        "setting": SETTING,
        "dataset": args.downstream_dataset,
        "slug": info["slug"],
        "datasets_dir": args.datasets_dir,
        "checkpoint": args.checkpoint,
        "seed": int(args.seed),
        "head": args.head,
        "hidden_dims": parse_hidden_dims(args.hidden_dims),
        "dropout": float(args.dropout),
        "encoder_dropout": float(args.encoder_dropout),
        "encoder_lr": float(args.encoder_lr),
        "head_lr": float(args.head_lr),
        "weight_decay": float(args.weight_decay),
        "label_smoothing": float(args.label_smoothing),
        "sampler_mode": args.sampler_mode,
        "class_weight_mode": args.class_weight_mode,
        "batch_size": int(args.batch_size),
        "max_steps_per_epoch": int(args.max_steps_per_epoch),
        "max_eval_batches": int(args.max_eval_batches),
        "epochs": int(args.epochs),
        "best_epoch": int(best_epoch),
        "best_val_balanced_accuracy": float(best),
        "num_classes": num_classes,
        "task": info["task"],
        "num_samples": sample_counts,
        "class_counts": {
            split: np.bincount(read_labels(args.datasets_dir, split), minlength=num_classes).astype(int).tolist()
            for split in ("train", "val", "test")
        },
        "val": metrics_for(num_classes, val_y, val_logits),
        "test": metrics_for(num_classes, test_y, test_logits),
    }
    done.write_text(json.dumps(result, indent=2) + "\n")
    print(f"[train/{args.downstream_dataset}] done test_ba={result['test']['balanced_accuracy']:.6f}", flush=True)
    return result


def metric_value(row: dict[str, Any], split: str, key: str):
    value = row.get(split, {}).get(key, "")
    if value == "" or value is None:
        return ""
    try:
        value = float(value)
    except Exception:
        return ""
    return value if math.isfinite(value) else ""


def aggregate(args) -> None:
    root = Path(args.aggregate_root or args.output_dir)
    rows = []
    for path in root.glob("*/grid_*/metrics.json"):
        try:
            data = json.loads(path.read_text())
            data["_grid"] = path.parent.name
            rows.append(data)
        except Exception as exc:
            print(f"[aggregate] skip {path}: {exc}", flush=True)
    root.mkdir(parents=True, exist_ok=True)
    fields = [
        "dataset", "grid", "head", "encoder_lr", "head_lr", "dropout", "hidden_dims",
        "best_epoch", "best_val_balanced_accuracy", "test_balanced_accuracy",
        "test_accuracy", "test_auroc", "test_auc_pr", "test_f1", "test_cohen_kappa", "test_macro_f1",
    ]
    all_path = root / "all_grid_metrics.tsv"
    with all_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, delimiter="\t", fieldnames=fields)
        writer.writeheader()
        for row in sorted(rows, key=lambda r: (r.get("dataset", ""), r.get("_grid", ""))):
            writer.writerow({
                "dataset": row.get("dataset", ""),
                "grid": row.get("_grid", ""),
                "head": row.get("head", ""),
                "encoder_lr": row.get("encoder_lr", ""),
                "head_lr": row.get("head_lr", ""),
                "dropout": row.get("dropout", ""),
                "hidden_dims": ",".join(str(x) for x in row.get("hidden_dims", [])),
                "best_epoch": row.get("best_epoch", ""),
                "best_val_balanced_accuracy": row.get("best_val_balanced_accuracy", ""),
                "test_balanced_accuracy": metric_value(row, "test", "balanced_accuracy"),
                "test_accuracy": metric_value(row, "test", "accuracy"),
                "test_auroc": metric_value(row, "test", "auroc"),
                "test_auc_pr": metric_value(row, "test", "auc_pr"),
                "test_f1": metric_value(row, "test", "f1"),
                "test_cohen_kappa": metric_value(row, "test", "cohen_kappa"),
                "test_macro_f1": metric_value(row, "test", "macro_f1"),
            })
    best_rows = []
    by_dataset: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_dataset.setdefault(str(row.get("dataset")), []).append(row)
    for dataset, items in by_dataset.items():
        best_rows.append(max(items, key=lambda r: float(r.get("best_val_balanced_accuracy", -1e9))))
    best_path = root / "best_by_dataset.tsv"
    with best_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, delimiter="\t", fieldnames=fields)
        writer.writeheader()
        for row in sorted(best_rows, key=lambda r: r.get("dataset", "")):
            writer.writerow({
                "dataset": row.get("dataset", ""),
                "grid": row.get("_grid", ""),
                "head": row.get("head", ""),
                "encoder_lr": row.get("encoder_lr", ""),
                "head_lr": row.get("head_lr", ""),
                "dropout": row.get("dropout", ""),
                "hidden_dims": ",".join(str(x) for x in row.get("hidden_dims", [])),
                "best_epoch": row.get("best_epoch", ""),
                "best_val_balanced_accuracy": row.get("best_val_balanced_accuracy", ""),
                "test_balanced_accuracy": metric_value(row, "test", "balanced_accuracy"),
                "test_accuracy": metric_value(row, "test", "accuracy"),
                "test_auroc": metric_value(row, "test", "auroc"),
                "test_auc_pr": metric_value(row, "test", "auc_pr"),
                "test_f1": metric_value(row, "test", "f1"),
                "test_cohen_kappa": metric_value(row, "test", "cohen_kappa"),
                "test_macro_f1": metric_value(row, "test", "macro_f1"),
            })
    vals = [metric_value(row, "test", "balanced_accuracy") for row in best_rows]
    vals = [float(v) for v in vals if v != ""]
    summary = {
        "setting": SETTING,
        "n_metrics": len(rows),
        "n_best_datasets": len(best_rows),
        "macro_test_balanced_accuracy": (sum(vals) / len(vals)) if vals else "",
        "best_by_dataset": [
            {
                "dataset": row.get("dataset", ""),
                "grid": row.get("_grid", ""),
                "test_balanced_accuracy": metric_value(row, "test", "balanced_accuracy"),
            }
            for row in sorted(best_rows, key=lambda r: r.get("dataset", ""))
        ],
    }
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[aggregate] rows={len(rows)} summary={root / 'summary.json'}", flush=True)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--datasets_dir", default="")
    parser.add_argument(
        "--downstream_dataset",
        default="",
        metavar="{" + ",".join(PAPER_DATASETS) + "}",
    )
    parser.add_argument("--output_dir", default="")
    parser.add_argument(
        "--head",
        default="gated_attn_pool",
        choices=[
            "mean_pool",
            "attn_pool",
            "gated_attn_pool",
            "attn_stats_pool",
            "query_attn_pool",
            "all_patch_mlp",
            "query_attn_mlp",
            "factorized_attn_pool",
            "factorized_attn_mlp",
            "class_query_attn",
        ],
    )
    parser.add_argument("--hidden_dims", default="128")
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--encoder_dropout", type=float, default=0.1)
    parser.add_argument("--attn_queries", type=int, default=4)
    parser.add_argument("--attn_heads", type=int, default=4)
    parser.add_argument("--input_scale_divisor", type=float, default=100.0)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--eval_batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--prefetch_factor", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=28)
    parser.add_argument("--early_patience", type=int, default=7)
    parser.add_argument("--max_steps_per_epoch", type=int, default=700)
    parser.add_argument("--max_eval_batches", type=int, default=0)
    parser.add_argument("--epoch_sample_ratio", type=float, default=1.0)
    parser.add_argument("--encoder_lr", type=float, default=3e-5)
    parser.add_argument("--head_lr", type=float, default=1e-3)
    parser.add_argument("--min_lr", type=float, default=1e-6)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--label_smoothing", type=float, default=0.05)
    parser.add_argument("--class_weight_mode", default="sqrt", choices=["none", "sqrt", "inverse"])
    parser.add_argument("--sampler_mode", default="none", choices=["none", "sqrt", "inverse"])
    parser.add_argument("--grad_accum_steps", type=int, default=1)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save_best", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--train_log_steps", type=int, default=100)
    parser.add_argument("--log_every", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--aggregate_only", action="store_true")
    parser.add_argument("--aggregate_root", default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.aggregate_only:
        aggregate(args)
        return
    args.downstream_dataset = DATASET_ALIASES.get(
        args.downstream_dataset,
        args.downstream_dataset,
    )
    if args.downstream_dataset not in DATASET_REGISTRY:
        accepted = ", ".join(PAPER_DATASETS)
        raise SystemExit(f"Unknown --downstream_dataset; paper tasks are: {accepted}")
    if not args.checkpoint or not args.downstream_dataset or not args.datasets_dir or not args.output_dir:
        raise SystemExit("--checkpoint, --downstream_dataset, --datasets_dir, and --output_dir are required unless --aggregate_only")
    train_one(args)


if __name__ == "__main__":
    main()
