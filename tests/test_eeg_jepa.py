import os
import pickle
import tempfile

import lmdb
import numpy as np
import torch

from datasets.pretraining_dataset import PretrainingDataset
from masks.nmet import NMETTargetSupportCollator
from models.eeg_jepa import compute_structured_latent_loss
from preprocessing.preprocess_tuh_eeg_lmdb import normalize_channel_name


def test_normalize_channel_name():
    assert normalize_channel_name('EEG FP1-REF') == 'FP1'
    assert normalize_channel_name('EEG FZ-LE') == 'FZ'
    assert normalize_channel_name('EEG T7-REF') == 'T3'


def test_lmdb_dataset_returns_valid_grid():
    with tempfile.TemporaryDirectory() as tmp:
        env = lmdb.open(tmp, map_size=1024 ** 3)
        sample = {
            'x': np.zeros((19, 30, 200), dtype=np.float32),
            'valid_grid': np.ones((19, 30), dtype=bool),
            'record_id': 'r0',
        }
        with env.begin(write=True) as txn:
            txn.put(b'k0', pickle.dumps(sample))
            txn.put(b'__keys__', pickle.dumps(['k0']))
        env.close()

        dataset = PretrainingDataset(tmp)
        x, valid = dataset[0]
        assert tuple(x.shape) == (19, 30, 200)
        assert tuple(valid.shape) == (19, 30)
        assert valid.dtype == torch.bool
        dataset.close()


def test_collator_excludes_invalid_tokens():
    valid = torch.ones(19, 30, dtype=torch.bool)
    valid[0] = False
    batch = [(torch.randn(19, 30, 200), valid) for _ in range(4)]
    collator = NMETTargetSupportCollator(
        ch_num=19,
        patch_num=30,
        min_keep_enc=20,
        min_keep_pred=20,
    )
    x, masks_enc, masks_pred, valid_grid = collator(batch)

    flat_valid = valid_grid.view(4, -1)
    ctx_ok = torch.gather(flat_valid, 1, masks_enc[0]).all()
    tgt_ok = torch.gather(flat_valid, 1, masks_pred[0]).all()
    assert tuple(x.shape) == (4, 19, 30, 200)
    assert bool(ctx_ok)
    assert bool(tgt_ok)


def test_nmet_target_ratio_is_budgeted():
    valid = torch.ones(19, 30, dtype=torch.bool)
    batch = [(torch.randn(19, 30, 200), valid) for _ in range(8)]
    collator = NMETTargetSupportCollator(
        ch_num=19,
        patch_num=30,
        target_support='nmet',
        target_mask_ratio=(0.40, 0.55),
        pred_mask_scale=(0.06, 0.18),
        aspect_ratio=(0.15, 0.80),
        temporal_mask_scale=(0.25, 0.60),
        temporal_channel_scale=(0.45, 0.90),
        channel_mask_scale=(0.10, 0.35),
        channel_time_scale=(0.60, 1.00),
        nmet_base_primitive_probs=(0.50, 0.25, 0.25),
        topo_pair_prob=0.10,
        npred=10,
    )
    _, masks_enc, masks_pred, valid_grid = collator(batch)

    total_valid = valid_grid.view(8, -1).sum(dim=1).float()
    ratios = masks_pred[0].shape[1] / total_valid
    assert float(ratios.min()) >= 0.35
    assert float(ratios.max()) <= 0.55
    assert masks_enc[0].shape[1] + masks_pred[0].shape[1] <= 19 * 30


def test_nmet_can_mask_complete_channels():
    valid = torch.ones(19, 30, dtype=torch.bool)
    batch = [(torch.randn(19, 30, 200), valid) for _ in range(8)]
    collator = NMETTargetSupportCollator(
        ch_num=19,
        patch_num=30,
        target_support='nmet',
        target_mask_ratio=(0.40, 0.55),
        pred_mask_scale=(0.02, 0.05),
        temporal_mask_scale=(0.05, 0.10),
        temporal_channel_scale=(0.10, 0.20),
        channel_mask_scale=(0.05, 0.10),
        channel_time_scale=(0.10, 0.20),
        nmet_base_primitive_probs=(1.0, 0.0, 0.0),
        topo_pair_prob=0.0,
        full_channel_prob=1.0,
        full_channel_scale=(0.05, 0.16),
        full_topo_pair_prob=0.0,
        npred=10,
    )
    _, _, masks_pred, _ = collator(batch)
    pred_mask = torch.zeros(8, 19 * 30, dtype=torch.bool)
    pred_mask.scatter_(1, masks_pred[0], True)
    pred_mask = pred_mask.view(8, 19, 30)
    full_channels = pred_mask.all(dim=2).sum(dim=1)
    assert bool((full_channels >= 1).all())


def test_structured_latent_loss_ignores_invalid_tokens():
    ctx_pred = [torch.ones(2, 3, 4)]
    tgt_pred = [torch.ones(2, 2, 4)]
    ctx_tgt = [torch.zeros(2, 3, 4)]
    tgt_tgt = [torch.zeros(2, 2, 4)]
    ctx_indices = torch.tensor([[0, 1, 2], [0, 1, 2]])
    tgt_indices = torch.tensor([[3, 4], [3, 4]])
    ctx_valid = torch.tensor([[1, 1, 0], [1, 0, 0]], dtype=torch.bool)
    tgt_valid = torch.tensor([[1, 0], [1, 0]], dtype=torch.bool)

    loss, l_pred, l_ctx, stats = compute_structured_latent_loss(
        ctx_pred,
        tgt_pred,
        ctx_tgt,
        tgt_tgt,
        ctx_indices,
        tgt_indices,
        patch_num=5,
        lambda_ctx=0.5,
        ctx_valid_mask=ctx_valid,
        tgt_valid_mask=tgt_valid,
        return_stats=True,
    )
    assert torch.isfinite(loss)
    assert l_pred > 0
    assert l_ctx > 0
    assert stats['ctx_valid_tokens'] == 3
    assert stats['tgt_valid_tokens'] == 2
    assert len(stats['l_pred_layers']) == 1
    assert len(stats['l_ctx_layers']) == 1
    assert 'l_var' in stats
    assert 'l_cov' in stats


def test_structured_latent_loss_can_add_vcreg():
    torch.manual_seed(0)
    ctx_pred = [torch.randn(2, 6, 4)]
    tgt_pred = [torch.randn(2, 5, 4)]
    ctx_tgt = [torch.zeros(2, 6, 4)]
    tgt_tgt = [torch.zeros(2, 5, 4)]
    ctx_indices = torch.tensor([[0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 5]])
    tgt_indices = torch.tensor([[6, 7, 8, 9, 10], [6, 7, 8, 9, 10]])
    ctx_valid = torch.ones(2, 6, dtype=torch.bool)
    tgt_valid = torch.ones(2, 5, dtype=torch.bool)

    loss, _, _, stats = compute_structured_latent_loss(
        ctx_pred,
        tgt_pred,
        ctx_tgt,
        tgt_tgt,
        ctx_indices,
        tgt_indices,
        patch_num=11,
        lambda_ctx=0.5,
        ctx_valid_mask=ctx_valid,
        tgt_valid_mask=tgt_valid,
        lambda_var=1e-3,
        lambda_cov=1e-4,
        vcreg_sample_size=8,
        return_stats=True,
    )
    assert torch.isfinite(loss)
    assert stats['l_var'] >= 0
    assert stats['l_cov'] >= 0
    assert stats['l_reg'] >= 0
    assert len(stats['l_var_layers']) == 1
    assert len(stats['l_cov_layers']) == 1
