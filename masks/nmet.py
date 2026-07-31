"""N-MET target-support sampling for the electrode-time token lattice.

N-MET expands to Neurotopology-Aware Multi-scale Electrode-Temporal Masking.
It composes six primitives: temporal stripe, channel stripe, local block,
topological-pair stripe, full channel, and full topological pair. ``block`` and
``eeg_mixed`` are retained as control strategies.
"""

import math
import torch
from torch.utils.data import default_collate


class NMETTargetSupportCollator:
    """
    在 DataLoader 的 collate_fn 中生成 I-JEPA 风格的块掩码。

    调用方式:
        collator = NMETTargetSupportCollator(...)
        loader = DataLoader(dataset, batch_size=B, collate_fn=collator)
        for x, masks_enc, masks_pred in loader:
            # x:          (B, ch, patch_num, patch_size)
            # masks_enc:  [(B, N_ctx)] 上下文位置索引列表
            # masks_pred: [(B, N_tgt)] 目标位置索引列表
            ...

    参数说明:
        ch_num         通道数（EEG 电极数），默认 19
        patch_num      每通道的时间片段数，默认 30
        pred_mask_scale 每个目标块占全部 token 数的比例范围，(min, max)
        aspect_ratio   目标块的长宽比（ch/t）范围，(min, max)
        npred          每个样本采样的目标块数量
        min_keep_enc   批内截断后最少保留的上下文 token 数
        min_keep_pred  批内截断后最少保留的目标 token 数
    """

    def __init__(
        self,
        ch_num: int = 19,
        patch_num: int = 30,
        pred_mask_scale: tuple = (0.15, 0.25),
        aspect_ratio: tuple = (0.5, 2.0),
        npred: int = 4,
        min_keep_enc: int = 20,
        min_keep_pred: int = 20,
        target_support: str = 'nmet',
        mask_mode: str = None,
        target_mask_ratio: tuple = None,
        temporal_mask_scale: tuple = (0.10, 0.30),
        temporal_channel_scale: tuple = (0.60, 1.00),
        channel_mask_scale: tuple = (0.08, 0.25),
        channel_time_scale: tuple = (0.35, 1.00),
        mask_mode_probs: tuple = (0.60, 0.30, 0.10),
        nmet_base_primitive_probs: tuple = None,
        topo_pair_prob: float = 0.0,
        topo_pair_time_scale: tuple = (0.50, 1.00),
        full_channel_prob: float = 0.0,
        full_channel_scale: tuple = (0.05, 0.16),
        full_topo_pair_prob: float = 0.0,
        full_topo_pair_scale: tuple = (0.05, 0.20),
    ):
        self.ch_num    = ch_num
        self.patch_num = patch_num
        self.N         = ch_num * patch_num   # 总 token 数，e.g. 19*30=570
        self.pred_mask_scale = pred_mask_scale
        self.aspect_ratio    = aspect_ratio
        self.npred           = npred
        self.min_keep_enc    = min_keep_enc
        self.min_keep_pred   = min_keep_pred
        # ``mask_mode`` is the historical argument retained for compatibility.
        selected_support = mask_mode if mask_mode is not None else target_support
        support_aliases = {
            'nmet': 'nmet',
            'eeg_jepa21': 'nmet',
            'random_block': 'block',
            'block': 'block',
            'eeg_mixed': 'eeg_mixed',
        }
        if selected_support not in support_aliases:
            raise ValueError(f'Unknown target support: {selected_support}')
        self.target_support = support_aliases[selected_support]
        self.mask_mode = self.target_support
        self.target_mask_ratio = target_mask_ratio
        self.temporal_mask_scale = temporal_mask_scale
        self.temporal_channel_scale = temporal_channel_scale
        self.channel_mask_scale = channel_mask_scale
        self.channel_time_scale = channel_time_scale
        primitive_probs = (
            mask_mode_probs
            if nmet_base_primitive_probs is None
            else nmet_base_primitive_probs
        )
        self.nmet_base_primitive_probs = self._normalize_mode_probs(primitive_probs)
        self.mask_mode_probs = self.nmet_base_primitive_probs
        self.topo_pair_prob = max(0.0, min(float(topo_pair_prob), 1.0))
        self.topo_pair_time_scale = topo_pair_time_scale
        self.full_channel_prob = max(0.0, min(float(full_channel_prob), 1.0))
        self.full_channel_scale = full_channel_scale
        self.full_topo_pair_prob = max(0.0, min(float(full_topo_pair_prob), 1.0))
        self.full_topo_pair_scale = full_topo_pair_scale

        if self.target_mask_ratio is not None:
            min_r, max_r = self.target_mask_ratio
            if not (0.0 < min_r <= max_r < 1.0):
                raise ValueError('target_mask_ratio must satisfy 0 < min <= max < 1')

    # ── 私有方法 ──────────────────────────────────────────────────────────────

    def _sample_block_size(self) -> tuple:
        """随机采样一个块的尺寸 (h, w)，h 为通道方向，w 为时间方向。"""
        min_s, max_s = self.pred_mask_scale
        scale = min_s + torch.rand(1).item() * (max_s - min_s)
        total_tokens = int(self.N * scale)

        min_ar, max_ar = self.aspect_ratio
        ar = min_ar + torch.rand(1).item() * (max_ar - min_ar)

        h = max(1, min(int(round(math.sqrt(total_tokens * ar))),      self.ch_num - 1))
        w = max(1, min(int(round(math.sqrt(total_tokens / ar))),  self.patch_num - 1))
        return h, w

    @staticmethod
    def _normalize_mode_probs(probs: tuple) -> torch.Tensor:
        probs = torch.tensor(probs, dtype=torch.float)
        if probs.numel() != 3:
            raise ValueError(
                'nmet_base_primitive_probs must contain temporal, local, and channel probabilities'
            )
        if probs.sum() <= 0:
            raise ValueError('nmet_base_primitive_probs must sum to a positive value')
        return probs / probs.sum()

    @staticmethod
    def _sample_span(total: int, scale_range: tuple, allow_full: bool = True) -> int:
        min_s, max_s = scale_range
        scale = min_s + torch.rand(1).item() * (max_s - min_s)
        max_value = total if allow_full else max(1, total - 1)
        return max(1, min(int(round(total * scale)), max_value))

    def _sample_block_flat_indices(self, h: int, w: int) -> torch.Tensor:
        """随机放置一个 h×w 的块，返回其展平索引（行优先）。"""
        top  = torch.randint(0, max(1, self.ch_num    - h + 1), (1,)).item()
        left = torch.randint(0, max(1, self.patch_num - w + 1), (1,)).item()
        # 防止越界
        top  = min(int(top),  self.ch_num    - h)
        left = min(int(left), self.patch_num - w)

        mask_2d = torch.zeros(self.ch_num, self.patch_num, dtype=torch.bool)
        mask_2d[top:top + h, left:left + w] = True
        return mask_2d.reshape(-1).nonzero(as_tuple=False).squeeze(1)  # (K,)

    def _sample_rows_time_indices(self, rows: torch.Tensor, w: int) -> torch.Tensor:
        """Return flattened indices for an arbitrary channel set over a time span."""
        rows = rows.long().unique()
        w = max(1, min(int(w), self.patch_num))
        left = torch.randint(0, max(1, self.patch_num - w + 1), (1,)).item()
        left = min(int(left), self.patch_num - w)
        mask_2d = torch.zeros(self.ch_num, self.patch_num, dtype=torch.bool)
        mask_2d[rows, left:left + w] = True
        return mask_2d.reshape(-1).nonzero(as_tuple=False).squeeze(1)

    def _sample_temporal_stripe_indices(self) -> torch.Tensor:
        """Sample a time-dominant target region for long EEG feature maps."""
        h = self._sample_span(self.ch_num, self.temporal_channel_scale, allow_full=True)
        w = self._sample_span(self.patch_num, self.temporal_mask_scale, allow_full=False)
        return self._sample_block_flat_indices(h, w)

    def _sample_channel_stripe_indices(self) -> torch.Tensor:
        """Sample a small channel group over a longer temporal span."""
        h = self._sample_span(self.ch_num, self.channel_mask_scale, allow_full=False)
        w = self._sample_span(self.patch_num, self.channel_time_scale, allow_full=True)
        return self._sample_block_flat_indices(h, w)

    def _sample_topo_pair_stripe_indices(self) -> torch.Tensor:
        """Sample homologous EEG channel pairs over a long temporal span."""
        rows = self._sample_topo_pair_rows(self.channel_mask_scale)
        w = self._sample_span(self.patch_num, self.topo_pair_time_scale, allow_full=True)
        return self._sample_rows_time_indices(rows, w)

    def _sample_topo_pair_rows(self, scale_range: tuple) -> torch.Tensor:
        """Sample rows from canonical homologous channel groups."""
        pair_groups = [
            (0, 1),    # FP1/FP2
            (2, 3),    # F3/F4
            (4, 5),    # C3/C4
            (6, 7),    # P3/P4
            (8, 9),    # O1/O2
            (10, 11),  # F7/F8
            (12, 13),  # T3/T4
            (14, 15),  # T5/T6
            (16,),     # FZ
            (17,),     # CZ
            (18,),     # PZ
        ]
        max_groups = len(pair_groups)
        n_groups = self._sample_span(max_groups, scale_range, allow_full=False)
        perm = torch.randperm(max_groups)[:n_groups].tolist()
        rows = []
        for group_idx in perm:
            rows.extend([r for r in pair_groups[group_idx] if r < self.ch_num])
        if not rows:
            rows = [int(torch.randint(0, self.ch_num, (1,)).item())]
        return torch.tensor(rows)

    def _sample_full_channel_indices(self) -> torch.Tensor:
        """Sample a small set of complete channels over the full 30s window."""
        h = self._sample_span(self.ch_num, self.full_channel_scale, allow_full=False)
        rows = torch.randperm(self.ch_num)[:h]
        return self._sample_rows_time_indices(rows, self.patch_num)

    def _sample_full_topo_pair_indices(self) -> torch.Tensor:
        """Sample complete homologous channel groups over the full 30s window."""
        rows = self._sample_topo_pair_rows(self.full_topo_pair_scale)
        return self._sample_rows_time_indices(rows, self.patch_num)

    def _sample_local_block_indices(self) -> torch.Tensor:
        h, w = self._sample_block_size()
        return self._sample_block_flat_indices(h, w)

    def _sample_eeg_mixed_indices(self) -> torch.Tensor:
        mode = int(torch.multinomial(self.mask_mode_probs, 1).item())
        if mode == 0:
            return self._sample_temporal_stripe_indices()
        if mode == 1:
            return self._sample_local_block_indices()
        return self._sample_channel_stripe_indices()

    def _sample_nmet_primitive_indices(self) -> torch.Tensor:
        """Budget-controlled N-MET primitive sampler for EEG-JEPA."""
        extra_prob = min(
            self.topo_pair_prob + self.full_channel_prob + self.full_topo_pair_prob,
            1.0,
        )
        if extra_prob > 0:
            base_probs = self.mask_mode_probs * (1.0 - extra_prob)
            probs = torch.cat([
                base_probs,
                torch.tensor(
                    [
                        self.topo_pair_prob,
                        self.full_channel_prob,
                        self.full_topo_pair_prob,
                    ],
                    dtype=base_probs.dtype,
                ),
            ])
            mode = int(torch.multinomial(probs, 1).item())
            if mode == 3:
                return self._sample_topo_pair_stripe_indices()
            if mode == 4:
                return self._sample_full_channel_indices()
            if mode == 5:
                return self._sample_full_topo_pair_indices()
        else:
            mode = int(torch.multinomial(self.mask_mode_probs, 1).item())

        if mode == 0:
            return self._sample_temporal_stripe_indices()
        if mode == 1:
            return self._sample_local_block_indices()
        return self._sample_channel_stripe_indices()

    def _sample_target_budget(self, valid_count: int, ratio: float = None) -> int:
        if self.target_mask_ratio is None:
            return -1
        if ratio is None:
            min_r, max_r = self.target_mask_ratio
            ratio = min_r + torch.rand(1).item() * (max_r - min_r)
        max_tgt = max(1, int(valid_count) - self.min_keep_enc)
        target = int(round(valid_count * ratio))
        return max(self.min_keep_pred, min(target, max_tgt))

    @staticmethod
    def _shuffle_indices(indices: torch.Tensor) -> torch.Tensor:
        if indices.numel() <= 1:
            return indices
        return indices[torch.randperm(indices.numel())]

    def _generate_one_sample_masks(
        self,
        valid_flat: torch.Tensor = None,
        target_budget_override: int = None,
    ) -> tuple:
        """
        为单个样本生成上下文和目标掩码索引。

        返回: (ctx_indices, tgt_indices) — 均为一维 LongTensor
        """
        if valid_flat is None:
            valid_flat = torch.ones(self.N, dtype=torch.bool)
        else:
            valid_flat = valid_flat.reshape(-1).bool().cpu()
            if valid_flat.numel() != self.N:
                raise ValueError(
                    f'valid grid has {valid_flat.numel()} tokens, expected {self.N}'
                )

        valid_indices = valid_flat.nonzero(as_tuple=False).squeeze(1)
        if valid_indices.numel() < self.min_keep_enc + self.min_keep_pred:
            raise ValueError(
                f'Only {valid_indices.numel()} valid EEG tokens; need at least '
                f'{self.min_keep_enc + self.min_keep_pred}'
            )

        tgt_bool = torch.zeros(self.N, dtype=torch.bool)
        valid_count = int(valid_indices.numel())
        max_tgt = valid_count - self.min_keep_enc
        if target_budget_override is not None:
            target_budget = max(
                self.min_keep_pred,
                min(int(target_budget_override), max_tgt),
            )
        else:
            target_budget = self._sample_target_budget(valid_count)

        max_attempts = max(40, self.npred * 16)
        for _ in range(max_attempts):
            current_tgt = int(tgt_bool.sum().item())
            if target_budget > 0:
                if current_tgt >= target_budget:
                    break
            elif current_tgt >= self.min_keep_pred and torch.rand(1).item() > 0.35:
                break
            if self.target_support == 'block':
                idx = self._sample_local_block_indices()
            elif self.target_support == 'nmet':
                idx = self._sample_nmet_primitive_indices()
            else:
                idx = self._sample_eeg_mixed_indices()
            candidate_bool = tgt_bool.clone()
            candidate_bool[idx] = True
            candidate_bool &= valid_flat
            if (
                target_budget > 0
                and int(candidate_bool.sum().item()) > target_budget
                and current_tgt >= self.min_keep_pred
            ):
                continue
            tgt_bool = candidate_bool
            if int(tgt_bool.sum().item()) >= max_tgt:
                break

        min_target = target_budget if target_budget > 0 else self.min_keep_pred
        if int(tgt_bool.sum().item()) < min_target:
            available = valid_indices[~tgt_bool[valid_indices]]
            need = min_target - int(tgt_bool.sum().item())
            if available.numel() > 0:
                perm = available[torch.randperm(available.numel())]
                tgt_bool[perm[:need]] = True

        trim_to = target_budget if target_budget > 0 else max_tgt
        trim_to = min(trim_to, max_tgt)
        if int(tgt_bool.sum().item()) > trim_to:
            tgt_idx = tgt_bool.nonzero(as_tuple=False).squeeze(1)
            keep = tgt_idx[torch.randperm(tgt_idx.numel())[:trim_to]]
            tgt_bool.zero_()
            tgt_bool[keep] = True

        ctx_bool = valid_flat & ~tgt_bool
        if int(ctx_bool.sum().item()) < self.min_keep_enc:
            raise ValueError(
                f'Only {int(ctx_bool.sum().item())} context tokens remain after masking'
            )
        return (
            self._shuffle_indices(ctx_bool.nonzero(as_tuple=False).squeeze(1)),
            self._shuffle_indices(tgt_bool.nonzero(as_tuple=False).squeeze(1)),
        )

    # ── DataLoader collate_fn ─────────────────────────────────────────────────

    def __call__(self, batch: list) -> tuple:
        """
        DataLoader collate_fn。

        输入:
            batch: 长度为 B 的列表，每个元素为 (ch, patch_num, patch_size) 的 EEG Tensor

        返回:
            collated_x:  (B, ch, patch_num, patch_size)
            masks_enc:   [(B, N_ctx)]  — 上下文位置索引（列表，兼容 I-JEPA 多掩码接口）
            masks_pred:  [(B, N_tgt)]  — 目标位置索引
        """
        B = len(batch)
        has_valid_grid = isinstance(batch[0], (tuple, list)) and len(batch[0]) >= 2
        if has_valid_grid:
            xs = [item[0] for item in batch]
            valid_grids = [item[1] for item in batch]
            collated_x = default_collate(xs)  # (B, ch, patch_num, patch_size)
            collated_valid = default_collate(valid_grids).bool()
        else:
            collated_x = default_collate(batch)  # (B, ch, patch_num, patch_size)
            collated_valid = torch.ones(B, self.ch_num, self.patch_num, dtype=torch.bool)

        all_ctx, all_tgt = [], []
        min_ctx = self.N
        min_tgt = self.N
        target_budget_override = None
        if self.target_mask_ratio is not None:
            valid_counts = [int(v.reshape(-1).bool().sum().item()) for v in collated_valid]
            min_valid_count = min(valid_counts)
            min_r, max_r = self.target_mask_ratio
            batch_ratio = min_r + torch.rand(1).item() * (max_r - min_r)
            target_budget_override = self._sample_target_budget(min_valid_count, batch_ratio)

        for i in range(B):
            ctx_idx, tgt_idx = self._generate_one_sample_masks(
                collated_valid[i],
                target_budget_override=target_budget_override,
            )
            all_ctx.append(ctx_idx)
            all_tgt.append(tgt_idx)
            min_ctx = min(min_ctx, len(ctx_idx))
            min_tgt = min(min_tgt, len(tgt_idx))

        # 对齐到批内最小长度（保证 stack 可行），并确保达到最少 token 数
        if min_ctx < self.min_keep_enc or min_tgt < self.min_keep_pred:
            raise ValueError(
                f'Insufficient valid tokens in batch: min_ctx={min_ctx}, min_tgt={min_tgt}'
            )

        masks_enc  = torch.stack([c[:min_ctx] for c in all_ctx])   # (B, N_ctx)
        masks_pred = torch.stack([t[:min_tgt] for t in all_tgt])   # (B, N_tgt)

        if has_valid_grid:
            return collated_x, [masks_enc], [masks_pred], collated_valid
        return collated_x, [masks_enc], [masks_pred]

# Historical class alias retained for existing scripts.
EEGBlockMaskCollator = NMETTargetSupportCollator


if __name__ == '__main__':
    import torch
    from datasets.pretraining_dataset import PretrainingDataset
    from torch.utils.data import DataLoader

    # 快速功能验证（不依赖真实数据集）
    ch, T, P = 19, 30, 200
    dummy_batch = [torch.randn(ch, T, P) for _ in range(8)]

    collator = NMETTargetSupportCollator(
        ch_num=ch, patch_num=T,
        pred_mask_scale=(0.15, 0.25),
        aspect_ratio=(0.5, 2.0),
        npred=4,
    )
    x, masks_enc, masks_pred = collator(dummy_batch)
    print(f'x:           {x.shape}')            # (8, 19, 30, 200)
    print(f'masks_enc:   {masks_enc[0].shape}')  # (8, N_ctx)
    print(f'masks_pred:  {masks_pred[0].shape}') # (8, N_tgt)

    N = ch * T
    N_ctx = masks_enc[0].shape[1]
    N_tgt = masks_pred[0].shape[1]
    print(f'N={N}, N_ctx={N_ctx}, N_tgt={N_tgt}, '
          f'coverage={100*(N_ctx+N_tgt)/N:.1f}%')
