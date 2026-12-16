"""EEG-JEPA: structured latent prediction for EEG foundation models.

The implementation follows the three target-design axes used in the paper:

* target content: contextual states from an EMA target encoder;
* target support: N-MET electrode-temporal target locations;
* target depth: hierarchical supervision at L3, L6, L9, and final.

The main target-prediction loss is complemented by distance-weighted context
consistency and VCReg variance-covariance regularization.
"""

import copy
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.criss_cross_transformer import TransformerEncoderLayer, _get_clones
from models.cbramod_jepa import (
    _weights_init_jepa,
    get_2d_sincos_pos_embed,
    PatchEmbedding,
)


def _resolve_target_depths(
    target_depths: tuple = (3, 6, 9),
    extract_layers: tuple = None,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return one-based public depths and zero-based encoder indices."""
    if extract_layers is not None:
        layer_indices = tuple(int(index) for index in extract_layers)
        depths = tuple(index + 1 for index in layer_indices)
    else:
        depths = tuple(int(depth) for depth in target_depths)
        layer_indices = tuple(depth - 1 for depth in depths)
    return depths, layer_indices


# ─── 辅助：距离权重计算 ────────────────────────────────────────────────────────

def compute_min_distances(
    ctx_indices: torch.Tensor,
    tgt_indices: torch.Tensor,
    patch_num: int,
) -> torch.Tensor:
    """
    计算每个 context token 到最近 target token 的 Manhattan 距离（网格坐标）。

    ctx_indices: (bz, N_ctx)  flat 索引 ∈ [0, ch*patch_num)
    tgt_indices: (bz, N_tgt)  flat 索引
    patch_num:   时间维度 patch 数量

    返回: (bz, N_ctx) 整型张量，距离 >= 1
    """
    # 展平索引 → 2D 网格坐标
    ctx_ch = ctx_indices // patch_num   # (bz, N_ctx)
    ctx_t  = ctx_indices %  patch_num   # (bz, N_ctx)
    tgt_ch = tgt_indices // patch_num   # (bz, N_tgt)
    tgt_t  = tgt_indices %  patch_num   # (bz, N_tgt)

    # 成对 Manhattan 距离：(bz, N_ctx, N_tgt)
    d = (torch.abs(ctx_ch.unsqueeze(2) - tgt_ch.unsqueeze(1)) +
         torch.abs(ctx_t.unsqueeze(2)  - tgt_t.unsqueeze(1)))

    # 取最小值并确保 >= 1（防止除零）
    return d.min(dim=2).values.clamp(min=1)   # (bz, N_ctx)


# ─── 1. 多层编码器 ─────────────────────────────────────────────────────────────

class EEGJEPAEncoder(nn.Module):
    """
    CBraMod-compatible encoder exposing states for hierarchical supervision.

    ``target_depths`` uses the paper's one-based L3/L6/L9 convention. The final
    layer is always returned. ``extract_layers`` is the historical zero-based
    alias retained for checkpoint-era callers.
    """

    def __init__(
        self,
        in_dim: int = 200,
        out_dim: int = 200,
        d_model: int = 200,
        dim_feedforward: int = 800,
        seq_len: int = 30,
        n_layer: int = 12,
        nhead: int = 8,
        dropout: float = 0.1,
        extract_layers: tuple = None,
        target_depths: tuple = (3, 6, 9),
    ):
        super().__init__()
        self.d_model = d_model
        self.target_depths, layer_indices = _resolve_target_depths(
            target_depths=target_depths,
            extract_layers=extract_layers,
        )
        if len(set(layer_indices)) != len(layer_indices):
            raise ValueError(f'Duplicate target depths: {self.target_depths}')
        if any(index < 0 or index >= n_layer - 1 for index in layer_indices):
            raise ValueError(
                f'Intermediate target depths must be within L1--L{n_layer - 1}; '
                f'got {self.target_depths}. The final layer is included automatically.'
            )
        self.extract_layers = list(layer_indices)
        self.n_levels = len(layer_indices) + 1

        self.patch_embedding = PatchEmbedding(in_dim, out_dim, d_model, seq_len)

        encoder_layer = TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            batch_first=True, norm_first=True, activation=F.gelu, dropout=dropout,
        )
        # 逐层存储，方便逐步执行和中间提取
        self.layers = _get_clones(encoder_layer, n_layer)

        # 每个提取级别（含最终层）独立的 LayerNorm
        self.level_norms = nn.ModuleList(
            [nn.LayerNorm(d_model) for _ in range(self.n_levels)]
        )
        self.apply(_weights_init_jepa)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> list:
        """
        x:    (bz, ch, patch_num, patch_size)
        mask: (bz, ch, patch_num) 二值掩码，1=target 位置

        返回: list of n_levels tensors，每个形状 (bz, N=ch*patch_num, d_model)
        """
        h = self.patch_embedding(x, mask)   # (bz, ch, patch_num, d_model)

        level_idx = 0
        outputs = []

        for i, layer in enumerate(self.layers):
            h = layer(h)
            if i in self.extract_layers:
                bz, ch, T, d = h.shape
                normed = self.level_norms[level_idx](h.reshape(bz, ch * T, d))
                outputs.append(normed)
                level_idx += 1

        # 最终层（始终包含）
        bz, ch, T, d = h.shape
        normed_final = self.level_norms[level_idx](h.reshape(bz, ch * T, d))
        outputs.append(normed_final)

        return outputs   # list of n_levels tensors (bz, N, d_model)


# ─── 2. 多层融合 MLP ───────────────────────────────────────────────────────────

class HierarchicalTargetFusion(nn.Module):
    """
    轻量 MLP，将多个中间层的特征沿 channel 维拼接后融合降维。

    输入: list of n_levels tensors，每个 (bz, N, d_model)
    输出: (bz, N, d_model)

    结构: Linear(n_levels*d → 2*d) → GELU → Linear(2*d → d) → LayerNorm
    """

    def __init__(self, d_model: int, n_levels: int):
        super().__init__()
        in_dim = d_model * n_levels
        self.fusion = nn.Sequential(
            nn.Linear(in_dim, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )
        self.norm = nn.LayerNorm(d_model)
        self.apply(_weights_init_jepa)

    def forward(self, feats_list: list) -> torch.Tensor:
        x = torch.cat(feats_list, dim=-1)   # (bz, N, n_levels * d_model)
        return self.norm(self.fusion(x))    # (bz, N, d_model)


# ─── 3. 密集多层预测器 ────────────────────────────────────────────────────────

class DepthSpecificLatentPredictor(nn.Module):
    """
    Predictor with one output head per supervised target depth.

    Predictions at hidden positions optimize latent target prediction.
    Predictions at visible positions optimize context consistency.

    前向流程:
      context tokens = input_proj(z_ctx) + 2D sincos pos_embed[ctx_indices]
      target queries  = mask_token       + 2D sincos pos_embed[tgt_indices]
      concat → Transformer → LayerNorm
      → n_levels 个 Linear 头，分别映射回 d_model
      → 对 context 位置 and target 位置都返回 n_levels 个预测
    """

    def __init__(
        self,
        d_model: int = 200,
        pred_dim: int = 100,
        n_levels: int = 4,
        n_layer: int = 4,
        nhead: int = 4,
        dim_feedforward: int = 400,
        ch_num: int = 19,
        patch_num: int = 30,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.pred_dim = pred_dim
        self.n_levels = n_levels
        self.d_model  = d_model

        self.input_proj = nn.Linear(d_model, pred_dim, bias=True)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, pred_dim))

        # 固定 2D sincos 位置编码
        pos_emb = get_2d_sincos_pos_embed(pred_dim, ch_num, patch_num)
        self.register_buffer('pos_embed', pos_emb.unsqueeze(0))   # (1, N, pred_dim)

        # 小型窄维 Transformer
        pred_layer = nn.TransformerEncoderLayer(
            d_model=pred_dim, nhead=nhead, dim_feedforward=dim_feedforward,
            batch_first=True, norm_first=True, activation='gelu', dropout=dropout,
        )
        self.transformer = nn.TransformerEncoder(
            pred_layer, num_layers=n_layer, enable_nested_tensor=False
        )
        self.pred_norm = nn.LayerNorm(pred_dim)

        # n_levels 个输出头：每头将 pred_dim → d_model
        self.output_projs = nn.ModuleList([
            nn.Linear(pred_dim, d_model, bias=True) for _ in range(n_levels)
        ])

        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0)

    def forward(
        self,
        z_ctx: torch.Tensor,
        ctx_indices: torch.Tensor,
        tgt_indices: torch.Tensor,
    ) -> tuple:
        """
        z_ctx:       (bz, N_ctx, d_model)  context encoder 在上下文位置的输出
        ctx_indices: (bz, N_ctx)           上下文 token 的 flat 索引
        tgt_indices: (bz, N_tgt)           目标 token 的 flat 索引

        返回:
            ctx_preds: list of n_levels tensors，每个 (bz, N_ctx, d_model)
            tgt_preds: list of n_levels tensors，每个 (bz, N_tgt, d_model)
        """
        bz    = z_ctx.shape[0]
        N_ctx = ctx_indices.shape[1]
        N_tgt = tgt_indices.shape[1]
        D     = self.pred_dim

        pos = self.pos_embed.expand(bz, -1, -1)   # (bz, N, pred_dim)

        # ── context tokens ───────────────────────────────────────────────
        x_ctx = self.input_proj(z_ctx)
        ctx_pos = torch.gather(pos, 1, ctx_indices.unsqueeze(-1).expand(-1, -1, D))
        x_ctx = x_ctx + ctx_pos                               # (bz, N_ctx, pred_dim)

        # ── target query tokens ──────────────────────────────────────────
        tgt_pos = torch.gather(pos, 1, tgt_indices.unsqueeze(-1).expand(-1, -1, D))
        x_tgt = self.mask_token.expand(bz, N_tgt, -1) + tgt_pos   # (bz, N_tgt, pred_dim)

        # ── Transformer 前向 ─────────────────────────────────────────────
        x = torch.cat([x_ctx, x_tgt], dim=1)   # (bz, N_ctx+N_tgt, pred_dim)
        x = self.transformer(x)
        x = self.pred_norm(x)

        x_ctx_out = x[:, :N_ctx]    # (bz, N_ctx, pred_dim)
        x_tgt_out = x[:, N_ctx:]    # (bz, N_tgt, pred_dim)

        # ── 每个级别独立输出头 ────────────────────────────────────────────
        ctx_preds = [proj(x_ctx_out) for proj in self.output_projs]  # list of (bz, N_ctx, d)
        tgt_preds = [proj(x_tgt_out) for proj in self.output_projs]  # list of (bz, N_tgt, d)

        return ctx_preds, tgt_preds


# ─── 4. EEG-JEPA ─────────────────────────────────────────────────────────────

class EEGJEPA(nn.Module):
    """
    Structured latent-prediction model used by the paper.

    Module attribute names are retained for checkpoint compatibility:
      - context_encoder / target_encoder
      - fusion_mlp
      - predictor
    """

    def __init__(
        self,
        in_dim: int = 200,
        out_dim: int = 200,
        d_model: int = 200,
        dim_feedforward: int = 800,
        seq_len: int = 30,
        n_layer: int = 12,
        nhead: int = 8,
        extract_layers: tuple = None,
        pred_n_layer: int = 4,
        pred_dim: int = 100,
        ch_num: int = 19,
        dropout: float = 0.1,
        target_depths: tuple = (3, 6, 9),
    ):
        super().__init__()
        self.d_model  = d_model
        self.ch_num   = ch_num
        self.seq_len  = seq_len
        self.target_depths, layer_indices = _resolve_target_depths(
            target_depths=target_depths,
            extract_layers=extract_layers,
        )
        n_levels = len(layer_indices) + 1
        self.n_levels = n_levels

        # ── context encoder（可训练，多层输出）─────────────────────────────
        self.context_encoder = EEGJEPAEncoder(
            in_dim=in_dim, out_dim=out_dim, d_model=d_model,
            dim_feedforward=dim_feedforward, seq_len=seq_len,
            n_layer=n_layer, nhead=nhead, dropout=dropout,
            extract_layers=layer_indices,
            target_depths=self.target_depths,
        )

        # ── target encoder（EMA 副本，无梯度，同样多层输出）───────────────
        self.target_encoder = copy.deepcopy(self.context_encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad = False

        # ── 多层融合 MLP（可训练）─────────────────────────────────────────
        self.fusion_mlp = HierarchicalTargetFusion(
            d_model=d_model,
            n_levels=n_levels,
        )

        # ── 预测器（可训练，密集多层输出）────────────────────────────────
        pred_nhead = max(1, pred_dim // 25)
        self.predictor = DepthSpecificLatentPredictor(
            d_model=d_model,
            pred_dim=pred_dim,
            n_levels=n_levels,
            n_layer=pred_n_layer,
            nhead=pred_nhead,
            dim_feedforward=pred_dim * 4,
            ch_num=ch_num,
            patch_num=seq_len,
            dropout=dropout,
        )

    def forward(
        self,
        x: torch.Tensor,
        ctx_indices: torch.Tensor,
        tgt_indices: torch.Tensor,
        binary_mask: torch.Tensor,
        *, research_features: bool = False,
    ) -> tuple:
        """
        x:            (bz, ch, patch_num, patch_size)
        ctx_indices:  (bz, N_ctx)  上下文 token 的 flat 索引
        tgt_indices:  (bz, N_tgt)  目标 token 的 flat 索引
        binary_mask:  (bz, ch, patch_num) 二值掩码（1=target 位置）

        返回:
            ctx_preds:  list of n_levels tensors (bz, N_ctx, d_model)
            tgt_preds:  list of n_levels tensors (bz, N_tgt, d_model)
            h_ctx_list: list of n_levels tensors (bz, N_ctx, d_model)  [无梯度]
            h_tgt_list: list of n_levels tensors (bz, N_tgt, d_model)  [无梯度]
        """
        d = self.d_model

        # ── Context encoder（多层） ────────────────────────────────────────
        ctx_intermediates = self.context_encoder(x, binary_mask)   # list of n_levels (bz, N, d)

        # 融合多层表示 → 输入 predictor
        fused = self.fusion_mlp(ctx_intermediates)                 # (bz, N, d)
        z_ctx = torch.gather(
            fused, 1,
            ctx_indices.unsqueeze(-1).expand(-1, -1, d)
        )  # (bz, N_ctx, d)

        # ── Predictor：在 context + target 两侧都产生 n_levels 预测 ────────
        ctx_preds, tgt_preds = self.predictor(z_ctx, ctx_indices, tgt_indices)

        # ── Target encoder（EMA，多层，无梯度） ────────────────────────────
        with torch.no_grad():
            tgt_intermediates = self.target_encoder(x, mask=None)   # list of n_levels (bz, N, d)
            # 特征维度归一化（提供稳定学习目标）
            tgt_normed = [F.layer_norm(h, (h.size(-1),)) for h in tgt_intermediates]

            # 提取 target 位置（用于 L_predict）
            h_tgt_list = [
                torch.gather(h, 1, tgt_indices.unsqueeze(-1).expand(-1, -1, d))
                for h in tgt_normed
            ]  # list of n_levels (bz, N_tgt, d)

            # 提取 context 位置（用于 L_ctx）
            h_ctx_list = [
                torch.gather(h, 1, ctx_indices.unsqueeze(-1).expand(-1, -1, d))
                for h in tgt_normed
            ]  # list of n_levels (bz, N_ctx, d)

        outputs = (ctx_preds, tgt_preds, h_ctx_list, h_tgt_list)
        if research_features:
            return outputs, z_ctx, ctx_intermediates
        return outputs

    @torch.no_grad()
    def update_target_encoder(self, momentum: float):
        """EMA 更新：target_encoder ← m * target_encoder + (1-m) * context_encoder"""
        for param_q, param_k in zip(
            self.context_encoder.parameters(),
            self.target_encoder.parameters(),
        ):
            param_k.data.mul_(momentum).add_((1.0 - momentum) * param_q.detach().data)


# ─── 5. Dense Loss 计算函数 ───────────────────────────────────────────────────

def compute_structured_latent_loss(
    ctx_preds: list,
    tgt_preds: list,
    h_ctx_list: list,
    h_tgt_list: list,
    ctx_indices: torch.Tensor,
    tgt_indices: torch.Tensor,
    patch_num: int,
    lambda_ctx: float,
    lambda_warmup_factor: float = 1.0,
    ctx_valid_mask: torch.Tensor = None,
    tgt_valid_mask: torch.Tensor = None,
    lambda_var: float = 0.0,
    lambda_cov: float = 0.0,
    vcreg_gamma: float = 1.0,
    vcreg_sample_size: int = 8192,
    vcreg_on_context: bool = True,
    vcreg_on_target: bool = True,
    return_stats: bool = False,
) -> tuple:
    """
    Compute the structured latent-prediction objective.

    L = (1/n_levels) * Σ_l [L_predict_l + L_ctx_l]
    L_predict_l = smooth_l1(tgt_preds_l, h_tgt_l)
    L_ctx_l     = mean( (λ/sqrt(d_min)) * smooth_l1(ctx_preds_l, h_ctx_l) )

    ctx_preds:  list of n_levels tensors (bz, N_ctx, d_model)
    tgt_preds:  list of n_levels tensors (bz, N_tgt, d_model)
    h_ctx_list: list of n_levels tensors (bz, N_ctx, d_model)
    h_tgt_list: list of n_levels tensors (bz, N_tgt, d_model)
    lambda_ctx: 上下文损失权重系数基准值
    lambda_warmup_factor: 当前 warmup 因子（0→1 线性增长）

    ctx_valid_mask/tgt_valid_mask: optional bool tensors shaped (bz, N_ctx/N_tgt).
    lambda_var/lambda_cov: VCReg weights applied to predictor outputs. EEG-JEPA
        uses only variance and covariance terms, without an augmentation-view
        invariance term.

    返回: (total_loss, l_predict_mean, l_ctx_mean), or with return_stats=True:
          (total_loss, l_predict_mean, l_ctx_mean, stats)
    """
    n_levels = len(tgt_preds)
    device = tgt_preds[0].device

    if ctx_valid_mask is None:
        ctx_valid_mask = torch.ones(ctx_indices.shape, dtype=torch.bool, device=device)
    else:
        ctx_valid_mask = ctx_valid_mask.to(device=device, dtype=torch.bool)
    if tgt_valid_mask is None:
        tgt_valid_mask = torch.ones(tgt_indices.shape, dtype=torch.bool, device=device)
    else:
        tgt_valid_mask = tgt_valid_mask.to(device=device, dtype=torch.bool)

    ctx_valid_f = ctx_valid_mask.unsqueeze(-1).float()
    tgt_valid_f = tgt_valid_mask.unsqueeze(-1).float()
    ctx_denom = ctx_valid_f.sum().clamp_min(1.0) * ctx_preds[0].shape[-1]
    tgt_denom = tgt_valid_f.sum().clamp_min(1.0) * tgt_preds[0].shape[-1]

    # ── 计算 context token 到最近 target token 的距离权重 ─────────────────
    # 只需计算一次（所有级别共用同一套距离）
    d_min = compute_min_distances(ctx_indices, tgt_indices, patch_num)  # (bz, N_ctx)
    lambda_eff = lambda_ctx * lambda_warmup_factor
    # 距离权重：λ / sqrt(d_min)，对 d_model 维广播
    ctx_weight = (lambda_eff / torch.sqrt(d_min.float())).unsqueeze(-1)  # (bz, N_ctx, 1)
    ctx_weight = ctx_weight * ctx_valid_f

    total_L_predict = 0.0
    total_L_ctx     = 0.0
    pred_layer_values = []
    ctx_layer_values = []

    for l in range(n_levels):
        # L_predict：对 target（被掩码）位置的标准损失
        pred_loss_elem = F.smooth_l1_loss(tgt_preds[l], h_tgt_list[l], reduction='none')
        l_pred = (pred_loss_elem * tgt_valid_f).sum() / tgt_denom

        # L_ctx：对 context（可见）位置的距离加权损失
        ctx_loss_elem = F.smooth_l1_loss(ctx_preds[l], h_ctx_list[l], reduction='none')
        l_ctx = (ctx_weight * ctx_loss_elem).sum() / ctx_denom

        total_L_predict = total_L_predict + l_pred
        total_L_ctx     = total_L_ctx     + l_ctx
        pred_layer_values.append(float(l_pred.detach().item()))
        ctx_layer_values.append(float(l_ctx.detach().item()))

    # 对级别数取平均（防止 n_levels 不同时梯度量级不一致）
    prediction_loss = (total_L_predict + total_L_ctx) / n_levels

    l_var = torch.zeros((), dtype=prediction_loss.dtype, device=device)
    l_cov = torch.zeros((), dtype=prediction_loss.dtype, device=device)
    reg_stats = {
        'l_var_layers': [0.0 for _ in range(n_levels)],
        'l_cov_layers': [0.0 for _ in range(n_levels)],
        'pred_std_mean': 0.0,
        'pred_std_min': 0.0,
    }
    if lambda_var > 0 or lambda_cov > 0:
        l_var, l_cov, reg_stats = compute_vcreg(
            ctx_preds=ctx_preds,
            tgt_preds=tgt_preds,
            ctx_valid_mask=ctx_valid_mask,
            tgt_valid_mask=tgt_valid_mask,
            gamma=vcreg_gamma,
            max_samples=vcreg_sample_size,
            use_context=vcreg_on_context,
            use_target=vcreg_on_target,
        )

    total_loss = prediction_loss + float(lambda_var) * l_var + float(lambda_cov) * l_cov

    stats = {
        'ctx_valid_tokens': int(ctx_valid_mask.sum().detach().item()),
        'tgt_valid_tokens': int(tgt_valid_mask.sum().detach().item()),
        'l_pred_layers': pred_layer_values,
        'l_ctx_layers': ctx_layer_values,
        'l_var': float(l_var.detach().item()),
        'l_cov': float(l_cov.detach().item()),
        'l_reg': float((float(lambda_var) * l_var + float(lambda_cov) * l_cov).detach().item()),
        'lambda_var': float(lambda_var),
        'lambda_cov': float(lambda_cov),
    }
    stats.update(reg_stats)
    result = (
        total_loss,
        total_L_predict.detach().item() / n_levels,
        total_L_ctx.detach().item()     / n_levels,
    )
    if return_stats:
        return result + (stats,)
    return result


def _off_diagonal(x: torch.Tensor) -> torch.Tensor:
    n, m = x.shape
    assert n == m
    return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()


def _select_valid_features(
    features: torch.Tensor,
    valid_mask: torch.Tensor,
    max_samples: int,
) -> torch.Tensor:
    d = features.shape[-1]
    flat = features.reshape(-1, d)
    valid = valid_mask.reshape(-1).bool()
    x = flat[valid]
    if max_samples and max_samples > 0 and x.shape[0] > max_samples:
        perm = torch.randperm(x.shape[0], device=x.device)[:max_samples]
        x = x[perm]
    return x


def compute_vcreg(
    ctx_preds: list,
    tgt_preds: list,
    ctx_valid_mask: torch.Tensor,
    tgt_valid_mask: torch.Tensor,
    gamma: float = 1.0,
    max_samples: int = 8192,
    eps: float = 1e-4,
    use_context: bool = True,
    use_target: bool = True,
):
    """VCReg regularization on trainable predictor outputs.

    EEG-JEPA uses the variance and covariance terms only:
      - variance hinge: keep every output dimension active
      - covariance penalty: reduce redundant dimensions
    """
    n_levels = len(tgt_preds)
    device = tgt_preds[0].device
    total_var = torch.zeros((), dtype=tgt_preds[0].dtype, device=device)
    total_cov = torch.zeros((), dtype=tgt_preds[0].dtype, device=device)
    layer_var_values = []
    layer_cov_values = []
    std_means = []
    std_mins = []
    n_terms = 0

    for level in range(n_levels):
        level_features = []
        if use_target:
            level_features.append(_select_valid_features(tgt_preds[level], tgt_valid_mask, max_samples))
        if use_context:
            level_features.append(_select_valid_features(ctx_preds[level], ctx_valid_mask, max_samples))
        if not level_features:
            layer_var_values.append(0.0)
            layer_cov_values.append(0.0)
            continue

        x = torch.cat(level_features, dim=0)
        if x.shape[0] < 2:
            layer_var_values.append(0.0)
            layer_cov_values.append(0.0)
            continue

        std = torch.sqrt(x.var(dim=0, unbiased=False) + eps)
        var_loss = F.relu(float(gamma) - std).mean()

        x = x - x.mean(dim=0, keepdim=True)
        cov = (x.T @ x) / max(1, x.shape[0] - 1)
        cov_loss = _off_diagonal(cov).pow(2).sum() / x.shape[-1]

        total_var = total_var + var_loss
        total_cov = total_cov + cov_loss
        layer_var_values.append(float(var_loss.detach().item()))
        layer_cov_values.append(float(cov_loss.detach().item()))
        std_means.append(float(std.detach().mean().item()))
        std_mins.append(float(std.detach().min().item()))
        n_terms += 1

    if n_terms > 0:
        total_var = total_var / n_terms
        total_cov = total_cov / n_terms
    stats = {
        'l_var_layers': layer_var_values,
        'l_cov_layers': layer_cov_values,
        'pred_std_mean': float(np.mean(std_means)) if std_means else 0.0,
        'pred_std_min': float(np.min(std_mins)) if std_mins else 0.0,
    }
    return total_var, total_cov, stats


# ─── 工具函数 ─────────────────────────────────────────────────────────────────

def indices_to_binary_mask(
    tgt_indices: torch.Tensor,
    bz: int, ch_num: int, patch_num: int,
) -> torch.Tensor:
    """将目标位置 flat 索引转为 (bz, ch_num, patch_num) 二值掩码。"""
    mask = torch.zeros(bz, ch_num * patch_num, dtype=torch.long, device=tgt_indices.device)
    mask.scatter_(1, tgt_indices, 1)
    return mask.view(bz, ch_num, patch_num)


# Historical public aliases retained for research-checkpoint compatibility.
CBraModEncoderMultiLevel = EEGJEPAEncoder
MultiLevelFusion = HierarchicalTargetFusion
EEGPredictorDenseMultiLevel = DepthSpecificLatentPredictor
CBraModJEPA21 = EEGJEPA
compute_dense_loss = compute_structured_latent_loss
compute_vcr_regularization = compute_vcreg


if __name__ == '__main__':
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    bz, ch, T, P = 4, 19, 30, 200
    model = EEGJEPA(
        in_dim=200, out_dim=200, d_model=200, dim_feedforward=800,
        seq_len=30, n_layer=6, nhead=8,          # 用 6 层加速测试
        target_depths=(2, 4),
        pred_n_layer=2, pred_dim=100, ch_num=19,
    ).to(device)

    x    = torch.randn(bz, ch, T, P, device=device)
    N    = ch * T   # 570
    perm = torch.stack([torch.randperm(N) for _ in range(bz)]).to(device)
    tgt_indices = perm[:, :120]
    ctx_indices = perm[:, 120:]
    binary_mask = indices_to_binary_mask(tgt_indices, bz, ch, T)

    ctx_preds, tgt_preds, h_ctx_list, h_tgt_list = model(
        x, ctx_indices, tgt_indices, binary_mask
    )
    print(f'n_levels = {model.n_levels}')
    print(f'ctx_preds[0]: {ctx_preds[0].shape}')   # (4, 450, 200)
    print(f'tgt_preds[0]: {tgt_preds[0].shape}')   # (4, 120, 200)

    loss, l_pred, l_ctx = compute_structured_latent_loss(
        ctx_preds, tgt_preds, h_ctx_list, h_tgt_list,
        ctx_indices, tgt_indices,
        patch_num=T,
        lambda_ctx=0.5,
        lambda_warmup_factor=1.0,
    )
    print(f'loss={loss.item():.4f}  L_pred={l_pred:.4f}  L_ctx={l_ctx:.4f}')
    loss.backward()
    print('backward OK')
    model.update_target_encoder(0.996)
    print('EMA update OK')
