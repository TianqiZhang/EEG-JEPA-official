"""
CBraMod with I-JEPA (Joint Embedding Predictive Architecture) pretraining.

架构总览:
  ┌─ context_encoder (CBraModEncoder, 可训练) ─────────────────────────────────┐
  │  输入: EEG，目标位置 → mask_encoding(零向量)                               │
  │  输出: (bz, N=ch*patch_num, d_model) 展平 token 序列                      │
  └────────────────────────────────────────────────────────────────────────────┘
                    │ 按 ctx_indices 索引提取
                    ▼ (bz, N_ctx, d_model)
  ┌─ predictor (EEGPredictor, 可训练) ─────────────────────────────────────────┐
  │  + 目标位置查询 = mask_token + 2D sincos 位置编码                          │
  │  小型 Transformer → 在目标位置输出预测表示                                 │
  └────────────────────────────────────────────────────────────────────────────┘
                    ▼ z_pred: (bz, N_tgt, d_model)

  ┌─ target_encoder (context_encoder 的 EMA 副本, 无梯度) ─────────────────────┐
  │  输入: 完整无遮蔽 EEG                                                      │
  │  输出: (bz, N, d_model) → 按 tgt_indices 索引 → LayerNorm                 │
  └────────────────────────────────────────────────────────────────────────────┘
                    ▼ h_tgt: (bz, N_tgt, d_model)

  Loss = smooth_l1_loss(z_pred, h_tgt)   [表示空间，非信号空间]
  EMA:  target_encoder ← m * target_encoder + (1-m) * context_encoder
"""

import copy
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.criss_cross_transformer import TransformerEncoderLayer, TransformerEncoder


# ─── 权重初始化 ──────────────────────────────────────────────────────────────

def _weights_init_jepa(m):
    if isinstance(m, nn.Linear):
        nn.init.trunc_normal_(m.weight, std=0.02)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.LayerNorm):
        nn.init.constant_(m.weight, 1.0)
        nn.init.constant_(m.bias, 0)
    elif isinstance(m, (nn.Conv1d, nn.Conv2d)):
        nn.init.trunc_normal_(m.weight, std=0.02)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)


# ─── 2D Sincos 位置编码 ───────────────────────────────────────────────────────

def _sincos_1d(dim: int, pos: np.ndarray) -> np.ndarray:
    """1D sincos 位置编码。pos: (M,)，返回 (M, dim)。"""
    assert dim % 2 == 0
    omega = np.arange(dim // 2, dtype=float) / (dim / 2.0)
    omega = 1.0 / (10000.0 ** omega)
    out = np.outer(pos.reshape(-1), omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)


def get_2d_sincos_pos_embed(embed_dim: int, ch_num: int, patch_num: int) -> torch.Tensor:
    """
    为 EEG (ch × patch) 网格生成 2D sincos 位置编码。

    位置 (i, j) 对应展平索引 i * patch_num + j。
    返回: (ch_num * patch_num, embed_dim) float tensor
    """
    assert embed_dim % 2 == 0
    ch_idx, t_idx = np.meshgrid(np.arange(ch_num), np.arange(patch_num), indexing='ij')
    ch_flat = ch_idx.reshape(-1).astype(float)
    t_flat  = t_idx.reshape(-1).astype(float)

    emb_ch = _sincos_1d(embed_dim // 2, ch_flat)   # (N, D/2)
    emb_t  = _sincos_1d(embed_dim // 2, t_flat)    # (N, D/2)

    return torch.from_numpy(np.concatenate([emb_ch, emb_t], axis=1)).float()  # (N, D)


# ─── PatchEmbedding（与原始 CBraMod 完全一致，独立声明避免循环导入）──────────

class PatchEmbedding(nn.Module):
    """
    CBraMod PatchEmbedding，与原始实现完全一致。
    输入: (bz, ch, patch_num, patch_size)
    输出: (bz, ch, patch_num, d_model)
    mask 为 None 时不做任何遮蔽；mask[b,c,t]=1 时用 mask_encoding(零向量)替换。
    """

    def __init__(self, in_dim, out_dim, d_model, seq_len):
        super().__init__()
        self.d_model = d_model
        self.positional_encoding = nn.Sequential(
            nn.Conv2d(
                in_channels=d_model, out_channels=d_model,
                kernel_size=(19, 7), stride=(1, 1), padding=(9, 3), groups=d_model
            ),
        )
        # mask_encoding 固定为零向量，不参与梯度
        self.mask_encoding = nn.Parameter(torch.zeros(in_dim), requires_grad=False)

        self.proj_in = nn.Sequential(
            nn.Conv2d(1, 25, kernel_size=(1, 49), stride=(1, 25), padding=(0, 24)),
            nn.GroupNorm(5, 25), nn.GELU(),
            nn.Conv2d(25, 25, kernel_size=(1, 3), stride=(1, 1), padding=(0, 1)),
            nn.GroupNorm(5, 25), nn.GELU(),
            nn.Conv2d(25, 25, kernel_size=(1, 3), stride=(1, 1), padding=(0, 1)),
            nn.GroupNorm(5, 25), nn.GELU(),
        )
        self.spectral_proj = nn.Sequential(
            nn.Linear(101, d_model),
            nn.Dropout(0.1),
        )

    def forward(self, x, mask=None):
        bz, ch_num, patch_num, patch_size = x.shape
        if mask is None:
            mask_x = x
        else:
            mask_x = x.clone()
            mask_x[mask == 1] = self.mask_encoding

        mask_x = mask_x.contiguous().view(bz, 1, ch_num * patch_num, patch_size)
        patch_emb = self.proj_in(mask_x)
        patch_emb = patch_emb.permute(0, 2, 1, 3).contiguous().view(bz, ch_num, patch_num, self.d_model)

        mask_x = mask_x.contiguous().view(bz * ch_num * patch_num, patch_size)
        spectral = torch.fft.rfft(mask_x, dim=-1, norm='forward')
        spectral = torch.abs(spectral).contiguous().view(bz, ch_num, patch_num, 101)
        spectral_emb = self.spectral_proj(spectral)

        patch_emb = patch_emb + spectral_emb
        pos_emb = self.positional_encoding(patch_emb.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        patch_emb = patch_emb + pos_emb

        return patch_emb


# ─── CBraModEncoder（无重建头） ───────────────────────────────────────────────

class CBraModEncoder(nn.Module):
    """
    CBraMod backbone 编码器，去掉了用于信号重建的 proj_out 头。

    保持与原始 CBraMod 相同的构造参数，方便从旧权重热启动。
    forward 返回展平的 token 序列 (bz, N=ch*patch_num, d_model)。
    """

    def __init__(self, in_dim=200, out_dim=200, d_model=200, dim_feedforward=800,
                 seq_len=30, n_layer=12, nhead=8, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.patch_embedding = PatchEmbedding(in_dim, out_dim, d_model, seq_len)
        encoder_layer = TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            batch_first=True, norm_first=True, activation=F.gelu, dropout=dropout,
        )
        self.encoder = TransformerEncoder(encoder_layer, num_layers=n_layer, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.apply(_weights_init_jepa)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
        x:    (bz, ch, patch_num, patch_size)
        mask: (bz, ch, patch_num) 整型/布尔，1 = 目标位置（用零向量替换）
        返回: (bz, N=ch*patch_num, d_model)
        """
        h = self.patch_embedding(x, mask)   # (bz, ch, patch_num, d_model)
        h = self.encoder(h)                  # (bz, ch, patch_num, d_model)
        h = self.norm(h)
        bz, ch, T, d = h.shape
        return h.reshape(bz, ch * T, d)      # (bz, N, d_model)


# ─── EEGPredictor ─────────────────────────────────────────────────────────────

class EEGPredictor(nn.Module):
    """
    I-JEPA 风格的预测器。

    给定 context encoder 在上下文位置的特征，预测 target encoder
    在目标位置的表示。采用小型窄维 Transformer（pred_dim < d_model），
    防止预测器过拟合成恒等映射。

    前向流程:
        1. context token = input_proj(z_ctx) + pos_embed[ctx_indices]
        2. target query  = mask_token        + pos_embed[tgt_indices]
        3. concat → 小 Transformer → 取后 N_tgt 个 token
        4. output_proj 投影回 d_model
    """

    def __init__(self, d_model=200, pred_dim=100, n_layer=4, nhead=4,
                 dim_feedforward=400, ch_num=19, patch_num=30, dropout=0.1):
        super().__init__()
        self.pred_dim = pred_dim
        self.d_model = d_model

        # encoder dim → predictor dim
        self.input_proj = nn.Linear(d_model, pred_dim, bias=True)

        # 可学习 mask token（代表"请在此处预测"）
        self.mask_token = nn.Parameter(torch.zeros(1, 1, pred_dim))

        # 固定 2D sincos 位置编码（ctx 和 tgt 共用）
        pos_emb = get_2d_sincos_pos_embed(pred_dim, ch_num, patch_num)  # (N, pred_dim)
        self.register_buffer('pos_embed', pos_emb.unsqueeze(0))          # (1, N, pred_dim)

        # 小型 Transformer（norm_first=True 时 enable_nested_tensor 须关闭）
        pred_layer = nn.TransformerEncoderLayer(
            d_model=pred_dim, nhead=nhead, dim_feedforward=dim_feedforward,
            batch_first=True, norm_first=True, activation='gelu', dropout=dropout,
        )
        self.transformer = nn.TransformerEncoder(
            pred_layer, num_layers=n_layer, enable_nested_tensor=False
        )
        self.pred_norm = nn.LayerNorm(pred_dim)

        # predictor dim → encoder dim
        self.output_proj = nn.Linear(pred_dim, d_model, bias=True)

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

    def forward(self,
                z_ctx: torch.Tensor,
                ctx_indices: torch.Tensor,
                tgt_indices: torch.Tensor) -> torch.Tensor:
        """
        z_ctx:       (bz, N_ctx, d_model)  context encoder 在上下文位置的输出
        ctx_indices: (bz, N_ctx)           上下文 token 在展平序列 [0, N) 中的索引
        tgt_indices: (bz, N_tgt)           目标 token 在展平序列 [0, N) 中的索引
        返回: (bz, N_tgt, d_model) 预测的目标表示
        """
        bz   = z_ctx.shape[0]
        N_ctx = ctx_indices.shape[1]
        N_tgt = tgt_indices.shape[1]
        D     = self.pred_dim

        pos = self.pos_embed.expand(bz, -1, -1)  # (bz, N, pred_dim)

        # ── context tokens ──────────────────────────────────────────────────
        x_ctx = self.input_proj(z_ctx)                                                      # (bz, N_ctx, D)
        ctx_pos = torch.gather(pos, 1, ctx_indices.unsqueeze(-1).expand(-1, -1, D))         # (bz, N_ctx, D)
        x_ctx = x_ctx + ctx_pos

        # ── target query tokens ─────────────────────────────────────────────
        tgt_pos = torch.gather(pos, 1, tgt_indices.unsqueeze(-1).expand(-1, -1, D))         # (bz, N_tgt, D)
        x_tgt = self.mask_token.expand(bz, N_tgt, -1) + tgt_pos                             # (bz, N_tgt, D)

        # ── Transformer 前向 ────────────────────────────────────────────────
        x = torch.cat([x_ctx, x_tgt], dim=1)   # (bz, N_ctx+N_tgt, D)
        x = self.transformer(x)
        x = self.pred_norm(x)

        # 只取目标位置的预测
        x_pred = x[:, N_ctx:]                  # (bz, N_tgt, D)
        return self.output_proj(x_pred)        # (bz, N_tgt, d_model)


# ─── CBraModJEPA（完整 I-JEPA 模型） ─────────────────────────────────────────

class CBraModJEPA(nn.Module):
    """
    CBraMod I-JEPA 完整预训练模型。

    预训练结束后，使用 context_encoder（或 target_encoder）作为下游微调的骨干网络。
    保存检查点时建议同时保存 context_encoder 和 target_encoder 的权重。
    """

    def __init__(self, in_dim=200, out_dim=200, d_model=200, dim_feedforward=800,
                 seq_len=30, n_layer=12, nhead=8,
                 pred_n_layer=4, pred_dim=100, ch_num=19, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.ch_num  = ch_num
        self.seq_len = seq_len

        # context encoder（可训练）
        self.context_encoder = CBraModEncoder(
            in_dim=in_dim, out_dim=out_dim, d_model=d_model,
            dim_feedforward=dim_feedforward, seq_len=seq_len,
            n_layer=n_layer, nhead=nhead, dropout=dropout,
        )

        # target encoder（EMA 副本，无梯度）
        self.target_encoder = copy.deepcopy(self.context_encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad = False

        # predictor（可训练，比 encoder 更窄）
        # pred_dim 默认为 d_model 的一半；nhead 使每个头约 25 维
        pred_nhead = max(1, pred_dim // 25)
        self.predictor = EEGPredictor(
            d_model=d_model,
            pred_dim=pred_dim,
            n_layer=pred_n_layer,
            nhead=pred_nhead,
            dim_feedforward=pred_dim * 4,
            ch_num=ch_num,
            patch_num=seq_len,
            dropout=dropout,
        )

    def forward(self,
                x: torch.Tensor,
                ctx_indices: torch.Tensor,
                tgt_indices: torch.Tensor,
                binary_mask: torch.Tensor):
        """
        x:            (bz, ch, patch_num, patch_size) EEG 信号
        ctx_indices:  (bz, N_ctx)  上下文位置的展平索引
        tgt_indices:  (bz, N_tgt)  目标位置的展平索引
        binary_mask:  (bz, ch, patch_num) 二值掩码，1=目标位置

        返回:
            z_pred: (bz, N_tgt, d_model)  predictor 输出（需要梯度）
            h_tgt:  (bz, N_tgt, d_model)  target encoder 输出（无梯度）
        """
        d = self.d_model

        # ── Context encoder：目标位置替换为零向量 ─────────────────────────
        z_all = self.context_encoder(x, binary_mask)   # (bz, N, d_model)

        # 按 ctx_indices 提取上下文特征
        z_ctx = torch.gather(
            z_all, 1,
            ctx_indices.unsqueeze(-1).expand(-1, -1, d)
        )  # (bz, N_ctx, d_model)

        # ── Predictor ─────────────────────────────────────────────────────
        z_pred = self.predictor(z_ctx, ctx_indices, tgt_indices)  # (bz, N_tgt, d_model)

        # ── Target encoder：处理完整无遮蔽信号（EMA，无梯度）─────────────
        with torch.no_grad():
            h_all = self.target_encoder(x, mask=None)            # (bz, N, d_model)
            h_all = F.layer_norm(h_all, (h_all.size(-1),))       # 特征维归一化（稳定学习目标）
            h_tgt = torch.gather(
                h_all, 1,
                tgt_indices.unsqueeze(-1).expand(-1, -1, d)
            )  # (bz, N_tgt, d_model)

        return z_pred, h_tgt

    @torch.no_grad()
    def update_target_encoder(self, momentum: float):
        """EMA 更新: target_encoder ← m * target_encoder + (1-m) * context_encoder"""
        for param_q, param_k in zip(
            self.context_encoder.parameters(),
            self.target_encoder.parameters(),
        ):
            param_k.data.mul_(momentum).add_((1.0 - momentum) * param_q.detach().data)


# ─── 工具函数 ─────────────────────────────────────────────────────────────────

def indices_to_binary_mask(tgt_indices: torch.Tensor,
                            bz: int, ch_num: int, patch_num: int) -> torch.Tensor:
    """
    将目标位置的展平索引转换为 (bz, ch_num, patch_num) 二值掩码。

    tgt_indices: (bz, N_tgt) 在 [0, ch_num*patch_num) 中的整型索引
    返回: (bz, ch_num, patch_num) int64 tensor，1=目标位置
    """
    N = ch_num * patch_num
    mask = torch.zeros(bz, N, dtype=torch.long, device=tgt_indices.device)
    mask.scatter_(1, tgt_indices, 1)
    return mask.view(bz, ch_num, patch_num)


if __name__ == '__main__':
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    bz, ch, T, patch_size = 4, 19, 30, 200
    model = CBraModJEPA(
        in_dim=200, out_dim=200, d_model=200, dim_feedforward=800,
        seq_len=30, n_layer=12, nhead=8, pred_n_layer=4, pred_dim=100, ch_num=19,
    ).to(device)

    x = torch.randn(bz, ch, T, patch_size).to(device)

    # 模拟 2D 块掩码：每个样本随机 N_tgt=120 个目标位置
    N = ch * T  # 570
    N_tgt = 120
    N_ctx = N - N_tgt

    perm = torch.stack([torch.randperm(N) for _ in range(bz)]).to(device)
    tgt_indices = perm[:, :N_tgt]       # (bz, 120)
    ctx_indices = perm[:, N_tgt:]       # (bz, 450)
    binary_mask = indices_to_binary_mask(tgt_indices, bz, ch, T)

    z_pred, h_tgt = model(x, ctx_indices, tgt_indices, binary_mask)
    print(f'z_pred: {z_pred.shape}')   # (4, 120, 200)
    print(f'h_tgt:  {h_tgt.shape}')   # (4, 120, 200)

    loss = F.smooth_l1_loss(z_pred, h_tgt)
    print(f'loss:   {loss.item():.4f}')
