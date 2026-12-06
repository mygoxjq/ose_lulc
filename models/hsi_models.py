"""纯 PyTorch 实现的三个经典高光谱空谱分类网络：SSRN、HybridSN、SpectralFormer.

统一外部输入形状: (B, C, P, P)
统一外部输出形状: (B, num_classes) [0-based 类别 logits]
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# 1. SSRN: Spectral-Spatial Residual Network (Zhong et al., IEEE TGRS 2018)
# ==============================================================================


class _SpectralResBlock3D(nn.Module):
    def __init__(self, channels: int, k_spec: int) -> None:
        super().__init__()
        pad = k_spec // 2
        self.conv1 = nn.Conv3d(channels, channels, kernel_size=(k_spec, 1, 1), padding=(pad, 0, 0), bias=False)
        self.bn1 = nn.BatchNorm3d(channels)
        self.conv2 = nn.Conv3d(channels, channels, kernel_size=(k_spec, 1, 1), padding=(pad, 0, 0), bias=False)
        self.bn2 = nn.BatchNorm3d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(F.relu(self.bn1(x), inplace=True))
        out = self.conv2(F.relu(self.bn2(out), inplace=True))
        return x + out


class _SpatialResBlock3D(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv3d(channels, channels, kernel_size=(1, 3, 3), padding=(0, 1, 1), bias=False)
        self.bn1 = nn.BatchNorm3d(channels)
        self.conv2 = nn.Conv3d(channels, channels, kernel_size=(1, 3, 3), padding=(0, 1, 1), bias=False)
        self.bn2 = nn.BatchNorm3d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(F.relu(self.bn1(x), inplace=True))
        out = self.conv2(F.relu(self.bn2(out), inplace=True))
        return x + out


class SSRN(nn.Module):
    """自适应窄波段 (如 15/16 通道) 与连续高光谱 (如 270 通道) 的 3D 空谱残差网络."""

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        patch_size: int = 11,
        hidden_channels: int = 24,
        dropout: float = 0.4,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.patch_size = int(patch_size)

        # 根据光谱维长度自适应首层核尺寸与步长，兼顾 15/16 通道多光谱与 200+ 通道高光谱
        if in_channels >= 32:
            k_init, s_init, k_res = 7, 2, 7
        else:
            k_init = min(5, in_channels if in_channels % 2 == 1 else max(3, in_channels - 1))
            s_init = 1
            k_res = min(5, k_init)

        c_after_init = (in_channels - k_init) // s_init + 1
        if c_after_init < 1:
            raise ValueError(f"输入波段数过少 ({in_channels})，无法构建 SSRN 3D 光谱卷积！")

        self.spec_conv_in = nn.Conv3d(1, hidden_channels, kernel_size=(k_init, 1, 1), stride=(s_init, 1, 1), bias=False)
        self.spec_res1 = _SpectralResBlock3D(hidden_channels, k_spec=k_res)
        self.spec_res2 = _SpectralResBlock3D(hidden_channels, k_spec=k_res)

        self.spec_bn = nn.BatchNorm3d(hidden_channels)
        self.spec_collapse = nn.Conv3d(hidden_channels, 128, kernel_size=(c_after_init, 1, 1), bias=False)
        self.collapse_bn = nn.BatchNorm3d(128)

        spat_pad = 0 if patch_size >= 7 else 1
        self.spat_conv_in = nn.Conv3d(1, hidden_channels, kernel_size=(128, 3, 3), padding=(0, spat_pad, spat_pad), bias=False)
        self.spat_res1 = _SpatialResBlock3D(hidden_channels)
        self.spat_res2 = _SpatialResBlock3D(hidden_channels)

        self.final_bn = nn.BatchNorm3d(hidden_channels)
        self.pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_channels, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, C, P, P) -> (B, 1, C, P, P)
        out = x.unsqueeze(1)
        out = self.spec_conv_in(out)
        out = self.spec_res1(out)
        out = self.spec_res2(out)

        out = self.spec_collapse(F.relu(self.spec_bn(out), inplace=True))  # (B, 128, 1, P, P)
        out = F.relu(self.collapse_bn(out), inplace=True)
        # 交换通道维与光谱维: (B, 1, 128, P, P)
        out = out.permute(0, 2, 1, 3, 4).contiguous()

        out = self.spat_conv_in(out)  # (B, hidden, 1, P', P')
        out = self.spat_res1(out)
        out = self.spat_res2(out)

        out = F.relu(self.final_bn(out), inplace=True)
        out = self.pool(out).flatten(1)
        out = self.dropout(out)
        return self.fc(out)


# ==============================================================================
# 2. HybridSN: Exploring 3-D-2-D CNN Feature Hierarchy (Roy et al., IEEE GRSL 2020)
# ==============================================================================


class HybridSN(nn.Module):
    """3D-2D 混合空谱卷积网络，自动兼容 9x9/11x11 小窗口与任意波段数 (15~270+)."""

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        patch_size: int = 11,
        dropout: float = 0.4,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.patch_size = int(patch_size)

        # 若波段数 >= 15，沿用原论文 (7, 5, 3) 无填充 3D 核；更少波段时自动补齐光谱 padding 防止维度坍缩
        if in_channels >= 15:
            ks_spec = (7, 5, 3)
            pad_spec = (0, 0, 0)
            s_spec1 = 2 if in_channels > 64 else 1  # 超高维原始高光谱适度下采样防显存暴涨
        else:
            ks_spec = (3, 3, 3)
            pad_spec = (1, 1, 1)
            s_spec1 = 1

        # 若窗口 >= 11，无填充下 4 次 3x3 空间卷积将 11->3；若窗口 <= 9，首两层加空间 padding 保持 >=3x3
        pad_sp = 1 if patch_size < 11 else 0

        self.conv3d_1 = nn.Sequential(
            nn.Conv3d(1, 8, kernel_size=(ks_spec[0], 3, 3), stride=(s_spec1, 1, 1), padding=(pad_spec[0], pad_sp, pad_sp), bias=False),
            nn.BatchNorm3d(8),
            nn.ReLU(inplace=True),
        )
        self.conv3d_2 = nn.Sequential(
            nn.Conv3d(8, 16, kernel_size=(ks_spec[1], 3, 3), padding=(pad_spec[1], pad_sp, pad_sp), bias=False),
            nn.BatchNorm3d(16),
            nn.ReLU(inplace=True),
        )
        self.conv3d_3 = nn.Sequential(
            nn.Conv3d(16, 32, kernel_size=(ks_spec[2], 3, 3), padding=(pad_spec[2], 0, 0), bias=False),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
        )

        # 用 dummy 前向自动推导 3D 展平至 2D 的通道维度
        with torch.no_grad():
            dummy = torch.zeros(1, 1, in_channels, patch_size, patch_size)
            d_out = self.conv3d_3(self.conv3d_2(self.conv3d_1(dummy)))
            _, ch3d, spec_d, sp_h, sp_w = d_out.shape
            in_2d_ch = ch3d * spec_d

        # 若未降维的 200+ 波段导致 2D 输入通道过大，先用 1x1 瓶颈压缩防全连接层显存溢出；15/16 波段直通
        self.proj_2d = (
            nn.Sequential(nn.Conv2d(in_2d_ch, 256, kernel_size=1, bias=False), nn.BatchNorm2d(256), nn.ReLU(inplace=True))
            if in_2d_ch > 512
            else nn.Identity()
        )
        eff_2d_ch = 256 if in_2d_ch > 512 else in_2d_ch
        pad_2d = 1 if min(sp_h, sp_w) < 3 else 0

        self.conv2d = nn.Sequential(
            nn.Conv2d(eff_2d_ch, 64, kernel_size=3, padding=pad_2d, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        # 对超大幅面窗口自适应池化限制上限为 5x5，小窗口 (如 9x9/11x11 得到的 3x3) 原样保留
        with torch.no_grad():
            d2 = d_out.view(1, in_2d_ch, sp_h, sp_w)
            d2 = self.conv2d(self.proj_2d(d2))
            h2, w2 = d2.shape[-2], d2.shape[-1]

        self.spatial_cap = nn.AdaptiveAvgPool2d((min(h2, 5), min(w2, 5))) if max(h2, w2) > 5 else nn.Identity()
        flat_dim = 64 * min(h2, 5) * min(w2, 5)

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x.unsqueeze(1)  # (B, 1, C, P, P)
        out = self.conv3d_1(out)
        out = self.conv3d_2(out)
        out = self.conv3d_3(out)
        b, ch, d_spec, h, w = out.shape
        out = out.reshape(b, ch * d_spec, h, w)
        out = self.proj_2d(out)
        out = self.conv2d(out)
        out = self.spatial_cap(out)
        return self.classifier(out)


# ==============================================================================
# 3. SpectralFormer: Rethinking HSI Classification With Transformers (Hong et al., IEEE TGRS 2022)
#    支持 Patch-wise 相邻光谱分组嵌入 (GSE) 与跨层自适应融合 (CAF)
# ==============================================================================


class _TransformerEncoderBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + self.drop(attn_out)
        x = x + self.mlp(self.norm2(x))
        return x


class SpectralFormer(nn.Module):
    """Patch-wise SpectralFormer，包含相邻光谱分组嵌入 (GSE) 与跨层自适应融合 (CAF)."""

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        patch_size: int = 11,
        band_group_size: int = 3,
        dim: int = 64,
        depth: int = 5,
        num_heads: int = 4,
        mlp_dim: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if band_group_size < 1:
            raise ValueError("band_group_size 必须 >= 1")
        self.in_channels = int(in_channels)
        self.patch_size = int(patch_size)
        self.band_group_size = int(band_group_size)
        self.depth = int(depth)

        # Group-wise Spectral Embedding (GSE): 每个波段融合相邻 g 个波段的 P*P 空间邻域展平向量
        patch_vec_dim = self.band_group_size * self.patch_size * self.patch_size
        self.gse_proj = nn.Linear(patch_vec_dim, dim)

        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, in_channels + 1, dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.pos_drop = nn.Dropout(dropout)

        self.blocks = nn.ModuleList(
            [_TransformerEncoderBlock(dim=dim, num_heads=num_heads, mlp_dim=mlp_dim, dropout=dropout) for _ in range(depth)]
        )
        # Cross-layer Adaptive Fusion (CAF): 从第 3 层 (idx=2) 起融合跨两层的特征表示
        self.caf_convs = nn.ModuleList(
            [nn.Conv1d(2, 1, kernel_size=1, bias=True) for _ in range(max(0, depth - 2))]
        )

        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

    def _extract_band_groups(self, x: torch.Tensor) -> torch.Tensor:
        """将 (B, C, P, P) 组织为相邻光谱分组序列 (B, C, g * P * P)."""
        b, c, p, _ = x.shape
        x_flat = x.reshape(b, c, p * p)  # (B, C, P^2)
        g = self.band_group_size
        if g == 1:
            return x_flat

        pad_left = g // 2
        pad_right = g - 1 - pad_left
        # 沿光谱维边缘复制填充后滑窗展开: (B, P^2, C + g - 1) -> unfold -> (B, C, g * P^2)
        x_perm = x_flat.transpose(1, 2)  # (B, P^2, C)
        x_pad = F.pad(x_perm, (pad_left, pad_right), mode="replicate")
        unfolded = x_pad.unfold(dimension=2, size=g, step=1)  # (B, P^2, C, g)
        grouped = unfolded.permute(0, 2, 3, 1).contiguous().view(b, c, g * p * p)
        return grouped

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        grouped = self._extract_band_groups(x)  # (B, C, g*P*P)
        tokens = self.gse_proj(grouped)  # (B, C, dim)

        cls_tokens = self.cls_token.expand(b, -1, -1)
        tokens = torch.cat([cls_tokens, tokens], dim=1)  # (B, C+1, dim)
        tokens = self.pos_drop(tokens + self.pos_embed.to(dtype=tokens.dtype))

        history = []
        cur = tokens
        for idx, blk in enumerate(self.blocks):
            cur = blk(cur)
            if idx >= 2:
                prev = history[idx - 2]
                # 堆叠为 (B*(C+1), 2, dim) 后用 1x1 Conv1d 自适应融合跨层信息
                stacked = torch.stack([cur, prev], dim=2).reshape(-1, 2, cur.shape[-1])
                cur = self.caf_convs[idx - 2](stacked).reshape(b, -1, cur.shape[-1])
            history.append(cur)

        cls_out = self.norm(cur[:, 0])
        return self.head(cls_out)


def build_hsi_model(
    name: str,
    in_channels: int,
    num_classes: int,
    patch_size: int = 11,
    **kwargs: Any,
) -> nn.Module:
    """统一构建高光谱空谱分类模型."""
    key = name.lower().replace("-", "").replace("_", "")
    if key == "ssrn":
        return SSRN(
            in_channels=in_channels,
            num_classes=num_classes,
            patch_size=patch_size,
            hidden_channels=int(kwargs.get("hidden_channels", 24)),
            dropout=float(kwargs.get("dropout", 0.4)),
        )
    if key == "hybridsn":
        return HybridSN(
            in_channels=in_channels,
            num_classes=num_classes,
            patch_size=patch_size,
            dropout=float(kwargs.get("dropout", 0.4)),
        )
    if key == "spectralformer":
        return SpectralFormer(
            in_channels=in_channels,
            num_classes=num_classes,
            patch_size=patch_size,
            band_group_size=int(kwargs.get("band_group_size", 3)),
            dim=int(kwargs.get("dim", 64)),
            depth=int(kwargs.get("depth", 5)),
            num_heads=int(kwargs.get("num_heads", 4)),
            mlp_dim=int(kwargs.get("mlp_dim", 128)),
            dropout=float(kwargs.get("dropout", 0.1)),
        )
    raise ValueError(f"不支持的高光谱模型 '{name}'，可选: 'SSRN' / 'HybridSN' / 'SpectralFormer'")
