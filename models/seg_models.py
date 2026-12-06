"""2D 语义分割模型库：SMP 任意波段封装 (UNet / DeepLabV3+ / SegFormer) 与轻量单文件版 UNetFormer."""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

import segmentation_models_pytorch as smp
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


def _pad_to_multiple(x: torch.Tensor, divisor: int = 32) -> Tuple[torch.Tensor, int, int]:
    """将输入 (B, C, H, W) 右/下反射填充至 divisor 的整数倍，返回填充后张量与原始 H, W."""
    h, w = x.shape[-2], x.shape[-1]
    pad_h = (divisor - h % divisor) % divisor
    pad_w = (divisor - w % divisor) % divisor
    if pad_h == 0 and pad_w == 0:
        return x, h, w
    # 若反射填充尺寸超过边长（极小图情况），退化为 replicate 填充
    pad_mode = "reflect" if (pad_h < h and pad_w < w) else "replicate"
    return F.pad(x, (0, pad_w, 0, pad_h), mode=pad_mode), h, w


class SMPSegModel(nn.Module):
    """基于 segmentation-models-pytorch 的多/高光谱语义分割统一封装.

    支持架构:
        - 'unet'          (默认骨干: resnet34)
        - 'deeplabv3plus' (默认骨干: resnet34)
        - 'segformer'     (默认骨干: mit_b0 / mit_b2)
    自动适配任意波段数 in_channels（如 15/16/20/22），输出通道数为 out_channels (= num_classes + 1)。
    """

    DEFAULT_ENCODERS = {
        "unet": "resnet34",
        "deeplabv3plus": "resnet34",
        "segformer": "mit_b0",
    }

    def __init__(
        self,
        arch: str,
        in_channels: int,
        out_channels: int,
        encoder_name: Optional[str] = None,
        encoder_weights: Optional[str] = None,
    ) -> None:
        super().__init__()
        arch_key = arch.lower().replace("-", "").replace("_", "")
        if arch_key == "deeplabv3+":
            arch_key = "deeplabv3plus"
        if arch_key not in self.DEFAULT_ENCODERS:
            raise ValueError(
                f"不支持的 SMP 分割架构 '{arch}'，支持: UNet / DeepLabV3Plus / SegFormer"
            )

        enc = encoder_name or self.DEFAULT_ENCODERS[arch_key]
        # 处理 YAML 中 'none' / False 字符串配置
        if isinstance(encoder_weights, str) and encoder_weights.lower() in ("none", "null", "false", ""):
            encoder_weights = None
        elif encoder_weights is False:
            encoder_weights = None

        if arch_key == "unet":
            self.net = smp.Unet(
                encoder_name=enc,
                encoder_weights=encoder_weights,
                in_channels=in_channels,
                classes=out_channels,
            )
        elif arch_key == "deeplabv3plus":
            self.net = smp.DeepLabV3Plus(
                encoder_name=enc,
                encoder_weights=encoder_weights,
                in_channels=in_channels,
                classes=out_channels,
            )
        elif arch_key == "segformer":
            self.net = smp.Segformer(
                encoder_name=enc,
                encoder_weights=encoder_weights,
                in_channels=in_channels,
                classes=out_channels,
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_pad, orig_h, orig_w = _pad_to_multiple(x, divisor=32)
        logits = self.net(x_pad)
        if logits.shape[-2:] != (orig_h, orig_w):
            logits = logits[:, :, :orig_h, :orig_w]
        return logits


# ==============================================================================
# 轻量单文件版 UNetFormer (Wang et al., ISPRS JPRS 2022)
# 基于 timm ResNet18 多尺度编码器 + 全局-局部 Transformer 解码块 (GLTB) + 特征细化头 (FRH)
# ==============================================================================


class ConvBNAct(nn.Sequential):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 1,
        groups: int = 1,
        act: bool = True,
    ) -> None:
        padding = kernel_size // 2
        layers: List[nn.Module] = [
            nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride, padding=padding, groups=groups, bias=False),
            nn.BatchNorm2d(out_ch),
        ]
        if act:
            layers.append(nn.ReLU6(inplace=True))
        super().__init__(*layers)


class SeparableConvBN(nn.Sequential):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3) -> None:
        padding = kernel_size // 2
        super().__init__(
            nn.Conv2d(in_ch, in_ch, kernel_size, padding=padding, groups=in_ch, bias=False),
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )


class Mlp2D(nn.Module):
    """带 3x3 深度卷积位置增强的二维前馈网络."""

    def __init__(self, dim: int, mlp_ratio: float = 2.0, drop: float = 0.0) -> None:
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Conv2d(dim, hidden, kernel_size=1)
        self.dwconv = nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, groups=hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Conv2d(hidden, dim, kernel_size=1)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.dwconv(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class GlobalLocalAttention(nn.Module):
    """UNetFormer 核心全局-局部注意力：窗口多头自注意力 (全局上下文) + 并行多核卷积 (局部边缘细节)."""

    def __init__(self, dim: int, num_heads: int = 8, window_size: int = 8) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.ws = window_size

        # 局部分支：并行 3x3 与 1x1 卷积提取细粒度地物边缘
        local_ch = dim // 2
        self.local1 = ConvBNAct(dim, local_ch, kernel_size=3, act=False)
        self.local2 = ConvBNAct(dim, dim - local_ch, kernel_size=1, act=False)

        # 全局分支：窗口多头自注意力 + 跨窗口水平/垂直池化上下文聚合
        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=True)
        self.rel_pos = nn.Parameter(torch.zeros(1, num_heads, window_size * window_size, window_size * window_size))
        nn.init.trunc_normal_(self.rel_pos, std=0.02)

        self.cross_h = nn.AdaptiveAvgPool2d((None, 1))
        self.cross_w = nn.AdaptiveAvgPool2d((1, None))
        self.proj = SeparableConvBN(dim, dim, kernel_size=3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape

        # 1) 局部细节分支
        local_feat = torch.cat([self.local1(x), self.local2(x)], dim=1)

        # 2) 全局窗口注意力分支（自动对齐窗口尺寸）
        ws = self.ws
        pad_h = (ws - h % ws) % ws
        pad_w = (ws - w % ws) % ws
        x_pad = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate") if (pad_h or pad_w) else x
        hp, wp = x_pad.shape[-2], x_pad.shape[-1]

        qkv = self.qkv(x_pad)  # (B, 3C, Hp, Wp)
        nh, nw = hp // ws, wp // ws
        qkv = qkv.view(b, 3, self.num_heads, self.head_dim, nh, ws, nw, ws)
        qkv = qkv.permute(1, 0, 4, 6, 2, 5, 7, 3).contiguous()
        qkv = qkv.view(3, b * nh * nw, self.num_heads, ws * ws, self.head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q * self.scale) @ k.transpose(-2, -1)
        attn = attn + self.rel_pos.to(dtype=attn.dtype)
        attn = attn.softmax(dim=-1)
        win_out = attn @ v  # (B*nh*nw, heads, ws*ws, head_dim)

        win_out = win_out.view(b, nh, nw, self.num_heads, ws, ws, self.head_dim)
        win_out = win_out.permute(0, 3, 6, 1, 4, 2, 5).contiguous().view(b, c, hp, wp)
        if pad_h or pad_w:
            win_out = win_out[:, :, :h, :w]

        # 跨窗口长程轴向注意力补偿
        cross_ctx = self.cross_h(win_out) + self.cross_w(win_out)
        global_feat = win_out + cross_ctx

        return self.proj(local_feat + global_feat)


class GLTBBlock(nn.Module):
    """全局-局部 Transformer 解码块 (Global-Local Transformer Block)."""

    def __init__(self, dim: int = 128, num_heads: int = 8, window_size: int = 8, mlp_ratio: float = 2.0) -> None:
        super().__init__()
        self.norm1 = nn.BatchNorm2d(dim)
        self.attn = GlobalLocalAttention(dim=dim, num_heads=num_heads, window_size=window_size)
        self.norm2 = nn.BatchNorm2d(dim)
        self.mlp = Mlp2D(dim=dim, mlp_ratio=mlp_ratio)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class WeightedFeatureFusion(nn.Module):
    """自适应可学习权重特征融合模块."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weights = nn.Parameter(torch.ones(2, dtype=torch.float32))
        self.eps = eps
        self.post_conv = ConvBNAct(dim, dim, kernel_size=3)

    def forward(self, x_high: torch.Tensor, x_skip: torch.Tensor) -> torch.Tensor:
        x_up = F.interpolate(x_high, size=x_skip.shape[-2:], mode="bilinear", align_corners=False)
        w = F.relu(self.weights)
        w = w / (w.sum() + self.eps)
        w = w.to(dtype=x_up.dtype)
        return self.post_conv(w[0] * x_up + w[1] * x_skip)


class FeatureRefinementHead(nn.Module):
    """UNetFormer 特征细化头 (FRH)：融合浅层高空间分辨率纹理与深层全局语义."""

    def __init__(self, in_ch: int, decode_dim: int) -> None:
        super().__init__()
        self.skip_proj = ConvBNAct(in_ch, decode_dim, kernel_size=1)
        self.fuse_conv = SeparableConvBN(decode_dim, decode_dim, kernel_size=3)
        # 通道注意力与空间注意力双路重标定
        self.ca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(decode_dim, max(16, decode_dim // 4), kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(16, decode_dim // 4), decode_dim, kernel_size=1),
            nn.Sigmoid(),
        )
        self.sa = nn.Sequential(
            nn.Conv2d(decode_dim, 1, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )
        self.act = nn.ReLU6(inplace=True)
        self.post = ConvBNAct(decode_dim, decode_dim, kernel_size=3)

    def forward(self, x_dec: torch.Tensor, x_c1: torch.Tensor) -> torch.Tensor:
        x_up = F.interpolate(x_dec, size=x_c1.shape[-2:], mode="bilinear", align_corners=False)
        fused = x_up + self.skip_proj(x_c1)
        residual = self.fuse_conv(fused)
        att = self.ca(residual) + self.sa(residual)
        out = self.act(fused + residual * att)
        return self.post(out)


class UNetFormer(nn.Module):
    """适配任意多/高光谱输入波段数 in_channels 的轻量级 UNetFormer."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        backbone_name: str = "resnet18",
        pretrained: bool = False,
        decode_dim: int = 128,
        num_heads: int = 8,
        window_size: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.encoder = timm.create_model(
            backbone_name,
            features_only=True,
            out_indices=(1, 2, 3, 4),
            in_chans=in_channels,
            pretrained=bool(pretrained),
        )
        enc_chs = self.encoder.feature_info.channels()  # resnet18 -> [64, 128, 256, 512]

        self.lat4 = ConvBNAct(enc_chs[3], decode_dim, kernel_size=1)
        self.lat3 = ConvBNAct(enc_chs[2], decode_dim, kernel_size=1)
        self.lat2 = ConvBNAct(enc_chs[1], decode_dim, kernel_size=1)

        self.b4 = GLTBBlock(decode_dim, num_heads=num_heads, window_size=window_size)
        self.f3 = WeightedFeatureFusion(decode_dim)
        self.b3 = GLTBBlock(decode_dim, num_heads=num_heads, window_size=window_size)
        self.f2 = WeightedFeatureFusion(decode_dim)
        self.b2 = GLTBBlock(decode_dim, num_heads=num_heads, window_size=window_size)

        self.frh = FeatureRefinementHead(enc_chs[0], decode_dim)
        self.head = nn.Sequential(
            ConvBNAct(decode_dim, decode_dim, kernel_size=3),
            nn.Dropout2d(dropout),
            nn.Conv2d(decode_dim, out_channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_pad, orig_h, orig_w = _pad_to_multiple(x, divisor=32)
        c1, c2, c3, c4 = self.encoder(x_pad)

        d4 = self.b4(self.lat4(c4))
        d3 = self.b3(self.f3(d4, self.lat3(c3)))
        d2 = self.b2(self.f2(d3, self.lat2(c2)))
        refined = self.frh(d2, c1)

        logits = self.head(refined)
        logits = F.interpolate(logits, size=x_pad.shape[-2:], mode="bilinear", align_corners=False)
        if logits.shape[-2:] != (orig_h, orig_w):
            logits = logits[:, :, :orig_h, :orig_w]
        return logits


def build_seg_model(
    name: str,
    in_channels: int,
    num_classes: int,
    ignore_background_zero: bool = True,
    **kwargs: Any,
) -> nn.Module:
    """统一构建 2D 语义分割模型.

    当 ignore_background_zero=True 时，模型输出通道数为 num_classes + 1：
    通道 0 对应背景 (ignore_index=0)，通道 1..K 对应 K 类有效前景地物。
    """
    out_ch = int(num_classes) + 1 if ignore_background_zero else int(num_classes)
    key = name.lower().replace("-", "").replace("_", "")

    if key == "unetformer":
        return UNetFormer(
            in_channels=in_channels,
            out_channels=out_ch,
            backbone_name=str(kwargs.get("backbone_name", kwargs.get("encoder_name", "resnet18"))),
            pretrained=bool(kwargs.get("pretrained", False)),
            decode_dim=int(kwargs.get("decode_dim", 128)),
            num_heads=int(kwargs.get("num_heads", 8)),
            window_size=int(kwargs.get("window_size", 8)),
            dropout=float(kwargs.get("dropout", 0.1)),
        )

    return SMPSegModel(
        arch=name,
        in_channels=in_channels,
        out_channels=out_ch,
        encoder_name=kwargs.get("encoder_name"),
        encoder_weights=kwargs.get("encoder_weights", None),
    )
