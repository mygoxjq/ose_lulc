"""2D 语义分割统一训练与高斯权重重叠滑窗整图推理引擎（默认支持 bfloat16 混合精度）."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from datasets.seg_dataset import build_seg_datasets, compute_sliding_positions
from .metrics import compute_classification_metrics
from .profiler import resolve_amp_dtype


def _make_gaussian_weight(tile_size: int, sigma_ratio: float = 0.25) -> np.ndarray:
    """生成二维高斯融合权重核，消除重叠滑窗拼接处的块效应伪影."""
    ax = np.linspace(-1.0, 1.0, tile_size, dtype=np.float32)
    xx, yy = np.meshgrid(ax, ax)
    sigma = float(sigma_ratio) * 2.0
    kernel = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
    return np.maximum(kernel, 1e-3).astype(np.float32)


@torch.no_grad()
def predict_full_map_seg(
    model: nn.Module,
    cube_hwc: np.ndarray,
    num_classes: int,
    tile_size: int = 256,
    stride: Optional[int] = None,
    infer_batch_size: int = 4,
    device: torch.device | str = "cuda",
    use_amp: bool = True,
) -> np.ndarray:
    """使用重叠滑窗 + 高斯加权拼接预测整幅遥感影像，输出 1-based 类别图 (H, W) [1..K]."""
    dev = torch.device(device if (str(device).startswith("cuda") and torch.cuda.is_available()) else "cpu")
    amp_enabled, amp_dtype = resolve_amp_dtype(use_amp=use_amp, device=dev)
    model = model.to(dev).eval()

    orig_h, orig_w, _ = cube_hwc.shape
    pad_h = max(0, tile_size - orig_h)
    pad_w = max(0, tile_size - orig_w)
    if pad_h > 0 or pad_w > 0:
        work_cube = np.pad(cube_hwc, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
    else:
        work_cube = cube_hwc

    eff_h, eff_w, _ = work_cube.shape
    cube_chw = np.ascontiguousarray(np.transpose(work_cube, (2, 0, 1)), dtype=np.float32)

    eff_stride = stride if (stride is not None and stride > 0) else max(1, tile_size // 2)
    ys = compute_sliding_positions(eff_h, tile_size, eff_stride)
    xs = compute_sliding_positions(eff_w, tile_size, eff_stride)
    coords = [(y0, x0) for y0 in ys for x0 in xs]

    prob_acc = np.zeros((num_classes, eff_h, eff_w), dtype=np.float32)
    weight_acc = np.zeros((1, eff_h, eff_w), dtype=np.float32)
    gauss_w = _make_gaussian_weight(tile_size)[None, :, :]  # (1, T, T)

    for start in range(0, len(coords), infer_batch_size):
        batch_coords = coords[start : start + infer_batch_size]
        tiles = np.stack(
            [cube_chw[:, y0 : y0 + tile_size, x0 : x0 + tile_size] for (y0, x0) in batch_coords],
            axis=0,
        )
        tiles_t = torch.from_numpy(tiles).to(dev, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
            logits = model(tiles_t)
            # 屏蔽通道 0 (ignore_index=0 背景通道)，仅在 1..K 前景通道上执行 softmax
            fg_logits = logits[:, 1 : num_classes + 1, :, :] if logits.shape[1] == num_classes + 1 else logits
            probs = torch.softmax(fg_logits.float(), dim=1).cpu().numpy()

        for idx, (y0, x0) in enumerate(batch_coords):
            prob_acc[:, y0 : y0 + tile_size, x0 : x0 + tile_size] += probs[idx] * gauss_w
            weight_acc[:, y0 : y0 + tile_size, x0 : x0 + tile_size] += gauss_w

    prob_acc /= np.maximum(weight_acc, 1e-6)
    pred_1based = np.argmax(prob_acc[:, :orig_h, :orig_w], axis=0).astype(np.int64) + 1
    return pred_1based


def train_seg_model(
    model: nn.Module,
    cube_hwc: np.ndarray,
    label_hw: np.ndarray,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    num_classes: int,
    save_dir: str | Path,
    model_name: str,
    epochs: int = 50,
    batch_size: int = 4,
    grad_accum_steps: int = 1,
    tile_size: int = 256,
    train_stride: int = 128,
    samples_per_epoch: Optional[int] = 128,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 12,
    use_amp: bool = True,
    ignore_index: int = 0,
    device: torch.device | str = "cuda",
) -> Dict[str, Any]:
    """训练 2D 语义分割模型（支持随机裁剪 samples_per_epoch、早停、余弦退火、梯度累积与 bf16 AMP）."""
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"{model_name}_best.pt"

    dev = torch.device(device if (str(device).startswith("cuda") and torch.cuda.is_available()) else "cpu")
    amp_enabled, amp_dtype = resolve_amp_dtype(use_amp=use_amp, device=dev)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_enabled and amp_dtype == torch.float16))

    train_ds, _ = build_seg_datasets(
        cube_hwc,
        label_hw,
        train_mask=train_mask,
        val_mask=val_mask,
        tile_size=tile_size,
        train_stride=train_stride,
        val_stride=tile_size,
        samples_per_epoch=samples_per_epoch,
        ignore_index=ignore_index,
    )
    # 防止最后一个 batch 恰好仅含 1 张图触发 DeepLabV3+ ASPP BatchNorm 报错
    drop_last = len(train_ds) > batch_size and (len(train_ds) % batch_size == 1)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(dev.type == "cuda"),
        drop_last=drop_last,
    )

    model = model.to(dev)
    criterion = nn.CrossEntropyLoss(ignore_index=ignore_index)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=lr * 0.01)

    best_val_miou = -1.0
    best_epoch = 0
    no_improve = 0
    t_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        # 若单张图切块总数本身 == 1（例如 256x256 冒烟图），冻结 BN 统计层或允许训练态安全前向
        if len(train_ds) == 1:
            for m in model.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()

        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        n_steps = 0

        for step_idx, (imgs, masks) in enumerate(train_loader, start=1):
            imgs = imgs.to(dev, non_blocking=True)
            masks = masks.to(dev, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                logits = model(imgs)
                loss = criterion(logits, masks) / max(1, grad_accum_steps)

            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if step_idx % max(1, grad_accum_steps) == 0 or step_idx == len(train_loader):
                if scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            running_loss += float(loss.item()) * max(1, grad_accum_steps)
            n_steps += 1

        scheduler.step()

        # 在验证集掩膜上执行整图滑窗验证，避免重叠块重复计权
        if np.any(val_mask):
            val_pred = predict_full_map_seg(
                model,
                cube_hwc,
                num_classes=num_classes,
                tile_size=tile_size,
                stride=tile_size,
                infer_batch_size=max(1, batch_size),
                device=dev,
                use_amp=use_amp,
            )
            val_metrics = compute_classification_metrics(
                label_hw, val_pred, num_classes=num_classes, eval_mask=val_mask, ignore_index=ignore_index
            )
            val_miou = float(val_metrics["mIoU (%)"])
        else:
            val_miou = -running_loss / max(1, n_steps)

        if val_miou > best_val_miou:
            best_val_miou = val_miou
            best_epoch = epoch
            no_improve = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    train_time_sec = time.perf_counter() - t_start
    if ckpt_path.exists():
        model.load_state_dict(torch.load(ckpt_path, map_location=dev, weights_only=True))
    model.eval()

    return {
        "best_epoch": best_epoch,
        "best_val_score": round(best_val_miou, 2),
        "train_time_sec": round(train_time_sec, 2),
        "checkpoint": str(ckpt_path),
    }
