"""3D/空谱高光谱分类网络统一训练与分批低显存整图逐像元邻域推理引擎."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from datasets.patch_dataset import build_hsi_patch_datasets, pad_cube_chw
from .profiler import resolve_amp_dtype


@torch.no_grad()
def _evaluate_patch_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
) -> float:
    """快速计算验证集 Patch 分类总体准确率 OA (%)."""
    model.eval()
    correct = 0
    total = 0
    for patches, labels in loader:
        patches = patches.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
            logits = model(patches)
        preds = logits.argmax(dim=1)
        correct += int((preds == labels).sum().item())
        total += int(labels.numel())
    return (correct / max(1, total)) * 100.0


@torch.no_grad()
def predict_full_map_hsi(
    model: nn.Module,
    cube_hwc: np.ndarray,
    patch_size: int = 11,
    infer_batch_size: int = 1024,
    active_mask: Optional[np.ndarray] = None,
    device: torch.device | str = "cuda",
    use_amp: bool = True,
    padded_cube_chw: Optional[np.ndarray] = None,
) -> np.ndarray:
    """流式分批对整幅影像 (或指定前景掩膜) 执行邻域切片推理，输出 1-based 类别图 (H, W)."""
    dev = torch.device(device if (str(device).startswith("cuda") and torch.cuda.is_available()) else "cpu")
    amp_enabled, amp_dtype = resolve_amp_dtype(use_amp=use_amp, device=dev)
    model = model.to(dev).eval()

    h, w, c_in = cube_hwc.shape
    padded_chw = padded_cube_chw if padded_cube_chw is not None else pad_cube_chw(cube_hwc, patch_size=patch_size)
    p = int(patch_size)

    # 全图推理走向量化按行条带 unfold，消除逐像元 Python 循环开销且显存恒定可控
    if active_mask is None:
        pred_map = np.empty((h, w), dtype=np.int64)
        rows_per_step = max(1, int(infer_batch_size) // max(1, w))
        for r0 in range(0, h, rows_per_step):
            r1 = min(r0 + rows_per_step, h)
            # padded_chw 形状为 (C, H + p - 1, W + p - 1)，行区间 [r0, r1 + p - 1) 恰好覆盖 [r0, r1) 所有邻域
            slab_t = torch.from_numpy(padded_chw[:, r0 : r1 + p - 1, :]).to(dev, non_blocking=True)
            grid = slab_t.unfold(1, p, 1).unfold(2, p, 1)  # (C, r1-r0, W, P, P)
            batch_t = grid.permute(1, 2, 0, 3, 4).contiguous().view(-1, c_in, p, p)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                logits = model(batch_t)
            preds_1based = (logits.argmax(dim=1).view(r1 - r0, w) + 1).cpu().numpy().astype(np.int64)
            pred_map[r0:r1] = preds_1based
        return pred_map

    coords = np.argwhere(active_mask > 0)
    pred_map = np.zeros((h, w), dtype=np.int64)
    n_pts = coords.shape[0]

    for start in range(0, n_pts, infer_batch_size):
        end = min(start + infer_batch_size, n_pts)
        batch_rc = coords[start:end]
        batch_np = np.stack(
            [padded_chw[:, int(r) : int(r) + p, int(c) : int(c) + p] for r, c in batch_rc],
            axis=0,
        )
        batch_t = torch.from_numpy(batch_np).to(dev, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
            logits = model(batch_t)
        preds_1based = logits.argmax(dim=1).cpu().numpy().astype(np.int64) + 1
        pred_map[batch_rc[:, 0], batch_rc[:, 1]] = preds_1based

    return pred_map


def train_hsi_model(
    model: nn.Module,
    cube_hwc: np.ndarray,
    label_hw: np.ndarray,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    test_mask: np.ndarray,
    save_dir: str | Path,
    model_name: str,
    patch_size: int = 11,
    epochs: int = 50,
    batch_size: int = 64,
    grad_accum_steps: int = 1,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 12,
    max_train_samples: Optional[int] = 80000,
    max_val_samples: Optional[int] = 30000,
    use_amp: bool = True,
    seed: int = 42,
    ignore_index: int = 0,
    device: torch.device | str = "cuda",
) -> Dict[str, Any]:
    """训练高光谱空谱分类模型（支持早停、余弦退火、梯度累积、bf16 AMP 与最佳权重恢复）."""
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"{model_name}_best.pt"

    dev = torch.device(device if (str(device).startswith("cuda") and torch.cuda.is_available()) else "cpu")
    amp_enabled, amp_dtype = resolve_amp_dtype(use_amp=use_amp, device=dev)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_enabled and amp_dtype == torch.float16))

    train_ds, val_ds, _, padded_chw = build_hsi_patch_datasets(
        cube_hwc,
        label_hw,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        patch_size=patch_size,
        max_train_samples=max_train_samples,
        max_val_samples=max_val_samples,
        seed=seed,
        ignore_index=ignore_index,
    )

    drop_last = len(train_ds) > batch_size and (len(train_ds) % batch_size == 1)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(dev.type == "cuda"),
        drop_last=drop_last,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=max(batch_size, 128),
        shuffle=False,
        num_workers=0,
        pin_memory=(dev.type == "cuda"),
    )

    model = model.to(dev)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=lr * 0.01)

    best_val_oa = -1.0
    best_epoch = 0
    no_improve = 0
    t_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        for step_idx, (patches, labels) in enumerate(train_loader, start=1):
            patches = patches.to(dev, non_blocking=True)
            labels = labels.to(dev, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                logits = model(patches)
                loss = criterion(logits, labels) / max(1, grad_accum_steps)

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

        scheduler.step()

        val_oa = _evaluate_patch_loader(model, val_loader, dev, amp_enabled, amp_dtype)
        if val_oa > best_val_oa:
            best_val_oa = val_oa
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
        "best_val_score": round(best_val_oa, 2),
        "train_time_sec": round(train_time_sec, 2),
        "checkpoint": str(ckpt_path),
        "padded_chw": padded_chw,
    }
