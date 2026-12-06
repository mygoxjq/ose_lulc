"""面向高光谱空谱分类网络 (SSRN / HybridSN / SpectralFormer) 的单像元邻域切片 Dataset."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from .pixel_dataset import sample_pixels


def pad_cube_chw(cube_hwc: np.ndarray, patch_size: int) -> np.ndarray:
    """将 (H, W, C) 立方体经边界反射填充后转换为连续内存的 (C, H+2r, W+2r) 数组."""
    if patch_size % 2 == 0 or patch_size < 3:
        raise ValueError(f"patch_size 必须为 >=3 的奇数（如 9, 11, 13），收到: {patch_size}")
    r = patch_size // 2
    padded_hwc = np.pad(cube_hwc, ((r, r), (r, r), (0, 0)), mode="reflect")
    return np.ascontiguousarray(np.transpose(padded_hwc, (2, 0, 1)), dtype=np.float32)


class HSIPatchDataset(Dataset):
    """按需切片的低内存高光谱邻域 Dataset，输出形状统一为 (C, P, P) 与 0-based 类别索引."""

    def __init__(
        self,
        padded_cube_chw: np.ndarray,
        coords: np.ndarray,
        labels_zero_based: np.ndarray,
        patch_size: int = 11,
        augment: bool = False,
    ) -> None:
        super().__init__()
        self.padded_cube_chw = padded_cube_chw
        self.coords = coords.astype(np.int32, copy=False)
        self.labels = labels_zero_based.astype(np.int64, copy=False)
        self.patch_size = int(patch_size)
        self.augment = bool(augment)

    def __len__(self) -> int:
        return int(self.coords.shape[0])

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        r, c = int(self.coords[index, 0]), int(self.coords[index, 1])
        p = self.patch_size
        # 由于 padded_cube_chw 已向四周反射填充 r=p//2，原始坐标 (r, c) 恰好对应邻域左上角 (r, c)
        patch = self.padded_cube_chw[:, r : r + p, c : c + p]

        if self.augment:
            patch = patch.copy()
            if np.random.rand() < 0.5:
                patch = patch[:, :, ::-1]
            if np.random.rand() < 0.5:
                patch = patch[:, ::-1, :]
            k_rot = np.random.randint(0, 4)
            if k_rot > 0:
                patch = np.rot90(patch, k=k_rot, axes=(1, 2))
            patch = np.ascontiguousarray(patch)
        else:
            patch = np.ascontiguousarray(patch)

        return torch.from_numpy(patch), torch.tensor(self.labels[index], dtype=torch.long)


def build_hsi_patch_datasets(
    cube_hwc: np.ndarray,
    label_hw: np.ndarray,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    test_mask: np.ndarray,
    patch_size: int = 11,
    max_train_samples: Optional[int] = 80000,
    max_val_samples: Optional[int] = 30000,
    max_test_samples: Optional[int] = None,
    seed: int = 42,
    ignore_index: int = 0,
) -> Tuple[HSIPatchDataset, HSIPatchDataset, HSIPatchDataset, np.ndarray]:
    """共享单份反射填充底图，构建训练/验证/测试三个 HSIPatchDataset."""
    padded_chw = pad_cube_chw(cube_hwc, patch_size=patch_size)

    _, y_tr, coords_tr = sample_pixels(
        cube_hwc, label_hw, train_mask, max_samples=max_train_samples, stratified=True, seed=seed, ignore_index=ignore_index
    )
    _, y_va, coords_va = sample_pixels(
        cube_hwc, label_hw, val_mask, max_samples=max_val_samples, stratified=True, seed=seed + 1, ignore_index=ignore_index
    )
    _, y_te, coords_te = sample_pixels(
        cube_hwc, label_hw, test_mask, max_samples=max_test_samples, stratified=True, seed=seed + 2, ignore_index=ignore_index
    )

    train_ds = HSIPatchDataset(padded_chw, coords_tr, y_tr, patch_size=patch_size, augment=True)
    val_ds = HSIPatchDataset(padded_chw, coords_va, y_va, patch_size=patch_size, augment=False)
    test_ds = HSIPatchDataset(padded_chw, coords_te, y_te, patch_size=patch_size, augment=False)
    return train_ds, val_ds, test_ds, padded_chw
