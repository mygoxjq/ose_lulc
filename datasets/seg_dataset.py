"""面向 2D 语义分割网络 (UNet / DeepLabV3+ / SegFormer / UNetFormer) 的整图切块与随机裁剪增强 Dataset."""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from .io_utils import build_masked_label_map


def compute_sliding_positions(length: int, tile_size: int, stride: int) -> List[int]:
    """生成完整覆盖边长 length 的滑窗起点列表（尾端自动回退对齐，不遗漏边缘）."""
    if length <= tile_size:
        return [0]
    positions = list(range(0, length - tile_size + 1, stride))
    if positions[-1] != length - tile_size:
        positions.append(length - tile_size)
    return positions


class SegTileDataset(Dataset):
    """支持 ignore_index=0、子集掩膜防泄漏、单景随机裁剪采样 (samples_per_epoch) 与几何增强的分割 Dataset.

    针对单景小幅面高光谱数据集（如 WHU-Hi 系列）:
        当 samples_per_epoch > 0 时，每轮迭代围绕有效训练前景像元动态随机裁剪 samples_per_epoch 次，
        并配合随机水平翻转、垂直翻转与 90 度旋转增强，彻底避免因规则网格切块数过少导致的严重欠拟合。
    """

    def __init__(
        self,
        cube_hwc: np.ndarray,
        split_label_hw: np.ndarray,
        tile_size: int = 256,
        stride: int = 128,
        samples_per_epoch: Optional[int] = None,
        augment: bool = False,
        min_valid_pixels: int = 1,
        ignore_index: int = 0,
    ) -> None:
        super().__init__()
        self.tile_size = int(tile_size)
        self.stride = int(stride)
        self.samples_per_epoch = (
            int(samples_per_epoch) if (samples_per_epoch is not None and int(samples_per_epoch) > 0) else None
        )
        self.augment = bool(augment)
        self.min_valid_pixels = int(min_valid_pixels)
        self.ignore_index = int(ignore_index)

        h, w, _ = cube_hwc.shape
        pad_h = max(0, self.tile_size - h)
        pad_w = max(0, self.tile_size - w)
        if pad_h > 0 or pad_w > 0:
            cube_hwc = np.pad(cube_hwc, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
            split_label_hw = np.pad(
                split_label_hw,
                ((0, pad_h), (0, pad_w)),
                mode="constant",
                constant_values=self.ignore_index,
            )

        self.cube_chw = np.ascontiguousarray(np.transpose(cube_hwc, (2, 0, 1)), dtype=np.float32)
        self.label_hw = np.ascontiguousarray(split_label_hw, dtype=np.int64)

        self.eff_h, self.eff_w = self.label_hw.shape
        self.fg_coords = np.argwhere(self.label_hw != self.ignore_index)

        ys = compute_sliding_positions(self.eff_h, self.tile_size, self.stride)
        xs = compute_sliding_positions(self.eff_w, self.tile_size, self.stride)

        all_tiles: List[Tuple[int, int]] = []
        valid_tiles: List[Tuple[int, int]] = []
        for y0 in ys:
            for x0 in xs:
                all_tiles.append((y0, x0))
                lbl_patch = self.label_hw[y0 : y0 + self.tile_size, x0 : x0 + self.tile_size]
                if int(np.sum(lbl_patch != self.ignore_index)) >= self.min_valid_pixels:
                    valid_tiles.append((y0, x0))

        self.tiles = valid_tiles if valid_tiles else all_tiles

    def __len__(self) -> int:
        if self.samples_per_epoch is not None:
            return self.samples_per_epoch
        return len(self.tiles)

    def _sample_random_crop_origin(self) -> Tuple[int, int]:
        """在整图范围内随机采样包含前景训练标签的裁剪窗口左上角坐标 (y0, x0)."""
        t = self.tile_size
        max_y0 = max(0, self.eff_h - t)
        max_x0 = max(0, self.eff_w - t)
        if max_y0 == 0 and max_x0 == 0:
            return 0, 0

        # 85% 概率以前景训练像元为锚点随机偏移裁剪，保证稀疏标注场景下裁剪块内必有监督信号
        if self.fg_coords.shape[0] > 0 and np.random.rand() < 0.85:
            anchor_idx = np.random.randint(0, self.fg_coords.shape[0])
            fy, fx = int(self.fg_coords[anchor_idx, 0]), int(self.fg_coords[anchor_idx, 1])
            low_y = max(0, fy - t + 1)
            high_y = min(max_y0, fy)
            low_x = max(0, fx - t + 1)
            high_x = min(max_x0, fx)
            y0 = np.random.randint(low_y, high_y + 1) if high_y > low_y else low_y
            x0 = np.random.randint(low_x, high_x + 1) if high_x > low_x else low_x
            return int(y0), int(x0)

        # 其余情况全域均匀随机裁剪，最多尝试 5 次以满足 min_valid_pixels
        for _ in range(5):
            y0 = int(np.random.randint(0, max_y0 + 1))
            x0 = int(np.random.randint(0, max_x0 + 1))
            lbl_patch = self.label_hw[y0 : y0 + t, x0 : x0 + t]
            if int(np.sum(lbl_patch != self.ignore_index)) >= self.min_valid_pixels:
                return y0, x0
        return y0, x0

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.samples_per_epoch is not None:
            y0, x0 = self._sample_random_crop_origin()
        else:
            y0, x0 = self.tiles[index]

        t = self.tile_size
        img = self.cube_chw[:, y0 : y0 + t, x0 : x0 + t]
        lbl = self.label_hw[y0 : y0 + t, x0 : x0 + t]

        if self.augment:
            img = img.copy()
            lbl = lbl.copy()
            # 随机水平翻转
            if np.random.rand() < 0.5:
                img = img[:, :, ::-1]
                lbl = lbl[:, ::-1]
            # 随机垂直翻转
            if np.random.rand() < 0.5:
                img = img[:, ::-1, :]
                lbl = lbl[::-1, :]
            # 随机 90° 倍数旋转 (0°, 90°, 180°, 270°)
            k_rot = np.random.randint(0, 4)
            if k_rot > 0:
                img = np.rot90(img, k=k_rot, axes=(1, 2))
                lbl = np.rot90(lbl, k=k_rot, axes=(0, 1))
            img = np.ascontiguousarray(img)
            lbl = np.ascontiguousarray(lbl)
        else:
            img = np.ascontiguousarray(img)
            lbl = np.ascontiguousarray(lbl)

        return torch.from_numpy(img), torch.from_numpy(lbl)


def build_seg_datasets(
    cube_hwc: np.ndarray,
    label_hw: np.ndarray,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    tile_size: int = 256,
    train_stride: int = 128,
    val_stride: int = 256,
    samples_per_epoch: Optional[int] = 128,
    ignore_index: int = 0,
) -> Tuple[SegTileDataset, SegTileDataset]:
    """构建严格屏蔽验证/测试像元标签的训练与验证 SegTileDataset."""
    train_lbl = build_masked_label_map(label_hw, train_mask, ignore_index=ignore_index)
    val_lbl = build_masked_label_map(label_hw, val_mask, ignore_index=ignore_index)

    train_ds = SegTileDataset(
        cube_hwc,
        train_lbl,
        tile_size=tile_size,
        stride=train_stride,
        samples_per_epoch=samples_per_epoch,
        augment=True,
        min_valid_pixels=1,
        ignore_index=ignore_index,
    )
    val_ds = SegTileDataset(
        cube_hwc,
        val_lbl,
        tile_size=tile_size,
        stride=val_stride,
        samples_per_epoch=None,
        augment=False,
        min_valid_pixels=1,
        ignore_index=ignore_index,
    )
    return train_ds, val_ds
