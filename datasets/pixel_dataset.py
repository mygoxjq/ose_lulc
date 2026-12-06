"""面向传统机器学习（RF / XGBoost）的像元级分层采样器."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


def sample_pixels(
    cube_hwc: np.ndarray,
    label_hw: np.ndarray,
    mask: np.ndarray,
    max_samples: Optional[int] = 100000,
    max_per_class: Optional[int] = None,
    stratified: bool = True,
    seed: int = 42,
    ignore_index: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """从指定掩膜中提取像元光谱特征 X (N, C)、0-based 类别标签 y (N,) 与坐标 coords (N, 2).

    约定:
        原始标签中 0 为背景 (ignore_index=0)，有效前景类别为 1..K；
        返回的 y 自动平移为 0..K-1，方便 RandomForest / XGBoost 直接训练。
    """
    valid_mask = (mask > 0) & (label_hw != ignore_index)
    coords = np.argwhere(valid_mask)
    if coords.shape[0] == 0:
        raise ValueError("当前掩膜下没有有效前景像元可供采样！")

    raw_labels = label_hw[coords[:, 0], coords[:, 1]]
    rng = np.random.default_rng(seed)

    # 1) 按单类上限裁剪
    if max_per_class is not None and max_per_class > 0:
        selected_idx = []
        for cls_id in np.unique(raw_labels):
            cls_idx = np.where(raw_labels == cls_id)[0]
            if cls_idx.size > max_per_class:
                cls_idx = rng.choice(cls_idx, size=max_per_class, replace=False)
            selected_idx.append(cls_idx)
        keep = np.concatenate(selected_idx, axis=0)
        rng.shuffle(keep)
        coords = coords[keep]
        raw_labels = raw_labels[keep]

    # 2) 按总像元数上限分层采样，防止大幅面影像撑爆内存同时保护小样本细粒度地物
    if max_samples is not None and max_samples > 0 and coords.shape[0] > max_samples:
        if stratified:
            classes, counts = np.unique(raw_labels, return_counts=True)
            n_total = coords.shape[0]
            min_quota = max(5, max_samples // max(1, len(classes) * 20))
            quotas = np.maximum(
                np.minimum(counts, min_quota),
                np.floor(counts.astype(np.float64) / n_total * max_samples).astype(np.int64),
            )
            quotas = np.minimum(quotas, counts)

            # 若保底配额导致略微超出 max_samples，从大类中按比例微调回落
            while int(quotas.sum()) > max_samples:
                largest = int(np.argmax(quotas))
                if quotas[largest] <= 1:
                    break
                diff = min(int(quotas.sum()) - max_samples, max(1, int(quotas[largest]) // 10))
                quotas[largest] -= diff

            selected_idx = []
            for cls_id, q in zip(classes, quotas):
                cls_idx = np.where(raw_labels == cls_id)[0]
                if cls_idx.size > q:
                    cls_idx = rng.choice(cls_idx, size=int(q), replace=False)
                selected_idx.append(cls_idx)
            keep = np.concatenate(selected_idx, axis=0)
            rng.shuffle(keep)
        else:
            keep = rng.choice(coords.shape[0], size=max_samples, replace=False)

        coords = coords[keep]
        raw_labels = raw_labels[keep]

    features = cube_hwc[coords[:, 0], coords[:, 1]].astype(np.float32, copy=False)
    labels_zero_based = (raw_labels - 1).astype(np.int64, copy=False)
    return features, labels_zero_based, coords.astype(np.int32, copy=False)
