"""统一读取遥感 .tif / .mat / .npy 数据、构建数据划分掩膜与防泄漏光谱归一化."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import scipy.io as sio


def _read_single_array(
    path: Path,
    expected_ndim: int,
    mat_key: Optional[str] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """读取单个影像立方体 (expected_ndim=3) 或二维标签/掩膜 (expected_ndim=2)."""
    suffix = path.suffix.lower()
    meta: Dict[str, Any] = {"source_path": str(path), "format": suffix}

    if suffix in (".tif", ".tiff"):
        import rasterio

        with rasterio.open(path) as src:
            arr = src.read()  # (C, H, W)
            meta["crs"] = src.crs
            meta["transform"] = src.transform
            meta["nodata"] = src.nodata
            meta["profile"] = dict(src.profile)

        if expected_ndim == 3:
            # rasterio 默认返回 (C, H, W)，统一转换为 (H, W, C)
            arr_hwc = np.transpose(arr, (1, 2, 0)).astype(np.float32, copy=False)
            if meta["nodata"] is not None and np.isfinite(meta["nodata"]):
                arr_hwc = np.where(arr_hwc == meta["nodata"], 0.0, arr_hwc)
            arr_hwc = np.nan_to_num(arr_hwc, nan=0.0, posinf=0.0, neginf=0.0)
            return arr_hwc, meta

        # 二维标签或掩膜读取第 1 个波段
        arr_hw = arr[0]
        if meta["nodata"] is not None and np.isfinite(meta["nodata"]):
            arr_hw = np.where(arr_hw == meta["nodata"], 0, arr_hw)
        arr_hw = np.nan_to_num(arr_hw, nan=0.0).astype(np.int64, copy=False)
        arr_hw = np.where(arr_hw < 0, 0, arr_hw)
        return arr_hw, meta

    if suffix == ".mat":
        mat_dict = sio.loadmat(str(path))
        valid_items = {
            k: v
            for k, v in mat_dict.items()
            if not k.startswith("__") and isinstance(v, np.ndarray)
        }
        if not valid_items:
            raise ValueError(f".mat 文件中未找到有效的 numpy 数组: {path}")

        if mat_key is not None:
            if mat_key not in valid_items:
                raise KeyError(
                    f"指定的键 '{mat_key}' 不存在于 {path}，可用键: {list(valid_items.keys())}"
                )
            arr = valid_items[mat_key]
            meta["mat_key"] = mat_key
        else:
            candidates = [
                (k, v) for k, v in valid_items.items() if v.ndim == expected_ndim
            ]
            if not candidates and expected_ndim == 2:
                # 兼容 (H, W, 1) 形式的标签
                candidates = [
                    (k, np.squeeze(v))
                    for k, v in valid_items.items()
                    if np.squeeze(v).ndim == 2
                ]
            if not candidates:
                raise ValueError(
                    f"在 {path} 中未找到维度为 {expected_ndim} 的数组，可用键与形状: "
                    f"{ {k: v.shape for k, v in valid_items.items()} }"
                )
            # 选择元素总数最大的主数组（适配 WHU-Hi 系列数据）
            chosen_key, arr = max(candidates, key=lambda kv: kv[1].size)
            meta["mat_key"] = chosen_key

        if expected_ndim == 3:
            arr_hwc = np.nan_to_num(
                arr.astype(np.float32, copy=False), nan=0.0, posinf=0.0, neginf=0.0
            )
            return arr_hwc, meta

        arr_hw = np.squeeze(arr).astype(np.int64, copy=False)
        arr_hw = np.where(arr_hw < 0, 0, arr_hw)
        return arr_hw, meta

    if suffix == ".npy":
        arr = np.load(str(path))
        if expected_ndim == 3:
            if arr.ndim != 3:
                raise ValueError(f"期望 3D 影像立方体 (H, W, C)，实际形状为 {arr.shape}")
            return np.nan_to_num(arr.astype(np.float32, copy=False)), meta
        arr_hw = np.squeeze(arr).astype(np.int64, copy=False)
        if arr_hw.ndim != 2:
            raise ValueError(f"期望 2D 标签图 (H, W)，实际形状为 {arr.shape}")
        return np.where(arr_hw < 0, 0, arr_hw), meta

    raise ValueError(f"不支持的文件格式 '{suffix}'（仅支持 .tif/.tiff/.mat/.npy）: {path}")


def load_raster_or_mat(
    image_path: str | Path,
    label_path: str | Path,
    data_key: Optional[str] = None,
    gt_key: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """统一读取影像与标签，返回 (cube_hwc [float32], label_hw [int64], meta).

    标签约定:
        0 表示背景/未标注像元 (ignore_index=0)；
        1..K 表示 K 类目标地物。
    """
    img_p = Path(image_path)
    lbl_p = Path(label_path)
    if not img_p.exists():
        raise FileNotFoundError(f"影像文件不存在: {img_p}")
    if not lbl_p.exists():
        raise FileNotFoundError(f"标签文件不存在: {lbl_p}")

    cube_hwc, img_meta = _read_single_array(img_p, expected_ndim=3, mat_key=data_key)
    label_hw, lbl_meta = _read_single_array(lbl_p, expected_ndim=2, mat_key=gt_key)

    if cube_hwc.shape[:2] != label_hw.shape[:2]:
        raise ValueError(
            f"影像空间尺寸 {cube_hwc.shape[:2]} 与标签尺寸 {label_hw.shape[:2]} 不一致！"
        )

    img_meta["label_meta"] = lbl_meta
    img_meta["height"], img_meta["width"], img_meta["raw_channels"] = cube_hwc.shape
    return cube_hwc, label_hw, img_meta


def save_prediction_tif(
    pred_hw: np.ndarray,
    save_path: str | Path,
    reference_meta: Optional[Dict[str, Any]] = None,
) -> None:
    """将整图分类预测结果 (H, W) 导出为单波段 GeoTIFF."""
    import rasterio
    from rasterio.transform import Affine

    out_p = Path(save_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    h, w = pred_hw.shape
    dtype = rasterio.uint8 if int(pred_hw.max()) < 255 else rasterio.uint16

    profile: Dict[str, Any] = {
        "driver": "GTiff",
        "height": h,
        "width": w,
        "count": 1,
        "dtype": dtype,
        "compress": "lzw",
    }
    if reference_meta and reference_meta.get("crs") is not None:
        profile["crs"] = reference_meta["crs"]
    if reference_meta and reference_meta.get("transform") is not None:
        profile["transform"] = reference_meta["transform"]
    else:
        profile["transform"] = Affine.identity()

    with rasterio.open(out_p, "w", **profile) as dst:
        dst.write(pred_hw.astype(dtype, copy=False), 1)


def load_split_masks(
    train_mask_path: str | Path,
    val_mask_path: str | Path,
    test_mask_path: str | Path,
    label_hw: Optional[np.ndarray] = None,
    ignore_index: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """从外部文件加载固定的训练/验证/测试布尔掩膜，并严格校验无重叠泄漏."""
    train_raw, _ = _read_single_array(Path(train_mask_path), expected_ndim=2)
    val_raw, _ = _read_single_array(Path(val_mask_path), expected_ndim=2)
    test_raw, _ = _read_single_array(Path(test_mask_path), expected_ndim=2)

    train_mask = train_raw > 0
    val_mask = val_raw > 0
    test_mask = test_raw > 0

    if label_hw is not None:
        valid_fg = label_hw != ignore_index
        train_mask = train_mask & valid_fg
        val_mask = val_mask & valid_fg
        test_mask = test_mask & valid_fg

    if np.any(train_mask & val_mask) or np.any(train_mask & test_mask) or np.any(val_mask & test_mask):
        raise ValueError("检测到外部划分掩膜之间存在重叠像元（数据泄漏风险），已终止！")

    return train_mask, val_mask, test_mask


def create_stratified_splits(
    label_hw: np.ndarray,
    train_ratio: float = 0.10,
    val_ratio: float = 0.05,
    min_train_per_class: int = 5,
    min_val_per_class: int = 2,
    split_mode: str = "stratified_pixel",
    block_size: int = 16,
    seed: int = 42,
    ignore_index: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """在前景标注像元上生成互不重叠的 (train_mask, val_mask, test_mask).

    支持两种划分模式:
        - 'stratified_pixel': 按类别分层随机像元划分（高光谱公开基准常用）
        - 'spatial_block': 按空间网格块分层划分（抑制相邻像元空间自相关泄漏）
    """
    if not (0.0 < train_ratio < 1.0) or not (0.0 <= val_ratio < 1.0) or (train_ratio + val_ratio >= 1.0):
        raise ValueError(f"非法的划分比例: train_ratio={train_ratio}, val_ratio={val_ratio}")

    rng = np.random.default_rng(seed)
    h, w = label_hw.shape
    train_mask = np.zeros((h, w), dtype=bool)
    val_mask = np.zeros((h, w), dtype=bool)
    test_mask = np.zeros((h, w), dtype=bool)

    classes = sorted(int(c) for c in np.unique(label_hw) if int(c) != ignore_index)
    if not classes:
        raise ValueError("标签图中未找到任何非背景前景类别！")

    if split_mode == "spatial_block":
        # 将图像划分为 block_size x block_size 的空间块，按块内主导类别分层分配
        n_bh = (h + block_size - 1) // block_size
        n_bw = (w + block_size - 1) // block_size
        class_blocks: Dict[int, list[Tuple[int, int]]] = {c: [] for c in classes}

        for bi in range(n_bh):
            for bj in range(n_bw):
                patch = label_hw[
                    bi * block_size : min((bi + 1) * block_size, h),
                    bj * block_size : min((bj + 1) * block_size, w),
                ]
                fg_vals = patch[patch != ignore_index]
                if fg_vals.size == 0:
                    continue
                vals, counts = np.unique(fg_vals, return_counts=True)
                dom_cls = int(vals[int(np.argmax(counts))])
                class_blocks[dom_cls].append((bi, bj))

        for cls_id, blocks in class_blocks.items():
            if not blocks:
                continue
            perm = rng.permutation(len(blocks))
            n_total = len(blocks)
            n_tr = max(1, int(round(n_total * train_ratio))) if n_total >= 3 else max(1, n_total - 1)
            n_va = max(1, int(round(n_total * val_ratio))) if (val_ratio > 0 and n_total - n_tr >= 2) else 0
            n_tr = min(n_tr, max(1, n_total - n_va - 1)) if n_total >= 3 else n_tr

            for rank, idx in enumerate(perm):
                bi, bj = blocks[int(idx)]
                ys = slice(bi * block_size, min((bi + 1) * block_size, h))
                xs = slice(bj * block_size, min((bj + 1) * block_size, w))
                valid_blk = label_hw[ys, xs] != ignore_index
                if rank < n_tr:
                    train_mask[ys, xs] |= valid_blk
                elif rank < n_tr + n_va:
                    val_mask[ys, xs] |= valid_blk
                else:
                    test_mask[ys, xs] |= valid_blk

        # 严格保持空间块隔离的兜底检查：若某次要类别在所有块中均非主导类导致某子集缺失，
        # 优先整块迁移包含该类别的网格块；若该类别仅存在于单一网格块内，则沿空间主轴连续切分而非随机散点抽样
        for cls_id in classes:
            cls_coords = np.argwhere(label_hw == cls_id)
            if cls_coords.shape[0] < 3:
                continue

            if not np.any(train_mask & (label_hw == cls_id)):
                # 寻找在 test_mask 中包含该类别的网格块（选总像元损失最小的一个整块划入 train_mask）
                cand_blocks = []
                for bi in range(n_bh):
                    for bj in range(n_bw):
                        ys = slice(bi * block_size, min((bi + 1) * block_size, h))
                        xs = slice(bj * block_size, min((bj + 1) * block_size, w))
                        c_in_te = int(np.sum(test_mask[ys, xs] & (label_hw[ys, xs] == cls_id)))
                        if c_in_te > 0:
                            cand_blocks.append((int(np.sum(test_mask[ys, xs])), c_in_te, bi, bj))
                if len(cand_blocks) >= 2:
                    cand_blocks.sort(key=lambda item: item[0])
                    _, _, bi, bj = cand_blocks[0]
                    ys = slice(bi * block_size, min((bi + 1) * block_size, h))
                    xs = slice(bj * block_size, min((bj + 1) * block_size, w))
                    valid_blk = label_hw[ys, xs] != ignore_index
                    test_mask[ys, xs] = False
                    val_mask[ys, xs] = False
                    train_mask[ys, xs] |= valid_blk
                else:
                    # 仅存于单一块时，沿空间长轴做连续半区切分，避免散点混杂
                    span_r = int(cls_coords[:, 0].max() - cls_coords[:, 0].min())
                    span_c = int(cls_coords[:, 1].max() - cls_coords[:, 1].min())
                    axis = 0 if span_r >= span_c else 1
                    order = np.argsort(cls_coords[:, axis])
                    sorted_pts = cls_coords[order]
                    cut_tr = max(1, int(round(sorted_pts.shape[0] * train_ratio)))
                    tr_pts = sorted_pts[:cut_tr]
                    test_mask[tr_pts[:, 0], tr_pts[:, 1]] = False
                    val_mask[tr_pts[:, 0], tr_pts[:, 1]] = False
                    train_mask[tr_pts[:, 0], tr_pts[:, 1]] = True

            if val_ratio > 0 and not np.any(val_mask & (label_hw == cls_id)):
                te_pts = np.argwhere(test_mask & (label_hw == cls_id))
                if te_pts.shape[0] >= 2:
                    span_r = int(te_pts[:, 0].max() - te_pts[:, 0].min())
                    span_c = int(te_pts[:, 1].max() - te_pts[:, 1].min())
                    axis = 0 if span_r >= span_c else 1
                    sorted_te = te_pts[np.argsort(te_pts[:, axis])]
                    cut_va = max(1, min(sorted_te.shape[0] - 1, int(round(sorted_te.shape[0] * (val_ratio / max(1e-6, 1.0 - train_ratio))))))
                    va_pts = sorted_te[:cut_va]
                    test_mask[va_pts[:, 0], va_pts[:, 1]] = False
                    val_mask[va_pts[:, 0], va_pts[:, 1]] = True

    elif split_mode == "stratified_pixel":
        for cls_id in classes:
            coords = np.argwhere(label_hw == cls_id)
            n = coords.shape[0]
            perm = rng.permutation(n)
            coords = coords[perm]

            if n < 3:
                train_mask[coords[:, 0], coords[:, 1]] = True
                continue

            n_tr = max(min_train_per_class, int(round(n * train_ratio)))
            n_va = max(min_val_per_class, int(round(n * val_ratio))) if val_ratio > 0 else 0

            # 确保测试集至少保留样本
            if n_tr + n_va >= n:
                n_tr = max(1, int(n * train_ratio))
                n_va = max(1, int(n * val_ratio)) if (val_ratio > 0 and n >= 3) else 0
                if n_tr + n_va >= n:
                    n_va = 1 if (val_ratio > 0 and n >= 3) else 0
                    n_tr = max(1, n - n_va - 1)

            tr_pts = coords[:n_tr]
            va_pts = coords[n_tr : n_tr + n_va]
            te_pts = coords[n_tr + n_va :]

            train_mask[tr_pts[:, 0], tr_pts[:, 1]] = True
            if va_pts.shape[0] > 0:
                val_mask[va_pts[:, 0], va_pts[:, 1]] = True
            if te_pts.shape[0] > 0:
                test_mask[te_pts[:, 0], te_pts[:, 1]] = True
    else:
        raise ValueError(f"未知的 split_mode: {split_mode}，可选 'stratified_pixel' 或 'spatial_block'")

    assert not np.any(train_mask & val_mask), "训练/验证掩膜存在重叠！"
    assert not np.any(train_mask & test_mask), "训练/测试掩膜存在重叠！"
    assert not np.any(val_mask & test_mask), "验证/测试掩膜存在重叠！"
    assert not np.any((train_mask | val_mask | test_mask) & (label_hw == ignore_index)), "前景掩膜混入背景像元！"

    return train_mask, val_mask, test_mask


def build_masked_label_map(
    label_hw: np.ndarray,
    active_mask: np.ndarray,
    ignore_index: int = 0,
) -> np.ndarray:
    """仅保留 active_mask 位置的标签，其余位置全部置为 ignore_index (防切块泄漏)."""
    out = np.full_like(label_hw, fill_value=ignore_index, dtype=np.int64)
    out[active_mask] = label_hw[active_mask]
    return out


class SpectralNormalizer:
    """严格防数据泄漏的逐波段归一化器.

    所有统计量（均值、标准差、分位数上下界）严格仅在 train_mask == True 的训练像元上拟合，
    再统一应用到训练、验证、测试与整图推理。
    """

    def __init__(
        self,
        mode: str = "zscore",
        q_low: float = 1.0,
        q_high: float = 99.0,
        eps: float = 1e-6,
    ) -> None:
        if mode not in ("zscore", "percentile_minmax", "percentile_zscore"):
            raise ValueError(
                f"不支持的归一化模式 '{mode}'，可选 'zscore' / 'percentile_minmax' / 'percentile_zscore'"
            )
        self.mode = mode
        self.q_low = float(q_low)
        self.q_high = float(q_high)
        self.eps = float(eps)

        self.mean_: Optional[np.ndarray] = None
        self.std_: Optional[np.ndarray] = None
        self.p_low_: Optional[np.ndarray] = None
        self.p_high_: Optional[np.ndarray] = None
        self.n_fitted_pixels_: int = 0

    def fit(self, cube_hwc: np.ndarray, train_mask: np.ndarray) -> "SpectralNormalizer":
        """仅在训练集掩膜像元上拟合统计量."""
        if train_mask.dtype != bool:
            train_mask = train_mask > 0
        if cube_hwc.shape[:2] != train_mask.shape:
            raise ValueError("cube_hwc 空间尺寸与 train_mask 不一致！")

        train_pixels = cube_hwc[train_mask].astype(np.float64, copy=False)
        if train_pixels.shape[0] == 0:
            raise ValueError("train_mask 中有效训练像元数为 0，无法拟合归一化器！")

        self.n_fitted_pixels_ = int(train_pixels.shape[0])

        if self.mode == "zscore":
            self.mean_ = train_pixels.mean(axis=0).astype(np.float32)
            self.std_ = np.maximum(train_pixels.std(axis=0), self.eps).astype(np.float32)
        elif self.mode == "percentile_minmax":
            self.p_low_ = np.percentile(train_pixels, self.q_low, axis=0).astype(np.float32)
            self.p_high_ = np.percentile(train_pixels, self.q_high, axis=0).astype(np.float32)
        elif self.mode == "percentile_zscore":
            self.p_low_ = np.percentile(train_pixels, self.q_low, axis=0).astype(np.float32)
            self.p_high_ = np.percentile(train_pixels, self.q_high, axis=0).astype(np.float32)
            clipped = np.clip(train_pixels, self.p_low_, self.p_high_)
            self.mean_ = clipped.mean(axis=0).astype(np.float32)
            self.std_ = np.maximum(clipped.std(axis=0), self.eps).astype(np.float32)

        return self

    def transform(self, cube_hwc: np.ndarray, row_chunk: int = 256) -> np.ndarray:
        """按行分块执行归一化转换，降低大幅面影像内存峰值."""
        if self.n_fitted_pixels_ == 0:
            raise RuntimeError("SpectralNormalizer 尚未调用 fit()，禁止转换！")

        h, w, c = cube_hwc.shape
        out = np.empty((h, w, c), dtype=np.float32)

        for r0 in range(0, h, row_chunk):
            r1 = min(r0 + row_chunk, h)
            slab = cube_hwc[r0:r1].astype(np.float32, copy=False)
            if self.mode == "zscore":
                out[r0:r1] = (slab - self.mean_) / self.std_
            elif self.mode == "percentile_minmax":
                denom = np.maximum(self.p_high_ - self.p_low_, self.eps)
                out[r0:r1] = (np.clip(slab, self.p_low_, self.p_high_) - self.p_low_) / denom
            elif self.mode == "percentile_zscore":
                clipped = np.clip(slab, self.p_low_, self.p_high_)
                out[r0:r1] = (clipped - self.mean_) / self.std_

        return out

    def fit_transform(self, cube_hwc: np.ndarray, train_mask: np.ndarray) -> np.ndarray:
        return self.fit(cube_hwc, train_mask).transform(cube_hwc)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "q_low": self.q_low,
            "q_high": self.q_high,
            "eps": self.eps,
            "n_fitted_pixels": self.n_fitted_pixels_,
            "mean": None if self.mean_ is None else self.mean_.tolist(),
            "std": None if self.std_ is None else self.std_.tolist(),
            "p_low": None if self.p_low_ is None else self.p_low_.tolist(),
            "p_high": None if self.p_high_ is None else self.p_high_.tolist(),
        }

    def save(self, json_path: str | Path) -> None:
        p = Path(json_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, json_path: str | Path) -> "SpectralNormalizer":
        data = json.loads(Path(json_path).read_text(encoding="utf-8"))
        norm = cls(
            mode=data["mode"],
            q_low=data["q_low"],
            q_high=data["q_high"],
            eps=data["eps"],
        )
        norm.n_fitted_pixels_ = int(data["n_fitted_pixels"])
        norm.mean_ = None if data["mean"] is None else np.array(data["mean"], dtype=np.float32)
        norm.std_ = None if data["std"] is None else np.array(data["std"], dtype=np.float32)
        norm.p_low_ = None if data["p_low"] is None else np.array(data["p_low"], dtype=np.float32)
        norm.p_high_ = None if data["p_high"] is None else np.array(data["p_high"], dtype=np.float32)
        return norm
