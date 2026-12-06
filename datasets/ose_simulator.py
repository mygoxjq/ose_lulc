"""东方慧眼 (OSE) 波段筛选与高斯光谱响应函数 (SRF) 窄波段模拟工具."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# 东方慧眼 (OSE) 400-1000 nm 区间 16 个可见光-近红外窄波段规格: (中心波长 nm, 半高全宽 FWHM nm)
OSE_VNIR_16_BANDS: List[Tuple[float, float]] = [
    (417.0, 16.0),
    (443.0, 20.0),
    (482.0, 65.0),
    (560.0, 35.0),
    (600.0, 30.0),
    (620.0, 26.0),
    (650.0, 20.0),
    (660.0, 30.0),
    (680.0, 20.0),
    (712.0, 16.0),
    (740.0, 16.0),
    (751.0, 40.0),
    (842.0, 115.0),
    (865.0, 20.0),
    (945.0, 20.0),  # 水汽吸收 40m 通道，可通过 exclude_945nm 控制是否剔除
    (986.0, 16.0),
]


def drop_bad_bands(
    cube_hwc: np.ndarray,
    wavelengths_nm: Optional[Sequence[float]] = None,
    drop_indices: Optional[Sequence[int]] = None,
    drop_wavelengths_nm: Optional[Sequence[float]] = (945.0, 1375.0),
    tol_nm: float = 8.0,
) -> Tuple[np.ndarray, List[int], Optional[List[float]]]:
    """剔除指定的异常波段或水汽/卷云大气吸收通道（如 OSE 的 945 nm、1375 nm 两个 40m 通道）.

    Args:
        cube_hwc: 原始多/高光谱立方体 (H, W, C).
        wavelengths_nm: 长度为 C 的各波段中心波长列表（可选）.
        drop_indices: 需要直接按 0-based 索引剔除的波段列表（可选）.
        drop_wavelengths_nm: 需要按波长匹配剔除的目标中心波长列表（默认 945 nm 与 1375 nm）.
        tol_nm: 波长匹配容差 (nm).

    Returns:
        filtered_cube: 剔除后的立方体 (H, W, C_kept)
        kept_indices: 保留的原始波段索引
        kept_wavelengths: 保留的波段中心波长（若未提供输入波长则为 None）
    """
    c = cube_hwc.shape[2]
    to_remove = set(int(i) for i in (drop_indices or []))

    wl_arr: Optional[np.ndarray] = None
    if wavelengths_nm is not None:
        wl_arr = np.asarray(wavelengths_nm, dtype=np.float64)
        if wl_arr.shape[0] != c:
            raise ValueError(f"wavelengths_nm 长度 ({wl_arr.shape[0]}) 与影像通道数 ({c}) 不一致！")
        if drop_wavelengths_nm:
            for target_wl in drop_wavelengths_nm:
                matched = np.where(np.abs(wl_arr - float(target_wl)) <= tol_nm)[0]
                to_remove.update(int(idx) for idx in matched)

    kept_indices = [i for i in range(c) if i not in to_remove]
    if not kept_indices:
        raise ValueError("所有波段均被剔除，请检查 drop_indices / drop_wavelengths_nm 配置！")

    filtered_cube = np.ascontiguousarray(cube_hwc[:, :, kept_indices], dtype=np.float32)
    kept_wls = [float(wl_arr[i]) for i in kept_indices] if wl_arr is not None else None
    return filtered_cube, kept_indices, kept_wls


def compute_gaussian_srf_weights(
    src_wavelengths_nm: Sequence[float] | np.ndarray,
    target_bands: Sequence[Tuple[float, float]],
) -> np.ndarray:
    """根据源高光谱波长与目标 (中心波长, FWHM) 计算归一化高斯光谱响应矩阵 (K, C_src).

    高斯半高全宽关系: FWHM = 2 * sqrt(2 * ln(2)) * sigma.
    """
    src_wl = np.asarray(src_wavelengths_nm, dtype=np.float64)  # (C_src,)
    if src_wl.ndim != 1 or src_wl.size == 0:
        raise ValueError("src_wavelengths_nm 必须为非空一维波长数组！")

    fwhm_to_sigma = 2.0 * np.sqrt(2.0 * np.log(2.0))
    weights = np.zeros((len(target_bands), src_wl.size), dtype=np.float64)

    for k, (center_nm, fwhm_nm) in enumerate(target_bands):
        if fwhm_nm <= 0:
            raise ValueError(f"第 {k} 个目标波段带宽必须为正数，收到 fwhm_nm={fwhm_nm}")
        sigma = float(fwhm_nm) / fwhm_to_sigma
        resp = np.exp(-0.5 * ((src_wl - float(center_nm)) / sigma) ** 2)
        resp_sum = resp.sum()
        if resp_sum <= 1e-12:
            # 若目标中心波长落在极窄间隙，退化为最近邻单波段采样
            nearest_idx = int(np.argmin(np.abs(src_wl - float(center_nm))))
            resp[nearest_idx] = 1.0
            resp_sum = 1.0
        weights[k] = resp / resp_sum

    return weights.astype(np.float32)


def get_ose_vnir_band_specs(exclude_945nm: bool = True) -> List[Tuple[float, float]]:
    """获取东方慧眼 400-1000nm 窄波段规格列表（15 或 16 波段）."""
    if exclude_945nm:
        return [(c, bw) for (c, bw) in OSE_VNIR_16_BANDS if abs(c - 945.0) > 1e-3]
    return list(OSE_VNIR_16_BANDS)


def simulate_ose_vnir(
    cube_hwc: np.ndarray,
    src_wavelengths_nm: Optional[Sequence[float]] = None,
    src_range_nm: Tuple[float, float] = (400.0, 1000.0),
    exclude_945nm: bool = True,
    custom_bands: Optional[Sequence[Tuple[float, float]]] = None,
    row_chunk: int = 128,
) -> Tuple[np.ndarray, List[float], List[float], np.ndarray]:
    """从连续高光谱立方体（如 WHU-Hi 400-1000nm 270 波段）模拟抽取东方慧眼窄波段数据.

    Args:
        cube_hwc: 输入高光谱影像 (H, W, C_src).
        src_wavelengths_nm: 源影像各通道中心波长 (nm)；若为 None 则在 src_range_nm 内等间距生成.
        src_range_nm: 当未显式提供波长列表时的默认起止波长范围 (默认 400-1000 nm).
        exclude_945nm: 是否排除 945 nm 水汽吸收波段（True 输出 15 波段，False 输出 16 波段）.
        custom_bands: 自定义目标波段 [(center_nm, fwhm_nm), ...]；若为 None 使用内置 OSE 16 波段.
        row_chunk: 按行分块矩阵乘法块大小，控制内存占用.

    Returns:
        sim_cube: 模拟后的多光谱影像 (H, W, K) [float32]
        centers_nm: K 个目标波段中心波长列表
        fwhms_nm: K 个目标波段带宽列表
        srf_weights: 归一化高斯响应权重矩阵 (K, C_src)
    """
    h, w, c_src = cube_hwc.shape
    if src_wavelengths_nm is None:
        src_wl = np.linspace(float(src_range_nm[0]), float(src_range_nm[1]), c_src, dtype=np.float64)
    else:
        src_wl = np.asarray(src_wavelengths_nm, dtype=np.float64)
        if src_wl.shape[0] != c_src:
            raise ValueError(f"src_wavelengths_nm 长度 ({src_wl.shape[0]}) 与影像波段数 ({c_src}) 不匹配！")

    if custom_bands is not None:
        target_specs = [
            (float(c_nm), float(bw_nm))
            for (c_nm, bw_nm) in custom_bands
            if not (exclude_945nm and abs(float(c_nm) - 945.0) <= 1e-3)
        ]
    else:
        target_specs = get_ose_vnir_band_specs(exclude_945nm=exclude_945nm)

    srf_weights = compute_gaussian_srf_weights(src_wl, target_specs)  # (K, C_src)
    k_out = srf_weights.shape[0]
    sim_cube = np.empty((h, w, k_out), dtype=np.float32)
    weight_t = np.ascontiguousarray(srf_weights.T, dtype=np.float32)  # (C_src, K)

    for r0 in range(0, h, row_chunk):
        r1 = min(r0 + row_chunk, h)
        slab = cube_hwc[r0:r1].astype(np.float32, copy=False)  # (B_h, W, C_src)
        sim_cube[r0:r1] = slab @ weight_t

    centers_nm = [c_nm for c_nm, _ in target_specs]
    fwhms_nm = [bw_nm for _, bw_nm in target_specs]
    return sim_cube, centers_nm, fwhms_nm, srf_weights


def apply_band_pipeline(
    cube_hwc: np.ndarray,
    band_cfg: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """根据配置文件统一执行：原图直通 / 异常波段剔除 / OSE 窄波段高斯 SRF 模拟."""
    if not band_cfg:
        return cube_hwc, {"mode": "identity", "out_channels": int(cube_hwc.shape[2])}

    mode = str(band_cfg.get("mode", "identity")).lower()
    if mode == "identity":
        return cube_hwc, {"mode": "identity", "out_channels": int(cube_hwc.shape[2])}

    if mode == "drop_bands":
        out_cube, kept_idx, kept_wls = drop_bad_bands(
            cube_hwc,
            wavelengths_nm=band_cfg.get("wavelengths_nm"),
            drop_indices=band_cfg.get("drop_indices"),
            drop_wavelengths_nm=band_cfg.get("drop_wavelengths_nm", [945.0, 1375.0]),
            tol_nm=float(band_cfg.get("tol_nm", 8.0)),
        )
        return out_cube, {
            "mode": "drop_bands",
            "out_channels": int(out_cube.shape[2]),
            "kept_indices": kept_idx,
            "kept_wavelengths_nm": kept_wls,
        }

    if mode == "simulate_ose":
        custom_raw = band_cfg.get("custom_bands")
        custom_tuples = [tuple(pair) for pair in custom_raw] if custom_raw else None
        src_range = tuple(band_cfg.get("src_range_nm", [400.0, 1000.0]))
        exclude_945 = bool(band_cfg.get("exclude_945nm", True))
        out_cube, centers, fwhms, _ = simulate_ose_vnir(
            cube_hwc,
            src_wavelengths_nm=band_cfg.get("src_wavelengths_nm"),
            src_range_nm=(float(src_range[0]), float(src_range[1])),
            exclude_945nm=exclude_945,
            custom_bands=custom_tuples,
        )
        return out_cube, {
            "mode": "simulate_ose",
            "exclude_945nm": exclude_945,
            "out_channels": int(out_cube.shape[2]),
            "centers_nm": centers,
            "fwhms_nm": fwhms,
        }

    raise ValueError(f"未知的波段处理模式 '{mode}'，支持: 'identity' / 'drop_bands' / 'simulate_ose'")
