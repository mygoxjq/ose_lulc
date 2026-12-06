"""本地 RTX 4060 (8GB) 离线全流程冒烟验证脚本 (Smoke Test).

测试覆盖项:
    1. 自动构造 256x256x270 (400-1000nm) 合成连续高光谱立方体（含 6 类细粒度地物 + 背景 0），
       调用 ose_simulator 按高斯 SRF 模拟生成 256x256x16 东方慧眼窄波段 GeoTIFF 与 .mat 数据，同时验证 945nm 剔除开关；
    2. 在离线模式 (encoder_weights=None, pretrained=False) 与 bfloat16 混合精度下，完整跑通
       RF、XGBoost、UNet、DeepLabV3Plus、SegFormer、UNetFormer、SSRN、HybridSN、SpectralFormer
       的 2-epoch 训练、整图滑窗/分批推理、thop + CUDA Event 测速、混淆矩阵绘制与汇总表导出；
    3. 额外验证 engine/eval_external.py 独立导入外部 .npy 预测图并入 summary_table.csv 的同口径流程。
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Tuple

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from datasets.win_env import ensure_windows_conda_dlls

ensure_windows_conda_dlls()

import numpy as np
import rasterio
from rasterio.transform import from_origin
import scipy.io as sio
import torch

from datasets.ose_simulator import drop_bad_bands, simulate_ose_vnir
from engine.eval_external import evaluate_external_prediction
from scripts.run_benchmark import run_benchmark


def generate_synthetic_hyperspectral_scene(
    height: int = 256,
    width: int = 256,
    num_src_bands: int = 270,
    num_classes: int = 6,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """生成具有真实空间斑块结构与类别特征光谱曲线的合成高光谱数据 (H, W, 270) 与标签 (H, W)."""
    rng = np.random.default_rng(seed)
    wavelengths = np.linspace(400.0, 1000.0, num_src_bands, dtype=np.float32)
    wl_norm = (wavelengths - 400.0) / 600.0  # [0, 1]

    # 设计 6 类典型地物的模拟反射率光谱曲线（含红边、绿峰、水体低反射等可分特征）
    prototypes = np.zeros((num_classes + 1, num_src_bands), dtype=np.float32)
    prototypes[0] = 0.12 + 0.05 * wl_norm  # 0: 未标注背景基底
    prototypes[1] = 0.06 + 0.08 * np.exp(-((wl_norm - 0.25) ** 2) / 0.01) + 0.38 / (1.0 + np.exp(-22.0 * (wl_norm - 0.52)))  # 冬小麦
    prototypes[2] = 0.05 + 0.10 * np.exp(-((wl_norm - 0.27) ** 2) / 0.01) + 0.46 / (1.0 + np.exp(-20.0 * (wl_norm - 0.55)))  # 玉米
    prototypes[3] = 0.04 + 0.06 * np.exp(-((wl_norm - 0.26) ** 2) / 0.01) + 0.32 / (1.0 + np.exp(-18.0 * (wl_norm - 0.50)))  # 林地
    prototypes[4] = 0.14 * np.exp(-3.5 * wl_norm) + 0.02  # 水体
    prototypes[5] = 0.18 + 0.22 * wl_norm + 0.04 * np.sin(8.0 * wl_norm)  # 建筑物
    prototypes[6] = 0.22 + 0.16 * wl_norm - 0.03 * np.cos(6.0 * wl_norm)  # 道路裸地

    # 生成规则田块 + 水系廊道 + 边缘背景 (0) 的空间分布真值图
    gt = np.zeros((height, width), dtype=np.int64)
    grid_h, grid_w = 4, 4
    bh, bw = height // grid_h, width // grid_w
    cls_counter = 0
    for gi in range(grid_h):
        for gj in range(grid_w):
            # 留出田块间隔作为 0 号未标注背景像元，检验 ignore_index=0 逻辑
            y0, y1 = gi * bh + 4, (gi + 1) * bh - 4
            x0, x1 = gj * bw + 4, (gj + 1) * bw - 4
            gt[y0:y1, x0:x1] = (cls_counter % num_classes) + 1
            cls_counter += 1

    # 叠加一条弯曲水体河道 (类别 4) 与一条贯穿道路 (类别 6) 增加空间异质性
    xs = np.arange(width)
    river_y = (height * 0.5 + 24.0 * np.sin(xs * 2.0 * np.pi / width)).astype(np.int32)
    for x_i, r_y in enumerate(river_y):
        gt[max(0, r_y - 6) : min(height, r_y + 6), x_i] = 4
    gt[:, width // 2 - 4 : width // 2 + 4] = 6
    gt[:6, :] = 0
    gt[-6:, :] = 0

    # 按类别合成高光谱立方体并叠加低频空间光照渐变与传感器高斯噪声
    cube = prototypes[gt]  # (H, W, 270)
    yy, xx = np.meshgrid(
        np.linspace(0.95, 1.05, height, dtype=np.float32),
        np.linspace(0.95, 1.05, width, dtype=np.float32),
        indexing="ij",
    )
    cube = cube * yy[:, :, None] * xx[:, :, None]
    cube += rng.normal(0.0, 0.025, size=cube.shape).astype(np.float32)
    cube = np.clip(cube, 0.001, 1.0)
    return cube, gt, wavelengths


def main() -> None:
    print("=" * 76)
    print("OSE-LULC-Bench Smoke Test (RTX 4060 8GB | Offline Weights | bfloat16 AMP)")
    print("=" * 76)
    print(f"PyTorch: {torch.__version__} | CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(
            f"GPU: {torch.cuda.get_device_name(0)} | "
            f"BF16 Supported: {torch.cuda.is_bf16_supported()}"
        )

    smoke_data_dir = ROOT_DIR / "data" / "smoke_synthetic"
    smoke_data_dir.mkdir(parents=True, exist_ok=True)
    smoke_out_dir = ROOT_DIR / "results"
    old_summary = smoke_out_dir / "summary_table.csv"
    if old_summary.exists():
        old_summary.unlink()

    # 1) 生成 256x256x270 合成高光谱数据并验证 OSE 16/15 窄波段模拟器与异常波段剔除
    hsi_270, gt_hw, src_wl = generate_synthetic_hyperspectral_scene(height=256, width=256, num_src_bands=270)

    ose_16_cube, centers_16, _, _ = simulate_ose_vnir(hsi_270, src_wavelengths_nm=src_wl, exclude_945nm=False)
    ose_15_cube, centers_15, _, _ = simulate_ose_vnir(hsi_270, src_wavelengths_nm=src_wl, exclude_945nm=True)
    dropped_cube, _, kept_wls = drop_bad_bands(ose_16_cube, wavelengths_nm=centers_16, drop_wavelengths_nm=[945.0, 1375.0])

    assert ose_16_cube.shape == (256, 256, 16), f"OSE 16 波段形状异常: {ose_16_cube.shape}"
    assert ose_15_cube.shape == (256, 256, 15), f"OSE 15 波段形状异常: {ose_15_cube.shape}"
    assert dropped_cube.shape == (256, 256, 15) and kept_wls == centers_15, "945nm 波段剔除校验不一致！"
    print(f"[Verified] OSE Simulator: 270 bands -> 16 bands {ose_16_cube.shape} & 15 bands (no 945nm) {ose_15_cube.shape}")

    # 同时导出 .tif 与 .mat 验证双格式读取器
    tif_img_path = smoke_data_dir / "synthetic_ose16.tif"
    tif_gt_path = smoke_data_dir / "synthetic_gt.tif"
    mat_img_path = smoke_data_dir / "synthetic_ose16.mat"

    transform = from_origin(116.76, 36.66, 0.00005, 0.00005)
    with rasterio.open(
        tif_img_path,
        "w",
        driver="GTiff",
        height=256,
        width=256,
        count=16,
        dtype="float32",
        crs="EPSG:4326",
        transform=transform,
    ) as dst:
        dst.write(np.transpose(ose_16_cube, (2, 0, 1)))

    with rasterio.open(
        tif_gt_path,
        "w",
        driver="GTiff",
        height=256,
        width=256,
        count=1,
        dtype="uint8",
        crs="EPSG:4326",
        transform=transform,
    ) as dst:
        dst.write(gt_hw.astype(np.uint8), 1)

    sio.savemat(str(mat_img_path), {"ose16_cube": ose_16_cube})

    # 2) 构建冒烟测试配置（离线关闭所有在线预训练权重下载，训练 2 个 epoch）
    smoke_cfg = {
        "experiment_name": "smoke_test_256x256x16",
        "output_dir": str(smoke_out_dir),
        "seed": 42,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "use_amp": True,
        "dataset": {
            "image_path": str(tif_img_path),
            "label_path": str(tif_gt_path),
            "num_classes": 6,
            "class_names": ["冬小麦", "玉米", "果园林地", "水体", "建筑物", "道路裸地"],
        },
        "bands": {"mode": "identity"},
        "split": {
            "split_mode": "spatial_block",
            "block_size": 16,
            "train_ratio": 0.25,
            "val_ratio": 0.10,
            "min_train_per_class": 20,
            "min_val_per_class": 10,
        },
        "normalization": {"mode": "zscore"},
        "training": {
            "ml": {
                "max_train_samples": 15000,
                "max_val_samples": 8000,
                "infer_batch_pixels": 65536,
            },
            "seg": {
                "epochs": 2,
                "batch_size": 4,
                "grad_accum_steps": 1,
                "tile_size": 128,
                "train_stride": 64,
                "samples_per_epoch": 64,  # 验证随机裁剪与翻转/旋转几何增强
                "infer_stride": 64,
                "lr": 0.002,
                "weight_decay": 0.0001,
                "patience": 5,
                "encoder_weights": None,  # 严格离线，禁止联网拉取权重
                "pretrained": False,      # 严格离线，禁止联网拉取权重
            },
            "hsi": {
                "epochs": 2,
                "batch_size": 128,
                "grad_accum_steps": 1,
                "patch_size": 11,
                "infer_batch_size": 1024,
                "lr": 0.002,
                "weight_decay": 0.0001,
                "patience": 5,
                "max_train_samples": 6000,
                "max_val_samples": 3000,
            },
        },
        "profiler": {
            "tile_hw": [256, 256],
            "warmup_runs": 10,
            "ml_timed_runs": 10,
            "seg_timed_runs": 30,
            "hsi_timed_runs": 10,
            "hsi_infer_batch_size": 1024,
        },
        "models": [
            {"name": "RF", "family": "ml", "arch": "rf", "enabled": True, "params": {"n_estimators": 80}},
            {"name": "XGBoost", "family": "ml", "arch": "xgboost", "enabled": True, "params": {"n_estimators": 60, "max_depth": 6}},
            {"name": "UNet", "family": "seg", "arch": "unet", "enabled": True, "params": {"encoder_name": "resnet34", "encoder_weights": None}},
            {"name": "DeepLabV3Plus", "family": "seg", "arch": "deeplabv3plus", "enabled": True, "params": {"encoder_name": "resnet34", "encoder_weights": None}},
            {"name": "SegFormer", "family": "seg", "arch": "segformer", "enabled": True, "params": {"encoder_name": "mit_b0", "encoder_weights": None}},
            {"name": "UNetFormer", "family": "seg", "arch": "unetformer", "enabled": True, "params": {"backbone_name": "resnet18", "pretrained": False}},
            {"name": "SSRN", "family": "hsi", "arch": "ssrn", "enabled": True, "params": {"hidden_channels": 24}},
            {"name": "HybridSN", "family": "hsi", "arch": "hybridsn", "enabled": True, "params": {"dropout": 0.3}},
            {"name": "SpectralFormer", "family": "hsi", "arch": "spectralformer", "enabled": True, "params": {"band_group_size": 3, "dim": 64, "depth": 4, "num_heads": 4}},
        ],
    }

    summary_df = run_benchmark(smoke_cfg)

    # 3) 验证外部模型同口径接入评估模块 (eval_external.py)
    rf_pred_npy = smoke_out_dir / "RF" / "RF_pred.npy"
    ext_res = evaluate_external_prediction(
        pred_path=rf_pred_npy,
        gt_path=tif_gt_path,
        model_name="External_Demo",
        family="EXTERNAL",
        test_mask_path=smoke_out_dir / "splits" / "test_mask.npy",
        num_classes=6,
        class_names=smoke_cfg["dataset"]["class_names"],
        out_dir=smoke_out_dir,
        summary_csv=smoke_out_dir / "summary_table.csv",
    )
    assert abs(ext_res["summary_row"]["OA (%)"] - float(summary_df.loc[summary_df["Model"] == "RF", "OA (%)"].iloc[0])) < 1e-5, (
        "外部模型评估模块与内部评估口径出现偏差！"
    )
    print("[Verified] eval_external.py: External .npy prediction matches internal metric pipeline 100%.")

    # 打印简洁美观的核心指标对比表
    import pandas as pd

    final_table = pd.read_csv(smoke_out_dir / "summary_table.csv")
    core_cols = [
        "Model",
        "Family",
        "OA (%)",
        "AA (%)",
        "Kappa",
        "mIoU (%)",
        "Macro-F1 (%)",
        "Params (M)",
        "Tile_FLOPs (G / 256x256)",
        "Tile_Latency (ms / 256x256)",
        "Throughput (MPixels/s)",
        "Peak VRAM (MB)",
    ]
    print("\n--- Smoke Test Summary Table (Unified 256x256 Tile Benchmark) ---")
    print(final_table[core_cols].to_string(index=False))


if __name__ == "__main__":
    main()
