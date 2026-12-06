"""一键运行 OSE-LULC-Bench 统一评估基准主脚本.

功能:
    1. 统一读取 .tif / .mat 遥感影像与标签，按配置执行 OSE 窄波段高斯 SRF 模拟或异常波段剔除；
    2. 生成并持久化无重叠的 train / val / test 划分掩膜，严格仅在 train_mask 上拟合光谱归一化器；
    3. 按顺序运行机器学习、2D 语义分割、3D 高光谱空谱三类模型，执行训练、整图推理、thop/CUDA 测速与精度评估；
    4. 自动导出 results/summary_table.csv、混淆矩阵 CSV+PNG、Top-5 易混类别对及分类专题图面板。
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from datasets.win_env import ensure_windows_conda_dlls

ensure_windows_conda_dlls()

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import torch
import yaml

from datasets import (
    SpectralNormalizer,
    apply_band_pipeline,
    create_stratified_splits,
    load_raster_or_mat,
    load_split_masks,
    sample_pixels,
    save_prediction_tif,
)
from engine import (
    compute_classification_metrics,
    export_metrics_artifacts,
    format_tile_metric_keys,
    plot_classification_map,
    predict_full_map_hsi,
    predict_full_map_seg,
    profile_hsi_model,
    profile_ml_model,
    profile_seg_model,
    train_hsi_model,
    train_seg_model,
    upsert_summary_row,
)
from engine.metrics import configure_chinese_matplotlib
from models import build_hsi_model, build_ml_model, build_seg_model


def set_global_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _plot_multi_model_gallery(
    gt_hw: np.ndarray,
    predictions: Dict[str, np.ndarray],
    num_classes: int,
    class_names: List[str],
    save_path: Path,
) -> None:
    """将真值图与所有参评模型的分类结果绘制为一张论文对比总览图."""
    if not predictions:
        return
    configure_chinese_matplotlib()
    items = [("真实标签 (GT)", gt_hw)] + list(predictions.items())
    n_panels = len(items)
    ncols = min(4, n_panels)
    nrows = int(math.ceil(n_panels / ncols))

    base_cmap = plt.colormaps["tab20"]
    colors = [(0.08, 0.08, 0.08, 1.0)] + [base_cmap(i % 20) for i in range(num_classes)]
    cmap = ListedColormap(colors)

    fig, axes = plt.subplots(nrows, ncols, figsize=(3.7 * ncols, 4.1 * nrows + 0.9), dpi=180)
    axes_flat = np.atleast_1d(axes).ravel()

    for idx, (title, arr) in enumerate(items):
        ax = axes_flat[idx]
        # 为便于与真值形态直观对比，总览图中对 GT==0 的未标注背景统一遮罩显示（单模型目录下保留完整全域预测图）
        vis = arr if idx == 0 else np.where(gt_hw == 0, 0, arr)
        ax.imshow(vis, cmap=cmap, vmin=0, vmax=num_classes, interpolation="nearest")
        ax.set_title(title, fontsize=10.5, pad=6)
        ax.axis("off")

    for idx in range(n_panels, len(axes_flat)):
        axes_flat[idx].axis("off")

    patches = [mpatches.Patch(color=colors[0], label="0: 背景")] + [
        mpatches.Patch(color=colors[i], label=f"{i}: {name}")
        for i, name in enumerate(class_names, start=1)
    ]
    fig.legend(handles=patches, loc="lower center", ncol=min(5, len(patches)), fontsize=9, frameon=True)
    plt.tight_layout(pad=1.2, h_pad=1.6, w_pad=0.8, rect=[0, 0.08, 1, 1])
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def run_benchmark(
    cfg: Dict[str, Any],
    only_models: Optional[List[str]] = None,
) -> pd.DataFrame:
    """根据解析后的配置字典执行完整基准评估，返回汇总 DataFrame."""
    seed = int(cfg.get("seed", 42))
    set_global_seed(seed)

    out_root = Path(cfg.get("output_dir", "results"))
    out_root.mkdir(parents=True, exist_ok=True)
    summary_csv_path = out_root / "summary_table.csv"

    device_str = str(cfg.get("device", "cuda"))
    use_amp = bool(cfg.get("use_amp", True))

    # ------------------------------------------------------------------
    # 1. 读取数据与波段筛选 / OSE 高斯光谱响应模拟
    # ------------------------------------------------------------------
    ds_cfg = cfg["dataset"]
    raw_cube, label_hw, img_meta = load_raster_or_mat(
        image_path=ds_cfg["image_path"],
        label_path=ds_cfg["label_path"],
        data_key=ds_cfg.get("data_key"),
        gt_key=ds_cfg.get("gt_key"),
    )
    cube_hwc, band_info = apply_band_pipeline(raw_cube, cfg.get("bands"))
    del raw_cube
    gc.collect()

    h, w, in_channels = cube_hwc.shape
    num_classes = int(ds_cfg.get("num_classes") or int(label_hw.max()))
    class_names = ds_cfg.get("class_names") or [f"Class_{i}" for i in range(1, num_classes + 1)]

    print(
        f"[Dataset] Spatial={h}x{w} | Channels={in_channels} (mode={band_info['mode']}) | "
        f"Classes={num_classes}"
    )

    # ------------------------------------------------------------------
    # 2. 统一训练/验证/测试划分并保存掩膜（供服务器外部模型复用）
    # ------------------------------------------------------------------
    sp_cfg = cfg.get("split", {})
    if sp_cfg.get("train_mask_path") and sp_cfg.get("val_mask_path") and sp_cfg.get("test_mask_path"):
        train_mask, val_mask, test_mask = load_split_masks(
            sp_cfg["train_mask_path"],
            sp_cfg["val_mask_path"],
            sp_cfg["test_mask_path"],
            label_hw=label_hw,
            ignore_index=0,
        )
    else:
        train_mask, val_mask, test_mask = create_stratified_splits(
            label_hw=label_hw,
            train_ratio=float(sp_cfg.get("train_ratio", 0.10)),
            val_ratio=float(sp_cfg.get("val_ratio", 0.05)),
            min_train_per_class=int(sp_cfg.get("min_train_per_class", 5)),
            min_val_per_class=int(sp_cfg.get("min_val_per_class", 2)),
            split_mode=str(sp_cfg.get("split_mode", "stratified_pixel")),
            block_size=int(sp_cfg.get("block_size", 16)),
            seed=seed,
            ignore_index=0,
        )

    splits_dir = out_root / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    np.save(splits_dir / "train_mask.npy", train_mask)
    np.save(splits_dir / "val_mask.npy", val_mask)
    np.save(splits_dir / "test_mask.npy", test_mask)
    np.save(splits_dir / "gt_label.npy", label_hw)
    (splits_dir / "band_info.json").write_text(
        json.dumps(band_info, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(
        f"[Split] Train={int(train_mask.sum())} px | Val={int(val_mask.sum())} px | "
        f"Test={int(test_mask.sum())} px (zero overlap verified)"
    )

    # ------------------------------------------------------------------
    # 3. 严格防泄漏归一化（仅在 train_mask 训练前景像元上拟合统计量）
    # ------------------------------------------------------------------
    norm_cfg = cfg.get("normalization", {})
    normalizer = SpectralNormalizer(
        mode=str(norm_cfg.get("mode", "zscore")),
        q_low=float(norm_cfg.get("q_low", 1.0)),
        q_high=float(norm_cfg.get("q_high", 99.0)),
    )
    cube_norm = normalizer.fit_transform(cube_hwc, train_mask=train_mask)
    normalizer.save(splits_dir / "normalizer_stats.json")
    del cube_hwc
    gc.collect()

    # ------------------------------------------------------------------
    # 4. 逐模型训练、整图推理、效率剖析与精度评估
    # ------------------------------------------------------------------
    train_cfg = cfg.get("training", {})
    ml_train_cfg = train_cfg.get("ml", {})
    seg_train_cfg = train_cfg.get("seg", {})
    hsi_train_cfg = train_cfg.get("hsi", {})
    prof_cfg = cfg.get("profiler", {})
    prof_tile_raw = prof_cfg.get("tile_hw", [256, 256])
    prof_tile_hw = (int(prof_tile_raw[0]), int(prof_tile_raw[1]))
    flops_col, lat_col = format_tile_metric_keys(prof_tile_hw)

    only_set = {m.lower() for m in only_models} if only_models else None
    predictions_gallery: Dict[str, np.ndarray] = {}
    final_df = pd.DataFrame()

    for m_entry in cfg.get("models", []):
        if not m_entry.get("enabled", True):
            continue
        model_name = str(m_entry["name"])
        if only_set is not None and model_name.lower() not in only_set:
            continue

        family = str(m_entry["family"]).lower()
        arch = str(m_entry["arch"])
        m_params = dict(m_entry.get("params") or {})
        model_dir = out_root / model_name
        model_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n>>> Running [{model_name}] (family={family}, arch={arch}) ...")
        set_global_seed(seed)

        if family == "ml":
            X_tr, y_tr, _ = sample_pixels(
                cube_norm,
                label_hw,
                train_mask,
                max_samples=ml_train_cfg.get("max_train_samples", 100000),
                stratified=True,
                seed=seed,
            )
            X_va, y_va, _ = sample_pixels(
                cube_norm,
                label_hw,
                val_mask,
                max_samples=ml_train_cfg.get("max_val_samples", 30000),
                stratified=True,
                seed=seed + 1,
            )
            ml_model = build_ml_model(
                name=arch,
                num_classes=num_classes,
                use_gpu=(device_str.startswith("cuda")),
                seed=seed,
                **m_params,
            )
            t0 = time.perf_counter()
            ml_model.fit(X_tr, y_tr, X_val=X_va, y_val=y_va)
            train_time_sec = round(time.perf_counter() - t0, 2)

            infer_bp = int(ml_train_cfg.get("infer_batch_pixels", 200000))
            pred_map = ml_model.predict_map(cube_norm, batch_pixels=infer_bp)
            eff_stats = profile_ml_model(
                ml_model,
                in_channels=in_channels,
                tile_hw=prof_tile_hw,
                batch_pixels=infer_bp,
                warmup_runs=min(3, int(prof_cfg.get("warmup_runs", 10))),
                timed_runs=int(prof_cfg.get("ml_timed_runs", 10)),
            )
            del ml_model, X_tr, y_tr, X_va, y_va

        elif family == "seg":
            if "encoder_weights" not in m_params and "encoder_weights" in seg_train_cfg:
                m_params["encoder_weights"] = seg_train_cfg["encoder_weights"]
            if "pretrained" not in m_params and "pretrained" in seg_train_cfg:
                m_params["pretrained"] = seg_train_cfg["pretrained"]

            seg_model = build_seg_model(
                name=arch,
                in_channels=in_channels,
                num_classes=num_classes,
                ignore_background_zero=True,
                **m_params,
            )
            tile_size = int(m_entry.get("tile_size", seg_train_cfg.get("tile_size", 256)))
            batch_size = int(m_entry.get("batch_size", seg_train_cfg.get("batch_size", 4)))
            grad_accum = int(m_entry.get("grad_accum_steps", seg_train_cfg.get("grad_accum_steps", 1)))
            samples_per_epoch = m_entry.get("samples_per_epoch", seg_train_cfg.get("samples_per_epoch", 128))

            tr_info = train_seg_model(
                model=seg_model,
                cube_hwc=cube_norm,
                label_hw=label_hw,
                train_mask=train_mask,
                val_mask=val_mask,
                num_classes=num_classes,
                save_dir=model_dir,
                model_name=model_name,
                epochs=int(m_entry.get("epochs", seg_train_cfg.get("epochs", 50))),
                batch_size=batch_size,
                grad_accum_steps=grad_accum,
                tile_size=tile_size,
                train_stride=int(seg_train_cfg.get("train_stride", max(1, tile_size // 2))),
                samples_per_epoch=samples_per_epoch,
                lr=float(m_entry.get("lr", seg_train_cfg.get("lr", 1e-3))),
                weight_decay=float(seg_train_cfg.get("weight_decay", 1e-4)),
                patience=int(seg_train_cfg.get("patience", 12)),
                use_amp=use_amp,
                ignore_index=0,
                device=device_str,
            )
            train_time_sec = tr_info["train_time_sec"]

            pred_map = predict_full_map_seg(
                model=seg_model,
                cube_hwc=cube_norm,
                num_classes=num_classes,
                tile_size=tile_size,
                stride=int(seg_train_cfg.get("infer_stride", max(1, tile_size // 2))),
                infer_batch_size=max(1, batch_size),
                device=device_str,
                use_amp=use_amp,
            )

            eff_stats = profile_seg_model(
                model=seg_model,
                in_channels=in_channels,
                tile_hw=prof_tile_hw,
                device=device_str,
                use_amp=use_amp,
                warmup_runs=int(prof_cfg.get("warmup_runs", 10)),
                timed_runs=int(prof_cfg.get("seg_timed_runs", 30)),
            )
            del seg_model

        elif family == "hsi":
            patch_size = int(m_entry.get("patch_size", hsi_train_cfg.get("patch_size", 11)))
            batch_size = int(m_entry.get("batch_size", hsi_train_cfg.get("batch_size", 64)))
            grad_accum = int(m_entry.get("grad_accum_steps", hsi_train_cfg.get("grad_accum_steps", 1)))
            infer_bs = int(hsi_train_cfg.get("infer_batch_size", 1024))

            hsi_model = build_hsi_model(
                name=arch,
                in_channels=in_channels,
                num_classes=num_classes,
                patch_size=patch_size,
                **m_params,
            )
            tr_info = train_hsi_model(
                model=hsi_model,
                cube_hwc=cube_norm,
                label_hw=label_hw,
                train_mask=train_mask,
                val_mask=val_mask,
                test_mask=test_mask,
                save_dir=model_dir,
                model_name=model_name,
                patch_size=patch_size,
                epochs=int(m_entry.get("epochs", hsi_train_cfg.get("epochs", 50))),
                batch_size=batch_size,
                grad_accum_steps=grad_accum,
                lr=float(m_entry.get("lr", hsi_train_cfg.get("lr", 1e-3))),
                weight_decay=float(hsi_train_cfg.get("weight_decay", 1e-4)),
                patience=int(hsi_train_cfg.get("patience", 12)),
                max_train_samples=hsi_train_cfg.get("max_train_samples", 80000),
                max_val_samples=hsi_train_cfg.get("max_val_samples", 30000),
                use_amp=use_amp,
                seed=seed,
                ignore_index=0,
                device=device_str,
            )
            train_time_sec = tr_info["train_time_sec"]

            pred_map = predict_full_map_hsi(
                model=hsi_model,
                cube_hwc=cube_norm,
                patch_size=patch_size,
                infer_batch_size=infer_bs,
                device=device_str,
                use_amp=use_amp,
                padded_cube_chw=tr_info["padded_chw"],
            )
            del tr_info

            eff_stats = profile_hsi_model(
                model=hsi_model,
                in_channels=in_channels,
                patch_size=patch_size,
                tile_hw=prof_tile_hw,
                infer_batch_size=int(prof_cfg.get("hsi_infer_batch_size", infer_bs)),
                device=device_str,
                use_amp=use_amp,
                warmup_runs=int(prof_cfg.get("warmup_runs", 10)),
                timed_runs=int(prof_cfg.get("hsi_timed_runs", 10)),
            )
            del hsi_model

        else:
            raise ValueError(f"未知的 family '{family}'，支持: 'ml' / 'seg' / 'hsi'")

        # 保存整图预测 (.npy 与 .tif) 及可视化专题图
        np.save(model_dir / f"{model_name}_pred.npy", pred_map.astype(np.uint16))
        save_prediction_tif(pred_map, model_dir / f"{model_name}_pred.tif", reference_meta=img_meta)

        metrics_res = compute_classification_metrics(
            y_true_hw=label_hw,
            y_pred_hw=pred_map,
            num_classes=num_classes,
            eval_mask=test_mask,
            class_names=class_names,
            ignore_index=0,
        )
        export_metrics_artifacts(metrics_res, out_dir=model_dir, model_name=model_name)
        plot_classification_map(
            pred_hw=pred_map,
            save_path=model_dir / f"{model_name}_map.png",
            num_classes=num_classes,
            class_names=class_names,
            gt_hw=label_hw,
            mask_background=False,
            title=f"{model_name} | OA={metrics_res['OA (%)']:.2f}% mIoU={metrics_res['mIoU (%)']:.2f}%",
        )
        predictions_gallery[f"{model_name} ({metrics_res['OA (%)']:.1f}%)"] = pred_map

        summary_row: Dict[str, Any] = {
            "Model": model_name,
            "Family": family.upper(),
            "OA (%)": metrics_res["OA (%)"],
            "AA (%)": metrics_res["AA (%)"],
            "Kappa": metrics_res["Kappa"],
            "mIoU (%)": metrics_res["mIoU (%)"],
            "Macro-F1 (%)": metrics_res["Macro-F1 (%)"],
            "Params (M)": eff_stats["Params (M)"],
            flops_col: eff_stats[flops_col],
            "Train_Time (s)": train_time_sec,
            lat_col: eff_stats[lat_col],
            "Throughput (MPixels/s)": eff_stats["Throughput (MPixels/s)"],
            "Peak VRAM (MB)": eff_stats["Peak VRAM (MB)"],
            "Top5_Confused": metrics_res["top_confused_summary"],
        }
        for cls_item in metrics_res["per_class"]:
            summary_row[f"F1_{cls_item['Class_Name']} (%)"] = cls_item["F1 (%)"]
            summary_row[f"IoU_{cls_item['Class_Name']} (%)"] = cls_item["IoU (%)"]

        final_df = upsert_summary_row(summary_csv_path, summary_row)
        print(
            f"    [Done] OA={summary_row['OA (%)']:.2f}% | AA={summary_row['AA (%)']:.2f}% | "
            f"Kappa={summary_row['Kappa']:.4f} | mIoU={summary_row['mIoU (%)']:.2f}% | "
            f"Macro-F1={summary_row['Macro-F1 (%)']:.2f}% | "
            f"Params={summary_row['Params (M)']}M | TileFLOPs={summary_row[flops_col]}G | "
            f"TileLat={summary_row[lat_col]}ms | Thrpt={summary_row['Throughput (MPixels/s)']}MPx/s | "
            f"PeakVRAM={summary_row['Peak VRAM (MB)']}MB"
        )

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    _plot_multi_model_gallery(
        gt_hw=label_hw,
        predictions=predictions_gallery,
        num_classes=num_classes,
        class_names=class_names,
        save_path=out_root / "all_models_comparison.png",
    )
    print(f"\n=== Benchmark Completed! Summary saved to: {summary_csv_path} ===")
    return final_df


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="运行 OSE-LULC-Bench 多/高光谱地物分类统一评估基准")
    parser.add_argument(
        "--config",
        default="configs/default_benchmark.yaml",
        help="YAML 配置文件路径",
    )
    parser.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="可选：仅运行指定名称的子集模型（例如 --models RF UNetFormer SpectralFormer）",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    cfg_dict = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    run_benchmark(cfg_dict, only_models=args.models)
