"""外部模型同口径独立评估脚本：导入服务器模型（如 MambaHSI / DOFA / HyperSIGMA）的 .npy 或 .tif 预测图并入总表."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any, Dict, Optional, Sequence

# 支持作为独立脚本直接运行
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from datasets.win_env import ensure_windows_conda_dlls

ensure_windows_conda_dlls()

import numpy as np
import pandas as pd

from datasets.io_utils import _read_single_array
from engine.metrics import compute_classification_metrics, export_metrics_artifacts, plot_classification_map
from engine.profiler import format_tile_metric_keys


def upsert_summary_row(summary_csv_path: str | Path, row: Dict[str, Any]) -> pd.DataFrame:
    """将单个模型的精度与效率汇总行写入或更新（按 Model 去重）至 summary_table.csv."""
    csv_p = Path(summary_csv_path)
    csv_p.parent.mkdir(parents=True, exist_ok=True)
    new_df = pd.DataFrame([row])

    if csv_p.exists():
        old_df = pd.read_csv(csv_p)
        if "Model" in old_df.columns and "Model" in new_df.columns:
            old_df = old_df[old_df["Model"] != row["Model"]]
        merged_df = pd.concat([old_df, new_df], ignore_index=True)
    else:
        merged_df = new_df

    merged_df.to_csv(csv_p, index=False, encoding="utf-8-sig")
    return merged_df


def evaluate_external_prediction(
    pred_path: str | Path,
    gt_path: str | Path,
    model_name: str,
    family: str = "External",
    test_mask_path: Optional[str | Path] = None,
    num_classes: Optional[int] = None,
    class_names: Optional[Sequence[str]] = None,
    zero_based_pred: bool = False,
    out_dir: str | Path = "results",
    summary_csv: Optional[str | Path] = "results/summary_table.csv",
    external_efficiency: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """读取外部模型保存的 .npy / .tif 预测图，使用完全一致的 metrics.py 口径评估并更新汇总表."""
    pred_hw, _ = _read_single_array(Path(pred_path), expected_ndim=2)
    gt_hw, _ = _read_single_array(Path(gt_path), expected_ndim=2)

    if zero_based_pred:
        pred_hw = pred_hw + 1

    test_mask: Optional[np.ndarray] = None
    if test_mask_path is not None:
        raw_mask, _ = _read_single_array(Path(test_mask_path), expected_ndim=2)
        test_mask = raw_mask > 0

    inferred_k = int(gt_hw.max()) if num_classes is None else int(num_classes)
    metrics_res = compute_classification_metrics(
        y_true_hw=gt_hw,
        y_pred_hw=pred_hw,
        num_classes=inferred_k,
        eval_mask=test_mask,
        class_names=class_names,
        ignore_index=0,
    )

    model_dir = Path(out_dir) / model_name
    artifact_paths = export_metrics_artifacts(metrics_res, out_dir=model_dir, model_name=model_name)
    map_png = plot_classification_map(
        pred_hw=pred_hw,
        save_path=model_dir / f"{model_name}_map.png",
        num_classes=inferred_k,
        class_names=metrics_res["class_names"],
        gt_hw=gt_hw,
        mask_background=False,
        title=f"{model_name} (OA={metrics_res['OA (%)']:.2f}%)",
    )
    artifact_paths["map_png"] = map_png

    eff = external_efficiency or {}
    tile_hw = tuple(eff.get("tile_hw", (256, 256)))
    flops_col, lat_col = format_tile_metric_keys((int(tile_hw[0]), int(tile_hw[1])))
    summary_row: Dict[str, Any] = {
        "Model": model_name,
        "Family": family,
        "OA (%)": metrics_res["OA (%)"],
        "AA (%)": metrics_res["AA (%)"],
        "Kappa": metrics_res["Kappa"],
        "mIoU (%)": metrics_res["mIoU (%)"],
        "Macro-F1 (%)": metrics_res["Macro-F1 (%)"],
        "Params (M)": eff.get("Params (M)", "-"),
        flops_col: eff.get(flops_col, eff.get("Tile_FLOPs", "-")),
        "Train_Time (s)": eff.get("Train_Time (s)", "-"),
        lat_col: eff.get(lat_col, eff.get("Tile_Latency", "-")),
        "Throughput (MPixels/s)": eff.get("Throughput (MPixels/s)", "-"),
        "Peak VRAM (MB)": eff.get("Peak VRAM (MB)", "-"),
        "Top5_Confused": metrics_res["top_confused_summary"],
    }
    for cls_item in metrics_res["per_class"]:
        summary_row[f"F1_{cls_item['Class_Name']} (%)"] = cls_item["F1 (%)"]
        summary_row[f"IoU_{cls_item['Class_Name']} (%)"] = cls_item["IoU (%)"]

    if summary_csv is not None:
        upsert_summary_row(summary_csv, summary_row)

    return {"metrics": metrics_res, "summary_row": summary_row, "artifacts": artifact_paths}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="将外部模型 (.npy/.tif，如 MambaHSI/DOFA/HyperSIGMA) 预测结果按统一口径并入 OSE-LULC-Bench 总对比表"
    )
    parser.add_argument("--pred", required=True, help="外部模型整图预测文件路径 (.npy 或 .tif)")
    parser.add_argument("--gt", required=True, help="真实地物标签文件路径 (.npy / .tif / .mat)")
    parser.add_argument("--model-name", required=True, help="写入对比表的模型名称，例如 MambaHSI")
    parser.add_argument("--family", default="External", help="模型类别标签（默认 External）")
    parser.add_argument("--test-mask", default=None, help="统一测试集布尔掩膜路径 (.npy 或 .tif)；不传则评估所有非背景像元")
    parser.add_argument("--num-classes", type=int, default=None, help="前景地物类别总数 K（默认从 GT 最大值推断）")
    parser.add_argument("--class-names", nargs="*", default=None, help="可选的类别名称列表")
    parser.add_argument("--zero-based", action="store_true", help="若外部预测图为 0..K-1 编码，自动加 1 对齐 1..K")
    parser.add_argument("--out-dir", default="results", help="评估图表与明细输出根目录")
    parser.add_argument("--summary-csv", default="results/summary_table.csv", help="总对比表 CSV 路径")
    parser.add_argument("--params-m", default="-", help="可选：外部模型参数量 Params (M)")
    parser.add_argument("--tile-flops-g", default="-", help="可选：外部模型 256x256 图块计算量 Tile_FLOPs (G / 256x256)")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    res = evaluate_external_prediction(
        pred_path=args.pred,
        gt_path=args.gt,
        model_name=args.model_name,
        family=args.family,
        test_mask_path=args.test_mask,
        num_classes=args.num_classes,
        class_names=args.class_names,
        zero_based_pred=args.zero_based,
        out_dir=args.out_dir,
        summary_csv=args.summary_csv,
        external_efficiency={"Params (M)": args.params_m, "Tile_FLOPs": args.tile_flops_g},
    )
    row = res["summary_row"]
    print(
        f"[External Eval Done] {row['Model']} -> "
        f"OA={row['OA (%)']:.2f}% | AA={row['AA (%)']:.2f}% | Kappa={row['Kappa']:.4f} | "
        f"mIoU={row['mIoU (%)']:.2f}% | Macro-F1={row['Macro-F1 (%)']:.2f}%"
    )
