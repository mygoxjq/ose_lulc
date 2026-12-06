"""统一精度评估模块：OA/AA/Kappa/mIoU/Macro-F1、逐类指标、混淆矩阵热力图与 Top-5 易混类别对."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import cohen_kappa_score, confusion_matrix


def configure_chinese_matplotlib() -> None:
    """配置 Windows 下中文字体回退链，避免混淆矩阵与专题图中文乱码."""
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def compute_classification_metrics(
    y_true_hw: np.ndarray,
    y_pred_hw: np.ndarray,
    num_classes: int,
    eval_mask: Optional[np.ndarray] = None,
    class_names: Optional[Sequence[str]] = None,
    ignore_index: int = 0,
    top_k_confused: int = 5,
) -> Dict[str, Any]:
    """在统一测试掩膜上严格忽略背景 (ignore_index=0)，计算全部总体与逐类评价指标.

    约定:
        有效前景类别编号为 1..num_classes；背景为 0。
    """
    if y_true_hw.shape != y_pred_hw.shape:
        raise ValueError(f"真实标签尺寸 {y_true_hw.shape} 与预测结果尺寸 {y_pred_hw.shape} 不一致！")

    valid = y_true_hw != ignore_index
    if eval_mask is not None:
        valid = valid & (eval_mask > 0)

    y_true = y_true_hw[valid].astype(np.int64)
    y_pred = y_pred_hw[valid].astype(np.int64)
    if y_true.size == 0:
        raise ValueError("评估掩膜内没有有效前景测试像元！")

    labels = list(range(1, int(num_classes) + 1))
    if class_names is None:
        names = [f"Class_{i}" for i in labels]
    else:
        if len(class_names) != num_classes:
            raise ValueError(f"class_names 长度 ({len(class_names)}) 与 num_classes ({num_classes}) 不一致！")
        names = [str(n) for n in class_names]

    cm = confusion_matrix(y_true, y_pred, labels=labels)  # (K, K)
    total_valid = int(y_true.size)
    correct = int(np.sum(y_true == y_pred))
    oa = float(correct / total_valid) * 100.0

    # 真实每类支持度按 y_true 精确统计（即使外部模型偶发输出越界值也不会漏计分母）
    true_support = np.array([int(np.sum(y_true == c)) for c in labels], dtype=np.float64)
    pred_support = cm.sum(axis=0).astype(np.float64)
    tp = np.diag(cm).astype(np.float64)
    fp = pred_support - tp

    precision = np.where(pred_support > 0, tp / np.maximum(pred_support, 1.0), 0.0) * 100.0
    recall = np.where(true_support > 0, tp / np.maximum(true_support, 1.0), 0.0) * 100.0
    f1 = np.where(
        (precision + recall) > 0,
        2.0 * precision * recall / np.maximum(precision + recall, 1e-12),
        0.0,
    )
    denom_iou = true_support + fp
    iou = np.where(denom_iou > 0, tp / np.maximum(denom_iou, 1.0), 0.0) * 100.0

    present = true_support > 0
    aa = float(np.mean(recall[present])) if np.any(present) else 0.0
    miou = float(np.mean(iou[present])) if np.any(present) else 0.0
    macro_f1 = float(np.mean(f1[present])) if np.any(present) else 0.0

    if np.unique(y_true).size <= 1 and np.array_equal(y_true, y_pred):
        kappa = 1.0
    elif np.unique(y_true).size <= 1:
        kappa = 0.0
    else:
        kappa = float(cohen_kappa_score(y_true, y_pred))

    # 提取 Top-K 最易混淆类别对（非对角线元素按误分像元数降序排列）
    confused_pairs: List[Dict[str, Any]] = []
    for i in range(num_classes):
        row_tot = float(true_support[i])
        if row_tot <= 0:
            continue
        for j in range(num_classes):
            if i == j:
                continue
            err_cnt = int(cm[i, j])
            if err_cnt > 0:
                confused_pairs.append(
                    {
                        "true_id": i + 1,
                        "true_name": names[i],
                        "pred_id": j + 1,
                        "pred_name": names[j],
                        "count": err_cnt,
                        "error_rate_pct": round(err_cnt / row_tot * 100.0, 2),
                    }
                )
    confused_pairs.sort(key=lambda d: (d["count"], d["error_rate_pct"]), reverse=True)
    top_confused = confused_pairs[:top_k_confused]

    per_class_rows: List[Dict[str, Any]] = []
    for idx in range(num_classes):
        per_class_rows.append(
            {
                "Class_ID": idx + 1,
                "Class_Name": names[idx],
                "Support": int(true_support[idx]),
                "Precision (%)": round(float(precision[idx]), 2),
                "Recall (%)": round(float(recall[idx]), 2),
                "F1 (%)": round(float(f1[idx]), 2),
                "IoU (%)": round(float(iou[idx]), 2),
            }
        )

    top_confused_str = "; ".join(
        f"{p['true_name']}->{p['pred_name']}({p['count']}px,{p['error_rate_pct']:.1f}%)"
        for p in top_confused
    )

    return {
        "OA (%)": round(oa, 2),
        "AA (%)": round(aa, 2),
        "Kappa": round(kappa, 4),
        "mIoU (%)": round(miou, 2),
        "Macro-F1 (%)": round(macro_f1, 2),
        "Valid_Pixels": total_valid,
        "class_names": names,
        "per_class": per_class_rows,
        "confusion_matrix": cm,
        "top_confused_pairs": top_confused,
        "top_confused_summary": top_confused_str if top_confused_str else "None",
    }


def export_metrics_artifacts(
    metrics_result: Dict[str, Any],
    out_dir: str | Path,
    model_name: str,
) -> Dict[str, str]:
    """保存逐类指标 CSV、混淆矩阵 CSV、混淆矩阵双视图热力图 PNG 与 Top-5 易混对."""
    configure_chinese_matplotlib()
    save_dir = Path(out_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    names: List[str] = metrics_result["class_names"]
    cm: np.ndarray = metrics_result["confusion_matrix"]
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    cm_norm = cm.astype(np.float64) / row_sums * 100.0

    # 1) 导出混淆矩阵 CSV（原始计数 + 行归一化百分比）
    cm_df = pd.DataFrame(cm, index=names, columns=names)
    cm_csv_path = save_dir / f"{model_name}_confusion_matrix.csv"
    cm_df.to_csv(cm_csv_path, encoding="utf-8-sig")

    cm_norm_df = pd.DataFrame(np.round(cm_norm, 2), index=names, columns=names)
    cm_norm_csv_path = save_dir / f"{model_name}_confusion_matrix_norm.csv"
    cm_norm_df.to_csv(cm_norm_csv_path, encoding="utf-8-sig")

    # 2) 导出逐类精度 CSV
    per_cls_df = pd.DataFrame(metrics_result["per_class"])
    per_cls_csv_path = save_dir / f"{model_name}_per_class_metrics.csv"
    per_cls_df.to_csv(per_cls_csv_path, index=False, encoding="utf-8-sig")

    # 3) 导出 Top-5 易混类别对 CSV & JSON
    top5_df = pd.DataFrame(metrics_result["top_confused_pairs"])
    top5_csv_path = save_dir / f"{model_name}_top5_confused.csv"
    top5_df.to_csv(top5_csv_path, index=False, encoding="utf-8-sig")

    summary_json_path = save_dir / f"{model_name}_metrics.json"
    serializable = {k: v for k, v in metrics_result.items() if k != "confusion_matrix"}
    summary_json_path.write_text(json.dumps(serializable, indent=2, ensure_ascii=False), encoding="utf-8")

    # 4) 绘制混淆矩阵热力图 PNG（左：行归一化召回率 %；右：像元计数）
    n_cls = len(names)
    fig_side = max(5.5, min(12.0, 0.75 * n_cls + 2.5))
    fig, axes = plt.subplots(1, 2, figsize=(fig_side * 2.05, fig_side), dpi=180)
    annot_flag = n_cls <= 20

    sns.heatmap(
        cm_norm,
        annot=annot_flag,
        fmt=".1f",
        cmap="Blues",
        xticklabels=names,
        yticklabels=names,
        vmin=0.0,
        vmax=100.0,
        cbar_kws={"label": "Recall (%)"},
        ax=axes[0],
    )
    axes[0].set_title(f"{model_name} 归一化混淆矩阵 (%)")
    axes[0].set_xlabel("预测类别 (Predicted)")
    axes[0].set_ylabel("真实类别 (Ground Truth)")

    sns.heatmap(
        cm,
        annot=annot_flag,
        fmt="d",
        cmap="Oranges",
        xticklabels=names,
        yticklabels=names,
        cbar_kws={"label": "Pixels"},
        ax=axes[1],
    )
    axes[1].set_title(
        f"{model_name} 混淆矩阵计数 | OA={metrics_result['OA (%)']:.2f}% mIoU={metrics_result['mIoU (%)']:.2f}%"
    )
    axes[1].set_xlabel("预测类别 (Predicted)")
    axes[1].set_ylabel("真实类别 (Ground Truth)")

    plt.tight_layout()
    cm_png_path = save_dir / f"{model_name}_confusion_matrix.png"
    fig.savefig(cm_png_path, bbox_inches="tight")
    plt.close(fig)

    return {
        "cm_csv": str(cm_csv_path),
        "cm_norm_csv": str(cm_norm_csv_path),
        "per_class_csv": str(per_cls_csv_path),
        "top5_csv": str(top5_csv_path),
        "cm_png": str(cm_png_path),
        "metrics_json": str(summary_json_path),
    }


def plot_classification_map(
    pred_hw: np.ndarray,
    save_path: str | Path,
    num_classes: int,
    class_names: Optional[Sequence[str]] = None,
    gt_hw: Optional[np.ndarray] = None,
    mask_background: bool = False,
    title: str = "Classification Map",
) -> str:
    """绘制地物分类专题图（可选将原始背景置黑以对照真值图）."""
    configure_chinese_matplotlib()
    out_p = Path(save_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    vis_map = pred_hw.copy()
    if mask_background and gt_hw is not None:
        vis_map = np.where(gt_hw == 0, 0, vis_map)

    base_cmap = plt.colormaps["tab20"]
    colors = [(0.08, 0.08, 0.08, 1.0)]  # 0: 深灰黑背景
    for i in range(num_classes):
        colors.append(base_cmap(i % 20))
    cmap = ListedColormap(colors)

    names = [str(c) for c in class_names] if class_names else [f"Class_{i}" for i in range(1, num_classes + 1)]

    if gt_hw is not None:
        fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), dpi=180)
        axes[0].imshow(gt_hw, cmap=cmap, vmin=0, vmax=num_classes, interpolation="nearest")
        axes[0].set_title("真实标签 (Ground Truth)")
        axes[0].axis("off")

        axes[1].imshow(vis_map, cmap=cmap, vmin=0, vmax=num_classes, interpolation="nearest")
        axes[1].set_title(title)
        axes[1].axis("off")
    else:
        fig, ax = plt.subplots(1, 1, figsize=(6.2, 5.2), dpi=180)
        ax.imshow(vis_map, cmap=cmap, vmin=0, vmax=num_classes, interpolation="nearest")
        ax.set_title(title)
        ax.axis("off")

    patches = [mpatches.Patch(color=colors[0], label="0: 背景 (Background)")]
    for idx, cname in enumerate(names, start=1):
        patches.append(mpatches.Patch(color=colors[idx], label=f"{idx}: {cname}"))
    fig.legend(handles=patches, loc="lower center", ncol=min(4, len(patches)), frameon=True, fontsize=8.5)
    plt.tight_layout(rect=[0, 0.08, 1, 1])
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    return str(out_p)
