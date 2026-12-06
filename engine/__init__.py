"""OSE-LULC-Bench 训练循环、统一精度评估、效率测速与外部模型同口径评测引擎."""

from .eval_external import evaluate_external_prediction, upsert_summary_row
from .metrics import compute_classification_metrics, export_metrics_artifacts, plot_classification_map
from .profiler import (
    format_tile_metric_keys,
    profile_hsi_model,
    profile_ml_model,
    profile_seg_model,
)
from .trainer_hsi import predict_full_map_hsi, train_hsi_model
from .trainer_seg import predict_full_map_seg, train_seg_model

__all__ = [
    "compute_classification_metrics",
    "export_metrics_artifacts",
    "plot_classification_map",
    "format_tile_metric_keys",
    "profile_seg_model",
    "profile_hsi_model",
    "profile_ml_model",
    "train_seg_model",
    "predict_full_map_seg",
    "train_hsi_model",
    "predict_full_map_hsi",
    "evaluate_external_prediction",
    "upsert_summary_row",
]
