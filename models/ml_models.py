"""传统机器学习地物分类器封装：RandomForest 与 XGBoost（统一 fit / predict_map 接口）."""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
from sklearn.ensemble import RandomForestClassifier


class MLClassifierWrapper:
    """支持像元级训练与分块低内存整图推理的标准化机器学习包装器."""

    def __init__(
        self,
        model_type: str,
        num_classes: int,
        use_gpu: bool = True,
        seed: int = 42,
        **kwargs: Any,
    ) -> None:
        self.model_type = model_type.lower()
        self.num_classes = int(num_classes)
        self.use_gpu = bool(use_gpu)
        self.seed = int(seed)
        self.kwargs = dict(kwargs)
        self.classes_: Optional[np.ndarray] = None
        self.estimator = self._init_estimator()

    def _init_estimator(self) -> Any:
        if self.model_type in ("rf", "random_forest", "randomforest"):
            params: Dict[str, Any] = {
                "n_estimators": int(self.kwargs.get("n_estimators", 200)),
                "max_depth": self.kwargs.get("max_depth", None),
                "min_samples_leaf": int(self.kwargs.get("min_samples_leaf", 1)),
                "class_weight": self.kwargs.get("class_weight", "balanced_subsample"),
                "n_jobs": int(self.kwargs.get("n_jobs", -1)),
                "random_state": self.seed,
            }
            return RandomForestClassifier(**params)

        if self.model_type in ("xgb", "xgboost"):
            import torch
            from xgboost import XGBClassifier

            cuda_ok = self.use_gpu and torch.cuda.is_available()
            params = {
                "n_estimators": int(self.kwargs.get("n_estimators", 300)),
                "max_depth": int(self.kwargs.get("max_depth", 8)),
                "learning_rate": float(self.kwargs.get("learning_rate", 0.08)),
                "subsample": float(self.kwargs.get("subsample", 0.8)),
                "colsample_bytree": float(self.kwargs.get("colsample_bytree", 0.8)),
                "tree_method": "hist",
                "device": "cuda" if cuda_ok else "cpu",
                "random_state": self.seed,
                "n_jobs": int(self.kwargs.get("n_jobs", -1)),
                "eval_metric": "mlogloss" if self.num_classes > 2 else "logloss",
            }
            if self.num_classes > 2:
                params["objective"] = "multi:softprob"
            return XGBClassifier(**params)

        raise ValueError(f"不支持的机器学习模型 '{self.model_type}'，可选: 'rf' / 'xgboost'")

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "MLClassifierWrapper":
        """拟合像元级光谱特征 X_train (N, C) 与 0-based 标签 y_train (N,)."""
        # 使用连续编码映射，防止极端小样本下某类缺失导致 XGBoost 报错
        unique_classes, y_encoded = np.unique(y_train, return_inverse=True)
        self.classes_ = unique_classes.astype(np.int64)

        if self.model_type in ("xgb", "xgboost"):
            fit_kwargs: Dict[str, Any] = {}
            if X_val is not None and y_val is not None:
                # 仅保留在训练集中出现过的类别用于验证监控
                in_train = np.isin(y_val, self.classes_)
                if np.all(in_train) and len(self.classes_) == self.num_classes:
                    val_encoded = np.searchsorted(self.classes_, y_val)
                    fit_kwargs["eval_set"] = [(X_val, val_encoded)]
                    fit_kwargs["verbose"] = False
            try:
                self.estimator.fit(X_train, y_encoded, **fit_kwargs)
                # 训练在 GPU 完成后将底层 Booster 推理设备切回 CPU，使 numpy 数组走零警告 inplace_predict
                self.estimator.set_params(device="cpu")
                self.estimator.get_booster().set_param({"device": "cpu"})
            except Exception:
                # 若本机 XGBoost 未编译 CUDA 支持，自动平滑回退到 CPU hist
                self.estimator.set_params(device="cpu")
                self.estimator.fit(X_train, y_encoded, **fit_kwargs)
        else:
            self.estimator.fit(X_train, y_encoded)

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """预测 0-based 类别索引 (0..K-1)."""
        if self.classes_ is None:
            raise RuntimeError("模型尚未调用 fit()，无法执行预测！")
        pred_encoded = self.estimator.predict(X)
        if pred_encoded.ndim > 1:
            pred_encoded = np.argmax(pred_encoded, axis=1)
        return self.classes_[pred_encoded.astype(np.int64)]

    def predict_map(
        self,
        cube_hwc: np.ndarray,
        batch_pixels: int = 200000,
    ) -> np.ndarray:
        """按像元块流式预测整幅遥感影像，输出 1-based 地物类别图 (1..K) [int64]."""
        h, w, c = cube_hwc.shape
        flat_x = cube_hwc.reshape(-1, c)
        total_pixels = flat_x.shape[0]
        pred_1based = np.empty(total_pixels, dtype=np.int64)

        for start in range(0, total_pixels, batch_pixels):
            end = min(start + batch_pixels, total_pixels)
            chunk = np.ascontiguousarray(flat_x[start:end], dtype=np.float32)
            pred_1based[start:end] = self.predict(chunk) + 1

        return pred_1based.reshape(h, w)


def build_ml_model(
    name: str,
    num_classes: int,
    use_gpu: bool = True,
    seed: int = 42,
    **kwargs: Any,
) -> MLClassifierWrapper:
    return MLClassifierWrapper(
        model_type=name,
        num_classes=num_classes,
        use_gpu=use_gpu,
        seed=seed,
        **kwargs,
    )
