"""OSE-LULC-Bench 数据读取、光谱模拟、防泄漏归一化与三类模型数据集封装."""

from .win_env import ensure_windows_conda_dlls

ensure_windows_conda_dlls()

from .io_utils import (
    SpectralNormalizer,
    build_masked_label_map,
    create_stratified_splits,
    load_raster_or_mat,
    load_split_masks,
    save_prediction_tif,
)
from .ose_simulator import (
    OSE_VNIR_16_BANDS,
    apply_band_pipeline,
    compute_gaussian_srf_weights,
    drop_bad_bands,
    simulate_ose_vnir,
)
from .patch_dataset import HSIPatchDataset, build_hsi_patch_datasets, pad_cube_chw
from .pixel_dataset import sample_pixels
from .seg_dataset import SegTileDataset, build_seg_datasets

__all__ = [
    "SpectralNormalizer",
    "build_masked_label_map",
    "create_stratified_splits",
    "load_raster_or_mat",
    "load_split_masks",
    "save_prediction_tif",
    "OSE_VNIR_16_BANDS",
    "apply_band_pipeline",
    "compute_gaussian_srf_weights",
    "drop_bad_bands",
    "simulate_ose_vnir",
    "HSIPatchDataset",
    "build_hsi_patch_datasets",
    "pad_cube_chw",
    "sample_pixels",
    "SegTileDataset",
    "build_seg_datasets",
]
