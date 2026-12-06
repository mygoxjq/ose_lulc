"""统一计算效率评估模块：以预测整张固定尺寸遥感图块（默认 256x256 = 65,536 像元）为统一基准，
横向对比 ML、2D SEG、3D HSI 三类模型的 Params、Tile_FLOPs、Tile_Latency、Throughput 与 Peak VRAM.
"""

from __future__ import annotations

import copy
import gc
import time
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def resolve_amp_dtype(use_amp: bool = True, device: torch.device | str = "cuda") -> Tuple[bool, torch.dtype]:
    """解析混合精度设置：在支持 bf16 的 RTX 4060 上默认启用 torch.bfloat16."""
    dev = torch.device(device)
    if not use_amp or dev.type != "cuda" or not torch.cuda.is_available():
        return False, torch.float32
    if torch.cuda.is_bf16_supported():
        return True, torch.bfloat16
    return True, torch.float16


def format_tile_metric_keys(tile_hw: Tuple[int, int] = (256, 256)) -> Tuple[str, str]:
    """生成带图块尺寸后缀的标准列名，默认 'Tile_FLOPs (G / 256x256)' 与 'Tile_Latency (ms / 256x256)'."""
    h, w = int(tile_hw[0]), int(tile_hw[1])
    return f"Tile_FLOPs (G / {h}x{w})", f"Tile_Latency (ms / {h}x{w})"


def _count_params_and_macs(
    model: nn.Module,
    single_input_shape: Tuple[int, ...],
    dev: torch.device,
) -> Tuple[float, float]:
    """在 deepcopy 副本上用 thop 统计参数量 Params (M) 与单输入前向计算量 (GFLOPs/GMACs)."""
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    flops_g = float("nan")
    try:
        from thop import profile as thop_profile

        model_copy = copy.deepcopy(model).to(dev).eval().float()
        dummy_fp32 = torch.randn(*single_input_shape, device=dev, dtype=torch.float32)
        with torch.no_grad():
            macs, params = thop_profile(model_copy, inputs=(dummy_fp32,), verbose=False)
        params_m = float(params) / 1e6
        flops_g = float(macs) / 1e9
        del model_copy, dummy_fp32
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    except Exception:
        pass
    return params_m, flops_g


def _measure_gpu_or_cpu_fn(
    fn: Any,
    dev: torch.device,
    warmup_runs: int = 10,
    timed_runs: int = 20,
) -> Tuple[float, float]:
    """使用 torch.cuda.Event（含 warmup_runs 次预热）精确测量函数单次执行耗时 (ms) 与峰值显存 (MB)."""
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        with torch.no_grad():
            for _ in range(max(1, warmup_runs)):
                fn()
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)

        start_evt = torch.cuda.Event(enable_timing=True)
        end_evt = torch.cuda.Event(enable_timing=True)
        with torch.no_grad():
            start_evt.record()
            for _ in range(max(1, timed_runs)):
                fn()
            end_evt.record()

        torch.cuda.synchronize(dev)
        latency_ms = float(start_evt.elapsed_time(end_evt)) / max(1, timed_runs)
        peak_vram_mb = float(torch.cuda.max_memory_allocated(dev)) / (1024.0 ** 2)
    else:
        with torch.no_grad():
            for _ in range(max(1, warmup_runs)):
                fn()
            t0 = time.perf_counter()
            for _ in range(max(1, timed_runs)):
                fn()
            t1 = time.perf_counter()
        latency_ms = (t1 - t0) * 1000.0 / max(1, timed_runs)
        peak_vram_mb = 0.0

    return latency_ms, peak_vram_mb


def profile_seg_model(
    model: nn.Module,
    in_channels: int,
    tile_hw: Tuple[int, int] = (256, 256),
    device: torch.device | str = "cuda",
    use_amp: bool = True,
    warmup_runs: int = 10,
    timed_runs: int = 30,
) -> Dict[str, Any]:
    """评测 2D 语义分割模型推完一整张 (H, W) 遥感图块的效率指标."""
    h, w = int(tile_hw[0]), int(tile_hw[1])
    num_pixels = h * w
    flops_col, lat_col = format_tile_metric_keys((h, w))

    dev = torch.device(device if (str(device).startswith("cuda") and torch.cuda.is_available()) else "cpu")
    amp_enabled, amp_dtype = resolve_amp_dtype(use_amp=use_amp, device=dev)

    params_m, tile_flops_g = _count_params_and_macs(model, (1, in_channels, h, w), dev)

    model = model.to(dev).eval()
    dummy_tile = torch.randn(1, in_channels, h, w, device=dev, dtype=torch.float32)

    def _run_seg_tile() -> None:
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
            logits = model(dummy_tile)
            _ = logits[:, 1:].argmax(dim=1) if logits.shape[1] > 1 else logits.argmax(dim=1)

    tile_latency_ms, peak_vram_mb = _measure_gpu_or_cpu_fn(
        _run_seg_tile, dev=dev, warmup_runs=warmup_runs, timed_runs=timed_runs
    )
    throughput_mpix = num_pixels / max(tile_latency_ms * 1000.0, 1e-6)

    del dummy_tile
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "Params (M)": round(params_m, 3),
        flops_col: round(tile_flops_g, 3) if np.isfinite(tile_flops_g) else "-",
        lat_col: round(tile_latency_ms, 3),
        "Throughput (MPixels/s)": round(throughput_mpix, 3),
        "Peak VRAM (MB)": round(peak_vram_mb, 2),
    }


def profile_hsi_model(
    model: nn.Module,
    in_channels: int,
    patch_size: int = 11,
    tile_hw: Tuple[int, int] = (256, 256),
    infer_batch_size: int = 1024,
    device: torch.device | str = "cuda",
    use_amp: bool = True,
    warmup_runs: int = 10,
    timed_runs: int = 10,
) -> Dict[str, Any]:
    """评测 3D/空谱高光谱模型批量滑窗推完一整张 (H, W) 图块全部像元 (默认 65,536 个 patch) 的效率指标.

    口径说明:
        - Tile_FLOPs = 单像元邻域 (1, C, P, P) 前向 FLOPs × (H × W)
        - Tile_Latency = 反射填充 + 2D unfold 切片 + 分批遍历全部 H×W 像元完成分类图预测的实测总耗时
    """
    h, w = int(tile_hw[0]), int(tile_hw[1])
    num_pixels = h * w
    flops_col, lat_col = format_tile_metric_keys((h, w))

    dev = torch.device(device if (str(device).startswith("cuda") and torch.cuda.is_available()) else "cpu")
    amp_enabled, amp_dtype = resolve_amp_dtype(use_amp=use_amp, device=dev)

    params_m, single_patch_flops_g = _count_params_and_macs(
        model, (1, in_channels, patch_size, patch_size), dev
    )
    tile_flops_g = single_patch_flops_g * num_pixels if np.isfinite(single_patch_flops_g) else float("nan")

    model = model.to(dev).eval()
    dummy_tile = torch.randn(1, in_channels, h, w, device=dev, dtype=torch.float32)
    r = patch_size // 2
    rows_per_step = max(1, int(infer_batch_size) // w)

    def _run_hsi_full_tile() -> None:
        padded = F.pad(dummy_tile, (r, r, r, r), mode="reflect")
        # 零拷贝展开为 (1, C, H, W, P, P) 视图，再按行块物化为 (B_step, C, P, P) 控制显存峰值
        grid = padded.unfold(2, patch_size, 1).unfold(3, patch_size, 1)
        out_preds = torch.empty((h, w), device=dev, dtype=torch.long)
        for r0 in range(0, h, rows_per_step):
            r1 = min(r0 + rows_per_step, h)
            batch_patches = (
                grid[0, :, r0:r1, :, :, :]
                .permute(1, 2, 0, 3, 4)
                .contiguous()
                .view(-1, in_channels, patch_size, patch_size)
            )
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                logits = model(batch_patches)
            out_preds[r0:r1] = logits.argmax(dim=1).view(r1 - r0, w)

    tile_latency_ms, peak_vram_mb = _measure_gpu_or_cpu_fn(
        _run_hsi_full_tile, dev=dev, warmup_runs=warmup_runs, timed_runs=timed_runs
    )
    throughput_mpix = num_pixels / max(tile_latency_ms * 1000.0, 1e-6)

    del dummy_tile
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "Params (M)": round(params_m, 3),
        flops_col: round(tile_flops_g, 3) if np.isfinite(tile_flops_g) else "-",
        lat_col: round(tile_latency_ms, 3),
        "Throughput (MPixels/s)": round(throughput_mpix, 3),
        "Peak VRAM (MB)": round(peak_vram_mb, 2),
    }


def profile_ml_model(
    ml_model: Any,
    in_channels: int,
    tile_hw: Tuple[int, int] = (256, 256),
    batch_pixels: int = 200000,
    warmup_runs: int = 3,
    timed_runs: int = 10,
) -> Dict[str, Any]:
    """评测传统机器学习模型通过 predict_map 推完一整张 (H, W) 图块的实测耗时与吞吐率."""
    h, w = int(tile_hw[0]), int(tile_hw[1])
    num_pixels = h * w
    flops_col, lat_col = format_tile_metric_keys((h, w))

    dummy_cube_hwc = np.random.randn(h, w, in_channels).astype(np.float32)
    for _ in range(max(1, warmup_runs)):
        _ = ml_model.predict_map(dummy_cube_hwc, batch_pixels=batch_pixels)

    t0 = time.perf_counter()
    for _ in range(max(1, timed_runs)):
        _ = ml_model.predict_map(dummy_cube_hwc, batch_pixels=batch_pixels)
    t1 = time.perf_counter()

    tile_latency_ms = (t1 - t0) * 1000.0 / max(1, timed_runs)
    throughput_mpix = num_pixels / max(tile_latency_ms * 1000.0, 1e-6)

    return {
        "Params (M)": "-",
        flops_col: "-",
        lat_col: round(tile_latency_ms, 3),
        "Throughput (MPixels/s)": round(throughput_mpix, 3),
        "Peak VRAM (MB)": 0.0,
    }
