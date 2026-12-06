# OSE-LULC-Bench：遥感多/高光谱细粒度地物分类统一评估框架

面向本科毕业论文《基于东方慧眼高光谱影像的细粒度地物分类方法性能评估》构建的轻量、防泄漏、Windows 单卡（NVIDIA RTX 4060 8GB）友好型统一评测基准库。

## 1. 核心特性
- **三类主流范式同台公平评测**：
  - **传统机器学习（像元级）**：`RandomForest`、`XGBoost`
  - **2D 语义分割（整图滑窗级）**：`U-Net`、`DeepLabV3+`、`SegFormer`（支持任意输入波段数）、内置轻量级 `UNetFormer`
  - **3D/空谱高光谱分类（邻域块级）**：`SSRN`、`HybridSN`、`SpectralFormer`（Patch-wise GSE + CAF）
  - **外部大模型无感并表**：`engine/eval_external.py` 支持直接导入服务器跑出的 `MambaHSI`、`DOFA`、`HyperSIGMA` 等 `.npy/.tif` 预测结果，共享同一测试掩膜与指标口径并入总对比表。
- **东方慧眼（OSE）窄波段光谱模拟**：支持从 WHU-Hi 等连续高光谱数据按高斯光谱响应函数（SRF）抽取 400–1000 nm 的 16/15 个窄波段，或剔除 945 nm / 1375 nm 大气吸收波段。
- **严格零泄漏保证**：三类模型共享同一份无重叠 `train/val/test` 掩膜；光谱归一化统计量严格仅在 `train_mask` 上拟合；2D 语义分割训练切块自动将验证/测试像元置为 `ignore_index=0`。
- **8GB 显存友好**：默认启用 `torch.amp.autocast('cuda', dtype=torch.bfloat16)`、支持梯度累积与按需反射填充切片。

## 2. 快速上手

### 2.1 运行全链路离线冒烟测试
```powershell
C:\Users\ll\miniforge3\envs\ose-local\python.exe scripts\smoke_test.py
```

### 2.2 按 YAML 配置文件运行正式实验
```powershell
# 运行默认或自定义配置
C:\Users\ll\miniforge3\envs\ose-local\python.exe scripts\run_benchmark.py --config configs\whuhi_ose_sim.yaml

# 仅重跑指定子集模型并自动更新汇总表
C:\Users\ll\miniforge3\envs\ose-local\python.exe scripts\run_benchmark.py --config configs\ose_real_tif.yaml --models UNetFormer SpectralFormer
```

### 2.3 导入外部服务器模型预测结果并入总表
```powershell
C:\Users\ll\miniforge3\envs\ose-local\python.exe engine\eval_external.py `
  --pred path\to\mambahsi_pred.npy `
  --gt results\splits\gt_label.npy `
  --test-mask results\splits\test_mask.npy `
  --model-name MambaHSI `
  --summary-csv results\summary_table.csv
```
