# PulmoScan: Hardware-Aware Pneumonia Detection — From 330.5 MB ResNet-18 to Sub-Millisecond FP16 ONNX Deployment

**Hardware Platform:** NVIDIA Tesla T4 GPU (CUDA 12.9, ONNX Runtime `CUDAExecutionProvider`)  
**Dataset:** PneumoniaMNIST (`64x64` Pediatric Chest X-Rays, `n = 624` clinical test images)  
**Result:** **5/5 Production SLAs Met** — **98.46% FLOP reduction**, **15.8x model compression** (`42.64 MB -> 2.77 MB`), **3.5x single-sample speedup** (`2.91 ms -> 0.828 ms`), **21.9x peak throughput boost** (`1,245 -> 27,295.79 samples/sec`), and **98.97% clinical sensitivity** (`4/390` false negatives at `threshold = 0.5`).

---

## 1. Executive Summary & Production SLA Scorecard

| Production SLA | Target | Baseline (PyTorch FP32) | Optimized PyTorch (Exp 7) | Final ONNX Runtime (FP16) | E2E Verification (`pulmoscan`) | Status |
|---|---|---|---|---|---|---|
| **Memory Footprint** | `< 100 MB` | `330.5 MB` peak (`42.64 MB` weights) | `91.2 MB` peak (`5.53 MB` weights) | **`2.77 MB`** model (`15.25 MB` peak GPU) | `2.768 MB` | **Met** |
| **Single-Sample Latency (`BS=1`)** | `< 3.0 ms` | `2.91 ms` (`3.22 ms` p95) | `4.34 ms` (eager Python overhead) | **`0.911 ms`** (`1,097.66 sps`) | **`0.828 ms`** (`1,208.13 sps`) | **Met** |
| **Batch Throughput** | `> 2,000 sps` | `1,245 sps` (`BS=32`) | `7,218 sps` (`BS=32`) | **`27,295.79 sps`** (`BS=64`, `2.345 ms`) | **`26,056.39 sps`** (`BS=64`, `2.456 ms`) | **Met** |
| **Compute Complexity** | `< 0.4 GFLOPs` (`>80%` cut) | `1.8192 GFLOPs/sample` | **`0.0281 GFLOPs/sample`** (**`-98.46%`**) | `0.0281 GFLOPs/sample` (`98.5%` cut) | `98.5%` cut | **Met** |
| **Clinical Sensitivity** | `> 98.0%` | `99.7%` (`0.965` AUC) | `99.0%` (`0.942` AUC, `t=0.5`) | **`98.97%`** (`t=0.5`, `86.54%` acc) | **`98.97%`** (`386 TP, 4 FN`) | **Met** |

---

## 2. Root-Cause Bottleneck Discovery (Notebook 1)

Profiling the baseline ResNet-18 (`11,177,538` parameters) exposed two compounding bottlenecks:
1. **Artificial Input Upsampling (`64x64 -> 224x224`)**: Upsampling inside `forward()` inflated spatial feature-map area by **12.25x**, generating **`225.7 MB` of activation memory** (`68.3%` of peak GPU memory) and **`99.69%` of total FLOPs** (`58.03 / 58.21 GFLOPs` at `BS=32`).
2. **Dense `3x3` Convolutions**: Standard `3x3` convolutions across `[64, 128, 256, 512]` channels accounted for `11.18M` parameters (`42.64 MB`).

Key visualization:
- [PneumoniaMNIST Clinical Radiograph Samples](images/charts/nb01_fig02_cell11.png)

---

## 3. Systematic 8-Experiment Architectural Ablation (Notebook 2)

Implemented 7 modular optimization techniques in [`src/pulmoscan/architecture_optimization.py`](../src/pulmoscan/architecture_optimization.py) and benchmarked 8 configurations on the NVIDIA Tesla T4 GPU (full JSON: [ablation_study_results.json](../benchmarks/ablation_study_results.json)):

| Experiment | Techniques | Params | Peak Mem (MB) | Throughput (sps) | Latency (ms) | FLOP Red. (%) | Sensitivity (%) | SLAs |
|---|---|---|---|---|---|---|---|---|
| **Baseline** | None (`224x224`) | 11.18M | 330.50 | 1,245.0 | 2.910 | 0.00% | 99.74% | 1/5 |
