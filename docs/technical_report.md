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
| **Exp 1** | Interpolation Removal (`64x64`) | 11.18M | 190.85 | 6,847.2 | 2.710 | 91.84% | 99.49% | 4/5 |
| **Exp 2** | Depthwise Separable Conv | 1.45M | 286.67 | 1,663.7 | 4.060 | 81.05% | 97.95% (`t=0.3`) | 1/5 |
| **Exp 3** | Grouped Conv (`groups=4`) | 2.94M | 298.96 | 1,076.7 | 2.950 | 69.11% | 99.74% | 2/5 |
| **Exp 4** | Inverted Residuals | 6.08M | 471.38 | 595.2 | 3.237 | 27.77% | 99.49% | 1/5 |
| **Exp 5** | Channel Optimization (`channels_last`) | 11.18M | 381.66 | 880.8 | 2.976 | 0.00% | 100.00% | 2/5 |
| **Exp 6** | Parameter Sharing | 4.87M | 327.34 | 1,239.1 | 2.878 | 0.00% | 100.00% | 2/5 |
| **Exp 7 (Champion)** | **Interp Removal + DW Sep + Channel Opt** | **1.45M** | **91.2** | **7,218** | **4.34** | **98.46%** | **99.0%** (`98.97%`) | **4/5** |
| **Exp 8** | Interp Removal + Grouped(4) + Channel Opt | 2.94M | 104.51 | 9,393.3 | 2.895 | 97.48% | 99.49% | 4/5 |

**Engineering Highlight:** Adding an ONNX-export-safe `_channels_last_pre_hook` (guarded by `torch.onnx.is_in_onnx_export()`) cut `Memory Ops` overhead to **`1.5%`** while preserving clean `NCHW` ONNX export.

Key visualizations:
- [Batch Size Latency, Throughput & Efficiency Scaling](images/charts/nb02_fig02_cell35.png)
- [Architecture Optimization Results vs Production Targets](images/charts/nb02_fig05_cell39.png)

---

## 4. Hardware Acceleration & Production Deployment (Notebook 3)

Exporting the champion model (`1,449,986` params) to **ONNX (`opset=17`)** and converting to **FP16** for **ONNX Runtime (`CUDAExecutionProvider`)** eliminated eager PyTorch `BS=1` dispatch overhead (`4.34 ms -> 0.911 ms`, a **4.76x** speedup):

- **ONNX Runtime Batch Scaling (`FP16`, `Peak GPU Memory = 15.25 MB` across all batch sizes):**
  - `BS=1`: `0.911 ms` (`1,097.66 samples/sec`)
  - `BS=4`: `1.030 ms` (`3,883.84 samples/sec`)
  - `BS=16`: `1.288 ms` (`12,419.22 samples/sec`)
  - `BS=32`: `1.775 ms` (`18,031.71 samples/sec`)
  - `BS=64`: **`2.345 ms` (`27,295.79 samples/sec`)**
- [ONNX Runtime Batch Scaling Chart](images/charts/nb03_fig01_cell19.png)
- **Production Artifacts Included:**
  - [`deployment/model_repository/pulmoscan_pneumonia_prod/1/model.onnx`](../deployment/model_repository/pulmoscan_pneumonia_prod/1/model.onnx) (`2.77 MB` FP16 ONNX)
  - [`deployment/openvino_hospital_config.yaml`](../deployment/openvino_hospital_config.yaml) (Intel CPU hospital workstation INT8 configuration)
  - [`src/pulmoscan/deployment.py`](../src/pulmoscan/deployment.py) & [e2e_test_results.json](../benchmarks/e2e_test_results.json)
