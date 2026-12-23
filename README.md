<div align="center">

<img src="assets/hero-banner.svg" alt="PulmoScan Hero Banner" width="100%" />

<p>
  <a href="https://github.com/kenseiAmit/pulmoscan-hardware-aware-onnx-radiology/actions/workflows/ci.yml">
    <img src="https://github.com/kenseiAmit/pulmoscan-hardware-aware-onnx-radiology/actions/workflows/ci.yml/badge.svg" alt="CI Status" />
  </a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/ONNX%20Runtime-FP16%202.77MB-059669" alt="ONNX FP16" />
  <img src="https://img.shields.io/badge/License-MIT-10B981" alt="MIT License" />
</p>

</div>

## Architecture Blueprint

![PulmoScan Architecture Blueprint](docs/images/architecture_blueprint.png)

## Overview

**PulmoScan** is a hardware-aware clinical computer vision and FP16 ONNX deployment suite (`PneumoniaMNIST` `64x64` pediatric chest radiographs, `n = 624`). By eliminating `64x64 -> 224x224` input upsampling (`99.69%` wasted FLOPs), substituting **Depthwise Separable Convolutions** (`11.18M -> 1.45M` params), adding an ONNX-safe `channels_last` memory-format hook, and exporting to **FP16 ONNX Runtime (`CUDAExecutionProvider`)**, PulmoScan satisfies **5/5 production clinical SLAs**.

## Production SLA Scorecard

| Production SLA | Target | FP32 ResNet-18 Baseline | Champion PyTorch (Exp 7) | FP16 ONNX Runtime (`verify`) |
| :--- | :---: | :---: | :---: | :---: |
| **Memory Footprint** | `< 100 MB` | `330.5 MB` peak (`42.64 MB` wts) | `91.2 MB` peak (`5.53 MB` wts) | **`2.77 MB` (`15.25 MB` peak GPU)** |
| **Single-Sample Latency (`BS=1`)** | `< 3.0 ms` | `2.91 ms` | `4.34 ms` | **`0.828 ms` (`1,208 sps`)** |
| **Batch Throughput** | `> 2,000 sps` | `1,245 sps` (`BS=32`) | `7,218 sps` (`BS=32`) | **`27,295.79 sps` (`BS=64`)** |
| **Compute Complexity** | `< 0.4 GFLOPs` | `1.8192 GFLOPs` | **`0.0281 GFLOPs (-98.46%)`** | **`0.0281 GFLOPs (-98.5%)`** |
| **Clinical Sensitivity** | `> 98.0%` | `99.7%` | `99.0%` | **`98.97%` (`386 TP, 4 FN`)** |

<p align="center">
  <img src="assets/live-demo.svg" alt="PulmoScan CLI Trace" width="92%" />
</p>

## Empirical Visualizations

| PneumoniaMNIST Radiograph Samples | Batch Size Latency & Throughput |
| :---: | :---: |
| ![PneumoniaMNIST Samples](docs/images/charts/nb01_fig02_cell11.png) | ![Batch Size Analysis](docs/images/charts/nb02_fig02_cell35.png) |
| **Architecture SLAs vs Targets** | **ONNX Runtime FP16 Scaling** |
| ![SLAs](docs/images/charts/nb02_fig05_cell39.png) | ![ONNX Scaling](docs/images/charts/nb03_fig01_cell19.png) |

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -v
pulmoscan verify-onnx
pulmoscan sla-report
```


### Additional Empirical Telemetry

![8-Experiment Hardware-Aware Ablation: GFLOPs vs. Clinical Sensitivity](docs/images/charts/ablation_waterfall_gflops_sensitivity.png)
