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
