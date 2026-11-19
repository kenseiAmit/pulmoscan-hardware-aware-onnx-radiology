"""ONNX Runtime verification, OpenVINO config inspection, and SLA telemetry."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict
import numpy as np
import onnx
import onnxruntime as ort
import yaml


def verify_onnx_artifact(onnx_path: str | Path, batch_size: int = 1) -> Dict[str, Any]:
    """Validate ONNX graph integrity via onnx.checker and run a dry-run ONNX Runtime forward pass."""
    path = Path(onnx_path)
    if not path.exists():
        raise FileNotFoundError(f"ONNX model not found: {path}")
    model = onnx.load(str(path))
    onnx.checker.check_model(model)

    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(str(path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    inp = session.get_inputs()[0]
    out = session.get_outputs()[0]
    is_fp16 = "float16" in str(inp.type).lower()
    dtype = np.float16 if is_fp16 else np.float32
    dummy = np.zeros((batch_size, 3, 64, 64), dtype=dtype)
    logits = session.run([out.name], {inp.name: dummy})[0]
    return {
        "model_size_mb": round(path.stat().st_size / (1024 * 1024), 3),
        "precision": "FP16" if is_fp16 else "FP32",
        "input_name": inp.name,
        "output_shape": list(logits.shape),
        "finite_logits": bool(np.isfinite(logits).all()),
    }


def load_openvino_config(yaml_path: str | Path) -> Dict[str, Any]:
    """Load Intel OpenVINO hospital workstation deployment configuration."""
    return yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8"))


def load_e2e_telemetry(json_path: str | Path) -> Dict[str, Any]:
    """Load verified T4 CUDAExecutionProvider E2E latency and clinical sensitivity metrics."""
    return json.loads(Path(json_path).read_text(encoding="utf-8"))
