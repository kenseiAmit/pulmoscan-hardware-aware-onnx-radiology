"""PulmoScan: Hardware-Aware Medical Vision & FP16 ONNX Engine."""

__version__ = "1.0.0"

from pulmoscan.architecture_optimization import (
    DepthwiseSeparableConv2d,
    NativeResolutionResNet,
    apply_interpolation_removal_optimization,
    apply_depthwise_separable_optimization,
    apply_channel_optimization,
)
from pulmoscan.deployment import verify_onnx_artifact, load_openvino_config, load_e2e_telemetry

__all__ = [
    "__version__",
    "DepthwiseSeparableConv2d",
    "NativeResolutionResNet",
    "apply_interpolation_removal_optimization",
    "apply_depthwise_separable_optimization",
    "apply_channel_optimization",
    "verify_onnx_artifact",
    "load_openvino_config",
    "load_e2e_telemetry",
]
