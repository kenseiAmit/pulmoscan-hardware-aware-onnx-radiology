"""
Architecture optimization utilities for hardware-aware model optimization in medical imaging.

This module provides comprehensive implementations of modern neural network optimization
techniques specifically designed for clinical deployment scenarios. Focuses on reducing
computational overhead, memory usage, and inference latency while maintaining diagnostic
accuracy for the PneumoniaMNIST binary classification task.

Key optimization strategies:
    - Interpolation Removal: Eliminates computational overhead from resolution upscaling
    - Depthwise Separable Convolutions: Reduces parameters and FLOPs significantly
    - Grouped Convolutions: Parallel channel processing for improved efficiency
    - Inverted Residual Blocks: Mobile-optimized residual architectures
    - Low-Rank Factorization: Matrix decomposition for parameter reduction
    - Channel Optimization: Memory layout and activation optimizations
    - Parameter Sharing: Weight reuse across similar layer configurations
"""

import copy
from typing import Any, Dict, List, Optional, Tuple, Type

import torch
import torch.nn as nn
import torchvision
from torchvision.models.resnet import BasicBlock


# =============================================================================
# MODULAR OPTIMIZATION BUILDING BLOCKS (Top-level classes for pickling & ONNX)
# =============================================================================

class NativeResolutionResNet(nn.Module):
    """
    Wrapper around ResNetBaseline that processes images at native resolution
    without bilinear upscaling to 224x224.
    """

    def __init__(self, base_model: nn.Module, native_size: int = 64) -> None:
        super().__init__()
        if hasattr(base_model, "model"):
            self.model = base_model.model
            self.num_classes = getattr(base_model, "num_classes", 2)
            base_name = getattr(base_model, "architecture_name", "ResNet-18")
        else:
            self.model = base_model
            self.num_classes = 2
            base_name = "ResNet-18"

        self.input_size = native_size
        self.target_size = native_size
        self.architecture_name = f"{base_name}-Native{native_size}"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class DepthwiseSeparableConv2d(nn.Module):
    """
    Depthwise separable 2D convolution block:
    depthwise spatial conv (groups=in_channels) -> BN -> ReLU -> pointwise 1x1 conv.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Tuple[int, int] = (3, 3),
        stride: Tuple[int, int] = (1, 1),
        padding: Tuple[int, int] = (1, 1),
        dilation: Tuple[int, int] = (1, 1),
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=in_channels,
            bias=False,
        )
        self.dw_bn = nn.BatchNorm2d(in_channels)
        self.dw_relu = nn.ReLU(inplace=True)
        self.pointwise = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.depthwise(x)
        x = self.dw_bn(x)
        x = self.dw_relu(x)
        x = self.pointwise(x)
        return x


class InvertedResidualBlock(nn.Module):
    """
    MobileNetV2-style Inverted Residual Block replacing ResNet BasicBlock:
    1x1 expand -> BN -> ReLU6 -> 3x3 depthwise -> BN -> ReLU6 -> 1x1 project -> BN (+ shortcut).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        expand_ratio: int = 6,
        downsample: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        self.stride = stride
        self.use_res_connect = (stride == 1 and in_channels == out_channels)
        hidden_dim = int(round(in_channels * expand_ratio))

        layers: List[nn.Module] = []
        if expand_ratio != 1:
            layers.extend([
                nn.Conv2d(in_channels, hidden_dim, kernel_size=1, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True),
            ])
        layers.extend([
            nn.Conv2d(
                hidden_dim,
                hidden_dim,
                kernel_size=3,
                stride=stride,
                padding=1,
                groups=hidden_dim,
                bias=False,
            ),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        ])
        self.conv = nn.Sequential(*layers)

        if not self.use_res_connect:
            if downsample is not None:
                self.downsample = downsample
            else:
                self.downsample = nn.Sequential(
                    nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                    nn.BatchNorm2d(out_channels),
                )
        else:
            self.downsample = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_res_connect:
            return x + self.conv(x)
        return self.downsample(x) + self.conv(x)


class LowRankLinear(nn.Module):
    """
    SVD-initialized low-rank factorized Linear layer: W ≈ V @ U.
    """

    def __init__(self, orig_linear: nn.Linear, rank: int) -> None:
        super().__init__()
        in_features = orig_linear.in_features
        out_features = orig_linear.out_features
        has_bias = orig_linear.bias is not None

        self.u_proj = nn.Linear(in_features, rank, bias=False)
        self.v_proj = nn.Linear(rank, out_features, bias=has_bias)

        with torch.no_grad():
            u, s, vh = torch.linalg.svd(orig_linear.weight.data.float(), full_matrices=False)
            sqrt_s = torch.sqrt(s[:rank])
            self.u_proj.weight.copy_((vh[:rank, :] * sqrt_s.unsqueeze(1)).to(orig_linear.weight.dtype))
            self.v_proj.weight.copy_((u[:, :rank] * sqrt_s.unsqueeze(0)).to(orig_linear.weight.dtype))
            if has_bias:
                self.v_proj.bias.copy_(orig_linear.bias.data)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.v_proj(self.u_proj(x))


def _set_submodule(root: nn.Module, target_name: str, new_module: nn.Module) -> None:
    """Replace a nested submodule by dotted name."""
    parts = target_name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_module)


# =============================================================================
# OPTIMIZATION PIPELINE ORCHESTRATOR
# =============================================================================

def create_optimized_model(base_model: nn.Module, optimizations: Dict[str, Any]) -> nn.Module:
    """
    Apply selected optimization strategies in order to create a clinically-optimized model.

    Args:
        base_model: Original ResNet model to optimize for clinical deployment
        optimizations: Dictionary specifying which optimizations to apply with parameters:
            - 'interpolation_removal': bool - Remove upscaling overhead (recommended: True)
            - 'depthwise_separable': bool - Apply depthwise separable convolutions
            - 'grouped_conv': bool - Use grouped convolutions for parallel processing
            - 'channel_optimization': bool - Optimize memory layout and activations
            - 'inverted_residuals': bool - Replace blocks with inverted residuals
            - 'lowrank_factorization': bool - Apply matrix factorization to linear layers
            - 'parameter_sharing': bool - Share weights between similar layers

    Returns:
        Optimized model with selected techniques applied, ready for clinical deployment
    """
    model = copy.deepcopy(base_model)

    print("Starting clinical model optimization pipeline...")

    # Principled order:
    # 1. Input/architecture-level resolution change
    # 2. Block-level topology replacement
    # 3. Layer-level convolution & linear decompositions
    # 4. Weight-tying across finalized layer shapes
    # 5. Hardware memory layout & in-place activation tuning
    optimization_order = [
        "interpolation_removal",
        "inverted_residuals",
        "depthwise_separable",
        "grouped_conv",
        "lowrank_factorization",
        "parameter_sharing",
        "channel_optimization",
    ]

    groups = optimizations.get("groups", 4)
    min_channels = optimizations.get("min_channels", 16)
    expand_ratio = optimizations.get("expand_ratio", 6)
    rank_ratio = optimizations.get("rank_ratio", 0.25)

    optimization_functions = {
        "interpolation_removal": lambda m: apply_interpolation_removal_optimization(m),
        "depthwise_separable": lambda m: apply_depthwise_separable_optimization(m, min_channels=min_channels),
        "grouped_conv": lambda m: apply_grouped_convolution_optimization(m, groups=groups, min_channels=max(32, min_channels)),
        "channel_optimization": lambda m: apply_channel_optimization(m),
        "inverted_residuals": lambda m: apply_inverted_residual_optimization(m, expand_ratio=expand_ratio),
        "lowrank_factorization": lambda m: apply_lowrank_factorization(m, rank_ratio=rank_ratio),
        "parameter_sharing": lambda m: apply_parameter_sharing(m),
    }

    applied_optimizations = []
    for opt_name in optimization_order:
        if optimizations.get(opt_name, False) and opt_name in optimization_functions:
            print(f"   Applying {opt_name.replace('_', ' ')} optimization...")
            try:
                model = optimization_functions[opt_name](model)
                applied_optimizations.append(opt_name)
            except Exception as e:
                print(f"   ERROR: {opt_name} optimization failed: {e}")
        elif opt_name not in optimization_functions:
            print(f"   WARNING: Unknown optimization: {opt_name}")

    if applied_optimizations:
        print(f"Applied optimizations in order: {' -> '.join(applied_optimizations)}")
    else:
        print("No optimizations were applied")

    return model


# --------------------------------------
# INTERPOLATION REMOVAL (NATIVE RESOLUTION)
# --------------------------------------

def apply_interpolation_removal_optimization(model: nn.Module, native_size: int = 64) -> nn.Module:
    """
    Remove interpolation overhead by processing images at native resolution.
    """
    optimized_model = copy.deepcopy(model)
    print(f"Applying native resolution optimization ({native_size}x{native_size})...")

    optimized_model = NativeResolutionResNet(optimized_model, native_size=native_size)

    print("INTERPOLATION REMOVAL completed.")
    return optimized_model


# --------------------------------------
# DEPTHWISE SEPARABLE CONVOLUTION MODULES
# --------------------------------------

def apply_depthwise_separable_optimization(
    model: nn.Module,
    layer_names: Optional[List[str]] = None,
