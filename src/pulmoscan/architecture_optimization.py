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
    min_channels: int = 16,
    preserve_residuals: bool = True,
) -> nn.Module:
    """
    Convert suitable Conv2d layers to DepthwiseSeparableConv2d for clinical efficiency.
    """
    optimized_model = copy.deepcopy(model)
    replacements = 0

    print("Applying depthwise separable convolution optimization...")

    candidates: List[Tuple[str, nn.Conv2d]] = []
    for name, module in optimized_model.named_modules():
        if not isinstance(module, nn.Conv2d):
            continue
        if layer_names is not None and name not in layer_names:
            continue
        if preserve_residuals and "downsample" in name:
            continue
        if (
            module.kernel_size[0] > 1
            and module.groups == 1
            and module.in_channels >= min_channels
            and module.out_channels >= min_channels
        ):
            candidates.append((name, module))

    for name, conv in candidates:
        dw_block = DepthwiseSeparableConv2d(
            in_channels=conv.in_channels,
            out_channels=conv.out_channels,
            kernel_size=conv.kernel_size,
            stride=conv.stride,
            padding=conv.padding,
            dilation=conv.dilation,
            bias=(conv.bias is not None),
        )
        _set_submodule(optimized_model, name, dw_block)
        replacements += 1

    if replacements > 0:
        print(f"DEPTHWISE SEPARABLE completed: Successfully applied to layers with {replacements} replacements")
    else:
        print("WARNING: DEPTHWISE SEPARABLE not applied: No suitable layers found for replacement")

    return optimized_model


# --------------------------------------
# GROUPED CONVOLUTION MODULES
# --------------------------------------

def apply_grouped_convolution_optimization(
    model: nn.Module,
    groups: int = 2,
    min_channels: int = 32,
    layer_names: Optional[List[str]] = None,
    do_depthwise: Optional[bool] = False,
) -> nn.Module:
    """
    Convert suitable Conv2d layers to grouped convolutions for parallel efficiency.
    """
    optimized_model = copy.deepcopy(model)
    replacements = 0
    skipped = 0

    print(f"Applying grouped convolution optimization (groups={groups})...")

    candidates: List[Tuple[str, nn.Conv2d]] = []
    for name, module in optimized_model.named_modules():
        if not isinstance(module, nn.Conv2d):
            continue
        if layer_names is not None and name not in layer_names:
            continue
        if module.kernel_size[0] <= 1 or module.groups != 1:
            skipped += 1
            continue

        target_groups = module.in_channels if do_depthwise else groups
        if (
            module.in_channels >= min_channels
            and module.out_channels >= min_channels
            and module.in_channels % target_groups == 0
            and module.out_channels % target_groups == 0
        ):
            candidates.append((name, module))
        else:
            skipped += 1

    for name, conv in candidates:
        target_groups = conv.in_channels if do_depthwise else groups
        grouped_conv = nn.Conv2d(
            in_channels=conv.in_channels,
            out_channels=conv.out_channels,
            kernel_size=conv.kernel_size,
            stride=conv.stride,
            padding=conv.padding,
            dilation=conv.dilation,
            groups=target_groups,
            bias=(conv.bias is not None),
        )
        _set_submodule(optimized_model, name, grouped_conv)
        replacements += 1

    if replacements > 0:
        print(f"GROUPED CONV completed: Successfully applied to layers with {replacements} replacements. Skipped {skipped} layers.")
        print("\nDEPLOYMENT TIP: For some hardware (like NVIDIA GPUs), grouped convolutions may require specific memory formats (channels_last) and mixed precision to achieve maximum throughput.")
    else:
        print("WARNING: GROUPED CONV not applied: No suitable layers found for replacement")

    return optimized_model


# --------------------------------------
# INVERTED RESIDUAL BLOCKS
# --------------------------------------

def apply_inverted_residual_optimization(
    model: nn.Module,
    target_layers: Optional[List[str]] = None,
    expand_ratio: int = 6,
) -> nn.Module:
    """
    Replace suitable BasicBlock modules with mobile-optimized InvertedResidualBlock.
    """
    optimized_model = copy.deepcopy(model)
    replacements = 0

    print("Applying mobile inverted residual optimization...")

    candidates: List[Tuple[str, BasicBlock]] = []
    for name, module in optimized_model.named_modules():
        if isinstance(module, BasicBlock):
            if target_layers is not None and not any(t in name for t in target_layers):
                continue
            candidates.append((name, module))

    for name, block in candidates:
        in_channels = block.conv1.in_channels
        out_channels = block.conv2.out_channels
        stride = block.stride
        inv_block = InvertedResidualBlock(
            in_channels=in_channels,
            out_channels=out_channels,
            stride=stride,
            expand_ratio=expand_ratio,
            downsample=copy.deepcopy(block.downsample) if block.downsample is not None else None,
        )
        _set_submodule(optimized_model, name, inv_block)
        replacements += 1

    if replacements > 0:
        print(f"INVERTED RESIDUALS completed: Successfully applied to layers with {replacements} replacements")
    else:
        print("WARNING: INVERTED RESIDUALS not applied: No suitable layers found for replacement")

    return optimized_model


# --------------------------------------
# LOW-RANK FACTORIZATION MODULES
# --------------------------------------

def apply_lowrank_factorization(
    model: nn.Module,
    min_params: int = 10_000,
    rank_ratio: float = 0.25,
) -> nn.Module:
    """
    Apply SVD-initialized low-rank factorization to large linear layers.
    """
    optimized_model = copy.deepcopy(model)
    replacements = 0

    print("Applying low-rank factorization optimization...")

    candidates: List[Tuple[str, nn.Linear, int]] = []
    for name, module in optimized_model.named_modules():
        if isinstance(module, nn.Linear):
            total_p = module.in_features * module.out_features
            if total_p >= min_params:
                rank = max(1, int(min(module.in_features, module.out_features) * rank_ratio))
                if rank * (module.in_features + module.out_features) < total_p:
                    candidates.append((name, module, rank))

    for name, linear, rank in candidates:
        _set_submodule(optimized_model, name, LowRankLinear(linear, rank))
        replacements += 1

    if replacements > 0:
        print(f"LOW RANK FACTORIZATION completed: Successfully applied to layers with {replacements} replacements")
    else:
        print("WARNING: LOW RANK FACTORIZATION not applied: No suitable layers found for replacement")

    return optimized_model


# --------------------------------------
# CHANNEL OPTIMIZATION FUNCTIONS
# --------------------------------------

def _channels_last_pre_hook(_module: nn.Module, inputs: Tuple[Any, ...]) -> Tuple[Any, ...]:
    """Convert 4D NCHW input tensors to channels_last (NHWC) at runtime (skipped during ONNX export)."""
    if inputs and isinstance(inputs[0], torch.Tensor) and inputs[0].dim() == 4:
        if not torch.onnx.is_in_onnx_export():
            return (inputs[0].to(memory_format=torch.channels_last),) + inputs[1:]
    return inputs


def apply_channel_optimization(
    model: nn.Module,
    enable_channels_last: bool = True,
    enable_inplace_relu: bool = True,
) -> nn.Module:
    """
    Apply channel-level optimizations (channels_last NHWC memory layout + in-place ReLU).
    """
    optimized_model = copy.deepcopy(model)

    print("Applying channel-level hardware optimizations...")

    inplace_count = 0
    if enable_inplace_relu:
        for module in optimized_model.modules():
            if isinstance(module, (nn.ReLU, nn.ReLU6)) and not module.inplace:
                module.inplace = True
                inplace_count += 1

    if enable_channels_last:
        optimized_model = optimized_model.to(memory_format=torch.channels_last)
        optimized_model._channels_last_enabled = True
        optimized_model.register_forward_pre_hook(_channels_last_pre_hook)

    print(f"CHANNEL OPTIMIZATION completed (inplace_relu={inplace_count}, channels_last={enable_channels_last})")
    return optimized_model


# --------------------------------------
# PARAMETER SHARING FUNCTIONS
# --------------------------------------

def apply_parameter_sharing(
    model: nn.Module,
    sharing_groups: Optional[List[List[str]]] = None,
    layer_types: Optional[List[Type[nn.Module]]] = None,
) -> nn.Module:
    """
    Apply parameter sharing between layers with identical weight shapes.
    """
    if layer_types is None:
        layer_types = [nn.Conv2d]

    optimized_model = copy.deepcopy(model)
    total_shared = 0
    total_parameters_shared = 0

    print("Applying parameter sharing optimization...")

    module_map = dict(optimized_model.named_modules())

    if sharing_groups is None:
        groups_by_sig: Dict[Tuple[Any, ...], List[nn.Module]] = {}
        for _, module in optimized_model.named_modules():
            if any(isinstance(module, t) for t in layer_types):
                sig = (
                    type(module),
                    tuple(module.weight.shape),
                    getattr(module, "stride", None),
                    getattr(module, "padding", None),
                    getattr(module, "groups", None),
                )
                groups_by_sig.setdefault(sig, []).append(module)
        resolved_groups = [grp for grp in groups_by_sig.values() if len(grp) > 1]
    else:
        resolved_groups = []
        for names in sharing_groups:
            grp = [module_map[n] for n in names if n in module_map]
            if len(grp) > 1:
                resolved_groups.append(grp)

    for grp in resolved_groups:
        master = grp[0]
        for target in grp[1:]:
            if target.weight.shape == master.weight.shape:
                target.weight = master.weight
                total_shared += 1
                total_parameters_shared += master.weight.numel()
                if master.bias is not None and target.bias is not None and target.bias.shape == master.bias.shape:
                    target.bias = master.bias
                    total_parameters_shared += master.bias.numel()

    if total_shared > 0:
        print(f"PARAMETER SHARING completed - Successfully shared parameters for {total_shared} layers")
        print(f"   Total parameters shared: {total_parameters_shared:,}")
    else:
        print("WARNING: PARAMETER SHARING failed - No suitable layer groups found for optimization")

    return optimized_model
