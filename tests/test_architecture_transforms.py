import torch
from pulmoscan.architecture_optimization import (
    NativeResolutionResNet,
    apply_channel_optimization,
    apply_depthwise_separable_optimization,
    apply_interpolation_removal_optimization,
)
from pulmoscan.model import ResNetBaseline


def test_remove_interpolation_and_dw_sep_reduces_params():
    base = ResNetBaseline(num_classes=2, input_size=64, pretrained=False, fine_tune=True)
    native = apply_interpolation_removal_optimization(base, native_size=64)
    assert isinstance(native, NativeResolutionResNet)
    before_params = sum(p.numel() for p in native.parameters())
    dw_model = apply_depthwise_separable_optimization(native)
    after_params = sum(p.numel() for p in dw_model.parameters())
    assert after_params < before_params * 0.25
    x = torch.randn(2, 3, 64, 64)
    out = dw_model(x)
    assert out.shape == (2, 2)


def test_channels_last_hook_forward():
    base = ResNetBaseline(num_classes=2, input_size=64, pretrained=False, fine_tune=True)
    opt = apply_channel_optimization(apply_interpolation_removal_optimization(base, native_size=64))
    out = opt(torch.randn(2, 3, 64, 64))
    assert out.shape == (2, 2) and torch.isfinite(out).all()
