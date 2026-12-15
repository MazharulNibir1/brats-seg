"""Explanations of one region's score over one window (reports/design.md, section 5).

Replaces the integrated gradients and Grad-CAM of SwinSSM's visualizations.py (MIT, (c) 2026
Imroz Eshan): one window instead of a squeezed volume, 32 steps instead of 4, and a target
restricted to the region the model predicts.
"""

from collections.abc import Callable

import torch
from torch import nn

type Target = Callable[[torch.Tensor], torch.Tensor]  # window (1, 4, x, y, z) to a scalar


def region_target(model: nn.Module, region: int, mask: torch.Tensor) -> Target:
    """The sum of one region's logits over `mask`, the voxels predicted as that region:
    summing every voxel would mostly explain the background."""
    return lambda window: (model(window)[0, region] * mask).sum()


def integrated_gradients(
    target: Target, window: torch.Tensor, steps: int
) -> tuple[torch.Tensor, float]:
    """Attribution per channel and voxel against an all-zero baseline (each scan's brain mean
    after normalisation), by the midpoint rule; and the completeness gap: |sum of attributions
    - (target(window) - target(baseline))|, relative to the latter."""
    gradients = torch.zeros_like(window)
    for step in range(steps):  # one pass at a time: memory, not speed, is the limit
        scaled = (window * (step + 0.5) / steps).requires_grad_()
        gradients += torch.autograd.grad(target(scaled), scaled)[0]
    attribution = window * gradients / steps
    with torch.no_grad():
        change = target(window) - target(torch.zeros_like(window))
    gap = (attribution.sum() - change).abs() / change.abs().clamp_min(1e-12)
    return attribution[0].detach(), float(gap)


def grad_cam(target: Target, layer: nn.Module, window: torch.Tensor) -> torch.Tensor:
    """Grad-CAM at `layer`'s output, upsampled to the window and scaled to a maximum of 1."""
    captured: list[torch.Tensor] = []
    hook = layer.register_forward_hook(lambda _, __, output: captured.append(output))
    try:
        # An input that needs gradients keeps the graph even when the weights are frozen.
        score = target(window.detach().requires_grad_())
    finally:
        hook.remove()
    (gradient,) = torch.autograd.grad(score, captured[0])
    weights = gradient.mean((2, 3, 4), keepdim=True)
    cam = torch.relu((weights * captured[0]).sum(1, keepdim=True))
    cam = nn.functional.interpolate(cam, window.shape[2:], mode="trilinear")[0, 0].detach()
    return cam / cam.max().clamp_min(1e-12)
