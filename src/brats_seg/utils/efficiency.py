"""Model size for the results table. Latency is measured in the browser."""

from torch import nn


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())
