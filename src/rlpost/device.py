"""Place a batch on the device the module is already on.

The collators build CPU tensors. A CUDA module cannot take those tensors
as they are. ``tensor_to_device`` moves one tensor. When the destination
is CUDA and the tensor is on CPU, the tensor is pinned first and the copy
is ``non_blocking``. ``pin_memory`` is not called for a CPU destination:
that call raises when CUDA is absent.

``align_optimizer_state`` moves Adam moment tensors onto each parameter's
device after ``load_checkpoint``. The scalar ``step`` counter is left
where ``load_state_dict`` put it. ``torch.load`` has already mapped the
file to CPU, so a checkpoint saved on CUDA loads into a CPU module, and
the same file loads into a CUDA module when that module was placed first.
"""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn
from torch.optim import Optimizer


def resolve_device(name: str) -> torch.device:
    """``cpu`` or ``cuda``. ``cuda`` requires ``torch.cuda.is_available()``."""
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested and torch.cuda.is_available() is false. "
                "The CPU wheel has no CUDA device."
            )
        return torch.device("cuda")
    raise ValueError(f"device must be cpu or cuda, got {name!r}")


def module_device(module: nn.Module) -> torch.device:
    """Device of the first parameter."""
    try:
        return next(module.parameters()).device
    except StopIteration as exc:
        raise ValueError("module has no parameters") from exc


def tensor_to_device(value: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Copy ``value`` to ``device``. Pin a CPU tensor on the way to CUDA.

    A tensor that is already on ``device`` is returned as it is.
    ``pin_memory`` runs only for a CUDA destination, and only for a CPU
    tensor that is not already pinned.
    """
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"value must be a tensor, got {type(value).__name__}")
    if value.device == device:
        return value
    if device.type == "cuda" and value.device.type == "cpu":
        if not value.is_pinned():
            value = value.pin_memory()
        return value.to(device, non_blocking=True)
    return value.to(device)


def tensors_to_device(batch: Mapping[str, object], device: torch.device) -> dict[str, object]:
    """Copy each tensor in ``batch`` to ``device``. Other values stay."""
    moved: dict[str, object] = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            moved[key] = tensor_to_device(value, device)
        else:
            moved[key] = value
    return moved


def align_optimizer_state(optimizer: Optimizer) -> None:
    """Move moment tensors onto the parameter they belong to.

    A checkpoint is loaded with ``map_location='cpu'``. ``load_state_dict``
    copies parameter data onto the module, which may be CUDA, and can leave
    ``exp_avg`` and ``exp_avg_sq`` on CPU. The next ``step`` then mixes
    devices. A 0-dim tensor, the Adam ``step`` counter, is not moved.
    """
    for group in optimizer.param_groups:
        for param in group["params"]:
            state = optimizer.state.get(param)
            if not state:
                continue
            for key, value in list(state.items()):
                if (
                    isinstance(value, torch.Tensor)
                    and value.dim() > 0
                    and value.device != param.device
                ):
                    state[key] = value.to(param.device)
