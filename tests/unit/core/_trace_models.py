"""Local model fixtures for the trace-liveness test modules.

``nn.Module`` fixtures exercising the storage-liveness scenarios (residual,
fan-out, aliasing/views, in-place mutation, custom autograd, error paths) on
``torch.device("meta")`` so byte totals are deterministic and
allocator-independent. Private module: the underscore prefix keeps pytest
from collecting it.
"""

from __future__ import annotations

import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# Local models — residual / fan-out / alias / in-place / checkpoint scenarios
# ---------------------------------------------------------------------------


class _ViewModule(nn.Module):
    """Leaf module returning a view of its input (same underlying storage)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.view(x.size(0), -1)


class _TransposeModule(nn.Module):
    """Leaf module returning a transposed view of its input (same storage)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.transpose(0, 1)


class _ExpandModule(nn.Module):
    """Leaf module returning an expanded view of its input (same storage)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, :1].expand(x.size(0), x.size(1))


class _SliceViewModule(nn.Module):
    """Leaf module returning a slice view of its input (same storage)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, :50]


class _DiamondModel(nn.Module):
    """Fan-out: one shared linear feeds two branches (diamond topology)."""

    def __init__(self) -> None:
        super().__init__()
        self.shared = nn.Linear(10, 20)
        self.branch_a = nn.Linear(20, 5)
        self.branch_b = nn.Linear(20, 5)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.shared(x)
        return self.branch_a(h), self.branch_b(h)


class _ResidualShortcutModel(nn.Module):
    """Two stacked residual blocks; each block input feeds a shortcut ``+``.

    Mirrors the DETR/ResNet bottleneck. The old hook engine retained every
    block input to the end of the forward (2048 B); the true steady-state
    peak is 1536 B. This is the headline regression the dispatch engine must
    fix.
    """

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Linear(10, 64)
        self.b1_conv1 = nn.Linear(64, 64)
        self.b1_relu = nn.ReLU()
        self.b1_conv2 = nn.Linear(64, 64)
        self.b2_conv1 = nn.Linear(64, 64)
        self.b2_relu = nn.ReLU()
        self.b2_conv2 = nn.Linear(64, 64)
        self.head = nn.Linear(64, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        r = self.b1_conv2(self.b1_relu(self.b1_conv1(h)))
        h = r + h
        r = self.b2_conv2(self.b2_relu(self.b2_conv1(h)))
        h = r + h
        return self.head(h)


class _InPlaceModel(nn.Module):
    """Linear followed by an in-place ReLU (mutates the linear output)."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(10, 20)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.linear(x))


class _ResidualOutputModel(nn.Module):
    """Returns ``(x, h)``: the input passthrough and a computed tensor."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(10, 20)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.linear(x)
        return x, h


class _DictOutputModel(nn.Module):
    """Returns a dict of tensors (HF-style output)."""

    def __init__(self) -> None:
        super().__init__()
        self.head = nn.Linear(10, 3)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"logits": self.head(x)}


class _BufferModel(nn.Module):
    """Linear whose output is added to a registered buffer."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(10, 20)
        self.register_buffer("running", torch.zeros(20))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x) + self.running


class _SharedModuleModel(nn.Module):
    """A single shared Linear invoked twice in one forward."""

    def __init__(self) -> None:
        super().__init__()
        self.shared = nn.Linear(20, 20)
        self.head = nn.Linear(20, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h1 = self.shared(x)
        h2 = self.shared(h1)
        return self.head(h2)


class _NoInitLinear(nn.Linear):
    """Linear whose ``reset_parameters`` is a no-op.

    Avoids torch's ``kaiming_uniform_`` warning ("Initializing zero-element
    tensors is a no-op") on the empty weight of a zero-output-size Linear.
    """

    def reset_parameters(self) -> None:
        pass


class _ZeroSizeModel(nn.Module):
    """Linear with zero output features (produces a zero-sized tensor)."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = _NoInitLinear(10, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class _BoomModel(nn.Module):
    """Forward raises after producing a large activation."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(10, 1000)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.linear(x)
        raise RuntimeError("boom")


class _CustomFn(torch.autograd.Function):
    """A custom autograd Function — an uncertain dispatch boundary."""

    @staticmethod
    def forward(ctx: object, x: torch.Tensor) -> torch.Tensor:
        return torch.erf(x)

    @staticmethod
    def backward(ctx: object, *grad_outputs: torch.Tensor) -> torch.Tensor:
        return grad_outputs[0]


class _CustomOpModel(nn.Module):
    """Linear followed by a custom autograd Function."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(10, 20)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _CustomFn.apply(self.linear(x))
