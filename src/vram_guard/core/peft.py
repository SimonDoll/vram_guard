"""PEFT / LoRA / QLoRA memory helper module for vram_guard.

Calculates parameter, gradient, and optimizer memory footprints when using Parameter-Efficient Fine-Tuning (PEFT)
like LoRA or QLoRA adapters on base models.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import nn


@dataclass(frozen=True)
class PeftMemoryBreakdown:
    """Breakdown of memory usage for PEFT / LoRA models in bytes."""

    base_parameters: int
    adapter_parameters: int
    trainable_gradients: int
    optimizer_states: int
    total_trainable: int

    @property
    def total_parameters(self) -> int:
        return self.base_parameters + self.adapter_parameters


def compute_peft_memory(
    model: nn.Module,
    adapter_prefix: str = "lora_",
    optimizer: str = "adamw",
) -> PeftMemoryBreakdown:
    """Analyze a model for PEFT / LoRA adapter layers versus frozen base parameters.

    Args:
        model: PyTorch module (on ``meta`` or CPU device).
        adapter_prefix: Prefix or string segment identifying adapter parameters.
        optimizer: Optimizer used for adapter parameters.

    Returns:
        :class:`PeftMemoryBreakdown` with categorized parameter and gradient byte counts.
    """
    base_bytes = 0
    adapter_bytes = 0
    trainable_grad_bytes = 0
    trainable_elements = 0

    for name, p in model.named_parameters():
        p_bytes = p.numel() * p.element_size()
        if adapter_prefix in name or p.requires_grad:
            adapter_bytes += p_bytes
            if p.requires_grad:
                trainable_grad_bytes += p_bytes
                trainable_elements += p.numel()
        else:
            base_bytes += p_bytes

    # AdamW costs 8 bytes per trainable element for states
    opt_bytes = 8 * trainable_elements if optimizer in ("adamw", "adam") else 4 * trainable_elements

    return PeftMemoryBreakdown(
        base_parameters=base_bytes,
        adapter_parameters=adapter_bytes,
        trainable_gradients=trainable_grad_bytes,
        optimizer_states=opt_bytes,
        total_trainable=adapter_bytes + trainable_grad_bytes + opt_bytes,
    )
