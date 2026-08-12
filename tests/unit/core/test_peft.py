"""Unit tests for PEFT / LoRA memory math."""

from __future__ import annotations

import torch.nn as nn

from vram_guard.core.devices import init_meta_weights
from vram_guard.core.peft import compute_peft_memory


class MockLoRAModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.base_layer = nn.Linear(100, 100)  # 10,000 + 100 = 10,100 params -> 40,400 bytes
        self.lora_A = nn.Parameter(nn.Linear(100, 8, bias=False).weight)  # 800 params -> 3,200 bytes
        self.lora_B = nn.Parameter(nn.Linear(8, 100, bias=False).weight)  # 800 params -> 3,200 bytes

        # Freeze base layer
        for p in self.base_layer.parameters():
            p.requires_grad = False


def test_compute_peft_memory() -> None:
    with init_meta_weights():
        model = MockLoRAModel()

    breakdown = compute_peft_memory(model, adapter_prefix="lora_")
    assert breakdown.base_parameters == 40400
    assert breakdown.adapter_parameters == 6400
    assert breakdown.trainable_gradients == 6400
    assert breakdown.optimizer_states == 12800  # 1600 trainable elements * 8 bytes
