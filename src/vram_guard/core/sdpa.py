"""SDPA (scaled_dot_product_attention) kernel-recompute accounting policy for saved-tensor estimation.

Policy summary
--------------
``scaled_dot_product_attention`` dispatches either a fused kernel op
(``_scaled_dot_product_flash_attention*`` / mem-efficient variants) or the
``_math`` decomposition.  A fused kernel recomputes the ``[B,H,N,N]``
attention-probability matrix in backward instead of saving it, so the matrix
is modeled as recomputed; the ``_math`` variant genuinely saves it.  On the
meta device the kernel cannot be probed, so ``_safe_softmax`` (the SDPA-math
signature) assumes the no-GPU modern-GPU default: flash/mem-efficient
eligibility, hence recompute.  ``no_flash_attn=True`` forces the conservative
math-path counting (matrix counted as saved) for unknown or old targets.
"""

from __future__ import annotations

from typing import Any

import torch


def args_on_meta(args: tuple[Any, ...]) -> bool:
    """True when any tensor argument of *args* lives on the meta device."""
    return any(isinstance(a, torch.Tensor) and a.device.type == "meta" for a in args)


def sdpa_op_recompute(base_name: str, args: tuple[Any, ...], no_flash_attn: bool) -> bool:
    """True when an SDPA-family op runs in recompute mode.

    Fused kernel ops (``_scaled_dot_product_flash_attention*``,
    ``_scaled_dot_product_flash_attention_for_cpu``, mem-efficient variants)
    recompute the attention matrix in backward.  The ``_math`` variant and a
    real-device ``_safe_softmax`` (the math decomposition actually executing)
    genuinely save it.  On the meta device the kernel cannot be probed, so
    ``_safe_softmax`` assumes the no-GPU modern-GPU default: flash/mem-efficient
    eligibility, hence recompute.  ``no_flash_attn=True`` forces the
    conservative math-path counting (matrix counted as saved).
    """
    if no_flash_attn:
        return False
    if base_name.startswith("_scaled_dot_product"):
        return "_math" not in base_name
    if base_name == "_safe_softmax":
        return args_on_meta(args)
    return False
