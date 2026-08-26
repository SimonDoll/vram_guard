"""SDPA (scaled_dot_product_attention) kernel-recompute accounting policy.

Policy summary
--------------
``scaled_dot_product_attention`` dispatches either a fused kernel op
(``_scaled_dot_product_flash_attention*`` / mem-efficient variants) or the
``_math`` decomposition.  A fused kernel recomputes the ``[B,H,N,N]``
attention-probability matrix in backward instead of saving it, so the matrix
is modeled as recomputed; the ``_math`` variant genuinely saves it.  The
prediction target is always a modern GPU, so the policy is device-independent:
``_safe_softmax`` (the SDPA-math signature, dispatched on the meta device or
by a forced math path on a real device) assumes flash/mem-efficient
eligibility, hence recompute.  ``no_flash_attn=True`` forces the conservative
math-path counting (matrix counted as saved) for old targets.
"""

from __future__ import annotations

from typing import Any

import torch

#: Upper bound on ops suppressed inside one SDPA math-decomposition window
#: (forward pseudo-fusion or saved-tensor marking) before it is aborted and
#: everything is counted conservatively again.
_MAX_FUSED_WINDOW_OPS = 64


def is_window_shape(tensor: torch.Tensor, q: int, k: int) -> bool:
    """True when *tensor* has the ``[.., q, k]`` attention-matrix geometry.

    Args:
        tensor: The tensor whose trailing geometry is checked.
        q: The expected second-to-last dimension size.
        k: The expected last dimension size.

    Returns:
        True when *tensor* is at least 2-D with trailing shape ``[q, k]``.
    """
    return tensor.dim() >= 2 and tensor.shape[-2] == q and tensor.shape[-1] == k


def sdpa_op_recompute(base_name: str, args: tuple[Any, ...], no_flash_attn: bool) -> bool:
    """True when an SDPA-family op runs in recompute mode.

    Fused kernel ops (``_scaled_dot_product_flash_attention*``,
    ``_scaled_dot_product_flash_attention_for_cpu``, mem-efficient variants)
    recompute the attention matrix in backward.  ``_safe_softmax`` — the
    SDPA-math signature, whether dispatched by the meta decomposition or a
    forced math path on a real device — is modeled as recompute-eligible too:
    the prediction target is a modern GPU whose fused kernel never saves the
    matrix.  ``no_flash_attn=True`` forces the conservative math-path counting
    (matrix counted as saved).

    Args:
        base_name: The op name with any namespace prefix stripped.
        args: Positional arguments passed to the op.
        no_flash_attn: When True, force conservative math-path counting.

    Returns:
        True when the op is modeled as recomputing the attention matrix.
    """
    if no_flash_attn:
        return False
    if base_name.startswith("_scaled_dot_product"):
        return "_math" not in base_name
    return base_name == "_safe_softmax"
