"""Static consumer graph from torch.fx symbolic tracing.

Provides :func:`build_consumer_graph`, which attempts to trace a
:class:`torch.nn.Module` with ``torch.fx.symbolic_trace`` and count how
many downstream leaf modules consume each module's output.  When tracing
fails (dynamic control flow, graph breaks, unsupported ops), the function
returns ``None`` — the caller falls back to dynamic reference counting.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch.fx  # noqa: F401 — for type annotations only
    from torch import nn


def _extract_nodes(obj: object) -> list[torch.fx.Node]:
    """Recursively extract :class:`torch.fx.Node` references from *obj*.

    Handles individual Nodes, tuples, lists, dicts, and nested structures
    that FX may place in ``node.args`` or ``node.kwargs``.
    """
    import torch.fx  # noqa: F401 — lazy import

    if isinstance(obj, torch.fx.Node):
        return [obj]
    if isinstance(obj, tuple | list):
        result: list[torch.fx.Node] = []
        for item in obj:
            result.extend(_extract_nodes(item))
        return result
    if isinstance(obj, dict):
        result = []
        for value in obj.values():
            result.extend(_extract_nodes(value))
        return result
    return []


def build_consumer_graph(model: nn.Module) -> dict[str, int] | None:
    """Build a consumer-count map via :func:`torch.fx.symbolic_trace`.

    Traces *model* and walks the resulting graph to count how many times
    each module's output is consumed by another node.  Returns a mapping
    from module name to consumer count.

    Returns ``None`` if tracing fails (dynamic control flow, graph breaks,
    unsupported ops) — the caller should fall back to dynamic refcounting.

    Args:
        model: The PyTorch module to trace.

    Returns:
        A dict mapping module names to their consumer counts, or ``None``
        if tracing failed.
    """
    try:
        import torch.fx  # noqa: F401 — lazy import

        traced = torch.fx.symbolic_trace(model)
    except Exception:  # noqa: BLE001 — tracing failure is expected
        return None

    # Count how many times each module node's output is consumed by other nodes.
    consumer_counts: dict[str, int] = {}
    for node in traced.graph.nodes:
        if node.op == "call_module":
            consumer_counts[node.target] = 0

    for node in traced.graph.nodes:
        if node.op not in {"call_module", "call_function", "call_method"}:
            continue
        all_refs = _extract_nodes(node.args) + _extract_nodes(node.kwargs)
        for ref in all_refs:
            if ref.op == "call_module":
                name = str(ref.target)
                if name in consumer_counts:
                    consumer_counts[name] += 1

    return consumer_counts
