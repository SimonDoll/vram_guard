"""Static consumer graph from torch.fx symbolic tracing.

Provides :func:`build_consumer_graph`, which attempts to trace a
:class:`torch.nn.Module` with ``torch.fx.symbolic_trace`` and count how
many downstream leaf modules consume each module's output.  When tracing
fails (dynamic control flow, graph breaks, unsupported ops), the function
returns ``None`` — the caller falls back to dynamic reference counting.

Shape-introspection uses of a module output (``size``, ``shape``,
``numel``, ``dim``, ``ndim``, ``dtype``, ``device``, ``is_contiguous``,
``stride``, ``element_size``, ``data_ptr``, ``item``, ``tolist``) read
metadata rather than tensor data and do not count as consumers.  Tensors
consumed by terminal non-module nodes (``call_function`` /
``call_method``) cannot be freed by module hooks: outputs consumed *only*
by non-module nodes are retained until the end of the forward pass (their
count stays zero — nothing ever decrements them), and outputs consumed by
*both* a module and a non-module node are counted one higher than their
module consumers so they survive the last module consumer.  The
end-of-forward cleanup of such tensors is handled by the tracker's
per-run scoping.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch.fx

if TYPE_CHECKING:
    from torch import nn

#: Ops that only introspect tensor metadata and must not count as consumers.
_METADATA_OPS = frozenset(
    {
        "size",
        "shape",
        "numel",
        "dim",
        "ndim",
        "dtype",
        "device",
        "is_contiguous",
        "stride",
        "element_size",
        "data_ptr",
        "item",
        "tolist",
    }
)


def _extract_nodes(obj: object) -> list[torch.fx.Node]:
    """Recursively extract :class:`torch.fx.Node` references from *obj*.

    Handles individual Nodes, tuples, lists, dicts, and nested structures
    that FX may place in ``node.args`` or ``node.kwargs``.
    """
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


def _is_metadata_introspection(node: torch.fx.Node) -> bool:
    """Return True when *node* only reads tensor metadata.

    ``call_method``/``call_function`` nodes whose target is a metadata op
    (e.g. ``x.size(0)`` traces to ``call_method('size', x, 0)``) and
    ``getattr`` nodes reading a metadata attribute (e.g. ``x.shape``
    traces to ``call_function(getattr, (x, 'shape'))``) introspect tensor
    metadata without producing tensor data, so they must not count as
    consumers of a module output.
    """
    if node.op == "call_method":
        return isinstance(node.target, str) and node.target in _METADATA_OPS
    if node.op == "call_function":
        if isinstance(node.target, str) and node.target in _METADATA_OPS:
            return True
        # proxy.shape / .dtype / .device / .ndim ->
        # call_function(getattr, (proxy, 'shape'))
        return (
            node.target is getattr
            and len(node.args) == 2
            and isinstance(node.args[1], str)
            and node.args[1] in _METADATA_OPS
        )
    return False


def build_consumer_graph(model: nn.Module) -> dict[str, int] | None:
    """Build a consumer-count map via :func:`torch.fx.symbolic_trace`.

    Traces *model* and walks the resulting graph to count how many times
    each module's output is consumed by another node.  Returns a mapping
    from module name to consumer count.

    Consumer counts include *all* downstream consumers that keep the output
    alive: ``call_module`` nodes, plus non-module ``call_function`` /
    ``call_method`` nodes (which have no hook to decrement a refcount).  A
    module output consumed by *both* a module and a non-module node is
    counted one higher than its module consumers, so the tracker retains it
    until the end of the forward pass instead of freeing it at the last
    module consumer while the non-module node still needs it.  Outputs
    consumed only by non-module nodes keep a count of zero, which the
    tracker also treats as retain-until-end (nothing ever decrements them).

    Returns ``None`` if tracing fails (dynamic control flow, graph breaks,
    unsupported ops) — the caller should fall back to dynamic refcounting.

    Args:
        model: The PyTorch module to trace.

    Returns:
        A dict mapping module names to their consumer counts, or ``None``
        if tracing failed.
    """
    try:
        traced = torch.fx.symbolic_trace(model)
    except Exception:  # noqa: BLE001 — tracing failure is expected
        return None

    # Count how many times each module node's output is consumed by other nodes.
    consumer_counts: dict[str, int] = {}
    for node in traced.graph.nodes:
        if node.op == "call_module":
            consumer_counts[node.target] = 0

    # Track which producers are consumed by a module node vs. a non-module
    # node, so mixed-consumer outputs can be retained through the forward.
    module_consumed: set[str] = set()
    non_module_consumed: set[str] = set()
    for node in traced.graph.nodes:
        if node.op not in {"call_module", "call_function", "call_method"}:
            continue
        if _is_metadata_introspection(node):
            continue
        all_refs = _extract_nodes(node.args) + _extract_nodes(node.kwargs)
        is_module_node = node.op == "call_module"
        for ref in all_refs:
            if ref.op == "call_module":
                name = str(ref.target)
                if name in consumer_counts:
                    consumer_counts[name] += 1
                    (module_consumed if is_module_node else non_module_consumed).add(name)

    for name in module_consumed & non_module_consumed:
        # Mixed consumers: the refcount must not reach zero at the last
        # module consumer, because a non-module node still needs the output.
        # The extra count keeps the tensor live until the end of the forward.
        consumer_counts[name] += 1

    return consumer_counts
