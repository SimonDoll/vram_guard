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

import operator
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


class _TupleLeafTracer(torch.fx.Tracer):
    """Tracer that keeps tuple-output modules as leaf ``call_module`` nodes.

    By default FX traces through custom (non-torch.nn) modules, flattening a
    module that returns a tuple into separate ``call_module`` nodes for its
    submodules.  For per-output-position consumer counting we need the
    tuple-returning module to survive as a single ``call_module`` node whose
    output is indexed via ``getitem``.  Modules opt in by setting the
    ``_vram_guard_tuple_outputs`` class attribute to their output arity.
    """

    def is_leaf_module(self, m: torch.nn.Module, module_qualified_name: str) -> bool:
        if getattr(type(m), "_vram_guard_tuple_outputs", None) is not None:
            return True
        return super().is_leaf_module(m, module_qualified_name)


def _iter_consumer_refs(node: torch.fx.Node) -> list[tuple[str, int | None]]:
    """Yield ``(module_name, position)`` for each call_module output *node* consumes.

    ``position`` is the integer index when the output is accessed via
    ``getitem(out, idx)`` (a specific output position of a multi-output
    module), or ``None`` when the whole output (single tensor or entire tuple)
    is consumed directly.  Non-module references that do not originate from a
    ``call_module`` node are ignored.
    """
    refs: list[tuple[str, int | None]] = []
    for arg in _extract_nodes(node.args) + _extract_nodes(node.kwargs):
        if arg.op == "call_function" and arg.target is operator.getitem:
            src = arg.args[0]
            idx = arg.args[1]
            if isinstance(src, torch.fx.Node) and src.op == "call_module":
                refs.append((str(src.target), idx if isinstance(idx, int) else None))
        elif arg.op == "call_module":
            refs.append((str(arg.target), None))
    return refs


def build_consumer_graph(model: nn.Module) -> dict[str, int | tuple[int, ...]] | None:
    """Build a consumer-count map via :func:`torch.fx.symbolic_trace`.

    Traces *model* and walks the resulting graph to count how many times
    each module's output is consumed by another node.  Returns a mapping
    from module name to consumer count.

    Single-output modules map to an ``int`` count.  A module that opts into
    tuple-output leaf treatment (by setting the ``_vram_guard_tuple_outputs``
    class attribute to its arity) maps to a ``tuple[int, ...]`` of
    *per-output-position* counts: position ``i`` of the tuple is consumed by
    exactly ``counts[i]`` downstream nodes.  This lets the tracker free each
    output of a multi-output module independently instead of retaining all of
    them until the last consumer of any output (the old overcount).

    Consumer counts include *all* downstream consumers that keep the output
    alive: ``call_module`` nodes, plus non-module ``call_function`` /
    ``call_method`` nodes (which have no hook to decrement a refcount).  A
    module output consumed by *both* a module and a non-module node is
    counted one higher than its module consumers, so the tracker retains it
    until the end of the forward pass instead of freeing it at the last
    module consumer while the non-module node still needs it.  For tuple-output
    modules the extra count is added to every position that has a module
    consumer.  Outputs consumed only by non-module nodes keep a count of zero,
    which the tracker also treats as retain-until-end (nothing ever decrements
    them).

    Returns ``None`` if tracing fails (dynamic control flow, graph breaks,
    unsupported ops) — the caller should fall back to dynamic refcounting.

    Args:
        model: The PyTorch module to trace.

    Returns:
        A dict mapping module names to their consumer counts (``int`` for
        single-output modules, ``tuple[int, ...]`` for multi-output modules),
        or ``None`` if tracing failed.
    """
    try:
        tracer = _TupleLeafTracer()
        graph = tracer.trace(model)
    except Exception:  # noqa: BLE001 — tracing failure is expected
        return None

    # Output arity per call_module node: modules that opt into tuple-output leaf
    # treatment expose their arity via ``_vram_guard_tuple_outputs``; everything
    # else is single-output (arity 1).
    arity: dict[str, int] = {}
    for node in graph.nodes:
        if node.op == "call_module":
            submodule = model.get_submodule(node.target)
            mod_arity = getattr(type(submodule), "_vram_guard_tuple_outputs", None)
            arity[node.target] = int(mod_arity) if mod_arity is not None else 1

    # Initialize consumer counts: int for single-output, tuple for multi-output.
    consumer_counts: dict[str, int | tuple[int, ...]] = {}
    for name, n in arity.items():
        consumer_counts[name] = 0 if n == 1 else tuple(0 for _ in range(n))

    # Track which producers are consumed by a module node vs. a non-module
    # node, so mixed-consumer outputs can be retained through the forward.
    module_consumed: set[str] = set()
    non_module_consumed: set[str] = set()
    for node in graph.nodes:
        if node.op not in {"call_module", "call_function", "call_method"}:
            continue
        if _is_metadata_introspection(node):
            continue
        if node.op == "call_function" and node.target is operator.getitem:
            # A getitem node only indexes a module's output; the consumers that
            # keep that element alive are the nodes that USE the getitem
            # result.  Counting the getitem itself would inflate every position
            # by one (its args reference the whole module node).
            continue
        is_module_node = node.op == "call_module"
        for name, position in _iter_consumer_refs(node):
            if name not in consumer_counts:
                continue
            entry = consumer_counts[name]
            if isinstance(entry, tuple):
                if position is None:
                    consumer_counts[name] = tuple(v + 1 for v in entry)
                elif isinstance(position, int) and 0 <= position < len(entry):
                    lst = list(entry)
                    lst[position] += 1
                    consumer_counts[name] = tuple(lst)
            else:
                consumer_counts[name] = entry + 1
            (module_consumed if is_module_node else non_module_consumed).add(name)

    for name in module_consumed & non_module_consumed:
        # Mixed consumers: the refcount must not reach zero at the last
        # module consumer, because a non-module node still needs the output.
        # The extra count keeps the tensor live until the end of the forward.
        entry = consumer_counts[name]
        if isinstance(entry, int):
            consumer_counts[name] = entry + 1
        else:
            consumer_counts[name] = tuple(v + 1 for v in entry)

    return consumer_counts
