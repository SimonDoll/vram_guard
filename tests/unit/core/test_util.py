"""Tests for :mod:`vram_guard.core._util` tensor helpers.

Covers :func:`iter_output_tensors` traversal across container types: sets,
frozensets, namedtuples, custom iterable containers, generators, and
non-iterables, plus the dict/list/tuple regression paths.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import NamedTuple

import torch

from vram_guard.core._util import iter_output_tensors


class _Pair(NamedTuple):
    first: torch.Tensor
    second: torch.Tensor


class _TensorContainer:
    """Custom iterable container yielding tensors."""

    def __init__(self, tensors: list[torch.Tensor]) -> None:
        self._tensors = tensors

    def __iter__(self):
        return iter(self._tensors)


def test_set_of_tensors() -> None:
    t1 = torch.empty(2)
    t2 = torch.empty(3)
    assert list(iter_output_tensors({t1, t2})) == [t1, t2]


def test_frozenset_of_tensors() -> None:
    t1 = torch.empty(2)
    t2 = torch.empty(3)
    assert list(iter_output_tensors(frozenset({t1, t2}))) == [t1, t2]


def test_namedtuple_of_tensors() -> None:
    t1 = torch.empty(2)
    t2 = torch.empty(3)
    pair = _Pair(t1, t2)
    assert list(iter_output_tensors(pair)) == [t1, t2]


def test_custom_iterable_container() -> None:
    t1 = torch.empty(2)
    t2 = torch.empty(3)
    container = _TensorContainer([t1, t2])
    assert list(iter_output_tensors(container)) == [t1, t2]


def test_generator_yields_tensors() -> None:
    t1 = torch.empty(2)
    t2 = torch.empty(3)
    assert list(iter_output_tensors(t for t in [t1, t2])) == [t1, t2]


def test_non_iterable_yields_nothing() -> None:
    assert list(iter_output_tensors(42)) == []
    assert list(iter_output_tensors(None)) == []


def test_string_not_traversed() -> None:
    assert list(iter_output_tensors("abc")) == []
    assert list(iter_output_tensors(b"abc")) == []


def test_dict_still_works() -> None:
    t1 = torch.empty(2)
    t2 = torch.empty(3)
    t3 = torch.empty(4)
    output = {"a": t1, "b": {"c": [t2, {"d": t3}]}}
    assert list(iter_output_tensors(output)) == [t1, t2, t3]


def test_custom_mapping_traverses_values() -> None:
    t1, t2 = torch.zeros(1), torch.zeros(1)
    mapping = OrderedDict([("a", t1), ("b", t2)])
    assert list(iter_output_tensors(mapping)) == [t1, t2]
