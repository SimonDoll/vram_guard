"""Unit tests for :func:`vram_guard.core.bytesize.parse_byte_size`.

Kept deliberately minimal: the parser is a lookup table plus a regex, so the
tests are table-driven — one case per unit, one alias check, and the edge
cases (whitespace, fractions, errors) that the table does not cover.
"""

from __future__ import annotations

import re

import pytest

from vram_guard.core.bytesize import parse_byte_size

# All units are binary (1024-based): GB == GiB (GPU VRAM is marketed in GB
# but is a binary amount), MB == MiB, KB == KiB.
_INVALID_MESSAGE = (
    "Invalid byte size '<value>'. Expected e.g. '6GB', '7000MB', '3000000' "
    "(units are binary: KB=2^10, MB=2^20, GB=2^30, TB=2^40; plain numbers are bytes)."
)

# Expected factors for every accepted unit spelling (case-insensitive).
_UNIT_FACTORS: dict[str, int] = {
    "B": 1,
    "KB": 1024,
    "KIB": 1024,
    "MB": 1024**2,
    "MIB": 1024**2,
    "GB": 1024**3,
    "GIB": 1024**3,
    "TB": 1024**4,
    "TIB": 1024**4,
}


@pytest.mark.parametrize(("value", "expected"), [("3000000", 3_000_000), ("0", 0)])
def test_plain_number_is_raw_bytes(value: str, expected: int) -> None:
    assert parse_byte_size(value) == expected


@pytest.mark.parametrize(("unit", "factor"), sorted(_UNIT_FACTORS.items()))
def test_units_are_binary(unit: str, factor: int) -> None:
    assert parse_byte_size(f"6{unit}") == 6 * factor


def test_si_and_iec_spellings_are_aliases() -> None:
    for si, iec in (("KB", "KiB"), ("MB", "MiB"), ("GB", "GiB"), ("TB", "TiB")):
        assert parse_byte_size(f"6{si}") == parse_byte_size(f"6{iec}")


def test_unit_is_case_insensitive() -> None:
    assert parse_byte_size("6gb") == parse_byte_size("6GB") == parse_byte_size("6GiB")


def test_whitespace_around_number_and_unit() -> None:
    assert parse_byte_size("6 GB") == parse_byte_size(" 6GB ") == 6 * 1024**3


def test_bare_float_rounded_to_nearest_int() -> None:
    assert parse_byte_size("3.5") == 4
    assert parse_byte_size("6.4") == 6


def test_fraction_rounded_to_nearest_int() -> None:
    assert parse_byte_size("1.5GB") == round(1.5 * 1024**3)
    # Fractions are rounded, not truncated: 6.5 GiB must not silently become 6 GiB.
    assert parse_byte_size("6.5GB") == round(6.5 * 1024**3)
    # A value below the half rounds down, and crucially differs from truncation
    # (int() would drop the fractional part, silently under-counting VRAM).
    assert parse_byte_size("6.4GB") == round(6.4 * 1024**3)
    assert parse_byte_size("6.4GB") != int(6.4 * 1024**3)


@pytest.mark.parametrize("value", ["abc", "", "-5", "6XB"])
def test_invalid_input_raises_value_error(value: str) -> None:
    with pytest.raises(ValueError, match=re.escape(_INVALID_MESSAGE.replace("<value>", value))):
        parse_byte_size(value)
