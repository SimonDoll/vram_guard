"""Unit tests for :func:`vram_guard.core.bytesize.parse_byte_size`."""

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


class TestParseByteSize:
    def test_plain_number_is_raw_bytes(self) -> None:
        assert parse_byte_size("3000000") == 3_000_000

    def test_plain_zero_is_zero_bytes(self) -> None:
        assert parse_byte_size("0") == 0

    def test_gb_is_primary(self) -> None:
        assert parse_byte_size("6GB") == 6 * 1024**3

    def test_gib_is_alias_for_gb(self) -> None:
        assert parse_byte_size("6GiB") == parse_byte_size("6GB") == 6 * 1024**3

    def test_mb_is_primary(self) -> None:
        assert parse_byte_size("7000MB") == 7000 * 1024**2

    def test_mib_is_alias_for_mb(self) -> None:
        assert parse_byte_size("3MiB") == parse_byte_size("3MB") == 3 * 1024**2

    def test_kb_is_primary(self) -> None:
        assert parse_byte_size("1KB") == 1024

    def test_kib_is_alias_for_kb(self) -> None:
        assert parse_byte_size("2KiB") == parse_byte_size("2KB") == 2 * 1024

    def test_zero_with_b_unit(self) -> None:
        assert parse_byte_size("0B") == 0

    def test_b_unit_is_one_byte(self) -> None:
        assert parse_byte_size("7B") == 7

    def test_tb_is_primary(self) -> None:
        assert parse_byte_size("4TB") == 4 * 1024**4

    def test_tib_is_alias_for_tb(self) -> None:
        assert parse_byte_size("4TiB") == parse_byte_size("4TB") == 4 * 1024**4

    def test_unit_is_case_insensitive(self) -> None:
        assert parse_byte_size("6gb") == 6 * 1024**3
        assert parse_byte_size("6GB") == 6 * 1024**3
        assert parse_byte_size("6gib") == 6 * 1024**3

    def test_whitespace_around_number_and_unit(self) -> None:
        assert parse_byte_size("6 GB") == 6 * 1024**3
        assert parse_byte_size(" 6GB ") == 6 * 1024**3

    def test_fraction_truncated_to_int(self) -> None:
        assert parse_byte_size("1.5GB") == int(1.5 * 1024**3)

    @pytest.mark.parametrize("value", ["abc", "", "-5", "6XB", "6 GBB"])
    def test_invalid_input_raises_value_error(self, value: str) -> None:
        with pytest.raises(ValueError, match=re.escape(_INVALID_MESSAGE.replace("<value>", value))):
            parse_byte_size(value)
