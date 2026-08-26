"""Parse human-readable byte sizes into integer byte counts.

Units are binary (1024-based): B=1, KB/KiB=2^10, MB/MiB=2^20, GB/GiB=2^30,
TB/TiB=2^40, with GB/GiB aliased and case-insensitive. A bare number is
interpreted as raw bytes.
"""

from __future__ import annotations

import re
from typing import Final

_UNITS: Final[dict[str, int]] = {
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

# Matches "<number>[ <unit>]" with optional surrounding whitespace;
# group(1) = number, group(2) = unit (optional letters, case-insensitive).
_PATTERN: Final = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([A-Za-z]+)?\s*$", re.IGNORECASE)

_MESSAGE: Final = (
    "Invalid byte size '<value>'. Expected e.g. '6GB', '7000MB', '3000000' "
    "(units are binary: KB=2^10, MB=2^20, GB=2^30, TB=2^40; plain numbers are bytes)."
)


def parse_byte_size(value: str) -> int:
    """Parse ``value`` into an integer byte count, rounding any fraction.

    Args:
        value: Human-readable size such as ``"6GB"``, ``"7000MB"``, or
            ``"3000000"``. Units are binary (KB=2^10, MB=2^20, GB=2^30,
            TB=2^40); a bare number is raw bytes.

    Returns:
        The parsed byte count as an integer.

    Raises:
        ValueError: If *value* is not a valid size string or uses an unknown
            unit.
    """
    match = _PATTERN.match(value)
    if match is None:
        raise ValueError(_MESSAGE.replace("<value>", value))
    number, unit = match.groups()
    if unit is None:
        return round(float(number))
    factor = _UNITS.get(unit.upper())
    if factor is None:
        raise ValueError(_MESSAGE.replace("<value>", value))
    return round(float(number) * factor)
