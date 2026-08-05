"""Entry point for `python -m vram_guard`."""

from __future__ import annotations

import sys

from vram_guard.cli import main

sys.exit(main())
