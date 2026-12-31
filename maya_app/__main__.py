# SPDX-License-Identifier: MIT
"""Executable module entry point for ``python3 -m maya_app``."""

from __future__ import annotations

import sys

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
