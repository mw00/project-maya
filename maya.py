#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""MayaEngine v2.0.0 source launcher and restart target for the v1.2.48 UI."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from maya_app import cli, legacy_upgrade

ROOT = Path(__file__).resolve().parent


def warn(message: str) -> None:
    print(f"MayaEngine: {message}", file=sys.stderr)


def _launcher_args(argv: list[str]) -> tuple[bool, list[str]]:
    """Consume v1 engine selectors before dispatching positional v2 commands."""
    legacy = os.environ.get("MAYA_APP", "").strip().lower() in ("0", "false", "off", "no")
    forwarded = []
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--":
            forwarded.extend(argv[i:])
            break
        key, equals, value = arg.partition("=")
        if key == "--engine" and (equals or i + 1 < len(argv)):
            engine = (value if equals else argv[i + 1]).strip().lower()
            if engine in ("legacy", "core", "maya-core"):
                legacy = engine == "legacy"
                i += 1 if equals else 2
                continue
        forwarded.append(arg)
        i += 1
    return legacy, forwarded


def _upgrade_restart(argv: list[str]) -> bool:
    # The v1 UI re-execs maya.py with --yes and the original launch options.
    # A direct config restart and reopening an upgraded checkout also migrate.
    if argv and argv[0] in cli.SUBCOMMANDS:
        return False
    options = {arg.partition("=")[0] for arg in argv[:argv.index("--") if "--" in argv else None]}
    if options & {"--version", "--probe", "--plan", "--from", "--dry-run", "--bench-export"}:
        return False
    return bool(options & {"--yes", "--config"}) or (not argv and any(ROOT.glob("maya-*.json")))


def main() -> int:
    argv = sys.argv[1:]
    legacy, forwarded = _launcher_args(argv)
    if legacy:
        warn(
            "--engine legacy and MAYA_APP=0 require a v1.2.48 checkout. "
            "See docs/LEGACY_MODELS.md for rollback instructions."
        )
        return 2

    try:
        if legacy_upgrade.should_handoff_from_maya_py(argv, os.environ) and _upgrade_restart(forwarded):
            return legacy_upgrade.run_maya_py_handoff(argv, repo_root=ROOT, warn_fn=warn)
    except Exception as exc:
        warn(f"v2 upgrade handoff failed ({exc}). See docs/LEGACY_MODELS.md for recovery.")
        return 1
    if forwarded != argv:
        # The explicit core selection also overrides inherited v1 routing in the app.
        return cli.main(forwarded, repo_root=ROOT, env=dict(os.environ, MAYA_APP="1"))
    return cli.main(forwarded, repo_root=ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
