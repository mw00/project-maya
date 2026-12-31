# SPDX-License-Identifier: MIT
"""Zero-console Windows GUI entry point for MayaEngine shortcuts and Start Menu (A18 / P0-D1 / P0-08)."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

# N01: Disable Python bytecode writes BEFORE importing any module from the signed release tree!
sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"


def _canonical_json_bytes(obj: object) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _resolve_verified_active_app_dir(data_dir: Path) -> Path | None:
    """Resolve and authenticate the signed active release's ``app`` dir using the single manager verifier (A18 / N01).

    Runs pending-transaction reconciliation AND full retained signed-index + inventory
    verification via ``maya_app.install.manager.resolve_active_release_app_state``:
      - ``verified_app`` -> returns the verified active release ``app_dir``
      - ``no_active_release`` / ``app_free_release`` -> returns ``None`` (static install allowed)
      - ``verification_failed`` -> raises ``RuntimeError`` (fails closed; NEVER falls back to static copy)
    """
    from maya_app.install.manager import resolve_active_release_app_state

    state = resolve_active_release_app_state(data_dir, production=True)
    status = state.get("status")
    if status == "verified_app":
        info = state.get("info")
        if isinstance(info, dict) and info.get("app_dir"):
            return Path(info["app_dir"])
        raise RuntimeError("verified active release did not supply a valid app_dir")
    if status in ("no_active_release", "app_free_release"):
        return None
    raise RuntimeError(
        f"active release verification failed: {state.get('error') or 'invalid or tampered active release'}"
    )


def _bootstrap_env(explicit_data_dir: str | None = None) -> tuple[Path, str]:
    sys.dont_write_bytecode = True
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ["PYTHONUTF8"] = "1"
    os.environ["PYTHONIOENCODING"] = "utf-8"
    here = Path(__file__).resolve().parent
    app_dir = here / "app"
    if app_dir.is_dir() and str(app_dir) not in sys.path:
        sys.path.insert(0, str(app_dir))
    elif str(here) not in sys.path:
        sys.path.insert(0, str(here))
    # A18: Resolve CLI > env > default data root BEFORE verifying active release & selecting app!
    raw_dd = (
        explicit_data_dir
        if (explicit_data_dir is not None and str(explicit_data_dir).strip())
        else (os.environ.get("MAYA_DATA_DIR") or os.environ.get("MAYA_DEFAULT_DATA_DIR") or str(here))
    )
    eff_dd = os.path.abspath(os.path.expanduser(str(raw_dd)))
    os.environ["MAYA_DATA_DIR"] = eff_dd
    active_app = _resolve_verified_active_app_dir(Path(eff_dd))
    if active_app is not None and str(active_app) != str(app_dir):
        if str(active_app) not in sys.path:
            sys.path.insert(0, str(active_app))
        for mod_k in list(sys.modules):
            if mod_k == "maya_app" or mod_k.startswith("maya_app."):
                sys.modules.pop(mod_k, None)
    return here, eff_dd


def _parse_early_flags(argv: list[str]) -> tuple[str | None, bool, list[str]]:
    """Enforce ONE strict grammar validating --data-dir, --core-bin, and --bench-export in original order (A18)."""
    if "--" in argv:
        sep_idx = argv.index("--")
        opt_tokens = argv[:sep_idx]
        tail_tokens = argv[sep_idx:]
    else:
        opt_tokens = argv
        tail_tokens = []

    def _consume_path_operand(opt_name: str, idx: int) -> str:
        if idx + 1 >= len(opt_tokens) or not opt_tokens[idx + 1].strip() or opt_tokens[idx + 1].startswith("-"):
            raise ValueError(f"{opt_name} requires a non-empty path (use {opt_name}=<path> for names starting with '-')")
        return opt_tokens[idx + 1].strip()

    explicit_data_dir: str | None = None
    dry_run = False
    clean_argv: list[str] = []
    i = 0
    while i < len(opt_tokens):
        arg = opt_tokens[i]
        if arg == "--data-dir":
            explicit_data_dir = os.path.abspath(os.path.expanduser(_consume_path_operand("--data-dir", i)))
            i += 2
            continue
        if arg.startswith("--data-dir="):
            val = arg.split("=", 1)[1]
            if not val.strip():
                raise ValueError("--data-dir requires a non-empty path")
            explicit_data_dir = os.path.abspath(os.path.expanduser(val.strip()))
            i += 1
            continue
        opt_head = arg.split("=", 1)[0]
        if opt_head.startswith("--data-") and "--data-dir".startswith(opt_head) and opt_head != "--data-dir":
            raise ValueError(f"abbreviated option {opt_head!r} is not allowed; use exact '--data-dir'")
        if arg in ("--core-bin", "--bench-export"):
            _consume_path_operand(arg, i)
            clean_argv.append(arg)
            clean_argv.append(opt_tokens[i + 1])
            i += 2
            continue
        if arg.startswith("--core-bin=") or arg.startswith("--bench-export="):
            opt_n, val = arg.split("=", 1)
            if not val.strip():
                raise ValueError(f"{opt_n} requires a non-empty path")
            clean_argv.append(arg)
            i += 1
            continue
        if arg == "--dry-run":
            dry_run = True
        clean_argv.append(arg)
        i += 1
    clean_argv.extend(tail_tokens)
    return explicit_data_dir, dry_run, clean_argv


def main() -> int:
    argv = list(sys.argv[1:])
    dry_run = "--dry-run" in argv
    install_root = Path(__file__).resolve().parent
    eff_data_dir: str | None = None
    try:
        explicit_data_dir, dry_run, clean_argv = _parse_early_flags(argv)
    except ValueError as exc:
        sys.stderr.write(f"MayaEngine Launch Error: {exc}\n")
        return 2
    eff_data_dir = explicit_data_dir
    try:
        install_root, eff_data_dir = _bootstrap_env(explicit_data_dir=explicit_data_dir)
        from maya_app.launch import gui_main
        from maya_app.paths import ensure_safe_utf8_runtime, resolve_paths

        paths = resolve_paths(data_dir=eff_data_dir)
        if not dry_run:
            paths.ensure_dirs()
            ensure_safe_utf8_runtime(log_file=paths.launch_log_file)
        else:
            ensure_safe_utf8_runtime(log_file=None)
        dispatch_argv = (["--data-dir", eff_data_dir] + clean_argv) if explicit_data_dir is not None else clean_argv
        return int(gui_main(dispatch_argv))
    except BaseException as exc:
        try:
            from maya_app.paths import resolve_paths as _rp

            log_path = _rp(data_dir=eff_data_dir).launch_log_file
        except Exception:
            log_path = install_root / "logs" / "maya-launch.log"
        if not dry_run:
            try:
                log_path.parent.mkdir(parents=True, exist_ok=True)
                with log_path.open("a", encoding="utf-8", errors="replace") as fh:
                    fh.write(f"Fatal launcher error: {exc!r}\n")
            except OSError:
                pass
        if not dry_run and "--headless" not in argv:
            try:
                import tkinter as tk
                from tkinter import messagebox

                root = tk.Tk()
                root.withdraw()
                messagebox.showerror(
                    "MayaEngine Launch Error",
                    f"MayaEngine could not start:\n{exc}\n\nLog: {log_path}",
                    parent=root,
                )
                root.destroy()
            except Exception:
                pass
        else:
            sys.stderr.write(f"MayaEngine Launch Error: {exc}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
