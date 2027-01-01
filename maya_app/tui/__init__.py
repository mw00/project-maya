# SPDX-License-Identifier: MIT
# Spec: docs/maya-core/spec/packs.md
"""Offline dependencies for the source launchers and both installer builders."""

from __future__ import annotations

import os
import stat
import subprocess
import sys
from pathlib import Path
from pkgutil import resolve_name

APP_TITLE = "MayaEngine"
ROOT = Path(__file__).resolve().parents[2]
WHEELS = ROOT / "third_party" / "wheels"


# Keep the optional frontend out of CLI, installer and headless imports.
# Resolve only these fixed components, including Textual's lazily exported widgets.
_COMPONENTS = {
    "Text": "rich.text:Text",
    "Group": "rich.console:Group",
    "Table": "rich.table:Table",
    "events": "textual.events",
    "App": "textual.app:App",
    "ComposeResult": "textual.app:ComposeResult",
    "Binding": "textual.binding:Binding",
    "Center": "textual.containers:Center",
    "Horizontal": "textual.containers:Horizontal",
    "Vertical": "textual.containers:Vertical",
    "VerticalScroll": "textual.containers:VerticalScroll",
    "ModalScreen": "textual.screen:ModalScreen",
    "Theme": "textual.theme:Theme",
    "Input": "textual.widgets:Input",
    "OptionList": "textual.widgets:OptionList",
    "ScrollBarRender": "textual.scrollbar:ScrollBarRender",
    "RichLog": "textual.widgets:RichLog",
    "Static": "textual.widgets:Static",
    "Option": "textual.widgets.option_list:Option",
}


def __getattr__(name: str):
    if name not in _COMPONENTS:
        raise AttributeError(name)
    component = resolve_name(_COMPONENTS[name])
    globals()[name] = component
    return component


def vendor(destination: Path) -> None:
    """Unpack pure Python wheels at build time, before signing and inventory."""
    import hashlib
    import io
    import zipfile

    # A split staging tree may contain only maya_app and packaging. Accept
    # the checkout's wheelhouse only when the exact checked-in bytes match.
    source = WHEELS if WHEELS.exists() else Path.cwd() / "third_party" / "wheels"
    wheels = sorted(source.glob("*.whl"))
    if len(wheels) != 9 or not any(w.name == "textual-8.2.8-py3-none-any.whl" for w in wheels):
        raise ValueError("Incomplete offline Textual wheel set")
    digest = hashlib.sha256()
    payloads = []
    for wheel in wheels:
        if wheel.is_symlink() or not wheel.name.endswith("-py3-none-any.whl"):
            raise ValueError(f"Expected a pure Python wheel: {wheel.name}")
        payloads.append(wheel.read_bytes())
        digest.update(wheel.name.encode())
        digest.update(hashlib.sha256(payloads[-1]).digest())
    if digest.hexdigest() != "2043ade514bb2d5b2a787bbb1b1cdd9f9f1543921e8291a22896eaba1e783646":
        raise ValueError("Unexpected offline Textual wheel set")
    destination.mkdir()
    for payload in payloads:
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            for entry in archive.infolist():
                path = destination / entry.filename
                if ("\\" in entry.filename or ".." in path.parts or not path.is_relative_to(destination)
                        or path.suffix in {".pth", ".pyd", ".so"} or (not entry.is_dir() and path.exists())):
                    raise ValueError(f"Unexpected wheel member: {entry.filename}")
                archive.extract(entry, destination)
    sys.path.insert(0, str(destination))
    for component in _COMPONENTS.values():
        resolve_name(component)


def bootstrap(args: list[str]) -> bool:
    """Select a private source environment only for interactive UI commands."""
    if (not sys.stdin or not sys.stdout or not sys.stdin.isatty() or not sys.stdout.isatty()
            or os.environ.get("TERM", "").lower() == "dumb"
            or os.environ.get("MAYA_HEADLESS", "").lower() in ("1", "true", "yes")
            or set(args) & {"--version", "--help", "-h", "--plain", "--headless", "--gui", "--dry-run",
                            "--plan", "--probe", "--check", "--yes", "--json", "serve", "install", "update", "paths", "bundle"}):
        return False
    env = ROOT / ".venv"
    python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if env.is_symlink() or (os.name == "nt" and env.exists()
                            and env.lstat().st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise ValueError("Expected a private .venv directory")

    def usable(check: str) -> bool:
        try:
            return subprocess.run([str(python), "-I", "-c", check], stdout=subprocess.DEVNULL,
                                  stderr=subprocess.DEVNULL).returncode == 0
        except OSError:
            return False

    if not usable("import pip, sys; sys.exit(sys.version_info < (3, 10) or sys.maxsize <= 2**32)"):
        # venv can leave a broken executable in place unless the old tree is cleared.
        subprocess.run([sys._base_executable, "-I", "-m", "venv", "--clear", str(env)], check=True)
    if not usable("from textual.app import App; from importlib.metadata import version; "
                  "assert version('textual') == '8.2.8'"):
        subprocess.run([str(python), "-I", "-m", "pip", "--isolated", "install", "--no-index",
                        "--find-links", str(WHEELS), "textual==8.2.8"], check=True)
    return True


if __name__ == "__main__":
    if sys.argv[1] == "--vendor":
        vendor(Path(sys.argv[2]).resolve())
    else:
        try:
            if os.name == "nt":
                import ctypes
                ctypes.windll.kernel32.SetConsoleTitleW(APP_TITLE)
            sys.exit(0 if bootstrap(sys.argv[2:]) else 1)
        except (OSError, ValueError, subprocess.CalledProcessError) as exc:
            print(f"{APP_TITLE}: offline terminal setup unavailable ({exc}). Using plain mode.", file=sys.stderr)
            sys.exit(1)
