# SPDX-License-Identifier: MIT
# Spec: docs/maya-core/spec/packs.md
"""Keyboard-driven setup for terminals, sharing the signed installer with the desktop wizard."""

from __future__ import annotations

import os
import sys
from dataclasses import replace
from pathlib import Path

from .install.bootstrap import BootstrapOptions, BootstrapRunner, run_preflight
from .install.catalog import CATALOG, resolve_catalog_model
from .install.gui import normalize_wizard_options
from .install.hf_models import plan_download
from .install.manager import InstallError, InstallManager
from .paths import resolve_paths


def interactive() -> bool:
    return bool(sys.stdin and sys.stdout and sys.stdin.isatty() and sys.stdout.isatty()
                and os.environ.get("MAYA_HEADLESS", "").lower() not in ("1", "true", "yes"))


def _ask(prompt: str, default: str = "") -> str:
    answer = input(f"{prompt} [{default}] " if default else f"{prompt} ").strip()
    if answer.lower() in ("q", "quit"):
        raise KeyboardInterrupt
    return answer or default


def _choose(prompt: str, options: list[tuple[str, str]], default: int = 0) -> str:
    for i, (_, label) in enumerate(options, 1):
        print(f"  {i}) {label}")
    while True:
        reply = _ask(prompt, str(default + 1))
        for i, (key, _) in enumerate(options, 1):
            if reply == str(i) or reply.lower() == key.lower():
                return key
        print(f"Enter a number from 1 to {len(options)}.")


def _yes(prompt: str, default: bool = True) -> bool:
    while True:
        reply = _ask(prompt + " (y/n)", "y" if default else "n").lower()
        if reply in ("y", "yes", "n", "no"):
            return reply.startswith("y")


def select_options(opts: BootstrapOptions) -> BootstrapOptions:
    paths = opts.paths or resolve_paths(data_dir=opts.data_dir)
    pf = run_preflight(paths)
    vendors = InstallManager._detect_gpu_vendors() or set()
    if sys.platform == "darwin":
        vendors.add("metal")
    gpu = ", ".join(sorted(vendors)) or "not detected"
    if pf.vram_detected:
        gpu += f" ({pf.vram_gb:g} GB)"
    print(f"\nMayaEngine setup    GPU: {gpu}    RAM: {pf.ram_gb:g} GB    q to quit")
    model = opts.model_id or _choose("Model", [(m.model_id, m.display_name) for m in CATALOG])
    entry = resolve_catalog_model(model)
    model = entry.model_id
    saved = BootstrapRunner._load_existing_config_once(paths.managed_configs_dir / f"{model}.json", entry,
                                                       quant_id=opts.quant_id)
    local = opts.model_dir
    reuse = None
    quant = opts.quant_id
    vision, drafter = opts.include_vision, opts.include_drafter
    if local is None:
        choices = [("local", "Use a GGUF file or model folder")]
        if saved:
            choices.insert(0, ("saved", f"Reuse {saved[0]['model_path']}"))
        if not opts.from_bundle:
            choices.append(("download", "Download from Hugging Face"))
        source = _choose("Weights", choices)
        if source == "saved" and saved:
            quant = quant or saved[0].get("quant") or None
            reuse = (model, saved[1], quant)
        elif source == "local":
            while not local:
                raw = _ask("GGUF file or folder").strip("\"'")
                if raw and Path(raw).expanduser().exists():
                    local = Path(raw).expanduser()
                else:
                    print("Enter an existing file or folder.")
    if reuse:
        print(f"  {entry.display_name} / {quant or 'saved weights'}")
    elif local is None:
        if not quant:
            options = [(q.quant_id, f"{q.display_name}  ({plan_download(model, q.quant_id).size / 1e9:.1f} GB)")
                       for q in entry.quants]
            default = next((i for i, q in enumerate(entry.quants) if q.recommended), 0)
            quant = _choose("Quantisation", options, default)
        vision = _yes("Include vision files?")
        if model == "glm53":
            drafter = _yes("Include DFlash2 (CC BY-NC-ND 4.0, non-commercial use only)?", False)
        plan = plan_download(model, quant, vision=vision, drafter=drafter)
        print(f"  {plan.size / 1e9:.2f} GB including companions in {paths.models_dir}")
    else:
        imported = InstallManager(paths.data_dir).import_model_dir(local, model_id=model, commit=False)
        candidates = [r for r in imported["gguf_files"] if r.get("shard_index", 1) == 1]
        if len(candidates) > 1 and not quant:
            selected = _choose("Weight file", [(r["path"], r["path"]) for r in candidates])
            local = Path(imported["path"]) / selected
        elif len(candidates) == 1:
            quant = quant or candidates[0].get("quant_id")
        print(f"  {entry.display_name} / {quant or 'custom local weights'}")
    context = entry.default_context
    if reuse and saved:
        context = BootstrapRunner._resolve_saved_context_tokens(saved[0]) or context
    while True:
        number = _ask(f"Context tokens (16 to {entry.max_context})", str(context))
        if number.isdecimal() and len(number) <= 9 and 16 <= int(number) <= entry.max_context:
            context = int(number)
            break
    backend, cpu = opts.backend, opts.allow_cpu
    if not backend and not cpu:
        backends = [(v, v.upper()) for v in sorted(vendors)] or [("auto", "Auto-detect GPU during install")]
        backend = _choose("Backend", backends + [("cpu", "CPU only")])
        cpu = backend == "cpu"
    if not _yes("Install and launch?"):
        raise KeyboardInterrupt
    return normalize_wizard_options(replace(
        opts, paths=paths, model_id=model, model_dir=local, quant_id=quant, context_tokens=context,
        backend=backend, allow_cpu=cpu, include_vision=vision, include_drafter=drafter,
        download_weights=local is None and not reuse, confirmed_saved_config=reuse, require_model_selection=True,
    ))


def run_setup(opts: BootstrapOptions) -> int:
    from .launch import run_launch

    def progress(stage: str, fraction: float, message: str) -> None:
        print(f"\r{fraction:4.0%}  {message}", end="" if stage == "download" and fraction < 1 else "\n", flush=True)

    try:
        chosen = select_options(opts)
        runner = BootstrapRunner(chosen.paths)
        result = runner.run(chosen, progress=progress)
        while not result.ok and not result.cancelled:
            print(f"\n{result.error}", file=sys.stderr)
            if not _yes("Retry setup?", False):
                return 1
            result = runner.run(chosen, progress=progress)
        if result.cancelled:
            return 130
        outcome = run_launch(paths=chosen.paths, model_id=chosen.model_id, headless=True,
                             backend=chosen.backend, allow_cpu=chosen.allow_cpu,
                             production=chosen.production, probe_binary=chosen.probe_binary,
                             allow_loopback_urls=chosen.allow_loopback_urls)
        if not outcome.ok:
            print(f"Launch failed: {outcome.error}", file=sys.stderr)
            return 1
        return 0
    except (EOFError, KeyboardInterrupt):
        print("\nSetup cancelled. Partial downloads can be resumed.")
        return 130
    except (InstallError, ValueError, RuntimeError, OSError) as exc:
        print(f"Setup failed: {exc}", file=sys.stderr)
        return 1
