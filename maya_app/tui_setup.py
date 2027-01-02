# SPDX-License-Identifier: MIT
# Spec: docs/maya-core/spec/packs.md
"""Shared setup choices, plain fallback and optional Textual entry point."""

from __future__ import annotations

import os
import sys
from dataclasses import replace
from pathlib import Path
from typing import TypeVar

from .install.bootstrap import BootstrapOptions, BootstrapRunner, run_preflight
from .install.catalog import CATALOG, resolve_catalog_model
from .install.gui import normalize_wizard_options
from .install.hf_models import plan_download
from .install.manager import InstallError, InstallManager
from .paths import resolve_paths
from .runtime_parity import parse_gpu_index_list, supports_multi_arc
from .tui import APP_TITLE
from .tui.bridge import Back


def interactive() -> bool:
    return bool(sys.stdin and sys.stdout and sys.stdin.isatty() and sys.stdout.isatty()
                and os.environ.get("MAYA_HEADLESS", "").lower() not in ("1", "true", "yes"))


def _ask(prompt: str, default: str = "") -> str:
    answer = input(f"{prompt} [{default}] " if default else f"{prompt} ").strip()
    if answer.lower() in ("q", "quit"):
        raise KeyboardInterrupt
    return answer or default


Choice = TypeVar("Choice")


def _choose(prompt: str, options: list[tuple[Choice, str]], default: int = 0) -> Choice:
    for i, (_, label) in enumerate(options, 1):
        print(f"  {i}) {label}")
    while True:
        reply = _ask(prompt, str(default + 1))
        for i, (key, _) in enumerate(options, 1):
            if reply == str(i) or (isinstance(key, str) and reply.lower() == key.lower()):
                return key
        print(f"Enter a number from 1 to {len(options)}.")


def _yes(prompt: str, default: bool = True) -> bool:
    while True:
        reply = _ask(prompt + " (y/n)", "y" if default else "n").lower()
        if reply in ("y", "yes", "n", "no"):
            return reply.startswith("y")


def _advanced(ask, choose, say, settings, server, saved, paths):
    from . import cli, launch
    from .config_store import SUPPORTED_KV_VALUES

    def number(prompt, default, low, high):
        while True:
            raw = ask(prompt, str(default))
            if raw.isascii() and raw.isdecimal() and len(raw) <= 9 and low <= int(raw) <= high:
                return int(raw)
            say(f"Enter a number from {low} to {high}.")

    current = {**saved.get("settings", {}), **settings}
    port = server.get("port") or launch._load_saved_port_override(paths) or launch.DEFAULT_PORT
    server["port"] = number("HTTP port", port, 1, 65535)
    hosts = [(launch.DEFAULT_HOST, "This PC only"), ("0.0.0.0", "All interfaces (network access)")]
    host = server.get("host") or launch.DEFAULT_HOST
    if host not in dict(hosts):
        hosts.append((host, host))
    server["host"] = choose("Bind host", hosts, [k for k, _ in hosts].index(host))
    kv = current.get("kv") or "auto"
    while True:
        value = ask("KV cache (auto, q8, f16 or another supported format)", kv).lower()
        if value in SUPPORTED_KV_VALUES:
            settings["kv"] = value
            break
        say("Choose a KV format from " + ", ".join(sorted(SUPPORTED_KV_VALUES)))
    settings["parallel"] = number("Answers at once (1 to 8)", current.get("parallel", 1), 1, 8)
    while True:
        raw = ask("Expert RAM limit in GiB (0 for disk only)", str(current.get("ram_gb", "auto")))
        if raw.lower() == "auto":
            settings["ram_gb"] = None
            break
        try:
            cli.validate_engine_flag_value("ram_gb", raw, require_nonempty=True)
        except ValueError as exc:
            say(str(exc))
        else:
            settings["ram_gb"] = raw
            break
    default = current.get("ablate_default") in ("on", True)
    settings["ablate_default"] = choose("Refusal ablation", [("off", "Off"), ("on", "On")], int(default))
    if settings["ablate_default"] == "on" and not current.get("ablate"):
        while True:
            raw = ask("Refusal direction file").strip("\"'")
            if raw and Path(raw).expanduser().is_file():
                settings["ablate"] = str(Path(raw).expanduser().resolve())
                break
            say("Enter an existing direction file.")


def _select_gpus(count, choose, ask, say, saved, *, multi=True):
    from . import cli

    indices = tuple(range(count))
    choices = [((i,), f"GPU {i}") for i in indices]
    saved = tuple(parse_gpu_index_list(saved))
    if multi:
        choices.append((indices, "All GPUs (" + ", ".join(map(str, indices)) + ")"))
        if len(saved) > 1 and saved != indices and set(saved) <= set(indices):
            choices.append((saved, "Saved GPUs (" + ", ".join(map(str, saved)) + ")"))
        choices.append((None, "Custom order or subset"))
    default = next((i for i, (ids, _) in enumerate(choices) if ids == saved), count if multi else 0)
    while True:
        picked = choose("GPUs", choices, default)
        if picked:
            return picked
        while True:
            try:
                raw = ask("GPU indices in order", ",".join(map(str, indices)))
                cli.validate_engine_flag_value("gpus", raw, require_nonempty=True)
                picked = tuple(map(int, raw.split(",")))
                if len(picked) == len(set(picked)) and set(picked) <= set(indices):
                    return picked
            except Back:
                break
            except ValueError:
                pass
            say(f"Enter distinct GPU indices from 0 to {count - 1}, separated by commas.")


def select_options(opts: BootstrapOptions, ui=None, launch_options=None) -> BootstrapOptions:
    def choose(prompt, options, default=0):
        if ui is None:
            return _choose(prompt, options, default)
        entries = [(label, None, None) for _, label in options]
        return options[ui.choose(prompt, [], entries, default)][0]

    def yes(prompt, default=True):
        if ui is None:
            return _yes(prompt, default)
        return ui.ask(prompt, ["y", "n"], "y" if default else "n") == "y"

    ask = ui.input if ui else _ask
    say = ui.say if ui else print
    if ui:
        ui.step(1, "Checking this PC")
    paths = opts.paths or resolve_paths(data_dir=opts.data_dir)
    pf = run_preflight(paths)
    adapters = InstallManager._detect_gpu_adapters()
    vendors = set(adapters)
    if sys.platform == "darwin":
        vendors.add("metal")
    gpu = ", ".join(sorted(vendors)) or "not detected"
    if pf.vram_detected:
        gpu += f" ({pf.vram_gb:g} GB)"
    if ui:
        ui.ok(f"{pf.os_name} {pf.arch} · {pf.cpu_count} CPU threads · {pf.ram_gb:g} GB RAM · GPU: {gpu}")
        ui.say(f"{pf.free_disk_gb:g} GB free · {paths.data_dir}")
        for warning in pf.warnings:
            ui.warn(warning)
        ui.step(2, "Choose your model and settings")
    else:
        say(f"\n{APP_TITLE} setup    GPU: {gpu}    RAM: {pf.ram_gb:g} GB    q to quit")
    model = opts.model_id or choose("Model", [(m.model_id, m.display_name) for m in CATALOG])
    entry = resolve_catalog_model(model)
    model = entry.model_id
    if ui:
        ui.model(entry.display_name)
    saved = BootstrapRunner._load_existing_config_once(paths.managed_configs_dir / f"{model}.json", entry,
                                                       quant_id=opts.quant_id)
    local = opts.model_dir
    reuse = None
    chose_download = False
    quant = opts.quant_id
    vision, drafter = opts.include_vision, opts.include_drafter
    if local is None and not opts.download_weights:
        choices = [("local", "Use a GGUF file or model folder")]
        if saved:
            choices.insert(0, ("saved", f"Reuse {saved[0]['model_path']}"))
        if not opts.from_bundle:
            choices.append(("download", "Download from Hugging Face"))
        while True:
            source = choose("Weights", choices)
            if source == "saved" and saved:
                quant = quant or saved[0].get("quant") or None
                reuse = (model, saved[1], quant)
            elif source == "local":
                try:
                    while not local:
                        raw = ask("GGUF file or folder").strip("\"'")
                        if raw and Path(raw).expanduser().exists():
                            local = Path(raw).expanduser()
                        else:
                            say("Enter an existing file or folder.")
                except Back:
                    continue
            elif source == "download":
                chose_download = True
            break
    if reuse:
        say(f"  {entry.display_name} / {quant or 'saved weights'}")
    elif local is None:
        if not quant:
            options = [(q.quant_id, f"{q.display_name}  ({plan_download(model, q.quant_id).size / 1e9:.1f} GB)")
                       for q in entry.quants]
            default = next((i for i, q in enumerate(entry.quants) if q.recommended), 0)
            quant = choose("Quantisation", options, default)
        roles = {f.role for f in plan_download(model, quant, drafter=True).files}
        if not entry.supports_vision or "vision" not in roles:
            vision = False
        elif vision is None:
            vision = yes("Include vision files?")
        if "drafter" in roles and drafter is None:
            name = {"glm53": "DFlash2 (CC BY-NC-ND 4.0, non-commercial use only)",
                    "hy4": "DFly2", "ds4": "DSpark", "ik2": "DSpark"}.get(model, entry.drafter_kind.upper())
            drafter = yes(f"Include {name}?", model != "glm53")
        if chose_download:
            raw_dir = ask("Download folder", str(paths.models_dir)).strip("\"'")
            if raw_dir:
                paths = replace(paths, models_dir=Path(raw_dir).expanduser().resolve())
        plan = plan_download(model, quant, vision=vision, drafter=drafter)
        say(f"  {plan.size / 1e9:.2f} GB including companions in {paths.models_dir}")
    else:
        imported = InstallManager(paths.data_dir).import_model_dir(local, model_id=model, commit=False)
        candidates = [r for r in imported["gguf_files"] if r.get("shard_index", 1) == 1]
        if len(candidates) > 1 and not quant:
            selected = choose("Weight file", [(r["path"], r["path"]) for r in candidates])
            local = Path(imported["path"]) / selected
        elif len(candidates) == 1:
            quant = quant or candidates[0].get("quant_id")
        say(f"  {entry.display_name} / {quant or 'custom local weights'}")
    existing = saved[0] if reuse and saved else {}
    default_context = BootstrapRunner._resolve_saved_context_tokens(existing) or entry.default_context
    context = opts.context_tokens
    while context is None:
        if ui:
            sizes = sorted({default_context, entry.max_context, *(n for n in (8192, 32768, 65536, 131072, 262144, 524288)
                                                                   if n <= entry.max_context)})
            choices = [(n, f"{n:,} tokens" + (" (default)" if n == default_context else "")) for n in sizes]
            context = choose("Context length", choices + [(None, "Custom length")], sizes.index(default_context))
            if context is not None:
                break
        try:
            number = ask(f"Context tokens (16 to {entry.max_context})", str(default_context))
        except Back:
            continue
        if number.isdecimal() and len(number) <= 9 and 16 <= int(number) <= entry.max_context:
            context = int(number)
        else:
            say(f"Enter a number from 16 to {entry.max_context}.")
    backend, cpu = opts.backend, opts.allow_cpu
    if not backend and not cpu:
        backends = [(v, v.upper()) for v in sorted(vendors)] or [("auto", "Auto-detect GPU during install")]
        backend = choose("Backend", backends if opts.gpus else backends + [("cpu", "CPU only")])
        cpu = backend == "cpu"
    gpus = opts.gpus
    vendor = next((v for v in vendors if (backend or "").startswith(v)), None)
    if backend == "auto" and len(vendors) == 1:
        vendor = next(iter(vendors))
    if not cpu and not gpus and adapters.count(vendor) > 1:
        saved_gpus = existing.get("gpus") if existing.get("backend") == vendor else None
        gpus = _select_gpus(adapters.count(vendor), choose, ask, say, saved_gpus,
                            multi=vendor != "sycl" or supports_multi_arc(model))
    settings = dict(opts.model_settings)
    while yes("Customize advanced settings?", False):
        advanced, server = dict(settings), dict(launch_options or {})
        try:
            _advanced(ask, choose, say, advanced, server, existing, paths)
        except Back:
            continue
        settings = advanced
        if launch_options is not None:
            launch_options.update(server)
        break
    if ui:
        ui.say(f"{entry.display_name} · {quant or 'local weights'} · {context:,} tokens · {backend or 'auto'}")
    if not yes("Install and launch?"):
        raise KeyboardInterrupt
    return normalize_wizard_options(replace(
        opts, paths=paths, model_id=model, model_dir=local, quant_id=quant, context_tokens=context,
        backend=backend, allow_cpu=cpu, include_vision=vision, include_drafter=drafter,
        gpus=gpus, model_settings=settings,
        download_weights=local is None and not reuse, confirmed_saved_config=reuse, require_model_selection=True,
    ))


def run_setup(opts: BootstrapOptions, *, plain=False, configured=False, launch_options=None) -> int:
    """Run the shared flow, importing Textual only when a terminal can draw it."""
    from . import __version__
    from .tui.setup_flow import run_flow

    try:
        if interactive() and not plain and os.environ.get("TERM", "").lower() != "dumb":
            try:
                from .tui.app import run
            except ImportError as exc:
                print(f"Textual unavailable ({exc}). Using plain mode.", file=sys.stderr)
            else:
                paths = opts.paths or resolve_paths(data_dir=opts.data_dir)
                log = None
                if not configured:
                    paths.log_dir.mkdir(parents=True, exist_ok=True)
                    log = paths.log_dir / "maya-setup.log"
                return run(lambda ui: run_flow(opts, ui, configured, launch_options),
                           __version__, log, "maya", steps=not configured)
        return run_flow(opts, None, configured, launch_options)
    except (EOFError, KeyboardInterrupt):
        print("\nSetup cancelled. Partial downloads can be resumed.")
        return 130
    except (InstallError, ValueError, RuntimeError, OSError) as exc:
        print(f"Setup failed: {exc}", file=sys.stderr)
        return 1
