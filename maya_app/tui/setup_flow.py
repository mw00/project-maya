# SPDX-License-Identifier: MIT
# Spec: docs/maya-core/spec/packs.md
"""Run the v2 installer and hold its verified HTTP controller on the same screen."""

from __future__ import annotations

import sys
import time
from collections import deque

from . import APP_TITLE
from ..install.bootstrap import BootstrapOptions, BootstrapRunner
from ..install.catalog import resolve_catalog_model
from ..install.manager import InstallError


class SetupProgress:
    """Turn installer progress into step transitions and a rolling transfer rate."""

    def __init__(self, ui):
        self.ui = ui
        self.samples = deque(maxlen=40)
        self.filename = None

    def __call__(self, stage, fraction, message):
        ui = self.ui
        if not ui:
            print(f"\r{fraction:4.0%}  {message}", end="" if stage == "download" and fraction < 1 else "\n",
                  flush=True)
            return
        data = getattr(message, "params", {})
        if ui.step_no == 3 and stage != "preflight":
            ui.step(4, "Model weights")
        if "filename" in data:
            from .look import clock

            now, done, total = time.monotonic(), data["done"], data["total"]
            if self.filename != data["filename"]:
                self.filename = data["filename"]
                self.samples.clear()
                ui.say(f"Downloading {self.filename}...")
            if self.samples and done < self.samples[-1][1]:
                self.samples.clear()
            # Ignore the initial jump to a resumed file's offset.
            if done and (not self.samples or self.samples[-1][1] != done):
                self.samples.append((now, done))
            meter = f"{done / 1e9:.2f}/{total / 1e9:.2f} GB"
            if len(self.samples) > 1 and now > self.samples[0][0]:
                rate = (done - self.samples[0][1]) / (now - self.samples[0][0])
                meter += f" · {rate / 1e6:.1f} MB/s · {clock((total - done) / rate)} left"
            ui.progress(meter, fraction)
        else:
            if stage == "done" and ui.step_no != 5:
                ui.step(5, "Configuration")
            ui.say(str(message))
            ui.progress(str(message).rstrip(".")[:37], fraction)


def _ready(ui, server, url, opts):
    from .dash import MetricsReader

    ui.cancel = None
    model = server.config.model_id
    label = resolve_catalog_model(model).display_name if model else "Standby"
    base = url.rstrip("/")
    config = server.supervisor.active_spec.config or {}
    ui.events.put(("serve", {
        "model": label, "quant": config.get("quant") or opts.quant_id, "context": server.engine.max_context,
        "dashboard": base + "/", "api": base + "/v1", "reader": MetricsReader(server, base, ui),
    }))
    ui.starting = None
    for line in list(ui.server_log):
        ui.events.put(("live", line))
    ui.events.put(("live", f"ready: {base}/v1"))
    # run_launch owns shutdown, engine.close() and lock release in its finally block.
    ui.stopped.wait()


def run_flow(opts: BootstrapOptions, ui, configured: bool, launch_options=None) -> int:
    from .. import launch, tui_setup

    try:
        launch_args = dict(launch_options or {})
        if not configured:
            opts = tui_setup.select_options(opts, ui, launch_args)
            while True:
                runner = BootstrapRunner(opts.paths)
                if ui:
                    ui.cancel = runner.cancel
                    ui.step(3, "Preparing maya-core")
                    ui.say(f"Backend: {opts.backend or 'auto'} · signed engine and backend packs")
                result = runner.run(opts, progress=SetupProgress(ui), reset_cancel=False)
                if result.cancelled:
                    raise KeyboardInterrupt
                if result.ok:
                    break
                if ui:
                    ui.warn(result.error)
                    if result.recovery_hint:
                        ui.say(result.recovery_hint)
                    retry = ui.ask("Retry setup?", ["y", "n"], "n") == "y"
                else:
                    print(result.error, file=sys.stderr)
                    retry = tui_setup._yes("Retry setup?", False)
                if not retry:
                    return 1
            if ui:
                ui.cancel = None
                ui.ok(f"maya-core {result.active_version or ''} · {result.managed_config_path or opts.model_id}")

        if opts.gpus:
            launch_args["gpus"] = opts.gpus
        settings = dict(opts.model_settings)
        if opts.context_tokens:
            settings["ctx_max"] = opts.context_tokens
        if settings:
            launch_args["model_settings"] = settings
        if ui:
            ui.progress()
            ui.say("Starting maya-core...")
            launch_args["on_server_ready"] = lambda srv, url, lock: _ready(ui, srv, url, opts)
            launch_args["terminal"] = ui
        outcome = launch.run_launch(
            paths=opts.paths, model_id=opts.model_id, quant_id=opts.quant_id, headless=True,
            backend=opts.backend, allow_cpu=opts.allow_cpu, production=opts.production,
            public_key=opts.public_key if isinstance(opts.public_key, str) else None,
            probe_binary=opts.probe_binary, allow_loopback_urls=opts.allow_loopback_urls, **launch_args,
        )
        if not outcome.ok:
            raise InstallError(f"Launch failed: {outcome.error}")
        if getattr(outcome, "reused_existing", False):
            if ui:
                ui.ok(f"{APP_TITLE} is already running at {outcome.url}")
            else:
                print(outcome.url)
        return 0
    except (InstallError, ValueError, RuntimeError, OSError) as exc:
        if ui:
            ui.fail(str(exc), "Run maya setup to review your selection.")
        raise
