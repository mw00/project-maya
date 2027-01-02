# SPDX-License-Identifier: MIT
# Spec: docs/maya-core/spec/gguf-quant-blocks.md
"""Resumable, revision-pinned Hugging Face model downloads for setup and the web UI."""

from __future__ import annotations

import hashlib
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote

from ._hf_catalog import CATALOG, Asset
from .catalog import canonicalize_quant_id, resolve_catalog_model, resolve_quant_option
from .downloader import DownloadCancelController, DownloadCancelledError, DownloadConfig, DownloadError, download_file
from .manager import InstallError, _exclusive_install_lock, _is_reparse_or_link_path

Progress = Callable[[int, int, str], None]


@dataclass(frozen=True)
class ModelPlan:
    model: str
    quant: str
    files: tuple[Asset, ...]

    @property
    def size(self) -> int:
        return sum(asset.size for asset in self.files)


def plan_download(model: str, quant: str | None = None, *, vision: bool = True,
                  drafter: bool | None = None) -> ModelPlan:
    entry = resolve_catalog_model(model)
    choice = resolve_quant_option(entry, canonicalize_quant_id(entry, quant))
    if choice is None:
        raise ValueError(f"No download for {model}")
    table = CATALOG[entry.model_id]
    # GLM's built-in MTP is the default. Its optional DFlash2 is CC BY-NC-ND 4.0.
    if drafter is None:
        drafter = entry.model_id != "glm53"
    files = tuple(
        asset for asset in table[choice.quant_id] + table["common"]
        if (vision or asset.role != "vision") and (drafter or asset.role != "drafter")
    )
    return ModelPlan(entry.model_id, choice.quant_id, files)


@dataclass(frozen=True)
class DownloadedModel:
    plan: ModelPlan
    directory: Path
    digests: dict[str, str]
    identities: dict[str, tuple[int, int, int, int]]

    def bind_import(self, imported: dict[str, Any]) -> None:
        """Carry verification into the staged import only for the exact files just checked."""
        staged = imported["_staged_identities"]
        weights = {rec["path"] for key in ("gguf_files", "fitq_files", "safetensors_files")
                   for rec in imported.get(key, ())}
        if weights != self.digests.keys() or any(staged.get(k) != v for k, v in self.identities.items()):
            raise InstallError("Downloaded weights changed during import. Retry the download.")
        imported["verified_revisions"] = dict(self.digests)
        imported["approved_revisions_checked"] = True

    def settings(self) -> dict[str, str]:
        settings = {}
        for asset in self.plan.files:
            path = str(self.directory / asset.filename)
            if asset.role == "vision" and asset.filename.lower().startswith("mmproj"):
                settings["mmproj"] = path
            elif asset.role == "vision" and asset.filename == "vision.json":
                settings["mmproj"] = str(self.directory)
            elif asset.role == "drafter" and not asset.filename.endswith(".bin"):
                key = {"qwen4moe": "mtp", "ik2": "dspark", "ds4": "dspark",
                       "hy4": "dfly2", "glm53": "draft_model"}[self.plan.model]
                settings[key] = path
                if self.plan.model == "glm53":
                    settings["draft"] = "dflash2"
        return settings


def _check_cancel(controller: DownloadCancelController) -> None:
    if controller.is_cancelled:
        raise DownloadCancelledError("Model download cancelled. Retry to resume.")


def _existing_digest(path: Path, asset: Asset, controller: DownloadCancelController) -> str:
    if path.stat().st_size == asset.size:
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for block in iter(lambda: source.read(4 * 1024 * 1024), b""):
                _check_cancel(controller)
                digest.update(block)
        if digest.hexdigest() in (asset.sha256, asset.previous_sha256):
            return digest.hexdigest()
    raise DownloadError(f"{asset.filename} differs from the pinned download. Move it or select it as a local file.")


def download_model(plan: ModelPlan, models_dir: Path, *,
                   controller: DownloadCancelController | None = None,
                   progress: Progress | None = None) -> DownloadedModel:
    """Download only catalog assets. Keep partial files across cancellation and retry."""
    ctrl = controller or DownloadCancelController()
    _check_cancel(ctrl)
    folder = models_dir / plan.model / plan.quant
    for directory in (models_dir, folder.parent, folder):
        if _is_reparse_or_link_path(directory):
            raise DownloadError("Refusing a linked model download directory")
        directory.mkdir(parents=True, exist_ok=True)
    cfg = DownloadConfig(allowed_schemes=("https",), chunk_size=1024 * 1024)
    digests = {}
    identities = {}
    total = plan.size
    done = 0
    last_update = 0.0
    with _exclusive_install_lock(folder / ".download.lock", timeout=1):
        needed = 0
        for asset in plan.files:
            dest = folder / asset.filename
            part = dest.with_name(dest.name + ".part")
            for target in (dest, part):
                if _is_reparse_or_link_path(target) or (target.exists() and not target.is_file()):
                    raise DownloadError(f"Unsafe download destination: {target.name}")
            if not dest.exists():
                offset = part.stat().st_size if part.exists() else 0
                if offset > asset.size:
                    part.unlink()
                    offset = 0
                needed += asset.size - offset
        free = shutil.disk_usage(folder).free
        if needed > free:
            raise DownloadError(f"Insufficient disk space: need {needed:,} more bytes, {free:,} free.")

        for asset in plan.files:
            _check_cancel(ctrl)
            dest = folder / asset.filename

            def report(current: int, _total: int | None) -> None:
                nonlocal last_update
                now = time.monotonic()
                if progress and (current in (0, asset.size) or now - last_update >= 0.15):
                    progress(done + current, total, asset.filename)
                    last_update = now

            report(0, asset.size)
            if dest.exists():
                digest = _existing_digest(dest, asset, ctrl)
            else:
                repo, revision = asset.source
                url = f"https://huggingface.co/{repo}/resolve/{revision}/{quote(asset.path)}"
                result = download_file(url, dest, asset.sha256, expected_size=asset.size,
                                       config=cfg, controller=ctrl, progress_callback=report)
                digest = result.sha256
            _check_cancel(ctrl)
            if asset.role == "weight":
                stat = dest.stat()
                identities[dest.name] = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
                digests[dest.name] = digest
            report(asset.size, asset.size)
            done += asset.size
    return DownloadedModel(plan, folder, digests, identities)


def register_download(receipt: DownloadedModel, data_dir: Path, configs_dir: Path,
                      controller: DownloadCancelController) -> str:
    """Publish a new web library entry without changing the user's active selection."""
    from .bootstrap import BootstrapRunner
    from .manager import ABSENT, InstallManager

    _check_cancel(controller)
    plan, root = receipt.plan, receipt.directory
    config = configs_dir / f"{plan.model}-{plan.quant}.json"
    if any(_is_reparse_or_link_path(p) for p in (data_dir, configs_dir, config)):
        raise InstallError("Refusing a linked managed configuration path")
    manager = InstallManager(data_dir, cancel_controller=controller)
    # A per-quant library ID is a custom label, so the importer skips its catalog family check.
    imported = manager.import_model_dir(root, model_id=config.stem, commit=False)
    family = imported["model_identity"].get("canonical_family")
    if family != plan.model:
        raise InstallError(f"Downloaded model family {family!r} does not match {plan.model!r}.")
    receipt.bind_import(imported)
    entry = resolve_catalog_model(plan.model)
    weight = Path(BootstrapRunner._select_weight_path_for_quant(
        imported, quant_id=plan.quant, selected_entry=entry,
    ))
    group, shards = BootstrapRunner._select_shard_group_for_model(imported, weight)
    from .. import registry as _reg

    v1_defs = _reg.resolve_model_defaults(plan.model, quant_id=plan.quant, backend="cuda")
    init_settings: dict[str, Any] = {
        "ctx_max": int(v1_defs.get("ctx_default") or entry.default_context),
        "kv": str(v1_defs.get("kv") or "auto"),
        "drafting": str(v1_defs.get("drafting") or "auto"),
        "ablate_default": str(v1_defs.get("ablate_default") or "off"),
        "reasoning_effort": str(v1_defs.get("reasoning_effort") or "high"),
        **{k: v for k, v in (v1_defs.get("sampling") or {}).items() if v is not None},
        **receipt.settings(),
    }
    doc: dict[str, Any] = {
        "schema": 1, "model_id": plan.model, "library_id": imported["id"],
        "model_path": str(weight), "import_root": str(root), "model_identity": imported["model_identity"],
        "format": imported["format"], "quant": plan.quant, "backend": "auto",
        "display_name": entry.display_name, "settings": init_settings,
        "server": {"thinking_budget": int(v1_defs["thinking_budget"])},
        "verified_revisions": receipt.digests, "require_verified_revisions": True,
    }
    if group:
        doc.update(shard_group=group, shards=[str(root / rel) for rel in shards])
    staged = {"library_entry": imported, "expected_library_entry_sha": imported["_library_key_meta"]["expected_entry_sha"]}
    if not config.exists():
        staged.update(config_path=config, config_doc=doc, expected_config_sha=ABSENT)
    manager.commit_staged_bootstrap_state(staged)
    return config.name
