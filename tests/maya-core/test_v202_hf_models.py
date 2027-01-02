# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/gguf-quant-blocks.md
"""Offline regressions for download preflight and per-quant web registration."""

import hashlib
import io
import json
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from maya_app.install import downloader, hf_models
from maya_app.install.manager import InstallError
from maya_app.paths import resolve_paths


def fixture(quant, arch="nemochonk", name="Test"):
    def string(value):
        raw = value.encode()
        return struct.pack("<Q", len(raw)) + raw

    data = b"GGUF" + struct.pack("<IQQ", 3, 0, 2)
    for key, value in (("general.architecture", arch), ("general.name", name)):
        data += string(key) + struct.pack("<I", 8) + string(value)
    data += bytes(64)
    plan = hf_models.plan_download("nemochonk", quant, vision=False)
    asset = plan.files[0]._replace(size=len(data), sha256=hashlib.sha256(data).hexdigest())
    return hf_models.ModelPlan(plan.model, quant, (asset,)), data


class HFModelsTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.paths = resolve_paths(data_dir=Path(temp.name), env={})
        self.controller = downloader.DownloadCancelController()

    def destination(self, plan):
        folder = self.paths.models_dir / plan.model / plan.quant
        folder.mkdir(parents=True, exist_ok=True)
        return folder / plan.files[0].filename

    def test_oversized_part_reclaimed_before_space_check(self):
        plan, data = fixture("Maya-XS")
        dest = self.destination(plan)
        part = dest.with_name(dest.name + ".part")
        part.write_bytes(data + b"!")

        def disk_usage(folder):
            return SimpleNamespace(free=0 if part.exists() else len(data) + 1)

        response = io.BytesIO(data)
        response.status = 200
        response.headers = {"Content-Length": str(len(data))}
        with patch.object(hf_models.shutil, "disk_usage", side_effect=disk_usage) as usage, \
                patch.object(downloader, "open_url_with_redirects", return_value=(response, "url")) as request:
            hf_models.download_model(plan, self.paths.models_dir)
        usage.assert_called_once_with(dest.parent)
        self.assertNotIn("Range", request.call_args.kwargs["headers"])
        self.assertEqual(dest.read_bytes(), data)
        self.assertFalse(part.exists())

    def test_discarded_part_still_requires_the_full_download(self):
        plan, data = fixture("Maya-XS")
        dest = self.destination(plan)
        dest.with_name(dest.name + ".part").write_bytes(data + b"!")
        with patch.object(hf_models.shutil, "disk_usage", return_value=SimpleNamespace(free=len(data) - 1)), \
                patch.object(hf_models, "download_file") as transfer:
            with self.assertRaisesRegex(downloader.DownloadError, f"need {len(data)} more bytes"):
                hf_models.download_model(plan, self.paths.models_dir)
        transfer.assert_not_called()

    def test_complete_part_needs_no_more_space(self):
        plan, data = fixture("Maya-XS")
        dest = self.destination(plan)
        dest.with_name(dest.name + ".part").write_bytes(data)
        with patch.object(hf_models.shutil, "disk_usage", return_value=SimpleNamespace(free=0)), \
                patch.object(downloader, "open_url_with_redirects") as request:
            hf_models.download_model(plan, self.paths.models_dir)
        request.assert_not_called()
        self.assertEqual(dest.read_bytes(), data)

    def receipt(self, quant, **kwargs):
        plan, data = fixture(quant, **kwargs)
        self.destination(plan).write_bytes(data)
        return hf_models.download_model(plan, self.paths.models_dir)

    def register(self, receipt):
        filename = hf_models.register_download(
            receipt, self.paths.data_dir, self.paths.managed_configs_dir, self.controller,
        )
        self.assertEqual(filename, f"nemochonk-{receipt.plan.quant}.json")
        return json.loads((self.paths.managed_configs_dir / filename).read_text(encoding="utf-8"))

    def models(self):
        return json.loads(self.paths.library_file.read_text(encoding="utf-8"))["models"]

    def test_two_quants_keep_separate_paths_and_verified_revisions(self):
        xs = self.receipt("Maya-XS")
        xs_config = self.register(xs)
        first = self.models()[xs_config["library_id"]]
        small = self.receipt("Maya-S", name="Small")
        small_config = self.register(small)

        models = self.models()
        self.assertNotEqual(xs_config["library_id"], small_config["library_id"])
        self.assertEqual(set(models), {xs_config["library_id"], small_config["library_id"]})
        self.assertEqual(models[xs_config["library_id"]], first)
        xs_path = self.paths.managed_configs_dir / "nemochonk-Maya-XS.json"
        self.assertEqual(json.loads(xs_path.read_text(encoding="utf-8")), xs_config)
        for receipt, config in ((xs, xs_config), (small, small_config)):
            entry = models[config["library_id"]]
            self.assertEqual(Path(entry["path"]), receipt.directory)
            self.assertEqual(entry["verified_revisions"], receipt.digests)
            self.assertEqual(config["model_id"], receipt.plan.model)
            self.assertEqual(config["verified_revisions"], receipt.digests)

    def test_same_quant_refreshes_one_entry(self):
        initial = self.register(self.receipt("Maya-XS"))
        updated = self.receipt("Maya-XS", name="Updated")
        self.assertEqual(self.register(updated)["library_id"], initial["library_id"])
        models = self.models()
        self.assertEqual(set(models), {initial["library_id"]})
        self.assertEqual(models[initial["library_id"]]["verified_revisions"], updated.digests)

    def test_wrong_family_is_rejected_before_publication(self):
        wrong = self.receipt("Maya-XS", arch="qwen4exp")
        with self.assertRaisesRegex(InstallError, "family.*qwen4moe"):
            self.register(wrong)
        self.assertFalse(self.paths.library_file.exists())
        self.assertFalse((self.paths.managed_configs_dir / "nemochonk-Maya-XS.json").exists())


if __name__ == "__main__":
    unittest.main()
