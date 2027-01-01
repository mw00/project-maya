# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/web-ui.md
"""Unit tests for dual-AMD KFD/HIP GPU ordering and APU unified-memory Fit telemetry."""
from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from maya_app.serve import web_api
try:
    from maya_app.tui import dash
except ModuleNotFoundError as exc:
    if exc.name not in ("textual", "rich"):
        raise
    dash = None


GIB = 1024**3
MIB = 1024**2


def _write_kfd_node(
    kfd_nodes: Path,
    node_id: int,
    *,
    simd_count: int,
    drm_render_minor: int,
    mem_banks: list[tuple[int, int]] | None = None,
    location_id: int = 0,
    domain: int = 0,
) -> None:
    node_dir = kfd_nodes / str(node_id)
    node_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        f"simd_count {simd_count}",
        f"drm_render_minor {drm_render_minor}",
        f"location_id {location_id}",
        f"domain {domain}",
    ]
    (node_dir / "properties").write_text("\n".join(lines) + "\n")
    if mem_banks:
        for bank_idx, (heap_type, size_bytes) in enumerate(mem_banks):
            bank_dir = node_dir / "mem_banks" / str(bank_idx)
            bank_dir.mkdir(parents=True, exist_ok=True)
            (bank_dir / "properties").write_text(
                f"heap_type {heap_type}\nsize_in_bytes {size_bytes}\nflags 0\n"
            )


def _write_drm_amd_device(
    root: Path,
    *,
    card_num: int,
    render_minor: int | None,
    pci_bus: str,
    vram_total: int,
    vram_used: int,
    gtt_total: int | None = None,
    gtt_used: int | None = None,
    util: int = 0,
    product_name: str | None = None,
) -> Path:
    pci_dir = root.parent / "pci" / pci_bus
    pci_dir.mkdir(parents=True, exist_ok=True)
    (pci_dir / "vendor").write_text("0x1002\n")
    (pci_dir / "mem_info_vram_total").write_text(f"{vram_total}\n")
    (pci_dir / "mem_info_vram_used").write_text(f"{vram_used}\n")
    if gtt_total is not None:
        (pci_dir / "mem_info_gtt_total").write_text(f"{gtt_total}\n")
    if gtt_used is not None:
        (pci_dir / "mem_info_gtt_used").write_text(f"{gtt_used}\n")
    (pci_dir / "gpu_busy_percent").write_text(f"{util}\n")
    if product_name is not None:
        (pci_dir / "product_name").write_text(f"{product_name}\n")

    card_dir = root / f"card{card_num}"
    card_dir.mkdir(parents=True, exist_ok=True)
    (card_dir / "device").symlink_to(pci_dir)

    if render_minor is not None:
        render_dir = root / f"renderD{render_minor}"
        render_dir.mkdir(parents=True, exist_ok=True)
        (render_dir / "device").symlink_to(pci_dir)
    return pci_dir


class DualAmdKfdOrderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.drm_root = self.base / "drm"
        self.drm_root.mkdir(parents=True)
        self.kfd_nodes = self.base / "kfd" / "kfd" / "topology" / "nodes"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _build_dual_amd_kfd_fixture(self) -> dict[str, dict[str, str]]:
        apu_vram = 512 * MIB
        apu_vram_used = 150 * MIB
        apu_gtt = 176 * GIB
        apu_gtt_used = 20 * MIB
        dgpu_vram = 24 * GIB
        dgpu_vram_used = 30 * MIB
        dgpu_gtt = 176 * GIB
        dgpu_gtt_used = 40 * MIB

        # CPU node 0 + APU node 1 (hip:0, renderD128) + discrete RX 7900 XTX node 2 (hip:1, renderD129)
        _write_kfd_node(self.kfd_nodes, 0, simd_count=0, drm_render_minor=0, mem_banks=[(0, 192 * GIB)])
        _write_kfd_node(
            self.kfd_nodes, 1, simd_count=80, drm_render_minor=128,
            mem_banks=[(1, apu_gtt)], location_id=0x4900,
        )
        _write_kfd_node(
            self.kfd_nodes, 2, simd_count=192, drm_render_minor=129,
            mem_banks=[(1, dgpu_vram)], location_id=0x3D00,
        )

        # DRM devices (card0=APU renderD128, card1=discrete renderD129)
        _write_drm_amd_device(
            self.drm_root, card_num=0, render_minor=128, pci_bus="0000:49:00.0",
            vram_total=apu_vram, vram_used=apu_vram_used,
            gtt_total=apu_gtt, gtt_used=apu_gtt_used, util=2,
        )
        _write_drm_amd_device(
            self.drm_root, card_num=1, render_minor=129, pci_bus="0000:3d:00.0",
            vram_total=dgpu_vram, vram_used=dgpu_vram_used,
            gtt_total=dgpu_gtt, gtt_used=dgpu_gtt_used, util=5,
        )

        # rocm-smi lists discrete card0 (Node ID 2) BEFORE APU card1 (Node ID 1)
        return {
            "card0": {
                "PCI Bus": "0000:3D:00.0",
                "Card Series": "AMD Radeon RX 7900 XTX",
                "VRAM Total Memory (B)": str(dgpu_vram),
                "VRAM Total Used Memory (B)": str(dgpu_vram_used),
                "GTT Total Memory (B)": str(dgpu_gtt),
                "GTT Total Used Memory (B)": str(dgpu_gtt_used),
                "GPU use (%)": "5",
                "Temperature (Sensor edge) (C)": "36.0",
                "Average Graphics Package Power (W)": "12.0",
                "Node ID": "2",
                "GFX Version": "gfx1100",
            },
            "card1": {
                "PCI Bus": "0000:49:00.0",
                "Card Series": "AMD Radeon Graphics",
                "VRAM Total Memory (B)": str(apu_vram),
                "VRAM Total Used Memory (B)": str(apu_vram_used),
                "GTT Total Memory (B)": str(apu_gtt),
                "GTT Total Used Memory (B)": str(apu_gtt_used),
                "GPU use (%)": "2",
                "Temperature (Sensor edge) (C)": "33.0",
                "Current Socket Graphics Package Power (W)": "7.75",
                "Node ID": "1",
                "GFX Version": "gfx1151",
            },
        }

    def test_dual_amd_kfd_order_and_apu_unified_memory(self) -> None:
        rocm_payload = self._build_dual_amd_kfd_fixture()
        fake_proc = subprocess.CompletedProcess(
            args=["rocm-smi"], returncode=0, stdout=json.dumps(rocm_payload), stderr=""
        )
        with patch.object(web_api.shutil, "which", return_value="/usr/bin/rocm-smi"), \
                patch.object(web_api.subprocess, "run", return_value=fake_proc) as run_mock:
            cards = web_api._drm_cards(self.drm_root)

        self.assertEqual(len(cards), 2)
        cmd = run_mock.call_args[0][0]
        self.assertIn("vram", cmd)
        self.assertIn("gtt", cmd)

        # Index 0 = KFD node 1 (hip:0, APU)
        apu = cards[0]
        self.assertEqual(apu["name"], "AMD Radeon Graphics")
        self.assertEqual(apu["mem_total"], 176 * GIB)
        self.assertEqual(apu["mem_used"], 170 * MIB)
        self.assertEqual(apu["integrated"], 1)
        self.assertEqual(apu["vram_dedicated"], 512 * MIB)

        # Index 1 = KFD node 2 (hip:1, discrete RX 7900 XTX, NOT inflated by GTT)
        dgpu = cards[1]
        self.assertEqual(dgpu["name"], "AMD Radeon RX 7900 XTX")
        self.assertEqual(dgpu["mem_total"], 24 * GIB)
        self.assertEqual(dgpu["mem_used"], 30 * MIB)
        self.assertNotIn("integrated", dgpu)
        self.assertNotIn("vram_dedicated", dgpu)

        # monitor_readings() allowlists vram_dedicated alongside integrated
        reading = web_api.monitor_readings({"gpus": cards}, "ik2")
        gpus = reading["hardware"]["gpus"]
        self.assertEqual([g["index"] for g in gpus], [0, 1])
        self.assertEqual(gpus[0]["integrated"], 1)
        self.assertEqual(gpus[0]["vram_dedicated"], 512 * MIB)
        self.assertEqual(gpus[0]["mem_total"], 176 * GIB)
        self.assertNotIn("integrated", gpus[1])
        self.assertEqual(gpus[1]["mem_total"], 24 * GIB)

    def test_rocm_cards_fallback_when_gtt_flag_unsupported(self) -> None:
        payload = {
            "card0": {
                "PCI Bus": "0000:3D:00.0",
                "Card Series": "AMD Radeon RX 7900 XTX",
                "VRAM Total Memory (B)": str(24 * GIB),
                "Node ID": "2",
            },
            "card1": {
                "PCI Bus": "0000:49:00.0",
                "Card Series": "AMD Radeon Graphics",
                "VRAM Total Memory (B)": str(512 * MIB),
                "Node ID": "1",
            },
        }
        calls: list[list[str]] = []

        def fake_run(cmd, **kwargs):
            calls.append(list(cmd))
            if "gtt" in cmd:
                raise subprocess.CalledProcessError(2, cmd, stderr="unsupported gtt")
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=json.dumps(payload), stderr="")

        with patch.object(web_api.shutil, "which", return_value="/usr/bin/rocm-smi"), \
                patch.object(web_api.subprocess, "run", side_effect=fake_run):
            cards = web_api._rocm_cards()

        self.assertEqual(len(calls), 2)
        self.assertIn("gtt", calls[0])
        self.assertNotIn("gtt", calls[1])
        # Sorted by ascending integer Node ID (1 before 2)
        self.assertEqual(list(cards.keys()), ["0000:49:00.0", "0000:3d:00.0"])

    def test_single_discrete_radeon_not_inflated_by_gtt(self) -> None:
        dgpu_vram = 24 * GIB
        dgpu_used = 2 * GIB
        host_gtt = 128 * GIB
        _write_kfd_node(self.kfd_nodes, 0, simd_count=0, drm_render_minor=0, mem_banks=[(0, 128 * GIB)])
        _write_kfd_node(self.kfd_nodes, 1, simd_count=192, drm_render_minor=128, mem_banks=[(1, dgpu_vram)])
        _write_drm_amd_device(
            self.drm_root, card_num=0, render_minor=128, pci_bus="0000:3d:00.0",
            vram_total=dgpu_vram, vram_used=dgpu_used, gtt_total=host_gtt, gtt_used=1 * GIB,
            product_name="AMD Radeon RX 7900 XTX",
        )
        with patch.object(web_api, "_rocm_cards", return_value={}):
            cards = web_api._drm_cards(self.drm_root)

        self.assertEqual(len(cards), 1)
        self.assertEqual(cards[0]["name"], "AMD Radeon RX 7900 XTX")
        self.assertEqual(cards[0]["mem_total"], dgpu_vram)
        self.assertEqual(cards[0]["mem_used"], dgpu_used)
        self.assertNotIn("integrated", cards[0])
        self.assertNotIn("vram_dedicated", cards[0])

    def test_single_apu_alone_with_and_without_kfd(self) -> None:
        apu_vram = 512 * MIB
        apu_vram_used = 100 * MIB
        apu_gtt = 96 * GIB
        apu_gtt_used = 250 * MIB
        _write_drm_amd_device(
            self.drm_root, card_num=0, render_minor=128, pci_bus="0000:49:00.0",
            vram_total=apu_vram, vram_used=apu_vram_used, gtt_total=apu_gtt, gtt_used=apu_gtt_used,
            product_name="AMD Radeon Graphics",
        )

        # Without KFD: small carve-out + large GTT + APU name indicator
        with patch.object(web_api, "_rocm_cards", return_value={}):
            no_kfd = web_api._drm_cards(self.drm_root)
        self.assertEqual(len(no_kfd), 1)
        self.assertEqual(no_kfd[0]["integrated"], 1)
        self.assertEqual(no_kfd[0]["vram_dedicated"], apu_vram)
        self.assertEqual(no_kfd[0]["mem_total"], apu_gtt)
        self.assertEqual(no_kfd[0]["mem_used"], apu_vram_used + apu_gtt_used)

        # With KFD present
        _write_kfd_node(self.kfd_nodes, 1, simd_count=80, drm_render_minor=128, mem_banks=[(1, apu_gtt)])
        with patch.object(web_api, "_rocm_cards", return_value={}):
            with_kfd = web_api._drm_cards(self.drm_root)
        self.assertEqual(len(with_kfd), 1)
        self.assertEqual(with_kfd[0]["integrated"], 1)
        self.assertEqual(with_kfd[0]["vram_dedicated"], apu_vram)
        self.assertEqual(with_kfd[0]["mem_total"], apu_gtt)
        self.assertEqual(with_kfd[0]["mem_used"], apu_vram_used + apu_gtt_used)

    def test_legacy_synthetic_drm_without_kfd_backwards_compatible(self) -> None:
        # No KFD tree, no Node ID, no GTT sysfs: preserves mocked ROCm PCI order and raw VRAM.
        _write_drm_amd_device(
            self.drm_root, card_num=0, render_minor=None, pci_bus="0000:08:00.0",
            vram_total=1 * GIB, vram_used=64 * MIB,
        )
        _write_drm_amd_device(
            self.drm_root, card_num=1, render_minor=None, pci_bus="0000:07:00.0",
            vram_total=24 * GIB, vram_used=128 * MIB,
        )
        mocked_rocm = {
            "0000:07:00.0": {"name": "Discrete-Legacy"},
            "0000:08:00.0": {"name": "APU-Legacy"},
        }
        with patch.object(web_api, "_rocm_cards", return_value=mocked_rocm):
            cards = web_api._drm_cards(self.drm_root)
        self.assertEqual([c["name"] for c in cards], ["Discrete-Legacy", "APU-Legacy"])
        self.assertEqual([c["mem_total"] for c in cards], [24 * GIB, 1 * GIB])
        self.assertNotIn("integrated", cards[0])
        self.assertNotIn("integrated", cards[1])

    @unittest.skipIf(dash is None, "textual/rich not installed in this interpreter")
    def test_dash_gpu_readings_parity_on_dual_amd_kfd(self) -> None:
        rocm_payload = self._build_dual_amd_kfd_fixture()
        fake_proc = subprocess.CompletedProcess(
            args=["rocm-smi"], returncode=0, stdout=json.dumps(rocm_payload), stderr=""
        )
        with patch.object(web_api.shutil, "which", return_value="/usr/bin/rocm-smi"), \
                patch.object(web_api.subprocess, "run", return_value=fake_proc):
            dash_cards = list(dash._gpu_readings(drm_root=self.drm_root))

        self.assertEqual(len(dash_cards), 2)
        self.assertEqual(dash_cards[0]["index"], 0)
        self.assertEqual(dash_cards[0]["name"], "AMD Radeon Graphics")
        self.assertEqual(dash_cards[0]["mem_total"], 176 * GIB)
        self.assertEqual(dash_cards[0]["integrated"], 1)
        self.assertEqual(dash_cards[0]["vram_dedicated"], 512 * MIB)

        self.assertEqual(dash_cards[1]["index"], 1)
        self.assertEqual(dash_cards[1]["name"], "AMD Radeon RX 7900 XTX")
        self.assertEqual(dash_cards[1]["mem_total"], 24 * GIB)
        self.assertNotIn("integrated", dash_cards[1])


if __name__ == "__main__":
    unittest.main()
