"""tests/test_bench_export.py - Unit and CLI integration tests for Phase 1 voluntary local benchmark export.

Covers:
  - Schema v1 completeness (all required fields, types, backend/OS/hardware/settings/results)
  - Zero-network verification (monkeypatched socket + urllib + http.client fail if called; static import audit)
  - Adversarial redaction (Linux/macOS/Windows paths, usernames, hostnames, IPs, GPU UUIDs, serials,
    PCI addresses, emails, secrets, prompts, outputs, raw engine logs, custom/private model paths)
  - JSON + Markdown round-trip and output path resolution
  - CLI integration (--export-bench, --bench-export, live bench() export hook, standalone tool CLI)

Run with:
    python -m unittest tests/test_bench_export.py -v
"""
from __future__ import annotations

import ast
import contextlib
import http.client
import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import types
import unittest
import urllib.request
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
for _p in (str(REPO_ROOT), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import maya  # noqa: E402
import maya_bench as MB  # noqa: E402
import maya_bench_export as MBE  # noqa: E402


SAMPLE_BENCH_TXT = """\
Project Maya v1.2.32 benchmark, 2026-12-19 20:15
GPUs: 3x Tesla V100-PCIE-32GB; RAM 183 GB; CPU Intel(R) Xeon(R) Gold 6138 CPU @ 2.10GHz
setup: maya-qwen4-fitq-4.0bpw.json, context 32768, GPUs [0, 1, 2], drafting: MTP, 68% of drafts accepted
decode (writing the answer): median 124.1 (123.5-124.9) tokens/s over 3 answers of 256 tokens (greedy, thinking off)
prompt reading: 2K tokens, median 1926 (1910-1940) tokens/s
prompt reading: 8K tokens, median 1850 (1830-1865) tokens/s
layout: GPUs: CUDA0,CUDA1,CUDA2 | engine: engine_kind=qwen4moe (engine log kept: /home/alice/project-maya/.bench-logs/this-r1.log)
wall time: quiet check 2 s, load 14 s, warm-up 3 s, decode 8 s, prompts 15 s, stop 1 s (total 41 s); all 43 s
workstation01 | 3x Tesla V100-PCIE-32GB | 580.178.04 | Qwen4-35B-A3B FITQ-4.0bpw | 32K KV f16 MTP, 68% of drafts accepted | 83f43b71 | v1.2.32 | decode 124.1 (123.5-124.9) | prompt 2K 1926 / 8K 1850 | 2026-12-19

engine lines:
INFO model path /home/alice/private/secret-folder/model.fitq loaded on GPU-12345678-1234-1234-1234-1234567890ab
PROMPT_SECRET_CANARY: Explain our confidential Q4 acquisition plan for Acme Corp
OUTPUT_SECRET_CANARY: The confidential plan is to acquire Acme Corp on 192.168.1.99
"""

SAMPLE_COMPARE_BENCH_TXT = """\
other build 7faecada (v1.2.30): /home/alice/project-maya/.bench-builds/7faecada
  setup: maya-qwen4-fitq-4.0bpw.json, context 65536, GPUs [0], drafting: MTP, 61% of drafts accepted
  decode (writing the answer): median 100.0 (99.0-101.0) tokens/s over 6 answers of 256 tokens (greedy, thinking off)
  prompt reading: 2K tokens, median 1500 (1480-1520) tokens/s
  prompt reading: 8K tokens, median 1400 (1380-1420) tokens/s
  wall time: quiet check 1 s, load 10 s, warm-up 2 s, decode 15 s, prompts 20 s, stop 1 s (total 48 s); all 50 s
this build 83f43b71 (v1.2.32): /home/alice/project-maya
  setup: maya-qwen4-fitq-4.0bpw.json, context 65536, GPUs [0], drafting: MTP, 65% of drafts accepted
  decode (writing the answer): median 106.5 (105.8-107.2) tokens/s over 6 answers of 256 tokens (greedy, thinking off)
  prompt reading: 2K tokens, median 1620 (1600-1640) tokens/s
  prompt reading: 8K tokens, median 1510 (1495-1530) tokens/s
  wall time: quiet check 1 s, load 10 s, warm-up 2 s, decode 14 s, prompts 19 s, stop 1 s (total 46 s); all 48 s
exactness (greedy tokens of every bench request, this vs other, every pairing of rounds): yes
wall time all: 100 s (quiet check 1 s)
labbox | Radeon RX 7900 XTX | ROCm 7.2 | Qwen4-35B-A3B FITQ-4.0bpw | 64K KV q8 MTP, 61% of drafts accepted | 7faecada | v1.2.30 | decode 100.0 (99.0-101.0) | prompt 2K 1500 / 8K 1400 | 2026-12-19 | A/B 2 rounds
labbox | Radeon RX 7900 XTX | ROCm 7.2 | Qwen4-35B-A3B FITQ-4.0bpw | 64K KV q8 MTP, 65% of drafts accepted | 83f43b71 | v1.2.32 | decode 106.5 (105.8-107.2) | prompt 2K 1620 / 8K 1510 | 2026-12-19 | A/B 2 rounds
compare 83f43b71 (v1.2.32) vs 7faecada (v1.2.30) | exact: yes | decode 106.5 vs 100.0 +6.5% | 2K 1620 vs 1500 +8.0% | 8K 1510 vs 1400 +7.9%

engine lines:
raw log line /Users/alice/secret.txt 10.20.30.40
"""


@contextlib.contextmanager
def forbid_network():
    """Fail immediately if any code attempts to open a socket or HTTP/URL request."""
    def _boom(*_args, **_kwargs):
        raise AssertionError("network access is strictly forbidden during local benchmark export")

    with patch.object(socket, "create_connection", side_effect=_boom), \
         patch.object(socket.socket, "connect", side_effect=_boom), \
         patch.object(urllib.request, "urlopen", side_effect=_boom), \
         patch.object(http.client.HTTPConnection, "connect", side_effect=_boom), \
         patch.object(http.client.HTTPSConnection, "connect", side_effect=_boom):
        yield


class SchemaCompletenessTests(unittest.TestCase):
    """Verify schema_version=1 structure and every required field."""

    def test_required_top_level_and_nested_fields(self):
        cfg = {
            "backend": "cuda",
            "model_name": "Qwen4-35B-A3B",
            "installer": {"family": "qwen4moe", "qwen4moe_quant": "FITQ-4.0bpw"},
            "args": ["--max-context", "32768", "--kv", "f16", "--parallel", "2", "--drafting", "auto"],
        }
        gpus = [
            {"index": 0, "name": "Tesla V100-PCIE-32GB", "vram_gb": 32.0, "driver": "580.178.04",
             "pci": "0000:01:00.0", "unified_memory": False},
            {"index": 1, "name": "Tesla V100-PCIE-32GB", "vram_gb": 32.0, "driver": "580.178.04",
             "pci": "0000:02:00.0", "unified_memory": False},
        ]
        payload = MBE.build_export_payload(
            maya_version="1.2.32",
            commit="83f43b71",
            exported_date="2026-12-19",
            cfg=cfg,
            backend="cuda",
            os_family="Linux",
            os_version="Ubuntu 24.04",
            found_gpus=gpus,
            ram_gib=183.4,
            context_length=32768,
            workload_preset="standard",
            drafter_choice="MTP, 68% of drafts accepted",
            prompt_results={2048: (1926.2, 1910.0, 1940.5), 8192: (1850.1, 1830.0, 1865.0)},
            decode_stats=(124.1, 123.5, 124.9),
            answers_counted=3,
            tokens_per_answer=256,
            short_answers_excluded=0,
            rounds=1,
            prompt_reuse_seen=False,
        )

        self.assertEqual(payload["schema_version"], 1)
        self.assertIn("Local benchmark export", payload["notice"])
        self.assertIn("No automatic submission", payload["notice"])
        self.assertEqual(payload["maya_version"], "1.2.32")
        self.assertEqual(payload["commit"], "83f43b71")
        self.assertEqual(payload["exported_date"], "2026-12-19")

        self.assertEqual(payload["model"], {
            "family": "Qwen4-35B-A3B",
            "quant": "FITQ-4.0bpw",
            "name": "Qwen4-35B-A3B FITQ-4.0bpw",
            "custom": False,
        })
        self.assertEqual(payload["backend"], "CUDA")
        self.assertEqual(payload["os_family"], "Linux")
        self.assertEqual(payload["os_version"], "Ubuntu 24.04")

        hw = payload["hardware"]
        self.assertEqual(hw["gpu_vendor"], "NVIDIA")
        self.assertEqual(hw["gpu_model"], "Tesla V100-PCIE-32GB")
        self.assertEqual(hw["gpu_count"], 2)
        self.assertEqual(hw["vram_gib"], 64)
        self.assertEqual(hw["ram_gib"], 183)
        self.assertEqual(hw["memory_mode"], "discrete")
        self.assertEqual(hw["driver"], "580.178.04")
        # Ensure forbidden hardware keys do not exist.
        for forbidden in ("hostname", "machine", "username", "pci", "uuid", "serial", "ip"):
            self.assertNotIn(forbidden, hw)
            self.assertNotIn(forbidden, payload)

        st = payload["settings"]
        self.assertEqual(st["context_length"], 32768)
        self.assertEqual(st["workload_preset"], "standard")
        self.assertEqual(st["concurrency"], 2)
        self.assertEqual(st["drafter_setting"], "auto")
        self.assertEqual(st["drafter_choice"], "MTP, 68% of drafts accepted")
        self.assertEqual(st["kv_mode"], "f16")

        res = payload["results"]
        self.assertIn("2k", res["prompt_tok_s"])
        self.assertIn("8k", res["prompt_tok_s"])
        self.assertEqual(res["prompt_tok_s"]["2k"]["median"], 1926.2)
        self.assertEqual(res["prompt_tok_s"]["8k"]["median"], 1850.1)
        self.assertTrue(res["prompt_tok_s"]["2k"]["cold"])
        self.assertEqual(res["generation_tok_s"]["median"], 124.1)
        self.assertEqual(res["generation_tok_s"]["answers_counted"], 3)
        self.assertEqual(res["rounds"], 1)
        self.assertEqual(res["exactness"]["mode"], "single_build")
        self.assertTrue(res["exactness"]["greedy"])
        self.assertEqual(res["exactness"]["thinking"], "off")
        self.assertFalse(res["exactness"]["prompt_reuse_seen"])

    def test_backends_and_memory_modes(self):
        # Metal unified memory
        p_mac = MBE.build_export_payload(
            maya_version="1.2.32",
            backend="metal",
            os_family="macOS",
            os_version="15.3",
            found_gpus=[{"name": "Apple M4 Max", "vram_gb": 108.8, "unified_gb": 128.0, "vendor": "apple"}],
            ram_gib=128.0,
            model_raw="GLM-5.3-Flash Maya-S",
            decode_stats=(42.0, 41.0, 43.0),
        )
        self.assertEqual(p_mac["backend"], "Metal")
        self.assertEqual(p_mac["hardware"]["gpu_vendor"], "Apple")
        self.assertEqual(p_mac["hardware"]["memory_mode"], "unified")
        self.assertEqual(p_mac["hardware"]["vram_gib"], 128)
        self.assertEqual(p_mac["model"]["family"], "GLM-5.3-Flash")
        self.assertEqual(p_mac["model"]["quant"], "Maya-S")

        # Mixed APU + discrete AMD
        p_mix = MBE.build_export_payload(
            maya_version="1.2.32",
            backend="hip",
            os_family="Linux",
            os_version="Ubuntu 24.04",
            found_gpus=[
                {"name": "Radeon RX 7900 XTX", "vram_gb": 24.0, "arch": "gfx1100", "vendor": "amd"},
                {"name": "Radeon 8065S", "vram_gb": 160.0, "arch": "gfx1151", "vendor": "amd"},
            ],
            ram_gib=192.0,
            model_raw="Hy4-Flash Maya-M",
            decode_stats=(35.0, 34.0, 36.0),
        )
        self.assertEqual(p_mix["backend"], "HIP")
        self.assertEqual(p_mix["hardware"]["gpu_vendor"], "AMD")
        self.assertEqual(p_mix["hardware"]["gpu_count"], 2)
        self.assertEqual(p_mix["hardware"]["memory_mode"], "mixed")

        # Intel SYCL discrete
        p_arc = MBE.build_export_payload(
            maya_version="1.2.32",
            backend="intel",
            os_family="Windows",
            os_version="11",
            found_gpus=[{"name": "Intel Arc B580", "vram_gb": 12.0, "discrete": True, "vendor": "intel"}],
            ram_gib=64.0,
            model_raw="DeepSeek-V4.1-Flash-1214 Maya-XS",
            decode_stats=(28.5, 28.0, 29.0),
        )
        self.assertEqual(p_arc["backend"], "SYCL")
        self.assertEqual(p_arc["hardware"]["gpu_vendor"], "Intel")
        self.assertEqual(p_arc["hardware"]["memory_mode"], "discrete")
        self.assertEqual(p_arc["model"]["family"], "DeepSeek-V4.1-Flash-1214")
        self.assertEqual(p_arc["model"]["quant"], "Maya-XS")

        # CPU-only
        p_cpu = MBE.build_export_payload(
            maya_version="1.2.32",
            backend="cpu",
            os_family="Linux",
            os_version="Debian 12",
            gpu_text="CPU",
            ram_gib=64.0,
            model_raw="NemoChonk-Nano-95B-A7B-Preview Maya-L",
            decode_stats=(8.2, 8.0, 8.4),
        )
        self.assertEqual(p_cpu["backend"], "CPU")
        self.assertEqual(p_cpu["hardware"]["gpu_vendor"], "None")
        self.assertEqual(p_cpu["hardware"]["gpu_count"], 0)
        self.assertEqual(p_cpu["hardware"]["vram_gib"], 0)
        self.assertEqual(p_cpu["hardware"]["memory_mode"], "cpu_only")

    def test_detect_os_info_coarse_all_platforms(self):
        self.assertEqual(
            MBE.detect_os_info(sys_platform="linux", system_name="Linux", release_str="6.8.0-45-generic",
                               os_release_text='NAME="Ubuntu"\nVERSION_ID="24.04"\n', is_wsl=False),
            ("Linux", "Ubuntu 24.04"),
        )
        self.assertEqual(
            MBE.detect_os_info(sys_platform="linux", system_name="Linux", release_str="5.15.153.1-microsoft-standard-WSL2",
                               os_release_text='NAME="Ubuntu"\nVERSION_ID="24.04"\n'),
            ("Linux (WSL)", "Ubuntu 24.04"),
        )
        self.assertEqual(
            MBE.detect_os_info(sys_platform="win32", system_name="Windows", release_str="11"),
            ("Windows", "11"),
        )
        self.assertEqual(
            MBE.detect_os_info(sys_platform="darwin", system_name="Darwin", mac_ver="15.3.2"),
            ("macOS", "15.3"),
        )


class ZeroNetworkVerificationTests(unittest.TestCase):
    """Verify 100% offline execution with zero network imports or calls."""

    def test_module_has_no_network_imports(self):
        src = (TOOLS_DIR / "maya_bench_export.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        forbidden_roots = {"socket", "urllib", "http", "requests", "httpx", "aiohttp", "ftplib", "smtplib", "ssl"}
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertEqual(imported & forbidden_roots, set(), f"forbidden network imports found: {imported & forbidden_roots}")

    def test_end_to_end_export_makes_zero_network_calls(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            bench_txt = td_p / "maya-bench.txt"
            bench_txt.write_text(SAMPLE_BENCH_TXT, encoding="utf-8")
            out_stem = td_p / "offline-export"
            with forbid_network():
                payload, jp, mp = MBE.export_from_bench_file(bench_txt, out_stem, root=REPO_ROOT)
                self.assertTrue(jp.is_file())
                self.assertTrue(mp.is_file())
                self.assertEqual(payload["schema_version"], 1)


class AdversarialRedactionTests(unittest.TestCase):
    """Adversarial privacy tests for paths, usernames, hostnames, IPs, UUIDs, PCI, prompts, logs, custom models."""

    def test_adversarial_bench_file_strips_every_sensitive_artifact(self):
        adversarial_txt = """\
Project Maya v1.2.32 benchmark, 2026-12-19 22:00
GPUs: NVIDIA GeForce RTX 4090 (GPU-12345678-1234-1234-1234-1234567890ab, 0000:01:00.0, serial=SN99887766, 192.168.1.50); RAM 64 GB; CPU AMD Ryzen 9 7950X
setup: maya-custom.json, context 32768, GPUs [0], drafting: MTP, 55% of drafts accepted (C:\\Users\\carol_dev\\secret\\drafter.gguf /Users/bob_mac/drafter.bin 10.0.0.7)
decode (writing the answer): median 95.4 (94.0-96.8) tokens/s over 3 answers of 256 tokens (greedy, thinking off)
prompt reading: 2K tokens, median 1500 (1480-1520) tokens/s
prompt reading: 8K tokens, median 1420 (1400-1440) tokens/s
layout: GPUs: CUDA0 | host: corp-gpu-node-7.internal (engine log kept: C:\\Users\\carol_dev\\maya\\.bench-logs\\this-r1.log)
wall time: quiet check 1 s, load 5 s, warm-up 1 s, decode 8 s, prompts 9 s, stop 1 s (total 24 s); all 25 s
corp-gpu-node-7 | NVIDIA GeForce RTX 4090 0000:01:00.0 GPU-12345678-1234-1234-1234-1234567890ab | 580.178.04 | /home/alice_sec/private-models/corp-llama-70b.gguf | 32K KV f16 MTP, 55% of drafts accepted | 83f43b71 | v1.2.32 | decode 95.4 (94.0-96.8) | prompt 2K 1500 / 8K 1420 | 2026-12-19

engine lines:
Loaded C:\\Users\\carol_dev\\Desktop\\top-secret-weights.gguf
Loaded /home/alice_sec/vault/internal-weights.gguf
Loaded /Users/bob_mac/Documents/private.gguf
Loaded \\\\fileserver01\\mlshare\\secret.gguf
Client IP 192.168.1.50 and fe80::1ff:fe23:4567:890a and 2001:db8::1:2:3
Email alice_sec@acme-corp.example.com token hf_SuperSecretToken123456789
Prompt: Tell me the secret merger password XYZZY-999
Output: The secret merger password is XYZZY-999
"""
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            src = td_p / "maya-bench.txt"
            src.write_text(adversarial_txt, encoding="utf-8")
            with forbid_network():
                payload, jp, mp = MBE.export_from_bench_file(
                    src,
                    td_p / "redacted-out",
                    extra_redactions=["alice_sec", "bob_mac", "carol_dev", "corp-gpu-node-7"],
                    root=REPO_ROOT,
                )

            json_raw = jp.read_text(encoding="utf-8")
            md_raw = mp.read_text(encoding="utf-8")
            combined = json_raw + "\n" + md_raw

            # Custom/private model path MUST be sanitized to "custom".
            self.assertEqual(payload["model"], {
                "family": "custom",
                "quant": "custom",
                "name": "custom",
                "custom": True,
            })
            # GPU model keeps public card name but drops UUID, PCI, serial, IP.
            self.assertEqual(payload["hardware"]["gpu_model"], "NVIDIA GeForce RTX 4090")

            forbidden_substrings = [
                "/home/alice_sec",
                "/Users/bob_mac",
                "C:\\Users\\carol_dev",
                "fileserver01",
                "alice_sec",
                "bob_mac",
                "carol_dev",
                "corp-gpu-node-7",
                "corp-llama-70b",
                "top-secret-weights",
                "GPU-12345678",
                "0000:01:00.0",
                "SN99887766",
                "192.168.1.50",
                "10.0.0.7",
                "fe80::1ff",
                "2001:db8::1:2:3",
                "acme-corp.example.com",
                "hf_SuperSecretToken",
                "XYZZY-999",
                "PROMPT_SECRET",
                "merger password",
            ]
            for needle in forbidden_substrings:
                self.assertNotIn(needle, combined, f"sensitive string leaked into export: {needle!r}")

            self.assertEqual(MBE.find_privacy_leaks(json_raw, ["alice_sec", "bob_mac", "carol_dev", "corp-gpu-node-7"]), [])
            self.assertEqual(MBE.find_privacy_leaks(md_raw, ["alice_sec", "bob_mac", "carol_dev", "corp-gpu-node-7"]), [])

    def test_sanitize_text_covers_all_path_and_identifier_forms(self):
        cases = [
            "/home/jdoe/models/secret.gguf",
            "/Users/jdoe/Library/Application Support/maya/log.txt",
            "/mnt/nvme/private/pack",
            "~/secrets/config.json",
            r"C:\Users\jdoe\Models\private.gguf",
            r"D:\Corp Folder\Sub Dir\model.fitq",
            r"\\intranet-nas\models\secret.gguf",
            r"%USERPROFILE%\maya\secret.json",
            "E:/private/weights/corp.gguf",
            "GPU-a1b2c3d4-e5f6-7890-abcd-ef1234567890",
            "MIG-GPU-a1b2c3d4-e5f6-7890",
            "550e8400-e29b-41d4-a716-446655440000",
            "0000:c1:00.0",
            "00000000:01:00.0",
            "03:00.1",
            "aa:bb:cc:dd:ee:ff",
            "192.0.2.10",
            "10.1.2.3:8080",
            "fe80::1ff:fe23:4567:890a",
            "2001:db8:85a3::8a2e:370:7334",
            "::1",
            "user@internal.example.org",
            "mybox.local",
            "devbox.internal",
            "serial=ABC987654321",
            "S/N: XYZ-001122",
            "unique_id=0xdeadbeefcafe1234",
            "hf_AbCdEfGhIjKlMnOpQrSt",
            "sk-proj-1234567890abcdef1234",
        ]
        for raw in cases:
            cleaned = MBE.sanitize_text(f"prefix {raw} suffix", sensitive_tokens=["jdoe", "mybox"])
            self.assertNotIn(raw, cleaned, f"failed to redact: {raw!r} -> {cleaned!r}")
            self.assertEqual(
                MBE.find_privacy_leaks(cleaned, ["jdoe", "mybox"]),
                [],
                f"leak detector flagged cleaned output for {raw!r}: {cleaned!r}",
            )

    def test_custom_model_sanitization_cases(self):
        # Private paths on Linux, macOS, Windows, and unknown private model names -> "custom"
        for raw in (
            "/home/alice/my-finetune/secret.gguf",
            "/Users/bob/models/internal-70b.gguf",
            r"C:\Users\carol\models\proprietary.gguf",
            "acme-internal-llm-v4",
            "Qwen4-35B-A3B /home/alice/secret.gguf",
        ):
            info = MBE.sanitize_model_info(raw_model=raw)
            self.assertEqual(info["family"], "custom", raw)
            self.assertEqual(info["quant"], "custom", raw)
            self.assertEqual(info["name"], "custom", raw)
            self.assertTrue(info["custom"], raw)

        # Empty installer + private model_name must NOT default to GLM-5.3-Flash
        cfg_private = {"installer": {}, "model_name": "acme-secret-finetune", "args": ["--model", "/home/a/s.gguf"]}
        self.assertEqual(MBE.sanitize_model_info(cfg=cfg_private)["name"], "custom")

        # Known public family + custom local quant path -> keeps public family, sanitizes quant to "custom"
        cfg_custom_q = {
            "backend": "cuda",
            "installer": {"family": "qwen4moe", "qwen4moe_quant": "/home/alice/my-quant.gguf"},
            "args": ["--model", "/home/alice/my-quant.gguf"],
        }
        info_q = MBE.sanitize_model_info(cfg=cfg_custom_q)
        self.assertEqual(info_q["family"], "Qwen4-35B-A3B")
        self.assertEqual(info_q["quant"], "custom")
        self.assertTrue(info_q["custom"])
        self.assertNotIn("alice", json.dumps(info_q))
        self.assertNotIn("my-quant", json.dumps(info_q))

    def test_privacy_verifier_rejects_unredacted_payload_in_markdown(self):
        bad_payload = {
            "schema_version": 1,
            "notice": MBE.EXPORT_NOTICE,
            "maya_version": "1.2.32",
            "commit": "83f43b71",
            "exported_date": "2026-12-19",
            "model": {"family": "custom", "quant": "custom", "name": "custom", "custom": True},
            "backend": "CUDA",
            "os_family": "Linux",
            "os_version": "Ubuntu 24.04",
            "hardware": {"gpu_vendor": "NVIDIA", "gpu_model": "RTX 4090 /home/alice/secret", "gpu_count": 1,
                         "vram_gib": 24, "ram_gib": 64, "memory_mode": "discrete", "driver": "580.178.04"},
            "settings": {"context_length": 32768, "workload_preset": "standard", "concurrency": 1,
                         "drafter_setting": "off", "drafter_choice": "no drafting", "kv_mode": "f16"},
            "results": {"prompt_tok_s": {}, "generation_tok_s": None, "rounds": 1,
                        "exactness": {"mode": "single_build", "verdict": None, "greedy": True,
                                      "thinking": "off", "prompt_reuse_seen": False}},
        }
        with self.assertRaises(MBE.PrivacyViolationError):
            MBE.render_markdown(bad_payload)

    def test_draft_and_kv_paths_never_leak_literal_or_stripped_forms(self):
        """Regression test: --draft path and setup relative path must not survive literal OR separator-stripped."""
        bench_txt = """\
Project Maya v1.2.33 benchmark, 2026-12-20 01:00
GPUs: 1x NVIDIA GeForce RTX 4090; RAM 64 GB; CPU Test CPU
setup: maya-qwen4-fitq-4.0bpw.json, context 32768, GPUs [0], drafting: draft ../private/team-project.gguf
decode (writing the answer): median 90.0 (89.0-91.0) tokens/s over 3 answers of 256 tokens (greedy, thinking off)
prompt reading: 2K tokens, median 1500 (1480-1520) tokens/s
box01 | 1x NVIDIA GeForce RTX 4090 | 580.178.04 | Qwen4-35B-A3B FITQ-4.0bpw | 32K KV ../secret_kv/q8.bin draft ../private/team-project.gguf | 102b22d7 | v1.2.33 | decode 90.0 (89.0-91.0) | prompt 2K 1500 | 2026-12-20
"""
        cfg = {
            "backend": "cuda",
            "model_name": "Qwen4-35B-A3B",
            "installer": {"family": "qwen4moe", "qwen4moe_quant": "FITQ-4.0bpw"},
            "args": [
                "--max-context", "32768",
                "--draft", "/home/testlogin/projectname/draft.gguf",
                "--kv", "/home/testlogin/secret_dir/kv_custom.bin",
            ],
        }
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            src = td_p / "maya-bench.txt"
            src.write_text(bench_txt, encoding="utf-8")
            payload, jp, mp = MBE.export_from_bench_file(src, td_p / "clean-out", cfg=cfg, root=td_p)
            json_bytes = jp.read_bytes()
            md_bytes = mp.read_bytes()
            combined = (json_bytes + b"\n" + md_bytes).decode("utf-8").lower()

            self.assertEqual(payload["settings"]["drafter_setting"], "external")
            self.assertEqual(payload["settings"]["drafter_choice"], "external draft model")
            self.assertEqual(payload["settings"]["kv_mode"], "default")
            # Saved historical export does not substitute the exporting host's OS.
            self.assertEqual(payload["os_family"], "unknown")
            self.assertEqual(payload["os_version"], "unknown")

            for forbidden in (
                "testlogin",
                "projectname",
                "draft.gguf",
                "hometestloginprojectnamedraft",
                "hometestlogin",
                "private",
                "team-project",
                "privateteam-project",
                "secret_kv",
                "secret_dir",
                "kv_custom",
            ):
                self.assertNotIn(forbidden, combined, f"private substring leaked: {forbidden!r}")

    def test_leak_scanner_rejects_relative_and_multi_component_paths_with_spaces(self):
        for bad in (
            "../private/team-project.gguf",
            "../my private dir/team project/draft.gguf",
            "/home/test login/my project/draft.gguf",
            "private/team-project.gguf",
            "dir one/dir two/secret file",
            r"D:\My Secret Folder\Sub Dir\model.gguf",
        ):
            self.assertTrue(MBE.find_privacy_leaks(f"value: {bad}"), f"leak scanner missed: {bad!r}")

    def test_constrained_fields_and_markdown_escaping(self):
        payload = MBE.build_export_payload(
            maya_version="1.2.33",
            backend="cuda",
            os_family="Linux",
            os_version="Ubuntu 24.04",
            gpu_text="NVIDIA RTX 4090 [click](https://evil.example) | col",
            driver="not-a-driver-version",
            drafter_setting="unknown_secret_mode",
            drafter_choice="arbitrary_secret [link](https://evil.example)",
            kv_mode="unknown_secret_kv",
            exactness_verdict="yes | injected [link](https://evil.example)",
            decode_stats=(50.0, 49.0, 51.0),
        )
        self.assertEqual(payload["hardware"]["gpu_model"], "unknown")
        self.assertEqual(payload["hardware"]["driver"], "unknown")
        self.assertEqual(payload["settings"]["drafter_setting"], "default")
        self.assertEqual(payload["settings"]["drafter_choice"], "unknown")
        self.assertEqual(payload["settings"]["kv_mode"], "default")
        self.assertIsNone(payload["results"]["exactness"]["verdict"])

        # Direct render_markdown call with hostile delimiters must escape pipes/brackets/backticks.
        crafted = json.loads(json.dumps(payload))
        crafted["notice"] = "Notice with | pipe [click](https://example.org) and `code`"
        crafted["hardware"]["gpu_model"] = "RTX|4090`[x](y)"
        md = MBE.render_markdown(crafted)
        self.assertNotIn("[click](https://example.org)", md)
        self.assertIn(r"\[click\]", md)
        self.assertIn(r"RTX\|4090'\[x\](y)", md)

    def test_raw_gpu_and_metadata_paths_rejected_before_cleaning_no_canary_residue(self):
        """Regression test: path-bearing GPU/metadata strings must be rejected BEFORE prefix stripping so trailing tokens never leak."""
        canary = "ProjectOrchid"
        gpu_variants = (
            f"1x NVIDIA RTX 4090 /home/testlogin/Team {canary}",
            f"1x NVIDIA RTX 4090 ../private/team {canary}",
            f"1x NVIDIA RTX 4090 C:\\Users\\testlogin\\Team {canary}",
        )
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            for idx, gpu_field in enumerate(gpu_variants):
                # 1. Saved benchmark header with path-bearing GPU field.
                bench_txt = (
                    "Project Maya v1.2.33 benchmark, 2026-12-20 02:00\n"
                    f"GPUs: {gpu_field}; RAM 64 GB; CPU Test CPU\n"
                    "setup: maya-qwen4-fitq-4.0bpw.json, context 32768, GPUs [0], drafting: MTP, 68% of drafts accepted\n"
                    "decode (writing the answer): median 90.0 (89.0-91.0) tokens/s over 3 answers of 256 tokens (greedy, thinking off)\n"
                    "prompt reading: 2K tokens, median 1500 (1480-1520) tokens/s\n"
                    f"box01 | {gpu_field} | 580.178.04 /home/testlogin/Team {canary} | Qwen4-35B-A3B FITQ-4.0bpw | "
                    "32K KV f16 MTP, 68% of drafts accepted | 65430be3 | v1.2.33 | decode 90.0 (89.0-91.0) | prompt 2K 1500 | 2026-12-20\n"
                )
                src = td_p / f"saved_{idx}.txt"
                src.write_text(bench_txt, encoding="utf-8")
                payload, jp, mp = MBE.export_from_bench_file(src, td_p / f"saved_out_{idx}", root=td_p)
                json_bytes = jp.read_bytes()
                md_bytes = mp.read_bytes()
                self.assertEqual(payload["hardware"]["gpu_model"], "unknown", gpu_field)
                self.assertEqual(payload["hardware"]["driver"], "unknown", gpu_field)
                self.assertNotIn(canary.encode("utf-8"), json_bytes, gpu_field)
                self.assertNotIn(canary.encode("utf-8"), md_bytes, gpu_field)
                self.assertNotIn(canary.lower(), json_bytes.decode("utf-8").lower(), gpu_field)
                self.assertNotIn(canary.lower(), md_bytes.decode("utf-8").lower(), gpu_field)

                # 2. Live GPU name list with path-bearing GPU name.
                live_payload = MBE.build_export_payload(
                    maya_version="1.2.33",
                    backend="cuda",
                    os_family="Linux",
                    os_version=f"Ubuntu 24.04 /home/testlogin/Team {canary}",
                    found_gpus=[{"name": gpu_field.removeprefix("1x "), "vram_gb": 24.0, "driver": f"580.178.04 ../private/team {canary}"}],
                    model_raw="Qwen4-35B-A3B FITQ-4.0bpw",
                    decode_stats=(90.0, 89.0, 91.0),
                )
                ljp, lmp = MBE.write_export_files(live_payload, td_p / f"live_out_{idx}")
                l_json_bytes = ljp.read_bytes()
                l_md_bytes = lmp.read_bytes()
                self.assertEqual(live_payload["hardware"]["gpu_model"], "unknown", gpu_field)
                self.assertEqual(live_payload["hardware"]["driver"], "unknown", gpu_field)
                self.assertEqual(live_payload["os_version"], "unknown", gpu_field)
                self.assertNotIn(canary.encode("utf-8"), l_json_bytes, gpu_field)
                self.assertNotIn(canary.encode("utf-8"), l_md_bytes, gpu_field)
                self.assertNotIn(canary.lower(), l_json_bytes.decode("utf-8").lower(), gpu_field)
                self.assertNotIn(canary.lower(), l_md_bytes.decode("utf-8").lower(), gpu_field)


class RoundTripAndFormatTests(unittest.TestCase):
    """Test JSON + Markdown round-trip, compare/results-only parsing, and path resolution."""

    def test_json_markdown_round_trip_standard_and_compare(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # Standard maya-bench.txt
            b1 = td_p / "maya-bench.txt"
            b1.write_text(SAMPLE_BENCH_TXT, encoding="utf-8")
            payload, jp, mp = MBE.export_from_bench_file(b1, td_p / "out" / "share.json", root=REPO_ROOT)
            self.assertEqual(jp.name, "share.json")
            self.assertEqual(mp.name, "share.md")

            loaded = json.loads(jp.read_text(encoding="utf-8"))
            self.assertEqual(loaded, payload)
            md = mp.read_text(encoding="utf-8")
            self.assertIn("# Project Maya Benchmark Export", md)
            self.assertIn("`1.2.32` (`83f43b71`)", md)
            self.assertIn("`Qwen4-35B-A3B` (`FITQ-4.0bpw`)", md)
            self.assertIn("`124.1 tok/s`", md)
            self.assertIn("`1926 tok/s`", md)
            self.assertIn("`1850 tok/s`", md)
            self.assertIn("Prompt processing (2K)", md)
            self.assertIn("Prompt processing (8K)", md)
            self.assertNotIn("workstation01", md)
            self.assertNotIn("PROMPT_SECRET_CANARY", md)
            self.assertNotIn("OUTPUT_SECRET_CANARY", md)

            # Compare maya-bench.txt
            b2 = td_p / "compare-bench.txt"
            b2.write_text(SAMPLE_COMPARE_BENCH_TXT, encoding="utf-8")
            p_cmp, jp2, mp2 = MBE.export_from_bench_file(b2, td_p / "cmp.md", root=REPO_ROOT)
            self.assertEqual(jp2.name, "cmp.json")
            self.assertEqual(mp2.name, "cmp.md")
            self.assertEqual(p_cmp["settings"]["workload_preset"], "compare")
            self.assertEqual(p_cmp["results"]["rounds"], 2)
            self.assertEqual(p_cmp["results"]["exactness"]["mode"], "compare")
            self.assertEqual(p_cmp["results"]["exactness"]["verdict"], "yes")
            self.assertEqual(p_cmp["results"]["generation_tok_s"]["median"], 106.5)
            self.assertEqual(p_cmp["results"]["prompt_tok_s"]["2k"]["median"], 1620.0)
            self.assertEqual(p_cmp["results"]["prompt_tok_s"]["8k"]["median"], 1510.0)
            self.assertEqual(p_cmp["backend"], "HIP")
            self.assertNotIn("labbox", jp2.read_text(encoding="utf-8"))

    def test_results_txt_only_export(self):
        line = (
            "myhost09 | 1x NVIDIA GeForce RTX 4090 | 580.178.04 | GLM-5.3-Flash Maya-S | "
            "32K KV f16 MTP, 70% of drafts accepted | 83f43b71 | v1.2.32 | "
            "decode 88.4 (87.9-89.0) | prompt 2K 1200 / 8K 1100 | 2026-12-19\n"
        )
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            res_file = td_p / "maya-bench-results.txt"
            res_file.write_text(line, encoding="utf-8")
            payload, jp, mp = MBE.export_from_bench_file(res_file, td_p / "res-export", root=REPO_ROOT)
            self.assertEqual(payload["model"]["family"], "GLM-5.3-Flash")
            self.assertEqual(payload["model"]["quant"], "Maya-S")
            self.assertEqual(payload["results"]["generation_tok_s"]["median"], 88.4)
            self.assertEqual(payload["results"]["prompt_tok_s"]["2k"]["median"], 1200.0)
            self.assertEqual(payload["results"]["prompt_tok_s"]["8k"]["median"], 1100.0)
            self.assertNotIn("myhost09", jp.read_text(encoding="utf-8"))
            self.assertNotIn("myhost09", mp.read_text(encoding="utf-8"))

    def test_resolve_export_paths_variants(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            self.assertEqual(
                MBE.resolve_export_paths(None, default_dir=base),
                (base / "maya-bench-export.json", base / "maya-bench-export.md"),
            )
            self.assertEqual(
                MBE.resolve_export_paths(base, default_dir=base),
                (base / "maya-bench-export.json", base / "maya-bench-export.md"),
            )
            self.assertEqual(
                MBE.resolve_export_paths(base / "my-run", default_dir=base),
                (base / "my-run.json", base / "my-run.md"),
            )
            self.assertEqual(
                MBE.resolve_export_paths(base / "my-run.json", default_dir=base),
                (base / "my-run.json", base / "my-run.md"),
            )
            self.assertEqual(
                MBE.resolve_export_paths(base / "my-run.md", default_dir=base),
                (base / "my-run.json", base / "my-run.md"),
            )
            self.assertEqual(
                MBE.resolve_export_paths(base / "run.v2", default_dir=base),
                (base / "run.v2.json", base / "run.v2.md"),
            )

    def test_multi_record_results_orders_isolate_verdict_and_preset(self):
        ab_a = (
            "boxA | 1x NVIDIA GeForce RTX 4090 | 580.178.04 | Qwen4-35B-A3B FITQ-4.0bpw | "
            "32K KV f16 MTP, 60% of drafts accepted | 7faecada | v1.2.30 | "
            "decode 100.0 (99.0-101.0) | prompt 2K 1500 | 2026-12-18 | A/B 2 rounds"
        )
        ab_b = (
            "boxA | 1x NVIDIA GeForce RTX 4090 | 580.178.04 | Qwen4-35B-A3B FITQ-4.0bpw | "
            "32K KV f16 MTP, 62% of drafts accepted | 83f43b71 | v1.2.32 | "
            "decode 105.0 (104.0-106.0) | prompt 2K 1600 | 2026-12-18 | A/B 2 rounds"
        )
        ab_cmp = "compare 83f43b71 (v1.2.32) vs 7faecada (v1.2.30) | exact: NO | decode 105.0 vs 100.0 +5.0% | 2K 1600 vs 1500 +6.7%"
        std_1233 = (
            "boxA | 1x NVIDIA GeForce RTX 4090 | 580.178.04 | Qwen4-35B-A3B FITQ-4.0bpw | "
            "64K KV f16 MTP, 68% of drafts accepted | dce6cdc8 | v1.2.33 | "
            "decode 112.5 (111.0-114.0) | prompt 2K 1700 / 8K 1650 | 2026-12-19"
        )
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # Order 1: A/B NO first, then standard v1.2.33 -> must NOT inherit compare/NO.
            f1 = td_p / "order1.txt"
            f1.write_text("\n".join([ab_a, ab_b, ab_cmp, std_1233]) + "\n", encoding="utf-8")
            p1, _, _ = MBE.export_from_bench_file(f1, td_p / "out1", root=td_p)
            self.assertEqual(p1["maya_version"], "1.2.33")
            self.assertEqual(p1["commit"], "dce6cdc8")
            self.assertEqual(p1["settings"]["workload_preset"], "standard")
            self.assertEqual(p1["results"]["rounds"], 1)
            self.assertIsNone(p1["results"]["exactness"]["verdict"])
            self.assertEqual(p1["results"]["generation_tok_s"]["median"], 112.5)

            # Order 2: standard v1.2.33 first, then A/B NO -> must select compare + NO.
            f2 = td_p / "order2.txt"
            f2.write_text("\n".join([std_1233, ab_a, ab_b, ab_cmp]) + "\n", encoding="utf-8")
            p2, _, _ = MBE.export_from_bench_file(f2, td_p / "out2", root=td_p)
            self.assertEqual(p2["maya_version"], "1.2.32")
            self.assertEqual(p2["commit"], "83f43b71")
            self.assertEqual(p2["settings"]["workload_preset"], "compare")
            self.assertEqual(p2["results"]["rounds"], 2)
            self.assertEqual(p2["results"]["exactness"]["verdict"], "NO")
            self.assertEqual(p2["results"]["generation_tok_s"]["median"], 105.0)

    def test_exclusive_write_collisions_links_rollback_and_defaults(self):
        payload = MBE.build_export_payload(
            maya_version="1.2.33",
            backend="cpu",
            os_family="Linux",
            os_version="Ubuntu 24.04",
            gpu_text="CPU",
            model_raw="Qwen4-35B-A3B FITQ-4.0bpw",
            decode_stats=(12.3, 12.0, 12.6),
        )
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)

            # 1. Dotted stem run.v2 -> run.v2.json + run.v2.md (existing run.json sentinel untouched).
            sentinel_run = td_p / "run.json"
            sentinel_run.write_text("KEEP-RUN-JSON", encoding="utf-8")
            jp, mp = MBE.write_export_files(payload, td_p / "run.v2")
            self.assertEqual(jp.name, "run.v2.json")
            self.assertEqual(mp.name, "run.v2.md")
            self.assertEqual(sentinel_run.read_text(encoding="utf-8"), "KEEP-RUN-JSON")

            # 2. Existing JSON collision refuses overwrite and does not create MD.
            coll_j = td_p / "coll_json.json"
            coll_j.write_text("SENTINEL-JSON", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                MBE.write_export_files(payload, td_p / "coll_json")
            self.assertEqual(coll_j.read_text(encoding="utf-8"), "SENTINEL-JSON")
            self.assertFalse((td_p / "coll_json.md").exists())

            # 3. Existing MD collision refuses overwrite AND rolls back newly created JSON.
            coll_m = td_p / "coll_md.md"
            coll_m.write_text("SENTINEL-MD", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                MBE.write_export_files(payload, td_p / "coll_md")
            self.assertEqual(coll_m.read_text(encoding="utf-8"), "SENTINEL-MD")
            self.assertFalse((td_p / "coll_md.json").exists())

            # 4. Hard link collision refuses overwrite and leaves original sentinel untouched.
            orig = td_p / "hard_orig.txt"
            orig.write_text("SENTINEL-HARDLINK", encoding="utf-8")
            hl = td_p / "hard_dest.json"
            os.link(orig, hl)
            with self.assertRaises(FileExistsError):
                MBE.write_export_files(payload, td_p / "hard_dest")
            self.assertEqual(orig.read_text(encoding="utf-8"), "SENTINEL-HARDLINK")
            self.assertFalse((td_p / "hard_dest.md").exists())

            # 5. Symlink collision refuses overwrite and leaves sentinel untouched (skip if OS blocks symlinks).
            sym_target = td_p / "sym_sentinel.txt"
            sym_target.write_text("SENTINEL-SYMLINK", encoding="utf-8")
            sym_dest = td_p / "sym_dest.json"
            try:
                os.symlink(sym_target, sym_dest)
                symlinks_ok = True
            except OSError:
                symlinks_ok = False
            if symlinks_ok:
                with self.assertRaises(FileExistsError):
                    MBE.write_export_files(payload, td_p / "sym_dest")
                self.assertEqual(sym_target.read_text(encoding="utf-8"), "SENTINEL-SYMLINK")
                self.assertFalse((td_p / "sym_dest.md").exists())

            # 6. Failing second write cleans up BOTH newly created files.
            real_write_all = MBE._write_all
            calls = {"n": 0}

            def _fail_second_write(fd, data):
                calls["n"] += 1
                if calls["n"] == 2:
                    raise OSError("simulated disk full on md write")
                return real_write_all(fd, data)

            with patch.object(MBE, "_write_all", side_effect=_fail_second_write):
                with self.assertRaises(OSError):
                    MBE.write_export_files(payload, td_p / "fail_second")
            self.assertFalse((td_p / "fail_second.json").exists())
            self.assertFalse((td_p / "fail_second.md").exists())

            # 7. Repeated default exports choose unique pairs without overwriting earlier ones.
            def_dir = td_p / "defaults"
            def_dir.mkdir()
            j1, m1 = MBE.write_export_files(payload, None, default_dir=def_dir)
            j2, m2 = MBE.write_export_files(payload, None, default_dir=def_dir)
            self.assertEqual(j1.name, "maya-bench-export.json")
            self.assertEqual(m1.name, "maya-bench-export.md")
            self.assertEqual(j2.name, "maya-bench-export-2.json")
            self.assertEqual(m2.name, "maya-bench-export-2.md")
            self.assertTrue(j1.is_file() and m1.is_file() and j2.is_file() and m2.is_file())

            # 8. Ancestor symlinks/reparse points are rejected for existing nested dirs, newly created subdirs, and configs.
            real_dir = td_p / "real"
            real_sub = real_dir / "sub"
            real_sub.mkdir(parents=True)
            real_cfg = real_sub / "cfg.json"
            real_cfg.write_text(json.dumps({"backend": "cuda", "args": ["--kv", "q8"]}), encoding="utf-8")
            alias_dir = td_p / "alias"
            alias_ok = False
            try:
                os.symlink(real_dir, alias_dir, target_is_directory=True)
                alias_ok = True
            except OSError:
                if sys.platform == "win32":
                    r = subprocess.run(
                        ["cmd", "/c", "mklink", "/J", str(alias_dir), str(real_dir)],
                        capture_output=True,
                        text=True,
                    )
                    alias_ok = r.returncode == 0 and alias_dir.exists()
            if alias_ok:
                # Existing nested directory beneath alias -> refused, nothing written into real/sub.
                with self.assertRaises(OSError):
                    MBE.write_export_files(payload, alias_dir / "sub" / "out")
                self.assertFalse((real_sub / "out.json").exists())
                self.assertFalse((real_sub / "out.md").exists())

                # Newly created nested directory beneath alias -> refused, nothing created under real.
                with self.assertRaises(OSError):
                    MBE.write_export_files(payload, alias_dir / "newsub" / "deep" / "out")
                self.assertFalse((real_dir / "newsub").exists())

                # Direct symlinked directory target -> refused.
                with self.assertRaises(OSError):
                    MBE.write_export_files(payload, alias_dir)
                self.assertFalse((td_p / "alias.json").exists())

                # Explicit config path through ancestor symlink/junction -> refused.
                with self.assertRaises(OSError):
                    MBE.read_safe_config_file(alias_dir / "sub" / "cfg.json")
            if symlinks_ok:
                sym_cfg = td_p / "direct_sym_cfg.json"
                os.symlink(real_cfg, sym_cfg)
                with self.assertRaises(OSError):
                    MBE.read_safe_config_file(sym_cfg)

            # 9. Rollback verifies created (st_dev, st_ino) identity and never unlinks a replaced sentinel on either side.
            if sys.platform != "win32":
                # 9a. JSON side renamed and replaced with sentinel before second write fails.
                j_swap_path = td_p / "swap_json.json"
                m_swap_path = td_p / "swap_json.md"
                j_calls = {"n": 0}

                def _swap_json_then_fail(fd, data):
                    j_calls["n"] += 1
                    if j_calls["n"] == 2:
                        os.rename(j_swap_path, td_p / "swap_json.moved")
                        j_swap_path.write_text("SENTINEL-KEEP-JSON", encoding="utf-8")
                        raise OSError("simulated write error after json replacement")
                    return real_write_all(fd, data)

                with patch.object(MBE, "_write_all", side_effect=_swap_json_then_fail):
                    with self.assertRaises(OSError):
                        MBE.write_export_files(payload, td_p / "swap_json")
                self.assertTrue(j_swap_path.is_file())
                self.assertEqual(j_swap_path.read_text(encoding="utf-8"), "SENTINEL-KEEP-JSON")
                self.assertFalse(m_swap_path.exists())

                # 9b. MD side renamed and replaced with sentinel before second write fails.
                j_swap2_path = td_p / "swap_md.json"
                m_swap2_path = td_p / "swap_md.md"
                m_calls = {"n": 0}

                def _swap_md_then_fail(fd, data):
                    m_calls["n"] += 1
                    if m_calls["n"] == 2:
                        os.rename(m_swap2_path, td_p / "swap_md.moved")
                        m_swap2_path.write_text("SENTINEL-KEEP-MD", encoding="utf-8")
                        raise OSError("simulated write error after md replacement")
                    return real_write_all(fd, data)

                with patch.object(MBE, "_write_all", side_effect=_swap_md_then_fail):
                    with self.assertRaises(OSError):
                        MBE.write_export_files(payload, td_p / "swap_md")
                self.assertFalse(j_swap2_path.exists())
                self.assertTrue(m_swap2_path.is_file())
                self.assertEqual(m_swap2_path.read_text(encoding="utf-8"), "SENTINEL-KEEP-MD")

            # Unestablished identity (st_ino == 0 or mismatched inode) never unlinks on any platform.
            keep_unowned = td_p / "keep_unowned.json"
            keep_unowned.write_text("KEEP-UNOWNED", encoding="utf-8")
            MBE._safe_unlink_owned(keep_unowned, keep_unowned.name, None, (0, 0), None)
            self.assertTrue(keep_unowned.is_file())
            self.assertEqual(keep_unowned.read_text(encoding="utf-8"), "KEEP-UNOWNED")

    def test_saved_export_ignores_nearby_same_named_config_unless_explicit(self):
        """Regression test: saved exports must NOT silently load a nearby same-named config file."""
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            dir_clean = td_p / "clean"
            dir_nearby = td_p / "nearby"
            dir_clean.mkdir()
            dir_nearby.mkdir()

            f1 = dir_clean / "maya-bench.txt"
            f2 = dir_nearby / "maya-bench.txt"
            f1.write_text(SAMPLE_BENCH_TXT, encoding="utf-8")
            f2.write_text(SAMPLE_BENCH_TXT, encoding="utf-8")

            # Place a modified regular same-named config beside f2 that would mutate backend, concurrency, drafting.
            modified_cfg = {
                "backend": "hip",
                "model_name": "Qwen4-35B-A3B",
                "parallel": 12,
                "installer": {"family": "qwen4moe", "qwen4moe_quant": "FITQ-4.0bpw"},
                "args": ["--max-context", "32768", "--parallel", "12", "--drafting", "off", "--kv", "q8"],
            }
            cfg_file = dir_nearby / "maya-qwen4-fitq-4.0bpw.json"
            cfg_file.write_text(json.dumps(modified_cfg), encoding="utf-8")

            p1, j1, m1 = MBE.export_from_bench_file(f1, dir_clean / "out", root=dir_clean)
            p2, j2, m2 = MBE.export_from_bench_file(f2, dir_nearby / "out", root=dir_nearby)

            self.assertEqual(p1, p2)
            self.assertEqual(j1.read_bytes(), j2.read_bytes())
            self.assertEqual(m1.read_bytes(), m2.read_bytes())
            self.assertEqual(p2["backend"], "CUDA")
            self.assertEqual(p2["settings"]["concurrency"], 1)
            self.assertEqual(p2["settings"]["drafter_setting"], "mtp")
            self.assertNotIn("metadata_provenance", p2)

            # Explicit --config enrichment IS allowed and records provenance.
            explicit_cfg = MBE.read_safe_config_file(cfg_file)
            p3, _, m3 = MBE.export_from_bench_file(f2, dir_nearby / "out_explicit", cfg=explicit_cfg, root=dir_nearby)
            self.assertEqual(p3["backend"], "HIP")
            self.assertEqual(p3["settings"]["concurrency"], 12)
            self.assertEqual(p3["metadata_provenance"], "saved_results_with_explicit_config")
            self.assertIn("saved_results_with_explicit_config", m3.read_text(encoding="utf-8"))

    def test_smoke_suppresses_rates_consistently_in_shared_builder_and_saved_file(self):
        # Shared builder suppresses numeric decode and prompt rates when workload_preset == "smoke".
        p_live = MBE.build_export_payload(
            maya_version="1.2.33",
            backend="cpu",
            os_family="Linux",
            os_version="Ubuntu 24.04",
            gpu_text="CPU",
            model_raw="Qwen4-35B-A3B FITQ-4.0bpw",
            workload_preset="smoke",
            prompt_results={2048: (400.0, 390.0, 410.0)},
            decode_stats=(64.0, 62.0, 66.0),
        )
        self.assertEqual(p_live["settings"]["workload_preset"], "smoke")
        self.assertIsNone(p_live["results"]["generation_tok_s"])
        self.assertEqual(p_live["results"]["prompt_tok_s"], {})

        smoke_txt = """\
Project Maya v1.2.33 smoke run, 2026-12-20 01:05
GPUs: CPU; RAM 64 GB; CPU Test CPU
setup: maya-qwen4-fitq-4.0bpw.json, context 32768, GPUs [], drafting: no drafting
2 answers of up to 32 tokens (greedy, thinking off): 32 tokens, 32 tokens - not a speed number
"""
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            sf = td_p / "smoke.txt"
            sf.write_text(smoke_txt, encoding="utf-8")
            p_saved, _, _ = MBE.export_from_bench_file(sf, td_p / "smoke-out", root=td_p)
            self.assertEqual(p_saved["settings"]["workload_preset"], "smoke")
            self.assertIsNone(p_saved["results"]["generation_tok_s"])
            self.assertEqual(p_saved["results"]["prompt_tok_s"], {})


class CLIIntegrationTests(unittest.TestCase):
    """CLI integration tests for maya.py (--export-bench, --bench-export) and standalone tools/maya_bench_export.py."""

    def _run_maya_main(self, argv: list[str], root: Path) -> tuple[int, str, str]:
        out_buf, err_buf = io.StringIO(), io.StringIO()
        with patch.object(sys, "argv", ["maya.py", *argv]), \
             patch.object(maya, "ROOT", root), \
             patch.dict(os.environ, {"MAYA_SH": "1"}), \
             forbid_network(), \
             contextlib.redirect_stdout(out_buf), \
             contextlib.redirect_stderr(err_buf):
            try:
                rc = maya.main()
            except SystemExit as e:
                rc = int(e.code) if isinstance(e.code, int) else 1
        return rc, out_buf.getvalue(), err_buf.getvalue()

    def test_cli_export_bench_default_and_explicit_paths(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "maya-bench.txt").write_text(SAMPLE_BENCH_TXT, encoding="utf-8")

            # 1. Bare --export-bench: reads ROOT/maya-bench.txt -> ROOT/maya-bench-export.{json,md}
            rc, out, _ = self._run_maya_main(["--export-bench"], root)
            self.assertEqual(rc, 0, out)
            self.assertTrue((root / "maya-bench-export.json").is_file())
            self.assertTrue((root / "maya-bench-export.md").is_file())
            data = json.loads((root / "maya-bench-export.json").read_text(encoding="utf-8"))
            self.assertEqual(data["schema_version"], 1)
            self.assertEqual(data["results"]["generation_tok_s"]["median"], 124.1)

            # 2. --export-bench <output_stem>: reads ROOT/maya-bench.txt -> <output_stem>.{json,md}
            custom_out = root / "exports" / "run1"
            rc, out, _ = self._run_maya_main(["--export-bench", str(custom_out)], root)
            self.assertEqual(rc, 0, out)
            self.assertTrue((root / "exports" / "run1.json").is_file())
            self.assertTrue((root / "exports" / "run1.md").is_file())

            # 3. --export-bench <input.txt> --bench-export <output.json>
            other_dir = root / "saved"
            other_dir.mkdir()
            other_txt = other_dir / "bench-copy.txt"
            other_txt.write_text(SAMPLE_COMPARE_BENCH_TXT, encoding="utf-8")
            explicit_out = root / "shared" / "cmp.json"
            rc, out, _ = self._run_maya_main(
                ["--export-bench", str(other_txt), "--bench-export", str(explicit_out)], root
            )
            self.assertEqual(rc, 0, out)
            self.assertTrue(explicit_out.is_file())
            self.assertTrue(explicit_out.with_suffix(".md").is_file())
            cmp_data = json.loads(explicit_out.read_text(encoding="utf-8"))
            self.assertEqual(cmp_data["settings"]["workload_preset"], "compare")
            self.assertEqual(cmp_data["results"]["exactness"]["verdict"], "yes")

            # 4. --export-bench <input.txt> alone writes sibling maya-bench-export.{json,md}
            rc, out, _ = self._run_maya_main(["--export-bench", str(other_txt)], root)
            self.assertEqual(rc, 0, out)
            self.assertTrue((other_dir / "maya-bench-export.json").is_file())
            self.assertTrue((other_dir / "maya-bench-export.md").is_file())

    def test_cli_flag_validation_errors(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # --bench-export without --bench or --export-bench -> argparse error (exit 2)
            rc, _, err = self._run_maya_main(["--bench-export", str(root / "x")], root)
            self.assertEqual(rc, 2)
            self.assertIn("--bench-export", err)

            # --bench and --export-bench together -> argparse error (exit 2)
            rc, _, err = self._run_maya_main(["--bench", "--export-bench"], root)
            self.assertEqual(rc, 2)
            self.assertIn("--export-bench", err)

    def test_live_bench_with_bench_export(self):
        """Run maya.bench(..., export_path=...) against a stubbed engine session and verify live export."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tok_dir = root / "tok"
            tok_dir.mkdir()
            (tok_dir / "vocab.json").write_text("{}", encoding="utf-8")
            cfg_path = root / "maya-qwen4-fitq-4.0bpw.json"
            cfg_data = {
                "exe": str(root / "maya-qwen4moe"),
                "backend": "cpu",
                "model_name": "Qwen4-35B-A3B",
                "tokenizer": str(tok_dir),
                "cwd": str(root),
                "parallel": 2,
                "installer": {"family": "qwen4moe", "qwen4moe_quant": "FITQ-4.0bpw"},
                "args": ["--model", str(root / "model.fitq"), "--max-context", "32768", "--kv", "f16", "--drafting", "off"],
                "env": {},
            }
            cfg_path.write_text(json.dumps(cfg_data), encoding="utf-8")

            fake_run = {
                "answers": [
                    MB.parse_done("DONE 256 32 50.0 4000.0 length 0 0 0".split()),
                    MB.parse_done("DONE 256 32 50.0 3900.0 length 0 0 0".split()),
                    MB.parse_done("DONE 256 32 50.0 4100.0 length 0 0 0".split()),
                ],
                "reads": {2048: [410.0, 420.0, 415.0], 8192: [380.0, 390.0, 385.0]},
                "tokens": {"warm-up": [1, 2], "decode 1": [10, 11], "decode 2": [12, 13], "decode 3": [14, 15]},
                "phases": {"load": 2.0, "warm-up": 1.0, "decode": 12.0, "prompts": 25.0, "stop": 0.5},
                "engine_lines": ["INFO engine_kind=qwen4moe"],
                "reused": 0,
                "facts": {"engine": "engine_kind=qwen4moe"},
                "log_kept": None,
            }

            class _FakeTok:
                def encode(self, text, parse_special=True):
                    return list(range(20000)) if len(text) > 500 else [1, 2, 3, 4]

            fake_st = types.ModuleType("strata_tokenizer")
            fake_st.Tokenizer = types.SimpleNamespace(from_dir=lambda _p: _FakeTok())
            fake_sv = types.ModuleType("serve.server")
            fake_sv.gpu_list = lambda _c: []
            fake_sv.engine_args = lambda c: list(c.get("args") or [])
            fake_sv.child_env = lambda c: dict(c.get("env") or {})
            fake_q4_tok = types.ModuleType("serve.qwen4_tokenizer")
            fake_q4_tok.load_tokenizer = lambda _p: _FakeTok()
            fake_serve_pkg = types.ModuleType("serve")
            fake_serve_pkg.server = fake_sv
            fake_serve_pkg.qwen4_tokenizer = fake_q4_tok

            export_stem = root / "exported" / "live-bench"
            out_buf = io.StringIO()
            with patch.dict(sys.modules, {
                "strata_tokenizer": fake_st,
                "serve": fake_serve_pkg,
                "serve.server": fake_sv,
                "serve.qwen4_tokenizer": fake_q4_tok,
            }), \
                 patch.object(maya, "ROOT", root), \
                 patch.object(maya, "wait_quiet", return_value=[]), \
                 patch.object(MB, "take_locks", return_value=[]), \
                 patch.object(MB, "release_locks", return_value=None), \
                 patch.object(MB, "run_session", return_value=fake_run), \
                 patch.object(MB, "commit_of", return_value="83f43b71"), \
                 patch.object(maya, "bench_prompt_text", return_value="x" * 1000), \
                 patch.object(maya, "bench_chat", return_value=lambda q: q), \
                 patch.object(maya, "mem_gb", return_value=(64.0, 48.0)), \
                 patch.object(maya.S, "cpu_info", return_value=("Test CPU", True, False)), \
                 patch("urllib.request.urlopen", side_effect=OSError("port closed")), \
                 contextlib.redirect_stdout(out_buf):
                rc = maya.bench(cfg_path, "1.2.32", export_path=export_stem)

            self.assertEqual(rc, 0)
            jp = export_stem.with_suffix(".json")
            mp = export_stem.with_suffix(".md")
            self.assertTrue(jp.is_file())
            self.assertTrue(mp.is_file())
            data = json.loads(jp.read_text(encoding="utf-8"))
            self.assertEqual(data["schema_version"], 1)
            self.assertEqual(data["maya_version"], "1.2.32")
            self.assertEqual(data["commit"], "83f43b71")
            self.assertEqual(data["model"]["family"], "Qwen4-35B-A3B")
            self.assertEqual(data["model"]["quant"], "FITQ-4.0bpw")
            self.assertEqual(data["backend"], "CPU")
            self.assertEqual(data["hardware"]["memory_mode"], "cpu_only")
            self.assertEqual(data["settings"]["concurrency"], 2)
            self.assertEqual(data["settings"]["kv_mode"], "f16")
            self.assertEqual(data["results"]["prompt_tok_s"]["2k"]["median"], 415.0)
            self.assertEqual(data["results"]["prompt_tok_s"]["8k"]["median"], 385.0)
            self.assertEqual(data["results"]["generation_tok_s"]["median"], 64.0)
            self.assertEqual(MBE.find_privacy_leaks(jp.read_text(encoding="utf-8")), [])
            self.assertEqual(MBE.find_privacy_leaks(mp.read_text(encoding="utf-8")), [])

            # Live smoke export must suppress numeric decode/prompt rates identically to saved smoke files.
            smoke_stem = root / "exported" / "live-smoke"
            with patch.dict(sys.modules, {
                "strata_tokenizer": fake_st,
                "serve": fake_serve_pkg,
                "serve.server": fake_sv,
                "serve.qwen4_tokenizer": fake_q4_tok,
            }), \
                 patch.object(maya, "ROOT", root), \
                 patch.object(maya, "wait_quiet", return_value=[]), \
                 patch.object(MB, "take_locks", return_value=[]), \
                 patch.object(MB, "release_locks", return_value=None), \
                 patch.object(MB, "run_session", return_value=fake_run), \
                 patch.object(MB, "commit_of", return_value="83f43b71"), \
                 patch.object(maya, "bench_prompt_text", return_value="x" * 1000), \
                 patch.object(maya, "bench_chat", return_value=lambda q: q), \
                 patch.object(maya, "mem_gb", return_value=(64.0, 48.0)), \
                 patch.object(maya.S, "cpu_info", return_value=("Test CPU", True, False)), \
                 patch("urllib.request.urlopen", side_effect=OSError("port closed")), \
                 contextlib.redirect_stdout(io.StringIO()):
                rc_smoke = maya.bench(cfg_path, "1.2.32", smoke=True, export_path=smoke_stem)
            self.assertEqual(rc_smoke, 0)
            smoke_data = json.loads(smoke_stem.with_suffix(".json").read_text(encoding="utf-8"))
            self.assertEqual(smoke_data["settings"]["workload_preset"], "smoke")
            self.assertIsNone(smoke_data["results"]["generation_tok_s"])
            self.assertEqual(smoke_data["results"]["prompt_tok_s"], {})

    def test_standalone_module_cli_subprocess(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            src = td_p / "maya-bench.txt"
            src.write_text(SAMPLE_BENCH_TXT, encoding="utf-8")
            out_stem = td_p / "cli-out"
            r = subprocess.run(
                [sys.executable, str(TOOLS_DIR / "maya_bench_export.py"), str(src), "-o", str(out_stem)],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertTrue(out_stem.with_suffix(".json").is_file())
            self.assertTrue(out_stem.with_suffix(".md").is_file())
            self.assertIn("nothing sent", r.stdout.lower())

    def test_export_bench_rejects_unc_no_suffix_before_fs_probe(self):
        """Remote network path with no suffix must be rejected before Path.is_file touches the filesystem."""
        import maya
        for remote in (r"\\server\share\out_no_suffix", "//server/share/out_no_suffix", "file://server/share/out"):
            self.assertTrue(MBE.is_remote_path(remote))
            probed = []
            real_is_file = Path.is_file

            def guarded_is_file(p_self):
                if "server" in str(p_self):
                    probed.append(str(p_self))
                return real_is_file(p_self)

            with patch.object(Path, "is_file", guarded_is_file), \
                 contextlib.redirect_stdout(io.StringIO()), \
                 contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    maya.export_bench(remote)
            self.assertEqual(probed, [], f"UNC/remote path {remote!r} was probed on filesystem before rejection")

    def test_parse_and_export_reject_redirected_dir_symlink_and_oversize_input(self):
        """Saved input uses guarded local no-follow open and enforces a sensible read limit."""
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            real_dir = td_p / "real_dir"
            real_dir.mkdir()
            real_file = real_dir / "maya-bench.txt"
            real_file.write_text(SAMPLE_BENCH_TXT, encoding="utf-8")

            # 1. Input through a redirected/symlinked parent directory must be rejected
            link_dir = td_p / "redir_dir"
            try:
                link_dir.symlink_to(real_dir, target_is_directory=True)
            except OSError:
                link_dir = None
            if link_dir is not None:
                with self.assertRaises(OSError):
                    MBE.export_from_bench_file(link_dir / "maya-bench.txt", td_p / "out")

            # 2. Direct symlinked input leaf must be rejected
            link_file = td_p / "link-bench.txt"
            try:
                link_file.symlink_to(real_file)
            except OSError:
                link_file = None
            if link_file is not None:
                with self.assertRaises(OSError):
                    MBE.export_from_bench_file(link_file, td_p / "out2")

            # 3. Oversized saved input exceeds MAX_BENCH_INPUT_BYTES cleanly
            big_file = real_dir / "huge-bench.txt"
            big_file.write_bytes(b"A" * 256)
            with patch.object(MBE, "MAX_BENCH_INPUT_BYTES", 128):
                with self.assertRaises(ValueError):
                    MBE.parse_bench_file(big_file)

    def test_mixed_slash_unc_and_cli_config_rejected_before_fs_probe(self):
        """Mixed slash/backslash UNC prefixes (\\/, /\\, //, \\\\) and explicit --config
        must be rejected in the actual CLI before any Path.is_file / read_json probe."""
        import maya
        remote_cases = (
            r"\\server\share\cfg.json",
            "//server/share/cfg.json",
            r"\/server/share/cfg.json",
            r"/\server\share\cfg.json",
            "file://server/share/cfg.json",
            "smb://server/share/cfg.json",
        )
        for remote in remote_cases:
            self.assertTrue(MBE.is_remote_path(remote), f"expected remote path rejection for {remote!r}")
            real_is_file = Path.is_file
            real_exists = Path.exists
            real_is_dir = Path.is_dir
            real_stat = os.stat
            real_lstat = os.lstat

            def _check_not_remote(op, p_arg):
                s = str(p_arg)
                if "server" in s:
                    raise AssertionError(f"remote path probed via {op}: {s!r}")

            def guarded_is_file(p_self):
                _check_not_remote("Path.is_file", p_self)
                return real_is_file(p_self)

            def guarded_exists(p_self):
                _check_not_remote("Path.exists", p_self)
                return real_exists(p_self)

            def guarded_is_dir(p_self):
                _check_not_remote("Path.is_dir", p_self)
                return real_is_dir(p_self)

            def guarded_stat(p_arg, *args, **kwargs):
                _check_not_remote("os.stat", p_arg)
                return real_stat(p_arg, *args, **kwargs)

            def guarded_lstat(p_arg, *args, **kwargs):
                _check_not_remote("os.lstat", p_arg)
                return real_lstat(p_arg, *args, **kwargs)

            def guarded_read_json(p):
                raise AssertionError(f"unguarded read_json called on {p!r}")

            # 1. Explicit --config remote path via actual maya.main() CLI with --backend
            with patch.object(sys, "argv", ["maya.py", "--export-bench", "--config", remote, "--backend", "cuda"]), \
                 patch.object(Path, "is_file", guarded_is_file), \
                 patch.object(Path, "exists", guarded_exists), \
                 patch.object(Path, "is_dir", guarded_is_dir), \
                 patch.object(os, "stat", guarded_stat), \
                 patch.object(os, "lstat", guarded_lstat), \
                 patch.object(maya, "read_json", guarded_read_json), \
                 contextlib.redirect_stdout(io.StringIO()), \
                 contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    maya.main()

            # 2. Mixed-slash UNC export target via actual maya.main() CLI
            with patch.object(sys, "argv", ["maya.py", "--export-bench", remote]), \
                 patch.object(Path, "is_file", guarded_is_file), \
                 patch.object(Path, "exists", guarded_exists), \
                 patch.object(Path, "is_dir", guarded_is_dir), \
                 patch.object(os, "stat", guarded_stat), \
                 patch.object(os, "lstat", guarded_lstat), \
                 patch.object(maya, "read_json", guarded_read_json), \
                 contextlib.redirect_stdout(io.StringIO()), \
                 contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    maya.main()

    def test_indirect_link_probes_blocked_for_redirected_parent_default_symlink_and_ambiguous_leaf(self):
        """Walking parents first and deferring default/leaf probes prevents following
        indirect links on redirected parents, default symlinks with explicit input/output, and ambiguous leaves."""
        import maya
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            real_out_dir = td_p / "real-out"
            real_out_dir.mkdir()
            bench_file = td_p / "explicit-bench.txt"
            bench_file.write_text(SAMPLE_BENCH_TXT, encoding="utf-8")

            # 1. Redirected parent: output leaf beneath a symlinked parent must NEVER be stat/lstat'd
            #    before the ancestor walk rejects the symlinked parent.
            link_parent = td_p / "link-parent"
            try:
                link_parent.symlink_to(real_out_dir)
            except OSError:
                link_parent = None
            if link_parent is not None:
                bad_out = link_parent / "never-touch-leaf.json"
                real_stat = os.stat
                real_lstat = os.lstat
                real_is_file = Path.is_file
                real_is_dir = Path.is_dir
                real_exists = Path.exists

                def fail_if_below_link(op, p_arg):
                    s = str(p_arg)
                    if "never-touch-leaf" in s or "real-out" in s:
                        raise AssertionError(f"probed leaf below redirected parent via {op}: {s!r}")

                with patch.object(os, "stat", lambda p, *a, **kw: (fail_if_below_link("os.stat", p), real_stat(p, *a, **kw))[1]), \
                     patch.object(os, "lstat", lambda p, *a, **kw: (fail_if_below_link("os.lstat", p), real_lstat(p, *a, **kw))[1]), \
                     patch.object(Path, "is_file", lambda p: (fail_if_below_link("Path.is_file", p), real_is_file(p))[1]), \
                     patch.object(Path, "is_dir", lambda p: (fail_if_below_link("Path.is_dir", p), real_is_dir(p))[1]), \
                     patch.object(Path, "exists", lambda p: (fail_if_below_link("Path.exists", p), real_exists(p))[1]):
                    with self.assertRaises(OSError):
                        MBE.export_from_bench_file(bench_file, bad_out)
                    with patch.object(sys, "argv", [
                        "maya.py", "--export-bench", str(bench_file), "--bench-export", str(bad_out),
                    ]), \
                         patch.object(maya, "ROOT", td_p), \
                         contextlib.redirect_stdout(io.StringIO()), \
                         contextlib.redirect_stderr(io.StringIO()):
                        with self.assertRaises(SystemExit):
                            maya.main()

            # 2. Default symlink with explicit input and output: default maya-bench.txt / results
            #    must NOT be probed at all when caller provides explicit input and output.
            default_link = td_p / "maya-bench.txt"
            try:
                default_link.symlink_to("//server/share/remote-bench.txt")
            except OSError:
                default_link = None
            if default_link is not None:
                explicit_out = real_out_dir / "clean-explicit"
                real_stat = os.stat
                real_lstat = os.lstat
                real_open = os.open
                real_is_file = Path.is_file
                real_exists = Path.exists

                def fail_if_default_probed(op, p_arg):
                    s = str(p_arg)
                    if "maya-bench.txt" in s or "maya-bench-results.txt" in s or "server" in s:
                        raise AssertionError(f"default symlink probed despite explicit input+output via {op}: {s!r}")

                with patch.object(sys, "argv", [
                    "maya.py", "--export-bench", str(bench_file), "--bench-export", str(explicit_out),
                ]), \
                     patch.object(maya, "ROOT", td_p), \
                     patch.object(os, "stat", lambda p, *a, **kw: (fail_if_default_probed("os.stat", p), real_stat(p, *a, **kw))[1]), \
                     patch.object(os, "lstat", lambda p, *a, **kw: (fail_if_default_probed("os.lstat", p), real_lstat(p, *a, **kw))[1]), \
                     patch.object(os, "open", lambda p, *a, **kw: (fail_if_default_probed("os.open", p), real_open(p, *a, **kw))[1]), \
                     patch.object(Path, "is_file", lambda p: (fail_if_default_probed("Path.is_file", p), real_is_file(p))[1]), \
                     patch.object(Path, "exists", lambda p: (fail_if_default_probed("Path.exists", p), real_exists(p))[1]), \
                     contextlib.redirect_stdout(io.StringIO()), \
                     contextlib.redirect_stderr(io.StringIO()):
                    rc = maya.main()
                self.assertEqual(rc, 0)
                self.assertTrue((real_out_dir / "clean-explicit.json").is_file())
                self.assertTrue((real_out_dir / "clean-explicit.md").is_file())

            # 3. Ambiguous leaf (no .txt/.log/.json/.md suffix) that is a symlink:
            #    must be classified without following it (no Path.is_file / Path.exists / Path.is_dir / os.stat).
            ambig_link = td_p / "ambig-target"
            try:
                ambig_link.symlink_to("//server/share/ambig-remote")
            except OSError:
                ambig_link = None
            if ambig_link is not None:
                real_stat = os.stat
                real_is_file = Path.is_file
                real_is_dir = Path.is_dir
                real_exists = Path.exists

                def fail_if_followed(op, p_arg):
                    s = str(p_arg)
                    if "ambig-target" in s or "ambig-remote" in s or "server" in s:
                        raise AssertionError(f"ambiguous leaf symlink followed via {op}: {s!r}")

                with patch.object(sys, "argv", ["maya.py", "--export-bench", str(ambig_link)]), \
                     patch.object(maya, "ROOT", td_p), \
                     patch.object(os, "stat", lambda p, *a, **kw: (fail_if_followed("os.stat", p), real_stat(p, *a, **kw))[1]), \
                     patch.object(Path, "is_file", lambda p: (fail_if_followed("Path.is_file", p), real_is_file(p))[1]), \
                     patch.object(Path, "is_dir", lambda p: (fail_if_followed("Path.is_dir", p), real_is_dir(p))[1]), \
                     patch.object(Path, "exists", lambda p: (fail_if_followed("Path.exists", p), real_exists(p))[1]), \
                     contextlib.redirect_stdout(io.StringIO()), \
                     contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit):
                        maya.main()

    def test_cli_export_config_uses_guarded_reader_for_backend_check(self):
        """--export-bench --config --backend reads config through read_safe_config_file (rejects symlink)."""
        import maya
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            bench_file = td_p / "maya-bench.txt"
            bench_file.write_text(SAMPLE_BENCH_TXT, encoding="utf-8")
            real_cfg = td_p / "real-cfg.json"
            real_cfg.write_text(json.dumps({"backend": "hip"}), encoding="utf-8")
            link_cfg = td_p / "link-cfg.json"
            try:
                link_cfg.symlink_to(real_cfg)
            except OSError:
                link_cfg = None
            if link_cfg is not None:
                with patch.object(sys, "argv", [
                    "maya.py", "--export-bench", str(bench_file),
                    "--bench-export", str(td_p / "out"),
                    "--config", str(link_cfg), "--backend", "hip",
                ]), \
                     patch.object(maya, "read_json", side_effect=AssertionError("unguarded read_json called")), \
                     contextlib.redirect_stdout(io.StringIO()), \
                     contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit):
                        maya.main()

            # Valid local config with mismatched --backend fails cleanly without calling unguarded read_json
            with patch.object(sys, "argv", [
                "maya.py", "--export-bench", str(bench_file),
                "--bench-export", str(td_p / "out-mismatch"),
                "--config", str(real_cfg), "--backend", "cuda",
            ]), \
                 patch.object(maya, "read_json", side_effect=AssertionError("unguarded read_json called")), \
                 contextlib.redirect_stdout(io.StringIO()), \
                 contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    maya.main()

    @unittest.skipUnless(hasattr(os, "mkfifo"), "POSIX FIFO only")
    def test_fifo_saved_input_and_config_rejected_without_blocking(self):
        """POSIX FIFO as saved input or config must fail immediately via O_NONBLOCK without hanging."""
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            fifo_bench = td_p / "hang-bench.txt"
            fifo_cfg = td_p / "hang-cfg.json"
            os.mkfifo(fifo_bench)
            os.mkfifo(fifo_cfg)
            with self.assertRaises(OSError):
                MBE.parse_bench_file(fifo_bench)
            with self.assertRaises(OSError):
                MBE.read_safe_config_file(fifo_cfg)


if __name__ == "__main__":
    unittest.main()
