"""Maya's SYCL (Intel Arc Pro B60) setup regressions; no GPU, oneAPI, network or model downloads required."""
import os
import json
import sys
import tempfile
import contextlib
import io
from pathlib import Path
from types import SimpleNamespace
import unittest
from typing import Any
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import maya

ONEAPI = "Intel oneAPI DPC++ Compiler 2026.2.0 (2026.2.0.20261001)\n"
# The cards as this PC has them: sysfs numbers the one at 0000:13:00.0 card2 and the one at 0000:03.00.0 card10, and
# the SYCL runtime lists them over Level Zero in the bus order: GPU 0 is card10 there.  An Arc A770M sits between.
L0 = "[level_zero:gpu][level_zero:{}] Intel(R) oneAPI Unified Runtime over Level-Zero V2, Intel(R) Arc(TM) {} [1.18]\n"
OCL = "[opencl:gpu][opencl:{}] Intel(R) OpenCL Graphics (discrete), Intel(R) Arc(TM) {} OpenCL 3.0 NEO [26.40.40196]\n"
B60, A770 = "Pro B60 Graphics", "A770M Graphics"
NAMES = {0x03: B60, 0x0D: A770, 0x13: B60}
UUIDS = {B60: "868011e2-0000-0000-{:02x}00-000000000000", A770: "86809056-0000-0000-{:02x}00-000000000000"}


def listing(buses: dict[str, list[int]]) -> str:
    """sycl-ls --verbose's output for cards at the PCI buses given (numbers): its header lines in `buses`' order for
    each platform, then each platform's block."""
    out = "[opencl:cpu][opencl:0] Intel(R) OpenCL, Intel(R) Xeon(R) CPU OpenCL 3.1 [2026.22.10.0.01_160000]\n"
    out += "".join(OCL.format(i, NAMES[b]) for i, b in enumerate(buses["opencl"]))
    out += "".join(L0.format(i, NAMES[b]) for i, b in enumerate(buses["level_zero"]))
    out += "Platforms: 2\n"
    for n, (kind, title) in enumerate((("opencl", "OpenCL 3.0 LINUX NEO"), ("level_zero", "oneAPI Unified Runtime over "
                                                                          "Level-Zero V2 20.1.0")), 1):
        out += f"Platform [#{n}]:\n    Version  : 1.0\n    Name     : Intel(R) {title}\n    Vendor   : Intel(R) Corporation\n"
        out += f"    Devices  : {len(buses[kind])}\n"
        for i, b in enumerate(buses[kind]):
            out += (f"        Device [#{i}]:\n        Type              : gpu\n        Name              : Intel(R) Arc(TM) "
                    f"{NAMES[b]}\n        Driver            : 26.40.40196\n        UUID              : "
                    f"{UUIDS[NAMES[b]].format(b)}\n        DeviceID          : 57873\n")
    return out


SYCL_LS = listing({"opencl": [0x13, 0x0D, 0x03], "level_zero": [0x03, 0x0D, 0x13]})


def card(drm: Path, name: str, vendor: str, device: str, driver: str | None, pci: str) -> None:
    """A card in a fake /sys/class/drm: card<N>/device a link to the card's PCI device folder, as in sysfs, which holds
    its vendor and PCI id and the driver it is bound to (a link)."""
    bus = drm / "pci" / pci
    bus.mkdir(parents=True)
    (bus / "vendor").write_text(vendor + "\n")
    (bus / "device").write_text(device + "\n")
    if driver:
        target = drm / "drivers" / driver
        target.mkdir(parents=True, exist_ok=True)
        (bus / "driver").symlink_to(target, target_is_directory=True)
    (drm / name).mkdir()
    (drm / name / "device").symlink_to(bus, target_is_directory=True)


def said(say) -> str:
    """Everything a patched say() was given, blank lines included as spaces."""
    return " ".join(str(arg) for call in say.call_args_list for arg in call.args)


class Machine:
    """A PC as the setup reads it: its folders, its cards in sysfs, a oneAPI, and the setup's arguments (a plain
    `--check` of the SYCL backend)."""

    def __init__(self):
        self.tmp = tempfile.TemporaryDirectory[str]()
        self.root = Path(self.tmp.name)
        self.drm = self.root / "drm"
        card(self.drm, "card0", "0x1002", "0x66a1", "amdgpu", "0000:0a:00.0")   # an AMD card: not Maya's, not listed
        card(self.drm, "card2", "0x8086", "0xe211", "xe", "0000:13:00.0")
        card(self.drm, "card3", "0x8086", "0x5690", "i915", "0000:0d:00.0")    # an Arc A770M: listed, refused
        card(self.drm, "card10", "0x8086", "0xe211", "xe", "0000:03:00.0")
        card(self.drm, "card12", "0x8086", "0x7d55", "i915", "0000:00:02.0")   # an integrated GPU: not listed
        (self.drm / "card2-DP-8").mkdir()
        self.oneapi = self.root / "oneapi"
        (self.oneapi / "compiler" / "latest" / "bin").mkdir(parents=True)
        (self.oneapi / "setvars.sh").write_text(":\n")
        (self.oneapi / "compiler" / "latest" / "bin" / "icpx").write_text("#!/bin/sh\n")
        self.a = SimpleNamespace(backend="sycl", gpu=None, gpus=None, port=8099, host=None, api_key=None, env=[],
                                 gguf_dir=None, parallel=None, vram_reserve_mib=None, no_start=True, yes=True)

    def patches(self) -> list[Any]:
        """What the setup must see instead of the machine the tests run on; oneAPI's tools answer with the cards
        above. The test starts them."""

        def oneapi(root, *cmd):
            return SimpleNamespace(stdout=ONEAPI if cmd[0] == "icpx" else SYCL_LS, returncode=0)

        return [patch.object(maya, "ROOT", self.root),
                patch.object(maya, "PROFILE", self.root / "expert-profile-glm.bin"),
                patch.object(maya, "WIN", False),
                patch.object(maya, "DRM_CARDS", self.drm),
                patch.object(maya, "ONEAPI_DEFAULT", self.root / "no-oneapi"),
                patch.object(maya, "mem_gb", return_value=(63.0, 54.0)),
                patch.object(maya, "pick_cmake", return_value="/usr/bin/cmake"),
                patch.object(maya, "tool_version", return_value=(4, 5)),
                patch.object(maya, "in_oneapi", side_effect=oneapi),
                patch.object(maya.S, "cpu_info", return_value=("Intel(R) Xeon(R) CPU E5-2680 v4", True, False)),
                patch.object(maya.S, "gpus", side_effect=AssertionError("the SYCL backend must not query NVIDIA")),
                patch.object(maya.S, "amd_gpus", side_effect=AssertionError("the SYCL backend must not query AMD"))]


class SyclSetupTests(unittest.TestCase):
    def machine(self) -> Machine:
        """This test's own PC, the setup patched to see it: gone with the test."""
        m = Machine()
        self.addCleanup(m.tmp.cleanup)
        for ctx in m.patches():
            ctx.start()
            self.addCleanup(ctx.stop)
        return m

    def oneapi_installed(self, m: Machine) -> None:
        """oneAPI found (the fake install): what the check needs to go past its first question."""
        ctx = patch.object(maya, "oneapi_root", return_value=m.oneapi)
        ctx.start()
        self.addCleanup(ctx.stop)

    def test_build_folder_and_program(self):
        m = self.machine()
        maya.select_build_backend("sycl")
        self.assertEqual((maya.BUILD, maya.EXE, maya.STAMP),
                         (m.root / "build-sycl-aot", m.root / "build-sycl-aot/maya",
                          m.root / "build-sycl-aot/MAYA-BUILD.json"))
        maya.select_build_backend("cuda")                       # (the other backends keep theirs)
        self.assertEqual(maya.EXE, m.root / "build/maya")

    def test_intel_gpus_come_from_sysfs_in_card_order(self):
        m = self.machine()
        gpus = maya.intel_gpus()
        self.assertEqual([(g["index"], g["name"], g["devid"], g["arch"], g["pci"]) for g in gpus],
                         [(2, "Intel Arc Pro B60", "e211", "xe", "0000:13:00.0"), (3, "Intel Arc A770M", "5690", "i915",
                          "0000:0d:00.0"), (10, "Intel Arc Pro B60", "e211", "xe", "0000:03:00.0")])
        self.assertAlmostEqual(gpus[0]["vram_gb"], 23.9)
        self.assertEqual(maya.gpu_label(gpus[0]), "GPU 2 (Intel Arc Pro B60, 24 GB)")

    def test_an_identifier_gives_a_cards_address_and_id(self):
        m = self.machine()
        self.assertEqual(maya.intel_pci_of_uuid("868011e2-0000-0000-0300-000000000000"), ("0000:03:00.0", "e211"))
        self.assertEqual(maya.intel_pci_of_uuid("86809056-0000-0000-0d00-000000000000"), ("0000:0d:00.0", "5690"))
        self.assertEqual(maya.intel_pci_of_uuid("868011e2-0000-0000-1301-000000000000"), ("0000:13:01.0", "e211"))
        self.assertEqual(maya.intel_pci_of_uuid("868011e2-0000-0000-1301-010000000000"), ("0000:13:01.1", "e211"))
        for other in ("", "868011e2", "10de11e2-0000-0000-0300-000000000000",       # another vendor
                      "868011e2-0000-0001-0300-000000000000", "868011e2-0000-0000-0300-000000000001",
                      "868011e2-0000-0000-03zz-000000000000"):
            self.assertEqual(maya.intel_pci_of_uuid(other), ("", ""))

    def test_the_runtime_numbers_the_cards_and_sysfs_does_not(self):
        m = self.machine()
        self.oneapi_installed(m)
        self.assertEqual(maya.sycl_level_zero_gpus(),
                         [(0, "0000:03:00.0", "e211"), (1, "0000:0d:00.0", "5690"), (2, "0000:13:00.0", "e211")])
        with patch.object(maya, "say") as say:
            pc = maya.check_pc(m.a)
        self.assertEqual(said(say), "  Intel GPUs:     GPU 0 (Intel Arc Pro B60, 24 GB) at 0000:03:00.0 - can be used "
                         "    GPU 2 (Intel Arc Pro B60, 24 GB) at 0000:13:00.0 - can be used "
                         "    Intel Arc A770M (16 GB) at 0000:0d:00.0, sysfs card3 - cannot be used (Maya's SYCL port is compiled "
                         "for the Arc Pro B60)     (Maya's SYCL backend runs on one Intel GPU by default: GPU 0, the first; "
                         "--gpu N picks another, --gpus 0,2 splits the model's layers across the cards)")
        self.assertEqual([(g["index"], g["sysfs"], g["pci"]) for g in pc["gpus"]], [(0, 10, "0000:03:00.0")])
        self.assertEqual(pc, {"backend": "sycl", "gpus": pc["gpus"], "archs": [], "oneapi": str(m.oneapi)})
        self.assertEqual(maya.EXE, m.root / "build-sycl-aot/maya")

    def test_oneapi_is_sourced_in_a_child_that_may_have_it_sourced_already(self):
        """oneAPI's setvars.sh answers "already been run. Skipping re-execution." and exits 3 whenever SETVARS_COMPLETED
        is in its environment, so from a shell whose profile sources it (the usual way) Maya's child shell, which
        sources it again, listed no card and would have compiled nothing. The fake install here behaves as that script
        does; the child's answer must come through all the same."""
        with tempfile.TemporaryDirectory() as tmp:
            oneapi = Path(tmp)
            (oneapi / "setvars.sh").write_text('[ "${SETVARS_COMPLETED:-}" = "1" ] && { echo "already run" >&2; exit 3; }\n'
                                               'export SETVARS_COMPLETED=1 MAYA_FAKE_ONEAPI=on\n')
            with patch.dict(os.environ, {"SETVARS_COMPLETED": "1"}):
                asked = maya.in_oneapi(oneapi, "sh", "-c", "echo $MAYA_FAKE_ONEAPI")
                self.assertEqual((asked.returncode, asked.stdout.strip()), (0, "on"))
                self.assertEqual(maya.oneapi_env(oneapi)["MAYA_FAKE_ONEAPI"], "on")

    def test_the_card_asked_for_is_the_one_used(self):
        m = self.machine()
        self.oneapi_installed(m)
        m.a.gpu = 2
        self.assertEqual([(g["index"], g["sysfs"]) for g in maya.check_pc(m.a)["gpus"]], [(2, 2)])
        m.a.gpu = 1                                                  # the A770M: compiled for the B60 only
        with patch.object(maya.S, "say") as stopped, self.assertRaises(SystemExit):
            maya.check_pc(m.a)
        self.assertIn("[X]  GPU 1 cannot be used", said(stopped))
        self.assertIn("use one of: 0, 2", said(stopped))
        m.a.gpu, m.a.gpus = None, "0,2"                         # a layer split over the two cards, in the order given
        with patch.object(maya, "say"), patch.object(maya, "ok") as noted:
            pc = maya.check_pc(m.a)
        self.assertEqual([(g["index"], g["sysfs"]) for g in pc["gpus"]], [(0, 10), (2, 2)])
        self.assertIn(
            "using GPU 0 (Intel Arc Pro B60, 24 GB) at 0000:03:00.0 + GPU 2 (Intel Arc Pro B60, 24 GB) at "
            "0000:13:00.0 - a layer split over 2 cards - experimental SYCL: GLM-5.3-Flash and "
            "DeepSeek-V4.1-Flash-1017, text only; several conversations at once with --parallel", said(noted))
        for asked, refused in (("0,1", "[X]  GPU 1 cannot be used"), ("0,0", "each number once"),
                              ("x", "--gpus takes GPU numbers"), ("0,x", "--gpus takes GPU numbers")):
            m.a.gpus = asked
            with patch.object(maya.S, "say") as stopped, self.assertRaises(SystemExit):
                maya.check_pc(m.a)
            self.assertIn(refused, said(stopped), asked)
        m.a.gpus, m.a.gpu = "2,0", None                        # the cards in the order given
        self.assertEqual([(g["index"], g["sysfs"]) for g in maya.check_pc(m.a)["gpus"]], [(2, 2), (0, 10)])
        m.a.gpus = None

    def test_a_card_the_runtime_does_not_list_is_said_so(self):
        m = self.machine()
        self.oneapi_installed(m)
        text = listing({"opencl": [0x13, 0x0D, 0x03], "level_zero": [0x03, 0x0D]})
        with patch.object(maya, "in_oneapi", return_value=SimpleNamespace(stdout=text, returncode=0)), \
             patch.object(maya, "say") as say:
            pc = maya.check_pc(m.a)
        self.assertIn("Intel Arc Pro B60 (24 GB) at 0000:13:00.0, sysfs card2 - cannot be used (the SYCL runtime does "
                      "not list it over Level Zero)", said(say))
        self.assertEqual([(g["index"], g["sysfs"]) for g in pc["gpus"]], [(0, 10)])

    def test_oneapi_is_found_by_its_setvars_and_compiler(self):
        m = self.machine()
        with patch.dict(os.environ, {"MAYA_ONEAPI_ROOT": str(m.oneapi), "ONEAPI_ROOT": str(m.root / "elsewhere")}):
            self.assertEqual(maya.oneapi_root(), m.oneapi)
        with patch.dict(os.environ, {"MAYA_ONEAPI_ROOT": "", "ONEAPI_ROOT": str(m.oneapi)}):
            self.assertEqual(maya.oneapi_root(), m.oneapi)
        with patch.dict(os.environ, {"MAYA_ONEAPI_ROOT": str(m.root), "ONEAPI_ROOT": str(m.root)}):
            self.assertIsNone(maya.oneapi_root())                        # a folder without icpx is no install
        (m.oneapi / "compiler" / "latest" / "bin" / "icpx").unlink()
        with patch.dict(os.environ, {"MAYA_ONEAPI_ROOT": str(m.oneapi), "ONEAPI_ROOT": ""}):
            self.assertIsNone(maya.oneapi_root())

    def test_check_needs_oneapi_and_the_runtime_seeing_the_card(self):
        m = self.machine()
        def missing(check) -> list[str]:
            """What the check says is missing (its [X] lines) before it stops."""
            with patch.object(maya, "say") as say, self.assertRaises(SystemExit):
                check()
            return [str(call.args[0]).strip() for call in say.call_args_list if call.args and "[X]" in str(call.args[0])]

        with patch.object(maya, "oneapi_root", return_value=None):
            self.assertEqual(missing(lambda: maya.check_pc(m.a)), [
                "[X] oneAPI is not installed (its DPC++ compiler builds the SYCL port, its SYCL runtime runs it)"])
        self.oneapi_installed(m)

        def oneapi(root, *cmd):                                       # the cards over OpenCL only: none over Level Zero
            return SimpleNamespace(stdout=ONEAPI if cmd[0] == "icpx" else listing({"opencl": [0x13, 0x0D, 0x03], "level_zero": []}),
                                   returncode=0)
        with patch.object(maya, "in_oneapi", side_effect=oneapi):
            self.assertEqual(missing(lambda: maya.check_pc(m.a)), ["[X] the SYCL runtime lists no GPU over Level Zero"])

    def test_the_config_has_its_own_name_on_this_backend(self):
        m = self.machine()
        maya.select_build_backend("sycl")
        self.assertEqual(maya.glm_config_path({"backend": "sycl"}, "GLM-Maya-XS"),
                         m.root / "maya-glm-maya-xs-sycl.json")
        self.assertEqual(maya.glm_config_path({"backend": "cuda"}, "GLM-Maya-XS"), m.root / "maya-glm-maya-xs.json")

    def test_the_setup_leaves_two_gib_free_on_each_intel_card(self):
        """On the xe driver a card filled to its last GiB can wedge (it pushes pages out instead of refusing an
        allocation): the setup's own reserve for the port is 2048 MiB (a reader saw 0.94 GiB free with 1536 on the Arc
        Pro B60: the first request takes about 330 MiB past the plan, a program coming to the card 150 to 300 MiB),
        counted by the context plan and written into the config's environment, and the user's --env and
        --vram-reserve-mib still win."""
        intel = {"backend": "sycl", "gpus": [{"index": 0, "name": "Intel Arc Pro B60", "vram_gb": 24}]}
        a = SimpleNamespace(vram_reserve_mib=None, env=[], parallel=None)
        quant = ("download", "GLM-5.3-Maya-XS")
        self.assertEqual(maya.sycl_reserve_mib(), 2048)
        self.assertEqual(maya.sycl_env(), {"MAYA_GLM_RESERVE_MB": "2048", maya.VRAM_RESERVE_SETUP: "2048",
                                           "MAYA_GLM_RAM_HEADROOM_GB": "8"})
        self.assertEqual(maya.sycl_env(2)["MAYA_GLM_RAM_HEADROOM_GB"], "16")     # two or more cards
        self.assertEqual(maya.g53_cache_plan(a, intel, quant)["reserve_mib"], 2048)
        env = SimpleNamespace(**{**vars(a), "env": ["MAYA_GLM_RESERVE_MB=4096"]})
        self.assertEqual(maya.g53_cache_plan(env, intel, quant)["reserve_mib"], 4096)
        given = SimpleNamespace(**{**vars(a), "vram_reserve_mib": 3072})
        self.assertEqual(maya.g53_cache_plan(given, intel, quant)["reserve_mib"], 3072)

    def test_the_setup_leaves_ram_free_for_the_linux_desktop(self):
        """The engine sizes its expert tier from the free RAM less MAYA_GLM_RAM_HEADROOM_GB, 6 GB by default, and pins
        it. On the B60's PC (62 GB) a quiet start pinned 50.2 GB and the host thrashed (3,918 major faults a second,
        612 MB of the engine on swap). The SYCL setup writes the HIP setup's 16 GB with two or more cards and 8 with
        one (three interleaved pairs on one B60: 8.2 to 8.5 against 5.5 to 6.0 tokens/s, 6.1 to 7.8 GB of RAM still
        available to the system); the user's --env still wins."""
        m = self.machine()
        self.oneapi_installed(m)
        pc = maya.check_pc(m.a, "glm")
        self.assertEqual(pc["backend"], "sycl")
        p = maya.write_config(m.a, pc, {}, m.root / "pack", "test", 8192, m.root / "data", None)
        env = maya.read_json(p)["env"]
        self.assertEqual(env["MAYA_GLM_RAM_HEADROOM_GB"], "8")
        self.assertEqual(env["MAYA_GLM_RESERVE_MB"], "2048")
        m.a.gpu, m.a.gpus = None, "0,2"                         # two cards: the HIP setup's 16
        with patch.object(maya, "say"), patch.object(maya, "ok"):
            two = maya.check_pc(m.a, "glm")
        p = maya.write_config(m.a, two, {}, m.root / "pack", "test", 8192, m.root / "data", None)
        self.assertEqual(maya.read_json(p)["env"]["MAYA_GLM_RAM_HEADROOM_GB"], "16")
        m.a.gpu, m.a.gpus = None, None                          # one card again for the user's setting
        given = SimpleNamespace(**{**vars(m.a), "env": ["MAYA_GLM_RAM_HEADROOM_GB=10"]})
        p = maya.write_config(given, pc, {}, m.root / "pack", "test", 8192, m.root / "data", None)
        self.assertEqual(maya.read_json(p)["env"]["MAYA_GLM_RAM_HEADROOM_GB"], "10")

    def test_the_sycl_backend_is_never_given_the_cuda_tuning(self):
        """The calibration store and the tuning that fills it are CUDA's (the setup sends HIP and Metal past both): on
        the SYCL backend no saved tuning is looked up, so nothing asks NVIDIA for its cards to key one."""
        with patch.object(maya, "hardware_key",
                          side_effect=AssertionError("the SYCL backend must not look up a CUDA calibration")):
            self.assertIsNone(maya.saved_calibration({"backend": "sycl", "gpu": [0]}, any_context=True))

    def test_the_engine_builds_ahead_of_time_with_oneapi_in_its_own_folder(self):
        m = self.machine()
        self.oneapi_installed(m)
        for part in ("compiler", "mkl"):
            (m.oneapi / part / "latest" / "lib").mkdir(parents=True)
        maya.select_build_backend("sycl")
        maya.BUILD.mkdir(parents=True)
        llama = m.root / "third_party" / "llama.cpp"
        runs = []
        with patch.object(maya, "venv_tool", return_value=None), patch.object(maya.shutil, "which", return_value="/usr/bin/ninja"), \
             patch.object(maya, "oneapi_env", return_value={"PATH": "/opt/oneapi/bin"}), \
             patch.object(maya, "cmake_steps", side_effect=lambda conf, build, env, *a: runs.append((conf, build, env))), \
             patch.object(maya.S, "say"):
            meta = maya.compile_engine_sycl(
                {"oneapi": str(m.oneapi), "gpus": [{"index": 0, "name": "Intel Arc Pro B60", "vram_gb": 23.9,
                                                       "devid": "e211", "pci": "0000:03:00.0"}]},
                llama, "abcd1234")
        assert meta is not None
        conf, build, env = runs[0]
        self.assertEqual(conf, ["/usr/bin/cmake", "-S", str(m.root / "sycl"), "-B", str(m.root / "build-sycl-aot"),
                                "-G", "Ninja", "-DCMAKE_MAKE_PROGRAM=/usr/bin/ninja", "-DCMAKE_BUILD_TYPE=Release",
                                "-DCMAKE_C_COMPILER=icx", "-DCMAKE_CXX_COMPILER=icpx", "-DMAYA_SYCL_AOT=bmg-g21",
                                "-DMAYA_SYCL_ENGINE=ON", f"-DMAYA_GGML_DIR={llama.as_posix()}"])
        self.assertEqual(build[:6], ["/usr/bin/cmake", "--build", str(m.root / "build-sycl-aot"), "--target", "maya", "-j"])
        self.assertEqual(env, {"PATH": "/opt/oneapi/bin"})
        self.assertEqual(meta["lib_dirs"], [str(m.oneapi / "compiler" / "latest" / "lib"),
                                            str(m.oneapi / "mkl" / "latest" / "lib")])
        stamp = json.loads((m.root / "build-sycl-aot" / "MAYA-BUILD.json").read_text())
        self.assertEqual((stamp["backend"], stamp["src"], stamp["oneapi"], stamp["aot"], stamp["targets"]),
                         ("sycl", "abcd1234", str(m.oneapi), ["bmg-g21"], ["maya"]))

    def test_refresh_rebuilds_a_changed_sycl_engine(self):
        m = self.machine()
        maya.select_build_backend("sycl")
        maya.BUILD.mkdir(parents=True)
        (m.oneapi / "setvars.sh").touch()
        (m.root / "llama.cpp" / "ggml").mkdir(parents=True)
        (m.root / "llama.cpp" / "ggml" / "CMakeLists.txt").touch()
        maya.STAMP.write_text(json.dumps({"backend": "sycl", "src": "old", "oneapi": str(m.oneapi),
                                          "llama": str(m.root / "llama.cpp"), "aot": ["bmg-g21"]}))
        with patch.object(maya.S, "source_hash", return_value="new"), \
             patch.object(maya, "compile_engine_sycl") as compile_:
            maya.refresh_engine({"backend": "sycl", "exe": str(maya.EXE), "gpu": [1]})
        compile_.assert_called_once_with({"oneapi": str(m.oneapi), "aot": ["bmg-g21"], "gpus": [{"index": 1}]},
                                         m.root / "llama.cpp", "new", soft=True, target="maya")

    def test_refresh_without_oneapi_stops(self):
        self.machine()
        maya.select_build_backend("sycl")
        maya.BUILD.mkdir(parents=True)
        maya.STAMP.write_text(json.dumps({"backend": "sycl", "src": "old", "oneapi": "/gone/oneapi"}))
        with patch.object(maya.S, "source_hash", return_value="new"), \
             patch.object(maya, "compile_engine_sycl", side_effect=AssertionError("nothing to compile")), \
             patch.object(maya, "fail", side_effect=SystemExit(1)) as stop:
            with self.assertRaises(SystemExit):
                maya.refresh_engine({"backend": "sycl", "exe": str(maya.EXE)})
        self.assertIn("not started", stop.call_args.args[0])
        self.assertIn("--setup --rebuild", stop.call_args.args[1])

    def test_other_models_and_systems_are_refused_and_parallel_is_taken(self):
        m = self.machine()
        with patch.object(maya.S, "say") as refused, self.assertRaises(SystemExit):
            maya.check_pc(m.a, "minimax")
        self.assertIn("[X]  Maya's SYCL backend runs GLM-5.3-Flash and DeepSeek-V4.1-Flash-1017 only so far", said(refused))
        with patch.object(maya.sys, "platform", "win32"), patch.object(maya, "say"), self.assertRaises(SystemExit):
            maya.check_pc(m.a)
        self.oneapi_installed(m)
        m.a.parallel = 2
        with patch.object(maya, "ok") as noted:
            self.assertEqual(maya.check_pc(m.a)["backend"], "sycl")    # taken, as on the CUDA and HIP builds
        self.assertIn("answers at once: 2 (--parallel: the engine decodes several conversations together)", said(noted))
        with patch.object(maya, "ok") as noted:
            maya.check_pc(m.a, "deepseek")
        self.assertNotIn("answers at once", said(noted))    # (DeepSeek's setup says it when it writes its config)
        m.a.parallel = None
        self.assertEqual(maya.check_pc(m.a, "glm")["backend"], "sycl")    # GLM-5.3-Flash: the model it takes
        self.assertEqual(maya.check_pc(m.a, "deepseek")["backend"], "sycl")    # and DeepSeek-V4.1-Flash-1017

    def test_the_setup_writes_parallel_into_the_glm_config(self):
        """--parallel above 1 is a setting of the SYCL backend too (measured on the Arc Pro B60 on 2026-12-05: four and
        six conversations at once through Maya's server, every arithmetic answer right and no cross-talk in Maya's
        concurrent check): given at a setup it is written into the config, as on the CUDA and HIP builds."""
        m = self.machine()
        self.oneapi_installed(m)
        m.a.parallel = 2
        p = maya.write_config(m.a, maya.check_pc(m.a, "glm"), {}, m.root / "pack", "test", 8192, m.root / "data", None)
        self.assertEqual(maya.flag_value(maya.read_json(p)["args"], "--parallel"), "2")

    def test_check_through_the_command_line_names_the_setup(self):
        with patch.object(maya, "configs", return_value=[]), patch.dict(os.environ, MAYA_SH="1"), \
             patch.object(sys, "argv", ["maya.py", "--backend", "sycl", "--check"]), \
             patch.object(maya, "check_pc", return_value={"backend": "sycl", "gpus": [{"index": 0}]}), \
             patch.object(maya, "say") as say:
            self.assertEqual(maya.main(), 0)
        self.assertIn("This PC can run Maya on Intel (SYCL: experimental, text only). Run ./maya.sh --backend sycl "
                      "--gpu 0 to set it up.", said(say))

    def test_check_with_two_cards_names_the_split_in_the_setup_it_names(self):
        with patch.object(maya, "configs", return_value=[]), patch.dict(os.environ, MAYA_SH="1"), \
             patch.object(sys, "argv", ["maya.py", "--backend", "sycl", "--gpus", "0,2", "--check"]), \
             patch.object(maya, "check_pc", return_value={"backend": "sycl", "gpus": [{"index": 0}, {"index": 2}]}), \
             patch.object(maya, "say") as say:
            self.assertEqual(maya.main(), 0)
        self.assertIn("Run ./maya.sh --backend sycl --gpus 0,2 to set it up.", said(say))


class SyclLinkModeTests(unittest.TestCase):
    """--mixed-gpus on for a GLM config on the SYCL backend: the link mode is the user's choice there (no speed check
    starts on its own, as it may on an AMD GPU's config), and the message says who leads."""

    def test_the_link_mode_is_opt_in_on_a_sycl_lead_and_says_who_leads(self):
        cfg = {"exe": "/b/build-sycl/maya", "backend": "sycl", "gpu": [0], "args": ["--glm-pack", "/m/pack"]}
        with patch.object(maya, "mixed_why_not", return_value=None):
            self.assertFalse(maya.needs_link_calibration(dict(cfg)))
            self.assertTrue(maya.needs_link_calibration(dict(cfg, backend="hip", exe="/b/build-hip/maya")))
        said = io.StringIO()
        with patch.object(maya, "warn"), contextlib.redirect_stdout(said):
            maya.set_glm_mixed_gpus(cfg, "on")
        self.assertIs(cfg["mixed_gpus"], True)
        self.assertIn("--mixed-gpus on: the Intel card(s) lead, the AMD GPU computes the other experts", said.getvalue())


class SyclBenchCardsTests(unittest.TestCase):
    """maya.py --bench names this backend's cards as the runtime numbers them (a config's numbers), with the kernel's
    driver; sysfs numbers them otherwise (card2, card10 here)."""

    def test_the_bench_names_the_cards_as_the_runtime_numbers_them(self):
        cards = [{"index": 2, "sysfs": 2, "pci": "0000:13:00.0", "name": "Intel Arc Pro B60", "vram_gb": 24.0,
                  "arch": "xe", "devid": "e211"},
                 {"index": 10, "sysfs": 10, "pci": "0000:03:00.0", "name": "Intel Arc Pro B60", "vram_gb": 24.0,
                  "arch": "xe", "devid": "e211"}]
        with patch.object(maya, "intel_gpus", return_value=cards), \
             patch.object(maya, "sycl_level_zero_gpus", return_value=[(0, "0000:03:00.0", "e211"),
                                                                      (1, "0000:13:00.0", "e211")]):
            found = maya.sycl_runtime_cards()
        self.assertEqual([(g["index"], g["pci"], g["name"], g["vram_gb"]) for g in found],
                         [(0, "0000:03:00.0", "Intel Arc Pro B60", 24.0), (1, "0000:13:00.0", "Intel Arc Pro B60", 24.0)])
        self.assertTrue(all(g["driver"].startswith("Linux ") for g in found), found[0]["driver"])


if __name__ == "__main__":
    unittest.main()
