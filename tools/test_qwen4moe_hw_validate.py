# SPDX-License-Identifier: Apache-2.0
# Project Maya - qwen4moe
"""tools/test_qwen4moe_hw_validate.py - the hardware validation harness (tools/qwen4/hw_validate.py, plan Step 9).

Without a GPU: the options and profiles, the GPU detection parsers, the three command forms, the token comparison and
its tie rule, the machine rules (locks, hot flag, temperature stop killing only our own children, free disk, files
restored), the dry run, resume, the report, and the GPU rows against a fake engine that speaks the stdio protocol:
"not_available" when the engine has no such backend (never "pass"), pass when its tokens equal the CPU's, fail when
they differ. With MAYA_TEST_Q4_ENGINE (a CPU maya-core) and the tiny GGUFs in bench/qwen4moe, rows c and speed run
on the real engine too.

    python -m pytest tools/test_qwen4moe_hw_validate.py -q
"""

from __future__ import annotations

import io
import json
import os
import re
import signal
import stat
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "qwen4"))
import hw_validate as H  # noqa: E402

NVIDIA_SMI = """0, Tesla V100-PCIE-32GB, 32768, 41, 570.86, 7.0
1, Tesla V100-PCIE-32GB, 32768, 39, 570.86, 7.0
2, Tesla V100-PCIE-32GB, 32768, 44, 570.86, 7.0
3, Quadro P400, 2048, 35, 570.86, 6.1
"""

ROCMINFO = """*******
Agent 1
*******
  Name:                    AMD Ryzen CPU
  Device Type:             CPU
*******
Agent 2
*******
  Name:                    gfx1151
  Marketing Name:          AMD Radeon Graphics
  Device Type:             GPU
"""

# a stand-in engine: the protocol's start, GEN -> T / LP / DONE, QUIT; tokens are a function of the prompt, and the
# environment makes it lack a backend (FAKE_NOT_BUILT), differ from the CPU (FAKE_SHIFT) or report a tie (FAKE_TIE)
FAKE_ENGINE = textwrap.dedent('''\
    import os, sys
    args = sys.argv[1:]
    backend = args[args.index("--backend") + 1] if "--backend" in args else "cpu"
    if "--help" in args:
        print("usage: fake --serve --model F"); sys.exit(0)
    if backend != "cpu" and os.environ.get("FAKE_NOT_BUILT"):
        sys.stderr.write("maya-core: error: the " + backend + " backend is not built into this maya-core yet\\n")
        sys.exit(1)
    mtp = "1" if ("--drafting" in args and args[args.index("--drafting") + 1] == "mtp"
                  and os.environ.get("FAKE_MTP")) else "0"
    print("INFO engine=fake engine_kind=qwen4moe arch=qwen4exp context=4096 mtp=" + mtp, flush=True)
    if os.environ.get("FAKE_PIDFILE"):
        open(os.environ["FAKE_PIDFILE"], "a").write("%d\\n" % os.getpid())
    print("READY 4096 stop pause", flush=True)
    for line in sys.stdin:
        f = line.split()
        if not f:
            continue
        if f[0] == "QUIT":
            sys.exit(0)
        if f[0] != "GEN":
            continue
        if os.environ.get("FAKE_SLOW"):
            import time; time.sleep(float(os.environ["FAKE_SLOW"]))
        n = int(f[1]); ids = [int(x) for x in f[-1].split(",")]
        for i in range(n):
            t = (sum(ids) + 7 * i) % 500
            if i == 3 and backend != "cpu" and os.environ.get("FAKE_SHIFT"):
                t += 1
            print("T %d" % t)
            gap = 0.0001 if (i == 3 and os.environ.get("FAKE_TIE")) else 1.5
            print("LP %d -0.100000 %d:-0.100000 %d:%.6f" % (t, t, t + 1, -0.1 - gap))
        acc, off = (n // 2, n) if mtp == "1" else (0, 0)
        ms = "0.0" if os.environ.get("FAKE_ZERO") else "2.0"
        print("DONE %d %d %s %s length %d %d 0 0 0" % (n, len(ids), ms, ms, acc, off), flush=True)
''')


def harness_args(tmp, *extra):
    return H.parse_args(["--repo", str(ROOT), "--out", str(Path(tmp) / "out"), "--tiny-dir", str(Path(tmp) / "tiny"),
                         "--build-root", str(Path(tmp) / "builds"), "--min-free-gb", "0", *extra])


class Options(unittest.TestCase):
    def test_profile_and_command_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            prof = Path(tmp) / "p.json"
            prof.write_text(json.dumps({"gpus": "0,1", "never-gpu": [3], "max_temp": 80, "lock": "/x/gpu0",
                                        "min_free_gb": 50}))
            a = H.parse_args(["--profile", str(prof), "--min-free-gb", "40"])
            self.assertEqual(a.gpus, [0, 1])
            self.assertEqual(a.never_gpu, [3])
            self.assertEqual(a.max_temp, 80)
            self.assertEqual(a.lock, ["/x/gpu0"])
            self.assertEqual(a.min_free_gb, 40.0)  # the command line wins
            prof.write_text(json.dumps({"no_such_option": 1}))
            with self.assertRaises(SystemExit), mock.patch("sys.stderr", io.StringIO()):
                H.parse_args(["--profile", str(prof)])

    def test_bad_lines(self):
        for argv in (["--gpus", "0,3", "--never-gpu", "3"], ["--rows", "a,zz"], ["--backends", "metal"],
                     ["--engine", "cuda"], ["--gpus", "x"]):
            with self.assertRaises(SystemExit, msg=argv), mock.patch("sys.stderr", io.StringIO()):
                H.parse_args(argv)
        a = H.parse_args(["--rows", "a,c", "--backends", "cpu,cuda", "--engine", "cpu=/e"])
        self.assertEqual((a.rows, a.backends, a.engine), (["a", "c"], ["cpu", "cuda"], {"cpu": "/e"}))


class Machine(unittest.TestCase):
    def test_nvidia_smi(self):
        g = H.parse_nvidia_smi(NVIDIA_SMI + "garbage\n")
        self.assertEqual([x["index"] for x in g], [0, 1, 2, 3])
        self.assertEqual(g[0]["arch"], "70")
        self.assertEqual(g[3]["arch"], "61")
        self.assertEqual(g[2]["temp_c"], 44.0)
        self.assertEqual(g[0]["memory_mib"], 32768)

    def test_rocminfo(self):
        self.assertEqual(H.parse_rocminfo(ROCMINFO), ["gfx1151"])
        self.assertEqual(H.parse_rocminfo(""), [])

    def test_sysfs(self):
        with tempfile.TemporaryDirectory() as tmp:
            dev = Path(tmp) / "card1" / "device"
            (dev / "hwmon" / "hwmon3").mkdir(parents=True)
            (dev / "vendor").write_text("0x1002\n")
            (dev / "device").write_text("0x1586\n")
            (dev / "hwmon" / "hwmon3" / "temp1_input").write_text("52000\n")
            (Path(tmp) / "card1-DP-1").mkdir()
            g = H.sysfs_gpus(tmp)
            self.assertEqual(len(g), 1)
            self.assertEqual((g[0]["vendor"], g[0]["backend"]), ("amd", "hip"))
            self.assertEqual(H.read_temps(g), [52.0])

    def test_auto_backends_need_gpu_and_toolchain(self):
        nv = H.parse_nvidia_smi(NVIDIA_SMI)
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(H, "detect_gpus", return_value=nv), \
                mock.patch.object(H, "toolchains", return_value={"cmake": "3.28", "cuda": "12.4"}):
            h = H.Harness(harness_args(tmp, "--never-gpu", "3"), out=io.StringIO())
            self.assertEqual(h.backends, ["cpu", "cuda"])
            self.assertEqual(h.gpu_env("cuda"), {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "0,1,2"})
            self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=70", h.configure_cmd("cuda"))
            self.assertEqual(h.engine_args("cuda")[-2:], ["--gpus", "0,1,2"])
            h2 = H.Harness(harness_args(tmp, "--gpus", "1"), out=io.StringIO())
            self.assertEqual(h2.gpu_env("cuda")["CUDA_VISIBLE_DEVICES"], "1")
            self.assertEqual(h2.engine_args("cuda")[-1], "0")  # the one visible GPU, inside the engine
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(H, "detect_gpus", return_value=[{"vendor": "intel", "backend": "sycl", "index": 0,
                                                                   "name": "igpu"}]), \
                mock.patch.object(H, "toolchains", return_value={"cmake": "3.28"}):
            self.assertEqual(H.Harness(harness_args(tmp), out=io.StringIO()).backends, ["cpu"])
        amd = [{"vendor": "amd", "backend": "hip", "index": i, "name": "gfx1151", "arch": "gfx1151"} for i in (0, 1)]
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(H, "detect_gpus", return_value=amd), \
                mock.patch.object(H, "toolchains", return_value={"cmake": "3.28", "hip": "6.4"}):
            h = H.Harness(harness_args(tmp, "--gpus", "1"), out=io.StringIO())
            env = h.gpu_env("hip")
            # one filter only: HIP numbers what ROCR leaves visible, so both set to "1" would select nothing
            self.assertEqual(env, {"HIP_VISIBLE_DEVICES": "1"} if os.name == "nt" else {"ROCR_VISIBLE_DEVICES": "1"})
            self.assertEqual(h.engine_args("hip")[-2:], ["--gpus", "0"])

    def test_sycl_ls(self):
        text = ("[opencl:cpu][opencl:0] Intel(R) OpenCL, Intel(R) Core(TM) Ultra 7 OpenCL 3.0 [2024.18.6.0.02]\n"
                "[level_zero:gpu][level_zero:0] Intel(R) oneAPI Unified Runtime over Level-Zero, Intel(R) Graphics "
                "12.71.4 [1.6.31294]\n"
                "[level_zero:gpu][level_zero:1] Intel(R) oneAPI Unified Runtime over Level-Zero, Intel(R) Arc(TM) "
                "A770 Graphics 12.55.8 [1.6.31294]\n")
        self.assertEqual(H.parse_sycl_ls(text), [(0, "Intel(R) Graphics"), (1, "Intel(R) Arc(TM) A770 Graphics")])
        old = "[ext_oneapi_level_zero:gpu:0] Intel(R) Level-Zero, Intel(R) Arc(TM) A750 Graphics 1.3 [1.3.26241]\n"
        self.assertEqual(H.parse_sycl_ls(old), [(0, "Intel(R) Arc(TM) A750 Graphics")])


class Commands(unittest.TestCase):
    def test_forms(self):
        cmd = ["ctest", "--test-dir", "/a b/c", "-R", "x|y"]
        env = {"CUDA_VISIBLE_DEVICES": "0,1"}
        self.assertEqual(H.show(cmd, env=env), "CUDA_VISIBLE_DEVICES=0,1 ctest --test-dir '/a b/c' -R 'x|y'")
        ps = H.show(cmd, env=env, shell="powershell")
        self.assertTrue(ps.startswith("$env:CUDA_VISIBLE_DEVICES=0,1; & ctest"), ps)
        self.assertIn("'/a b/c'", ps)
        self.assertTrue(H.show(cmd, shell="wsl").startswith("wsl -e bash -lc '"))

    def test_runner_kills_its_own_child(self):
        r = H.Runner()
        p = r.popen([sys.executable, "-c", "import time; time.sleep(60)"])
        self.assertIn(p.pid, r.procs)
        r.kill_all()
        self.assertIsNotNone(p.wait(timeout=10))
        r.forget(p)
        self.assertEqual(r.procs, {})

    def test_run_timeout(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = H.Runner()
            with self.assertRaises(TimeoutError):
                r.run([sys.executable, "-c", "import time; time.sleep(30)"], Path(tmp) / "l.log", timeout=1)
            rc, text = r.run([sys.executable, "-c", "print('hello')"], Path(tmp) / "l.log")
            self.assertEqual(rc, 0)
            self.assertIn("hello", text)
            self.assertEqual(r.procs, {})


class Tokens(unittest.TestCase):
    def test_compare(self):
        self.assertEqual(H.compare_tokens([1, 2, 3], [1, 2, 3]), (True, ""))
        ok, note = H.compare_tokens([1, 2, 3], [1, 5, 3])
        self.assertFalse(ok)
        self.assertIn("token 1", note)
        lps = [[(1, -0.1), (9, -2.0)], [(2, -0.5), (5, -0.5005)], [(3, -0.1), (4, -3)]]
        ok, note = H.compare_tokens([1, 2, 3], [1, 5, 7], lps)
        self.assertTrue(ok)
        self.assertIn("tie at token 1", note)
        lps[1] = [(2, -0.5), (5, -0.6)]
        self.assertFalse(H.compare_tokens([1, 2, 3], [1, 5, 7], lps)[0])
        self.assertFalse(H.compare_tokens([1, 2], [1, 2, 3])[0])


class Rules(unittest.TestCase):
    def guard(self, tmp, *extra):
        a = harness_args(tmp, *extra)
        return H.Guard(a, [], H.Runner(), lambda s: None)

    def test_locks(self):
        with tempfile.TemporaryDirectory() as tmp:
            lock = Path(tmp) / "gpu0"
            g1 = self.guard(tmp, "--lock", str(lock))
            g1.take_locks()
            self.assertTrue(lock.read_text().startswith(g1.note))
            g2 = self.guard(tmp, "--lock", str(lock))
            g2.note = "someone else"
            self.assertEqual(len(g2.held_by_others()), 1)
            with self.assertRaises(RuntimeError):
                g2.take_locks()
            self.assertTrue(lock.exists())
            g2.release_locks()
            self.assertTrue(lock.exists())  # never removes a lock it does not hold
            g1.release_locks()
            self.assertFalse(lock.exists())
            lock.write_text("taken by hand\n")
            g3 = self.guard(tmp, "--lock", str(lock), "--lock-held-ok")
            g3.take_locks()
            g3.release_locks()
            self.assertEqual(lock.read_text(), "taken by hand\n")

    def test_hot_flag_and_disk(self):
        with tempfile.TemporaryDirectory() as tmp:
            flag = Path(tmp) / "hot"
            g = self.guard(tmp, "--hot-flag", str(flag))
            g.check()
            flag.write_text("")
            with self.assertRaises(H.Abort):
                g.check()
            g = self.guard(tmp, "--min-free-gb", "1e9")
            with self.assertRaises(H.Abort):
                g.disk_ok(tmp)

    def test_temperature_stop_kills_our_child(self):
        with tempfile.TemporaryDirectory() as tmp:
            g = self.guard(tmp, "--max-temp", "80", "--temp-poll", "0.2",
                           "--temp-cmd", f"{sys.executable} -c \"print('GPU0 41 GPU1 81')\"")
            self.assertEqual(g.temp_source(), "--temp-cmd")
            self.assertEqual(g.temperatures(), [0.0, 41.0, 1.0, 81.0])
            p = g.runner.popen([sys.executable, "-c", "import time; time.sleep(60)"])
            g.start_watch()
            t0 = time.monotonic()
            while p.poll() is None and time.monotonic() - t0 < 15:
                time.sleep(0.1)
            g.stop_watch()
            self.assertIsNotNone(p.poll(), "the child was not killed")
            self.assertIn("81", g.stop_reason)
            with self.assertRaises(H.Abort):
                g.check()

    def test_restore(self):
        with tempfile.TemporaryDirectory() as tmp:
            kept, absent = Path(tmp) / ".wslconfig", Path(tmp) / "new.cfg"
            kept.write_text("[wsl2]\nmemory=16GB\n")
            g = self.guard(tmp, "--restore-file", str(kept), "--restore-file", str(absent))
            g.save_files(Path(tmp) / "out")
            kept.write_text("[wsl2]\nmemory=48GB\n")
            absent.write_text("x")
            done = g.restore_files()
            self.assertEqual(kept.read_text(), "[wsl2]\nmemory=16GB\n")
            self.assertFalse(absent.exists())
            self.assertEqual(len(done), 2)
            self.assertEqual(g.restore_files(), [])  # nothing changed since


class FakeEngineRuns(unittest.TestCase):
    """GPU rows against the stand-in engine (no GPU, no toolchain)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = Path(self.tmp.name)
        self.fake = t / "fake-engine"
        script = t / "fake_engine.py"
        script.write_text(FAKE_ENGINE)
        if os.name == "nt":  # no shebangs: a .cmd shim starts the interpreter on the script
            self.fake = t / "fake-engine.cmd"
            self.fake.write_text(f'@"{sys.executable}" "{script}" %*\r\n')
        else:
            self.fake.write_text(f"#!{sys.executable}\n" + FAKE_ENGINE)
            self.fake.chmod(self.fake.stat().st_mode | stat.S_IEXEC)
        (t / "tiny").mkdir()
        for n in ("q4tiny-full.gguf", "q4tiny-wide.gguf", "q4tiny-dense.gguf"):
            (t / "tiny" / n).write_bytes(b"GGUF")
        self.lock = t / "gpu0"
        self.env = mock.patch.dict(os.environ, {k: "" for k in ("FAKE_NOT_BUILT", "FAKE_SHIFT", "FAKE_TIE",
                                                                  "FAKE_MTP", "FAKE_PIDFILE", "FAKE_SLOW",
                                                                  "FAKE_ZERO")})
        self.env.start()
        self.patches = [mock.patch.object(H, "detect_gpus", return_value=[]),
                        mock.patch.object(H, "toolchains", return_value={"cmake": "3.28"})]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.env.stop()
        self.tmp.cleanup()

    def run_rows(self, rows, *extra):
        a = harness_args(self.tmp.name, "--backends", "cpu,cuda", "--rows", rows, "--gpus", "0",
                         "--no-quiet-check", "--lock", str(self.lock), "--engine", f"cpu={self.fake}",
                         "--engine", f"cuda={self.fake}", *extra)
        h = H.Harness(a, out=io.StringIO())
        rc = h.run()
        return rc, h, {k: v["status"] for k, v in h.results.items()}

    def test_missing_backend_is_not_available(self):
        os.environ["FAKE_NOT_BUILT"] = "1"
        rc, h, st = self.run_rows("a,b,c,f,speed")
        for k in ("a-cuda", "b-cuda", "c-cuda", "f-cuda", "speed-cuda"):
            self.assertEqual(st[k], "not_available", (k, h.results[k]["reason"]))
        self.assertIn("no cuda backend yet", h.results["c-cuda"]["reason"])
        self.assertEqual(st["c-cpu"], "not_available")  # no ctest build dir for the goldens: a prerequisite, no pass
        self.assertIn("tiny GGUFs", h.results["c-cpu"]["reason"])  # the token checks still ran
        self.assertEqual(st["a-cpu"], "not_available")
        self.assertEqual(st["speed-cpu"], "pass")
        self.assertFalse(self.lock.exists(), "the lock was not released")
        rep = json.loads((h.outdir / "report.json").read_text())
        self.assertEqual(rep["counts"]["not_available"], 8)  # the 5 cuda items, a-cpu, c-cpu, f-cpu
        md = (h.outdir / "report.md").read_text()
        self.assertIn("| c | not_available | not_available |", md)
        self.assertEqual(rc, 1)
        rc, h, st = self.run_rows("build", "--backends", "cuda")  # no nvcc
        self.assertEqual(st["build-cuda"], "not_available")

    def test_gpu_tokens_against_cpu(self):
        rc, h, st = self.run_rows("c,d,speed")
        self.assertEqual(st["c-cuda"], "pass", h.results["c-cuda"]["reason"])
        self.assertEqual(st["d-cuda"], "not_run")  # no --model
        self.assertEqual(st["speed-cuda"], "pass")
        self.assertIn("decode", h.results["speed-cuda"]["reason"])
        os.environ["FAKE_SHIFT"] = "1"
        rc, h, st = self.run_rows("c")
        self.assertEqual(st["c-cuda"], "fail")
        self.assertIn("cuda != cpu", h.results["c-cuda"]["reason"])
        os.environ["FAKE_TIE"] = "1"
        rc, h, st = self.run_rows("c")
        self.assertEqual(st["c-cuda"], "pass", h.results["c-cuda"]["reason"])
        self.assertIn("tie at token 3", h.results["c-cuda"]["reason"])

    def test_mtp(self):
        rc, h, st = self.run_rows("f")
        self.assertEqual(st["f-cuda"], "not_available")
        self.assertIn("drafts nothing", h.results["f-cuda"]["reason"])
        os.environ["FAKE_MTP"] = "1"
        rc, h, st = self.run_rows("f")
        self.assertEqual(st["f-cuda"], "pass", h.results["f-cuda"]["reason"])

    def test_pictures_require_projector_and_api_answers(self):
        from maya_app.tok import bytes_to_unicode, write_gguf_metadata
        vocab = list(bytes_to_unicode().values()) + [f"<tok{i}>" for i in range(256, 500)]
        (Path(self.tmp.name) / "tiny" / "q4tiny-full.gguf").write_bytes(
            write_gguf_metadata({"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.tokens": vocab}))
        rc, h, st = self.run_rows("j,api")
        self.assertEqual(st["j-cuda"], "not_available")
        self.assertIn("--mmproj", h.results["j-cuda"]["reason"])
        self.assertEqual(st["api-cpu"], "pass", h.results["api-cpu"]["reason"])

    def test_no_gpu_is_not_run(self):
        a = harness_args(self.tmp.name, "--backends", "cuda", "--rows", "c", "--engine", f"cuda={self.fake}")
        h = H.Harness(a, out=io.StringIO())
        h.run()
        self.assertEqual(h.results["c-cuda"]["status"], "not_run")

    def test_ctest_known_failures(self):
        b = Path(self.tmp.name) / "builds" / "build-q4-hw-cpu"
        b.mkdir(parents=True)
        py = sys.executable.replace("\\", "/")
        (b / "CTestTestfile.cmake").write_text(f'add_test(q4_test_ok "{py}" "-c" "pass")\n'
                                               f'add_test(q4_test_ref "{py}" "-c" "raise SystemExit(1)")\n')
        rc, h, st = self.run_rows("a", "--backends", "cpu")
        self.assertEqual(st["a-cpu"], "fail")
        self.assertIn("q4_test_ref", h.results["a-cpu"]["reason"])
        rc, h, st = self.run_rows("a", "--backends", "cpu", "--known-fail", "q4_test_ref")
        self.assertEqual(st["a-cpu"], "known_fail", h.results["a-cpu"]["reason"])
        self.assertEqual(rc, 0)
        rc, h, st = self.run_rows("c", "--backends", "cpu")
        self.assertEqual(st["c-cpu"], "fail")  # q4_test_ref is one of the goldens' tests
        rc, h, st = self.run_rows("c", "--backends", "cpu", "--known-fail", "q4_test_ref")
        self.assertEqual(st["c-cpu"], "known_fail", h.results["c-cpu"]["reason"])  # never shown as a pass
        self.assertEqual(rc, 0)
        (b / "CTestTestfile.cmake").write_text("")
        rc, h, st = self.run_rows("a", "--backends", "cpu")
        self.assertEqual(st["a-cpu"], "not_available")  # zero tests never pass

    def test_resume_and_hot_stop(self):
        rc, h, st = self.run_rows("speed")
        self.assertEqual(st["speed-cpu"], "pass")
        with mock.patch.object(H.Harness, "row_speed", side_effect=AssertionError("ran again")):
            rc, h, st = self.run_rows("speed", "--resume")
        self.assertEqual(st["speed-cpu"], "pass")
        flag = Path(self.tmp.name) / "hot"
        flag.write_text("")
        rc, h, st = self.run_rows("c,speed", "--hot-flag", str(flag))
        self.assertEqual(st["c-cpu"], "stopped")
        self.assertEqual(st["speed-cuda"], "not_run")
        self.assertEqual(rc, 1)

    def test_resume_needs_the_same_options(self):
        rc, h, st = self.run_rows("speed")
        self.assertEqual(st["speed-cpu"], "pass")
        with mock.patch.object(H.Harness, "row_speed", return_value=("pass", "ran again", {})) as m:
            rc, h, st = self.run_rows("speed", "--resume", "--tokens", "5")
        self.assertEqual(m.call_count, 2)  # another --tokens: both items measured again, nothing kept
        self.assertEqual(h.results["speed-cpu"]["options"]["tokens"], 5)
        model = Path(self.tmp.name) / "real.gguf"
        model.write_bytes(b"GGUF")
        with mock.patch.object(H.Harness, "row_speed", return_value=("pass", "ran again", {})) as m:
            self.run_rows("speed", "--resume", "--tokens", "5", "--model", str(model))
        self.assertEqual(m.call_count, 2)  # a --model now: the tiny-only passes are not kept

    def test_max_temp_without_a_reading_is_not_run(self):
        # --gpus 0 with no GPU detected: a made-up entry without a vendor, so nothing reads its temperature
        rc, h, st = self.run_rows("speed", "--max-temp", "80")
        self.assertEqual(st["speed-cuda"], "not_run")
        self.assertIn("no temperature source", h.results["speed-cuda"]["reason"])
        self.assertEqual(st["speed-cpu"], "pass")
        self.assertFalse(self.lock.exists())
        rc, h, st = self.run_rows("speed", "--max-temp", "80", "--temp-cmd", f"{sys.executable} -c pass")
        self.assertEqual(st["speed-cuda"], "not_run")
        self.assertIn("no number", h.results["speed-cuda"]["reason"])
        rc, h, st = self.run_rows("speed", "--max-temp", "80", "--temp-cmd", f"{sys.executable} -c 'print(45)'")
        self.assertEqual(st["speed-cuda"], "pass", h.results["speed-cuda"]["reason"])
        rc, h, st = self.run_rows("speed", "--max-temp", "40", "--temp-cmd", f"{sys.executable} -c 'print(45)'")
        self.assertEqual(st["speed-cuda"], "stopped")  # too hot at the first read: never started

    def test_hot_flag_stops_a_running_item(self):
        os.environ["FAKE_SLOW"] = "60"
        flag = Path(self.tmp.name) / "hot"
        timer = threading.Timer(1.0, flag.write_text, args=("",))
        timer.start()
        t0 = time.monotonic()
        try:
            rc, h, st = self.run_rows("speed", "--backends", "cpu", "--temp-poll", "0.2", "--hot-flag", str(flag))
        finally:
            timer.cancel()
        self.assertLess(time.monotonic() - t0, 30, "the engine was not killed when the flag appeared")
        self.assertEqual(st["speed-cpu"], "stopped", h.results["speed-cpu"]["reason"])
        self.assertEqual(h.runner.procs, {})

    @unittest.skipIf(os.name == "nt", "POSIX signals")
    def test_hangup_cleans_up(self):
        t = Path(self.tmp.name)
        pids = t / "pids"
        env = dict(os.environ, FAKE_SLOW="120", FAKE_PIDFILE=str(pids))
        cmd = [sys.executable, str(ROOT / "tools" / "qwen4" / "hw_validate.py"), "--repo", str(ROOT), "--out",
               str(t / "out"), "--tiny-dir", str(t / "tiny"), "--build-root", str(t / "builds"), "--min-free-gb", "0",
               "--backends", "cuda", "--gpus", "0", "--rows", "speed", "--no-quiet-check", "--lock", str(self.lock),
               "--engine", f"cuda={self.fake}"]
        p = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            t0 = time.monotonic()
            while not (self.lock.exists() and pids.exists() and pids.read_text().strip()):
                self.assertLess(time.monotonic() - t0, 60, "the harness never started the engine")
                time.sleep(0.1)
            p.send_signal(signal.SIGHUP)
            p.wait(timeout=30)
        finally:
            if p.poll() is None:
                p.kill()
        self.assertFalse(self.lock.exists(), "the lock outlived a hangup")
        for pid in map(int, pids.read_text().split()):
            t0 = time.monotonic()
            while time.monotonic() - t0 < 10:
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    break
                time.sleep(0.1)
            else:
                self.fail(f"the engine {pid} outlived a hangup")
        self.assertTrue((t / "out" / "report.json").is_file())

    def test_engine_start_failure_leaks_nothing(self):
        os.environ["FAKE_NOT_BUILT"] = "1"
        r = H.Runner()
        fds = Path("/proc/self/fd")
        before = len(list(fds.iterdir())) if fds.is_dir() else None
        for _ in range(3):
            with self.assertRaises(H.EngineError):
                H.Engine(r, self.fake, "m.gguf", ["--backend", "cuda"], Path(self.tmp.name) / "e.log")
        self.assertEqual(r.procs, {})
        if before is not None:
            self.assertLessEqual(len(list(fds.iterdir())), before)

    def test_real_contract_not_measured_is_no_pass(self):
        model = Path(self.tmp.name) / "real.gguf"
        model.write_bytes(b"GGUF")
        part = lambda self_, it, g: ("pass", "3 passed in 1s") if "tiny" in str(g) else (  # noqa: E731
            "not_run", "every contract test was skipped: 3 skipped in 1s")
        with mock.patch.object(H.Harness, "contract", part):
            rc, h, st = self.run_rows("b", "--backends", "cpu", "--model", str(model))
        self.assertEqual(st["b-cpu"], "not_run", h.results["b-cpu"]["reason"])

    def test_real_model_on_cpu_is_not_a_bare_pass(self):
        model = Path(self.tmp.name) / "other.gguf"
        model.write_bytes(b"GGUF")
        tok = mock.Mock()
        tok.decode = lambda ids: " ".join(map(str, ids))
        with mock.patch.object(H.Harness, "real_prompts", return_value=([[1, 2, 3], [4, 5], [6]], tok)):
            rc, h, st = self.run_rows("d", "--backends", "cpu", "--model", str(model))
        self.assertEqual(st["d-cpu"], "not_run", h.results["d-cpu"]["reason"])
        self.assertIn("not compared", h.results["d-cpu"]["reason"])

    def test_speed_without_a_measurement_fails(self):
        os.environ["FAKE_ZERO"] = "1"
        rc, h, st = self.run_rows("speed", "--backends", "cpu")
        self.assertEqual(st["speed-cpu"], "fail", h.results["speed-cpu"]["reason"])

    def test_picture_path_without_spaces(self):
        h = H.Harness(harness_args(self.tmp.name), out=io.StringIO())
        d = Path(self.tmp.name) / "a folder"
        d.mkdir()
        pic = d / "p.ppm"
        pic.write_bytes(b"P6 1 1 255\n\x00\x00\x00")
        got = h.spaceless(pic)
        if got is not None:
            try:
                self.assertNotRegex(str(got), r"\s")
                self.assertEqual(got.read_bytes(), pic.read_bytes())
            finally:
                got.unlink()
        plain = Path(self.tmp.name) / "p.ppm"
        plain.write_bytes(b"x")
        if not re.search(r"\s", str(plain.resolve())):
            self.assertEqual(h.spaceless(plain), plain.resolve())

    def test_dry_run_runs_nothing(self):
        nv = H.parse_nvidia_smi(NVIDIA_SMI)
        out = io.StringIO()
        real_which = H.shutil.which                      # (the PC running the test may have no nvidia-smi: CI)
        with mock.patch.object(H.shutil, "which",
                               side_effect=lambda n, *a, **k: "/usr/bin/nvidia-smi" if n == "nvidia-smi"
                               else real_which(n, *a, **k)), \
                mock.patch.object(H, "detect_gpus", return_value=nv), \
                mock.patch.object(H, "toolchains", return_value={"cmake": "3.28", "cuda": "12.4"}), \
                mock.patch.object(H.Runner, "popen", side_effect=AssertionError("a dry run started a process")):
            a = harness_args(self.tmp.name, "--dry-run", "--never-gpu", "3", "--max-temp", "80", "--shell",
                             "powershell")
            h = H.Harness(a, out=out)
            self.assertEqual(h.dry_run(), 0)
        text = out.getvalue()
        for row in H.ROWS:
            self.assertIn(f"[{row}-cuda]", text)
        self.assertIn("expected time", text)
        self.assertIn("disk:", text)
        self.assertIn("$env:CUDA_VISIBLE_DEVICES=0,1,2", text)
        self.assertIn("read by nvidia-smi", text)
        self.assertFalse((Path(self.tmp.name) / "out").exists())


@unittest.skipUnless(os.environ.get("MAYA_TEST_Q4_ENGINE") and (ROOT / "bench/qwen4moe/q4tiny-full.gguf").is_file(),
                     "set MAYA_TEST_Q4_ENGINE (a CPU maya-core) with the tiny GGUFs in bench/qwen4moe")
class RealEngineCpu(unittest.TestCase):
    def test_rows_c_and_speed(self):
        with tempfile.TemporaryDirectory() as tmp:
            # --build-root without a ctest build: the goldens are not_available, the token checks still run
            a = H.parse_args(["--repo", str(ROOT), "--out", tmp, "--backends", "cpu", "--rows", "c,f,j,speed",
                              "--engine", "cpu=" + os.environ["MAYA_TEST_Q4_ENGINE"], "--min-free-gb", "0",
                              "--build-root", tmp])
            h = H.Harness(a, out=io.StringIO())
            h.run()
            st = {k: v["status"] for k, v in h.results.items()}
            self.assertEqual(st["c-cpu"], "not_available", h.results["c-cpu"]["reason"])
            self.assertIn("tiny GGUFs", h.results["c-cpu"]["reason"])  # every fixture's token checks passed
            self.assertEqual(st["speed-cpu"], "pass", h.results["speed-cpu"]["reason"])
            self.assertEqual(st["f-cpu"], "pass", h.results["f-cpu"]["reason"])  # the tiny model's MTP block drafts
            # the tiny model keeps no draft (random MTP weights), so row f checks the rejection path only; kept
            # drafts are covered by test_draft.cpp's oracle head
            self.assertGreater(h.results["f-cpu"]["details"]["drafts_offered"], 0)
            # pictures: the engine takes --mmproj now; this run gives none, so the row is not run (and says why)
            self.assertIn(st["j-cpu"], ("not_run", "not_available"), h.results["j-cpu"]["reason"])
            if st["j-cpu"] == "not_run":
                self.assertIn("--mmproj", h.results["j-cpu"]["reason"])


if __name__ == "__main__":
    unittest.main()
