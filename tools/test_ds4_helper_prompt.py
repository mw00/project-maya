"""Opt-in integration test. Point MAYA_TEST_DS4_HELPER_CONFIG at a HIP helper config with vision.
Run python -m unittest tools.test_ds4_helper_prompt on a free machine with both GPUs.
"""
import json
import os
from pathlib import Path
import re
import tempfile
import unittest


@unittest.skipUnless(os.environ.get("MAYA_TEST_DS4_HELPER_CONFIG"), "needs an installed DeepSeek helper layout")
class HelperPromptTests(unittest.TestCase):
    def test_prompt_grows_after_warmup(self):
        from serve.server import child_env, engine_args
        from tools.maya_bench import Session
        from tools.calibrate_ds4_tp import layout_env
        cfg = json.loads(Path(os.environ["MAYA_TEST_DS4_HELPER_CONFIG"]).read_text())
        env = child_env(cfg)
        self.assertEqual(env.get("MAYA_DS4_HELPER_PROMPT", env.get("DS4_HELPER_PROMPT")), "1")
        args = engine_args(cfg)
        # Use the default chunk size. Grow once, shrink, then exercise the retained scratch.
        for flag in ("--prefill-chunk", "--expert-profile"):
            if flag in args:
                i = args.index(flag)
                del args[i:i + 2]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "empty.dsi").write_bytes(b"DSI1" + bytes(4))
            env = layout_env(env, args, root)
            cmd = [cfg["exe"], "--serve", *args, "--expert-profile", str(root / "expert-profile.bin")]
            sizes = (2048, 6144, 2048, 6144)
            requests = []
            for i, n in enumerate(sizes):
                ids = ",".join(str(100 + i * 500 + t % 500) for t in range(n))
                requests.append(f"GENI 2 temperature=0 cold=1 logprobs=1 {root / 'empty.dsi'} {ids}")
            # QUIT cancels the current read. Wait for every DONE before writing the next request.
            session = Session(cmd, env, cfg["cwd"], root / "engine.log")
            try:
                self.assertFalse(session.multi, "test needs --parallel 1")
                for n, request in zip(sizes, requests):
                    session.p.stdin.write(request + "\n")
                    session.p.stdin.flush()
                    lp = 0
                    while True:
                        line = session.p.stdout.readline()
                        self.assertTrue(line, "engine exited before DONE")
                        self.assertFalse(line.startswith("ERR "), line)
                        lp += int(line.startswith("LP "))
                        if line.startswith("DONE "):
                            self.assertEqual(line.split()[1:3], ["2", str(n)], line)
                            self.assertEqual(lp, 2)
                            break
            finally:
                session.close()
                session.p.stdin.close()
                session.p.stdout.close()
            log = session.log_path.read_text()
            self.assertEqual(session.p.returncode, 0, log[-2000:])
        chunks = [int(n) for n in re.findall(r"prompt path ready \(chunk (\d+)", log)]
        self.assertGreaterEqual(len(chunks), 1, log[-2000:])
        self.assertGreaterEqual(max(chunks), 3072, log[-2000:])
