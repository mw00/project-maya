"""Download badges (.github/scripts/hf_badges.py): multi-repo sums, failure preservation and README parity."""
import importlib.util
import io
import re
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / ".github" / "scripts" / "hf_badges.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("hf_badges", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


B = _load_module()


class HfBadgesTest(unittest.TestCase):
    def test_sums_multi_repo_badges_and_writes_all_svgs(self):
        counts = {}
        i = 1
        for _, _, repos in B.BADGES:
            for repo in ((repos,) if isinstance(repos, str) else repos):
                counts[repo] = i * 1000 + i
                i += 1

        with tempfile.TemporaryDirectory() as td, patch.object(B, "downloads", side_effect=counts.__getitem__):
            out = Path(td)
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = B.main(out)
            self.assertEqual(rc, 0)
            self.assertEqual(
                sorted(p.name for p in out.iterdir()),
                sorted(f"{name}.svg" for name, _, _ in B.BADGES),
            )
            glm_expected = (
                counts["peasantsmith/GLM-5.3-Flash-Maya-GGUF"]
                + counts["peasantsmith/GLM-5.3-Flash-Maya-M-Derisked-IQ2_S-GGUF"]
            )
            qwen4_expected = (
                counts["peasantsmith/Qwen4-35B-A3B-FITQ"]
                + counts["peasantsmith/Qwen4-35B-A3B-Maya-GGUF"]
                + counts["peasantsmith/Qwen4-35B-A3B-Maya-Experimental-Kernel-FT"]
                + counts["peasantsmith/Qwen4-35B-A3B-exl3-4.0bpw"]
            )
            inkling_expected = (
                counts["peasantsmith/Inkling-2-Mini-Maya-GGUF"]
                + counts["peasantsmith/Inkling-2-Mini-exl3-4.0bpw"]
            )
            hy41_expected = counts["peasantsmith/Hy4.1-Flash-Maya-GGUF"]
            glm_svg = (out / "glm.svg").read_text(encoding="utf-8")
            qwen4_svg = (out / "qwen4.svg").read_text(encoding="utf-8")
            inkling_svg = (out / "inkling.svg").read_text(encoding="utf-8")
            hy41_svg = (out / "hy41.svg").read_text(encoding="utf-8")
            self.assertIn(f'aria-label="GLM-5.3-Flash Maya downloads: {glm_expected:,}"', glm_svg)
            self.assertIn(f">{glm_expected:,}</text>", glm_svg)
            self.assertIn(f'aria-label="Qwen4-35B-A3B Maya downloads: {qwen4_expected:,}"', qwen4_svg)
            self.assertIn(f">{qwen4_expected:,}</text>", qwen4_svg)
            self.assertIn(f'aria-label="Inkling 2 Mini Maya downloads: {inkling_expected:,}"', inkling_svg)
            self.assertIn(f">{inkling_expected:,}</text>", inkling_svg)
            self.assertIn(f'aria-label="Hy4.1-Flash Maya downloads: {hy41_expected:,}"', hy41_svg)
            self.assertIn(f">{hy41_expected:,}</text>", hy41_svg)
            self.assertFalse((out / "glm-m-derisked.svg").exists())

    def test_partial_sum_failure_keeps_previous_svg(self):
        # First repo of glm fails; second repo of qwen4 fails; all others succeed.
        def fake_downloads(repo: str) -> int:
            if repo in (
                "peasantsmith/GLM-5.3-Flash-Maya-GGUF",
                "peasantsmith/Qwen4-35B-A3B-Maya-GGUF",
            ):
                raise OSError("network blip")
            return 4200

        with tempfile.TemporaryDirectory() as td, patch.object(B, "downloads", side_effect=fake_downloads):
            out = Path(td)
            old_glm = "<svg>old glm</svg>\n"
            old_qwen4 = "<svg>old qwen4</svg>\n"
            (out / "glm.svg").write_text(old_glm, encoding="utf-8")
            (out / "qwen4.svg").write_text(old_qwen4, encoding="utf-8")

            stdout_buf, stderr_buf = io.StringIO(), io.StringIO()
            with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
                rc = B.main(out)

            self.assertEqual(rc, 0)
            self.assertEqual((out / "glm.svg").read_text(encoding="utf-8"), old_glm)
            self.assertEqual((out / "qwen4.svg").read_text(encoding="utf-8"), old_qwen4)
            self.assertIn(">4,200</text>", (out / "glm53.svg").read_text(encoding="utf-8"))
            self.assertIn("peasantsmith/GLM-5.3-Flash-Maya-GGUF", stderr_buf.getvalue())
            self.assertIn("peasantsmith/Qwen4-35B-A3B-Maya-GGUF", stderr_buf.getvalue())

    def test_all_failed_returns_nonzero_and_keeps_existing(self):
        with tempfile.TemporaryDirectory() as td, patch.object(B, "downloads", side_effect=OSError("offline")):
            out = Path(td)
            (out / "glm.svg").write_text("<svg>keep</svg>\n", encoding="utf-8")
            stderr_buf = io.StringIO()
            with redirect_stderr(stderr_buf):
                rc = B.main(out)
            self.assertEqual(rc, 1)
            self.assertEqual((out / "glm.svg").read_text(encoding="utf-8"), "<svg>keep</svg>\n")

    def test_badges_and_readmes_match(self):
        names = [name for name, _, _ in B.BADGES]
        self.assertEqual(len(names), len(set(names)))
        self.assertNotIn("glm-m-derisked", names)

        expected = []
        for name, label, repos in B.BADGES:
            repo_list = (repos,) if isinstance(repos, str) else tuple(repos)
            self.assertTrue(repo_list)
            expected.append((repo_list[0], name, label))

        pat = re.compile(
            r'<a href="https://huggingface\.co/([^"]+)">'
            r'<img src="https://raw\.githubusercontent\.com/mw00/project-maya/badges/([^"]+)\.svg" alt="([^"]+)"></a>'
        )
        for readme in ("README.md", "README.ja.md", "README.pt-BR.md", "README.zh-CN.md"):
            text = (ROOT / readme).read_text(encoding="utf-8")
            self.assertNotIn("glm-m-derisked", text, readme)
            found = pat.findall(text)
            self.assertEqual(found, expected, readme)


if __name__ == "__main__":
    unittest.main()
