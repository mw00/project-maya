"""Static check: no per-call std::getenv on the DS4 CPU lane or shared CPU kernel hot paths (#1525).

On Windows the CRT's getenv() acquires a process-wide lock and scans the environment block, so
calling it per work chunk from worker threads serialises the CPU lane. Every environment read on
these hot paths must sit inside a function-local static initializer or std::call_once block.
"""
from __future__ import annotations

import pathlib
import re
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent

# Hot-path per-call functions in the DS4 CPU lane and shared CPU kernels.
# Inside each function, any std::getenv call must be inside a `static const` initializer or `std::call_once`.
HOT_FUNCTIONS = {
    "src/ds4/ds4_iq_cpu.cpp": [
        "bool own(int type)",
        "bool own_nt(int type, int nt)",
        "void iq_cpu_gate_up(",
        "void iq_cpu_down(",
        "void iq_cpu_q4x_gate_up(",
        "void iq_cpu_q4x_down(",
        "void iq_rows_n(",
    ],
    "src/ds4/ds4_gguf_cpu.cpp": [
        "void mx_rows(",
        "void mx_rows_tier(",
        "void mx_cpu_rows(",
    ],
    "src/kernels/cpu/native_expert.cpp": [
        "RowsFn exact_rows(int type)",
        "RowsFn exact_rows1(int type)",
        "RowsFn exact_rows_nt(int type, int nt)",
    ],
    "src/kernels/cpu/iq_avx2.cpp": [
        "void rows1(",
        "bool iq256_rows1_supported(int type)",
        "void iq256_rows1(",
    ],
    "src/kernels/cpu/exl3_cpu.cpp": [
        "bool use_vbmi2_k8()",
        "bool avx2_shuf()",
        "void band_on(",
        "void band_on_n(",
        "void rows_on_n(",
    ],
}

GETENV_RE = re.compile(r"\bgetenv\s*\(")
ONCE_OPEN_RE = re.compile(r"(?:\bstatic\s+(?:const\s+)?[^;=\n]+=\s*\[[^\]]*\]|\bstd::call_once\s*\()")
STATIC_LINE_RE = re.compile(r"\bstatic\s+(?:const\s+)?[^;\n]*\bgetenv\s*\(")


def extract_function_body(text: str, signature_prefix: str) -> str:
    idx = text.find(signature_prefix)
    if idx < 0:
        raise AssertionError(f"function signature not found: {signature_prefix!r}")
    brace = text.find("{", idx)
    if brace < 0:
        raise AssertionError(f"opening brace not found for: {signature_prefix!r}")
    depth = 0
    for pos in range(brace, len(text)):
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[brace : pos + 1]
    raise AssertionError(f"unclosed brace for: {signature_prefix!r}")


def find_bare_getenv_lines(body: str) -> list[str]:
    """Return any lines inside `body` that call getenv() outside a `static` initializer or `std::call_once`."""
    bad: list[str] = []
    depth = 0
    once_depths: list[int] = []
    for raw in body.splitlines():
        line = raw.split("//", 1)[0]
        if GETENV_RE.search(line):
            in_once = bool(once_depths)
            if not in_once and not STATIC_LINE_RE.search(line):
                bad.append(raw.strip())
        # Track nested braces of static-lambda / std::call_once blocks
        opened_once = bool(ONCE_OPEN_RE.search(line))
        for ch in line:
            if ch == "{":
                depth += 1
                if opened_once:
                    once_depths.append(depth)
                    opened_once = False
            elif ch == "}":
                if once_depths and once_depths[-1] == depth:
                    once_depths.pop()
                depth -= 1
    return bad


class Ds4CpuLaneGetenvTest(unittest.TestCase):
    def test_no_per_call_getenv_on_cpu_lane_hot_paths(self):
        offenders = []
        for rel, sigs in HOT_FUNCTIONS.items():
            text = (ROOT / rel).read_text(encoding="utf-8")
            for sig in sigs:
                body = extract_function_body(text, sig)
                for ln in find_bare_getenv_lines(body):
                    offenders.append(f"{rel} :: {sig} -> {ln}")
        self.assertEqual(offenders, [], "per-call getenv found on CPU lane hot path:\n" + "\n".join(offenders))

    def test_detector_catches_bare_getenv_regression(self):
        regressed = """{
            static const bool allowed = [] {
                const char* a2 = std::getenv("DS4_IQ_AVX2");
                return a2 != nullptr;
            }();
            const char* a2v = std::getenv("DS4_IQ_AVX2");
            return allowed && a2v != nullptr;
        }"""
        caught = find_bare_getenv_lines(regressed)
        self.assertEqual(len(caught), 1)
        self.assertIn("DS4_IQ_AVX2", caught[0])


if __name__ == "__main__":
    unittest.main()
