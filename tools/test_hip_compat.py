"""tools/test_hip_compat.py - the AMD build compiles the CUDA-shaped sources through include/maya/hip_compat/: every
CUDA runtime / cuBLAS name it compiles must have a mapping there (v1.0.21 shipped three without, and no AMD build
compiled).  No ROCm or GPU needed.

    python -m unittest tools.test_hip_compat
"""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_hip_compat as C  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


class HipCompat(unittest.TestCase):
    def test_every_cuda_name_the_hip_build_compiles_is_mapped(self):
        bad = C.unmapped(REPO)
        self.assertEqual(bad, [], "\n".join(f"{f}:{n}: {name} - add it to include/maya/hip_compat/"
                                            for f, n, name in bad))

    def test_the_check_sees_what_it_must(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            compat = root / "include" / "maya" / "hip_compat"
            compat.mkdir(parents=True)
            (compat / "cuda_runtime.h").write_text("#define cudaMalloc hipMalloc\n#define cudaFree hipFree\n")
            (root / "src").mkdir()
            (root / "src" / "a.cu").write_text(
                "void f() {\n"
                "  cudaMalloc(&p, 4);                       // mapped\n"
                "  cudaDeviceGetPCIBusId(b, 16, 0);         // not: the AMD build breaks\n"
                "  puts(\"cudaMemcpyPeer failed\");         // a string\n"
                "#ifndef MAYA_USE_HIP\n"
                "  cudaMemcpyPeerAsync(a, 1, b, 0, n, s);   // CUDA only\n"
                "#endif\n"
                "#if defined(MAYA_USE_HIP)\n"
                "  hipFree(p);\n"
                "#else\n"
                "  cudaFuncGetAttributes(&x, k);            // CUDA only: the #else of a HIP block\n"
                "#endif\n"
                "}\n")
            self.assertEqual([(n, name) for _, n, name in C.unmapped(root)], [(3, "cudaDeviceGetPCIBusId")])

    def test_cuda_only_targets_are_skipped(self):
        for rel in C.CUDA_ONLY_FILES:
            self.assertTrue((REPO / rel).is_file(), f"missing CUDA-only entry: {rel}")
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            compat = root / "include" / "maya" / "hip_compat"
            compat.mkdir(parents=True)
            (compat / "cuda_runtime.h").write_text("#define cudaMalloc hipMalloc\n")
            cu_only = root / "tests" / "qwen4moe" / "gpu_real" / "q4_real_dec_multi.cu"
            cu_only.parent.mkdir(parents=True)
            cu_only.write_text("void f() { cudaFuncAttributes a{}; cudaFuncGetAttributes(&a, k); }\n")
            other = root / "tests" / "other.cu"
            other.write_text("void g() { cudaErrorNoDevice; }\n")
            self.assertEqual([(f.replace("\\", "/"), n, name) for f, n, name in C.unmapped(root)],
                             [("tests/other.cu", 1, "cudaErrorNoDevice")])

    def test_glm_dsa_prompt_gemms_are_mapped(self):
        # the glm-dsa prompt path (src/core/glm_prefill_dsa.cu) builds on HIP: its absorbed MLA products are
        # strided-batched GemmEx calls, mapped like Maya's own GemmEx
        have = C.mapped_names(REPO / "include" / "maya" / "hip_compat")
        for name in ("cublasGemmStridedBatchedEx", "cublasGemmEx", "cublasSgemmStridedBatched", "CUBLAS_COMPUTE_32F",
                     "CUBLAS_GEMM_DEFAULT_TENSOR_OP", "CUDA_R_16F", "CUDA_R_32F"):
            self.assertIn(name, have)

    def test_no_bad_shared_alignas_order_in_repo(self):
        bad = C.bad_attr_order(REPO)
        self.assertEqual(bad, [], "\n".join(f"{f}:{n}: {s} - put alignas(...) before __shared__"
                                            for f, n, s in bad))

    def test_bad_attr_order_catches_rocm72_clang21_error(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "include" / "maya" / "hip_compat").mkdir(parents=True)
            (root / "src").mkdir()
            (root / "src" / "k.cu").write_text(
                "__global__ void k() {\n"
                "    alignas(16) __shared__ float ok1[64];\n"
                "    __shared__ __align__(16) float ok2[64];\n"
                "    __shared__ alignas(16) float bad1[64];\n"
                "    // __shared__ alignas(16) float comment_ignored[64];\n"
                "#ifndef MAYA_USE_HIP\n"
                "    __shared__ alignas(16) float cuda_only[64];\n"
                "#endif\n"
                "    __device__ [[maybe_unused]] int bad2;\n"
                "}\n")
            hits = [(f.replace("\\", "/"), n) for f, n, _ in C.bad_attr_order(root)]
            self.assertEqual(hits, [("src/k.cu", 4), ("src/k.cu", 9)])

    def test_no_host_memcpy_in_device_code_in_repo(self):
        bad = C.device_memcpy(REPO)
        self.assertEqual(bad, [], "\n".join(f"{f}:{n}: {s} in device code - the MSVC CRT's memcpy is a host "
                                            "function, write memcpy (HIP's device function)" for f, n, s in bad))

    def test_device_memcpy_catches_the_windows_amd_error(self):
        # v1.2.44: std::memcpy in ds4_kernels.cu's device code - ROCm's clang on Windows: "reference to __host__
        # function 'memcpy' in __global__ function", and no Windows AMD build of maya-ds4 compiled
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "include" / "maya" / "hip_compat").mkdir(parents=True)
            (root / "src").mkdir()
            (root / "src" / "k.cu").write_text(
                "#define HD __host__ __device__ inline\n"                        # 1  a macro: no function
                "#define BODY(x) __device__ void x() { \\\n"                     # 2
                "    std::memcpy(a, b, 4); }\n"                                  # 3  its continuation line
                "__device__ void declared(float* p);\n"                          # 4  a declaration: no body
                "void host_only(float* p) { std::memcpy(p, p + 1, 4); }\n"       # 5  host code
                "__device__ __forceinline__ void st(uint4& u, const __half2& h) {\n"   # 6
                "    std::memcpy(&u.x, &h, 4);\n"                                # 7  bad
                "    memcpy(&u.y, &h, 4);\n"                                     # 8  HIP's own device memcpy
                "    __builtin_memcpy(&u.z, &h, 4);\n"                           # 9  the builtin
                "    // std::memcpy(&u.w, &h, 4);\n"                             # 10 a comment
                "}\n"                                                            # 11
                "__host__ __device__ inline float both(uint32_t b) {\n"          # 12 refused only when device calls it
                "    float f; std::memcpy(&f, &b, 4); return f;\n"               # 13
                "}\n"                                                            # 14
                "template <bool kF16>\n"                                         # 15
                "__global__ void k(const uint16_t* __restrict__ y,\n"            # 16 the signature goes on
                "                  float* __restrict__ out, int n) {\n"          # 17
                "    if constexpr (kF16) {\n"                                    # 18
                "        __half2 h; std::memcpy(&h, y, 4);\n"                    # 19 bad
                "    }\n"                                                        # 20
                "#if defined(__HIP_DEVICE_COMPILE__)\n"                          # 21
                "    __builtin_memcpy(out, y, 4);\n"                             # 22
                "#else\n"                                                        # 23
                "    std::memcpy(out, y, 4);\n"                                  # 24 the host pass's
                "#endif\n"                                                       # 25
                "#ifndef MAYA_USE_HIP\n"                                         # 26
                "    std::memcpy(out, y, 4);\n"                                  # 27 CUDA only
                "#endif\n"                                                       # 28
                "}\n"                                                            # 29
                "void host_after(float* p) { std::memcpy(p, p + 1, 4); }\n")     # 30 host code after a kernel
            hits = [(f.replace("\\", "/"), n) for f, n, _ in C.device_memcpy(root)]
            self.assertEqual(hits, [("src/k.cu", 7), ("src/k.cu", 19)])

    def test_amdgcn_s_sleep_takes_constant_immediate(self):
        # Issue #2213: __builtin_amdgcn_s_sleep requires an integer constant operand (0..15);
        # passing a runtime expression (e.g. from __nanosleep(sleep_ns) on gfx906) fails to compile.
        import re
        compat = REPO / "include" / "maya" / "hip_compat"
        call_re = re.compile(r"__builtin_amdgcn_s_sleep\s*\(([^)]*)\)")
        found = 0
        for h in sorted(compat.rglob("*")):
            if not h.is_file() or h.suffix not in (".h", ".hpp"):
                continue
            text = C.strip_comments_and_strings(h.read_text(encoding="utf-8", errors="replace"))
            for m in call_re.finditer(text):
                found += 1
                arg = m.group(1).strip()
                self.assertRegex(arg, r"^[0-9]+[uU]?$", f"{h.name}: non-constant s_sleep arg {arg!r}")
                val = int(arg.rstrip("uU"))
                self.assertTrue(0 <= val <= 15, f"{h.name}: s_sleep immediate out of range 0..15: {val}")
        self.assertGreater(found, 0)


if __name__ == "__main__":
    unittest.main()
