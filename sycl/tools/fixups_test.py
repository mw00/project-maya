#!/usr/bin/env python3
import contextlib, pathlib, shutil, subprocess, sys, tempfile, unittest
from typing import Any, Iterator

TOOLS = pathlib.Path(__file__).resolve().parent
helpers: dict[str, Any] = {"__file__": str(TOOLS / "fixups.py")}
exec(compile((TOOLS / "fixups.py").read_text().split("\n# With twin paths as arguments")[0], "fixups.py", "exec"), helpers)


@contextlib.contextmanager
def scratch_sycl(twin: str, device_hpp: str = "", twin_path: str = "src/x.cpp",
                 cuda: str = "") -> Iterator[pathlib.Path]:
    """A sycl/ directory holding one twin. With `cuda`, the CUDA source it was made of sits where the tool looks for
    it: the twin's path without `.dp`, from the sycl/ directory's parent."""
    with tempfile.TemporaryDirectory() as d:
        repo = pathlib.Path(d)
        root = repo / "sycl"
        for sub in ("tools", "include/dpct"):
            (root / sub).mkdir(parents=True)
        (root / twin_path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(TOOLS / "fixups.py", root / "tools/fixups.py")
        (root / "include/dpct/dpct.hpp").write_text("#define DPCT_COMPATIBILITY_TEMP (900)\n")
        if device_hpp:
            (root / "include/dpct/device.hpp").write_text(device_hpp)
        (root / twin_path).write_text(twin)
        if cuda:
            source = repo / (twin_path[:-len(".dp.cpp")] + ".cu")
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_text(cuda)
        yield root


def run_fixups(root: pathlib.Path, *twins: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(root / "tools/fixups.py"), *twins], capture_output=True, text=True)


class LiveCodeSpans(unittest.TestCase):
    def test_skip_what_the_port_never_compiles_and_keep_what_it_does(self):
        s = '// a comment quoting int commented_out;\n#if defined(MAYA_USE_HIP)\nint hip_only;\n#endif\nint live;\n'
        code = "".join(s[a:b] for a, b in helpers["live_code_spans"](s))
        self.assertIn("int live;", code)
        self.assertNotIn("hip_only", code)
        self.assertNotIn("commented_out", code)


class StripSyclExternal(unittest.TestCase):
    INSIDE = "namespace {\nSYCL_EXTERNAL __dpct_inline__ int f(const void *x) { return 1; }\n" \
             "__dpct_inline__ int g() { return f(nullptr); }\n}\n"

    def test_removes_the_mark_inside_an_anonymous_namespace_and_nothing_else(self):
        s = "#include <dpct/dpct.hpp>\n" + self.INSIDE
        with scratch_sycl(s) as root:
            r = run_fixups(root, "src/x.cpp")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual((root / "src/x.cpp").read_text(), s.replace("SYCL_EXTERNAL ", ""))

    def test_leaves_a_quoted_mark_alone(self):
        s = "namespace {\n// SYCL_EXTERNAL int old();\nSYCL_EXTERNAL int f();\n}\n"
        with scratch_sycl(s) as root:
            r = run_fixups(root, "src/x.cpp")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual((root / "src/x.cpp").read_text(), s.replace("\nSYCL_EXTERNAL int f();", "\nint f();"))

    def test_is_the_same_again_with_live_code_ahead_of_the_namespace(self):
        s = "int before() { return 0; }\n\n// a comment\n" + self.INSIDE
        with scratch_sycl(s) as root:
            first = run_fixups(root, "src/x.cpp")
            self.assertEqual(first.returncode, 0, first.stderr)
            once = (root / "src/x.cpp").read_text()
            self.assertEqual(once, s.replace("SYCL_EXTERNAL ", ""))
            again = run_fixups(root, "src/x.cpp")
            self.assertEqual(again.returncode, 0, again.stderr)
            self.assertIn("fixups: 0 file(s) changed", again.stdout)
            self.assertEqual((root / "src/x.cpp").read_text(), once)


class Replaced(unittest.TestCase):
    def test_is_the_same_again_when_what_it_writes_holds_what_it_reads(self):
        rule = helpers["replaced"]("(nullptr)->launch(", "q_of(nullptr)->launch(")
        once = rule("a (nullptr)->launch(x); b (nullptr)->launch(y);")
        self.assertEqual(once, "a q_of(nullptr)->launch(x); b q_of(nullptr)->launch(y);")
        self.assertEqual(rule(once), once)

    def test_is_the_same_again_when_what_it_writes_holds_nothing_of_what_it_reads(self):
        rule = helpers["replaced"]("const float2 d", "const sycl::float2 d")
        once = rule("const float2 d = f();")
        self.assertEqual(once, "const sycl::float2 d = f();")
        self.assertEqual(rule(once), once)

    def test_stops_when_neither_the_text_nor_what_it_becomes_is_there(self):
        with self.assertRaises(SystemExit):
            helpers["replaced"]("old thing", "new thing")("nothing of the kind")


class QOf(unittest.TestCase):
    CASTS = ("#include <maya/sycl_queue.hpp>\n"
             "void f(void *stream, void *other) {\n"
             "    auto a = static_cast<dpct::queue_ptr>(stream);\n"
             "    auto b = (dpct::queue_ptr)stream;\n"
             "    auto c = static_cast<dpct::queue_ptr>( other );\n"
             "    // static_cast<dpct::queue_ptr>(stream) as it was written by the tool\n"
             "}\n")

    def test_takes_a_queue_cast_in_either_spelling_and_nothing_in_a_comment(self):
        through = ("#include <maya/sycl_queue.hpp>\n"
                   "void f(void *stream, void *other) {\n"
                   "    auto a = maya::gpuport::q_of(stream);\n"
                   "    auto b = maya::gpuport::q_of(stream);\n"
                   "    auto c = maya::gpuport::q_of(other);\n"
                   "    // static_cast<dpct::queue_ptr>(stream) as it was written by the tool\n"
                   "}\n")
        with scratch_sycl(self.CASTS) as root:
            first = run_fixups(root, "src/x.cpp")
            self.assertEqual(first.returncode, 0, first.stderr)
            self.assertEqual((root / "src/x.cpp").read_text(), through)
            again = run_fixups(root, "src/x.cpp")
            self.assertEqual(again.returncode, 0, again.stderr)
            self.assertIn("fixups: 0 file(s) changed", again.stdout)


class VendoredDeviceHeader(unittest.TestCase):
    SIGNATURE = "static void get_version(const sycl::device &dev, int &major, int &minor) {\n"
    HEADER = (
        "#include <sycl/sycl.hpp>\n#include <string>\nnamespace dpct {\nnamespace detail {\n" + SIGNATURE +
        "  // Version string has the following format:\n"
        "  // a. OpenCL<space><major.minor><space><vendor-specific-information>\n"
        "  // b. <major.minor>\n"
        "  std::string ver;\n"
        "  ver = dev.get_info<sycl::info::device::version>();\n"
        "  std::string::size_type i = 0;\n"
        "  while (i < ver.size()) {\n"
        "    if (isdigit(ver[i]))\n"
        "      break;\n"
        "    i++;\n"
        "  }\n"
        "  if (i < ver.size())\n"
        "    major = std::stoi(&(ver[i]));\n"
        "  else\n"
        "    major = 0;\n"
        "  while (i < ver.size()) {\n"
        "    if (ver[i] == '.')\n"
        "      break;\n"
        "    i++;\n"
        "  }\n"
        "  i++;\n"
        "  if (i < ver.size())\n"
        "    minor = std::stoi(&(ver[i]));\n"
        "  else\n"
        "    minor = 0;\n"
        "}\n} // namespace detail\n\n"
        "class dev_mgr {\n  public:\n"
        "  static dev_mgr &instance() {\n"
        "    static dev_mgr d_m;\n"
        "    return d_m;\n"
        "  }\n"
        "};\n} // namespace dpct\n")

    def test_a_device_reports_the_capability_the_port_compiles_for(self):
        with scratch_sycl("int x;\n", self.HEADER) as root:
            first = run_fixups(root, "src/x.cpp")               # named twins only, as migrate.sh runs it
            self.assertEqual(first.returncode, 0, first.stderr)
            text = (root / "include/dpct/device.hpp").read_text()
            at = text.index("static void get_version(")
            body = text[text.index("{", at) + 1:text.index("}\n", at)]
            statements = [line for line in body.splitlines() if line.strip() and not line.strip().startswith("//")]
            self.assertEqual(statements, ["  major = 6;", "  minor = 1;"])
            self.assertNotIn("device::version", text)
            self.assertIn("#define DPCT_COMPATIBILITY_TEMP (610)", (root / "include/dpct/dpct.hpp").read_text())
            again = run_fixups(root, "src/x.cpp")
            self.assertEqual(again.returncode, 0, again.stderr)
            self.assertIn("fixups: 0 file(s) changed", again.stdout)

    def test_the_manager_lives_until_the_process_ends(self):
        with scratch_sycl("int x;\n", self.HEADER) as root:
            first = run_fixups(root, "src/x.cpp")
            self.assertEqual(first.returncode, 0, first.stderr)
            text = (root / "include/dpct/device.hpp").read_text()
            self.assertEqual(text.count("static dev_mgr &instance() {"), 1)
            self.assertIn("static dev_mgr *d_m = new dev_mgr;\n    return *d_m;\n", text)
            self.assertNotIn("static dev_mgr d_m;", text)


class LdgThroughCast(unittest.TestCase):
    NOTE = ("    /*\n    DPCT1098: The '*' expression is used instead of the __ldg call. These\n"
            "    two expressions do not provide the exact same functionality. Check the\n"
            "    generated code for potential precision and/or performance issues.\n    */\n")
    CUDA = (
        "__device__ float k(const uint8_t *x, bool flag) {\n"
        "    const uint8_t *blk = x, *xb = x + 4;\n"
        "    const float d = __ldg((const float*) blk);\n"
        "    const float e = flag ? __ldg((const float*) xb) : __ldg((const unsigned short*) xb) * x[1];\n"
        "    return d + e;\n}\n")
    TOOL_OUTPUT = (
        "__dpct_inline__ float k(const uint8_t *x, bool flag) {\n"
        "    const uint8_t *blk = x, *xb = x + 4;\n" + NOTE +
        "    const float d = *blk;\n"
        "    const float byte = *(const uint8_t *)blk;          // the same name, another type: not a site\n" + NOTE +
        "    const float e = flag ? *xb\n"
        "                       : *(const uint16_t *)xb * x[1];\n"
        "    return d + e;\n}\n")
    PATH = "src/kernels/cuda/x.dp.cpp"

    def test_puts_back_the_cast_the_tool_dropped_and_leaves_the_ones_it_kept(self):
        with scratch_sycl(self.TOOL_OUTPUT, twin_path=self.PATH, cuda=self.CUDA) as root:
            first = run_fixups(root, self.PATH)
            self.assertEqual(first.returncode, 0, first.stderr)
            once = (root / self.PATH).read_text()
            self.assertEqual(once.count("*(const float *)blk;"), 1)
            self.assertEqual(once.count("flag ? *(const float *)xb"), 1)
            self.assertNotIn("*blk;\n", once.replace("*(const float *)blk;\n", ""))
            self.assertEqual(once.count("*(const uint8_t *)blk;"), 1)
            self.assertEqual(once.count("*(const uint16_t *)xb * x[1]"), 1)
            again = run_fixups(root, self.PATH)
            self.assertEqual(again.returncode, 0, again.stderr)
            self.assertIn("fixups: 0 file(s) changed", again.stdout)

    def test_stops_on_a_site_the_twin_does_not_have_in_either_form(self):
        with scratch_sycl(self.TOOL_OUTPUT.replace("    const float d = *blk;\n", ""), twin_path=self.PATH,
                          cuda=self.CUDA) as root:
            r = run_fixups(root, self.PATH)
            self.assertEqual(r.returncode, 1, r.stderr)
            self.assertIn("x.dp.cpp: __ldg((const float *) blk) of x.cu is at 0 of 1 sites", r.stderr)

    def test_stops_on_an_ldg_of_a_shape_it_does_not_read(self):
        cuda = self.CUDA + "__device__ float4 g(const uint8_t *x) { return __ldg((const float4 *) (x + 1)); }\n"
        with scratch_sycl(self.TOOL_OUTPUT, twin_path=self.PATH, cuda=cuda) as root:
            r = run_fixups(root, self.PATH)
            self.assertEqual(r.returncode, 1, r.stderr)
            self.assertIn("x.cu has 1 __ldg(...) of a parenthesized operand in a shape pass 20 does not read", r.stderr)


class HelperHeaders(unittest.TestCase):
    USES = ("float f(void *s) {\n"
            "    return maya::gpuport::fmaf_rn(1, 2, 3) + maya::gpuport::q_of(s)->device().get_info<sycl::info::device::name>().size();\n"
            "}\n")

    def test_the_helpers_includes_come_out_in_one_order_however_they_were_added(self):
        clean = "#include <sycl/sycl.hpp>\n#include <dpct/dpct.hpp>\n" + self.USES
        once_before = ("#include <sycl/sycl.hpp>\n#include <dpct/dpct.hpp>\n#include \"maya/sycl_queue.hpp\"\n" + self.USES)
        outs = []
        for twin in (clean, once_before):
            with scratch_sycl(twin) as root:
                r = run_fixups(root, "src/x.cpp")
                self.assertEqual(r.returncode, 0, r.stderr)
                outs.append((root / "src/x.cpp").read_text())
        self.assertEqual(outs[0], outs[1])
        self.assertEqual(outs[0].count('#include "maya/'), 2)
        self.assertIn('#include <dpct/dpct.hpp>\n#include "maya/sycl_math.hpp"\n#include "maya/sycl_queue.hpp"\n', outs[0])


class TablesReadAsConstants(unittest.TestCase):
    THREADED = (
        "#define GGML_COMMON_DECL_CUDA\n"
        "#define GGML_COMMON_IMPL_CUDA\n"
        "namespace {\n"
        "__dpct_inline__ int helper(const int &q4, const int8_t *table) { return table[q4]; }\n"
        "__dpct_inline__ int leaf(const uint8_t *row, const int8_t *kvalues_iq4nl) {\n"
        "    return helper(row[0], kvalues_iq4nl) + kvalues_iq4nl[1];\n"
        "}\n"
        "__dpct_inline__ void kernel(const uint8_t *row, int8_t *kvalues_iq4nl) { leaf(row, kvalues_iq4nl); }\n"
        "}\n"
        "void launch(dpct::queue_ptr s, const uint8_t *row) {\n"
        "    kvalues_iq4nl.init(*s);\n"
        "    auto kvalues_iq4nl_ptr_ct1 = kvalues_iq4nl.get_ptr();\n"
        "    s->parallel_for([=](sycl::nd_item<3> item_ct1) { kernel(row, kvalues_iq4nl_ptr_ct1); });\n"
        "}\n"
        "#define HANDS_TABLE(T, TABLE) struct F<T> { "
        "static int dot(const uint8_t *row, const int8_t *kvalues_iq4nl) { "
        "return dw(row, (const int8_t *) TABLE, kvalues_iq4nl); } };\n"
        "HANDS_TABLE(17, kvalues_iq4nl)\n")
    UNTANGLED = (
        "#define GGML_COMMON_DECL_SYCL #define GGML_COMMON_IMPL_SYCL namespace { "
        "__dpct_inline__ int helper(const int &q4, const int8_t *table) { return table[q4]; } "
        "__dpct_inline__ int leaf(const uint8_t *row) { return helper(row[0], kvalues_iq4nl) + kvalues_iq4nl[1]; } "
        "__dpct_inline__ void kernel(const uint8_t *row) { leaf(row); } } "
        "void launch(dpct::queue_ptr s, const uint8_t *row) { "
        "s->parallel_for([=](sycl::nd_item<3> item_ct1) { kernel(row); }); } "
        "#define HANDS_TABLE(T, TABLE) struct F<T> { static int dot(const uint8_t *row) { "
        "return dw(row, (const int8_t *) TABLE); } }; HANDS_TABLE(17, kvalues_iq4nl)")

    def test_take_back_the_signatures_the_tool_threaded_them_through(self):
        with scratch_sycl(self.THREADED) as root:
            first = run_fixups(root, "src/x.cpp")
            self.assertEqual(first.returncode, 0, first.stderr)
            self.assertEqual(" ".join((root / "src/x.cpp").read_text().split()), self.UNTANGLED)
            again = run_fixups(root, "src/x.cpp")
            self.assertEqual(again.returncode, 0, again.stderr)
            self.assertIn("fixups: 0 file(s) changed", again.stdout)


class VolatileAccesses(unittest.TestCase):
    """Pass 21: in device code the source's `volatile` access becomes an access to memory, an atomic one for device
    memory and the uncached hint for host-mapped memory. Host code keeps its own `volatile`."""
    HEAD = "#include <dpct/dpct.hpp>\n"
    PATH = "src/kernels/cuda/x.dp.cpp"
    LAUNCH = "void launch(dpct::queue_ptr s) {\n    s->parallel_for([=](sycl::nd_item<3> item_ct1) { %s; });\n}\n"

    def fixed(self, body: str) -> str:
        with scratch_sycl(self.HEAD + body, twin_path=self.PATH) as root:
            first = run_fixups(root, self.PATH)
            self.assertEqual(first.returncode, 0, first.stderr)
            once = (root / self.PATH).read_text()
            again = run_fixups(root, self.PATH)
            self.assertEqual(again.returncode, 0, again.stderr)
            self.assertIn("fixups: 0 file(s) changed", again.stdout)
            return once

    def stopped(self, body: str, words: str) -> None:
        with scratch_sycl(self.HEAD + body, twin_path=self.PATH) as root:
            r = run_fixups(root, self.PATH)
            self.assertEqual(r.returncode, 1, r.stdout)
            self.assertIn(words, r.stderr)
            self.assertEqual((root / self.PATH).read_text(), self.HEAD + body)

    def test_reads_device_memory_through_volatile_casts_atomically(self):
        fixed = self.fixed(
            "__dpct_inline__ void grid_barrier(unsigned long long *ctr, unsigned int nb, unsigned long long v) {\n"
            "    if (item_ct1.get_local_id(2) == 0) {\n"
            "        const unsigned long long target = (v / nb + 1) * nb;\n"
            "        while (*(volatile unsigned long long*) ctr < target) {\n"
            "        }\n"
            "    }\n"
            "}\n"
            "__dpct_inline__ void pf_wait(const unsigned int *need, const unsigned int *flag, unsigned int *wait_seq) {\n"
            "    const unsigned int n = *(volatile const unsigned int*) need;\n"
            "    if ((int) (*(volatile const unsigned int*) flag - n) >= 0) return;\n"
            "    if (*(volatile unsigned int*) wait_seq == n) *(volatile unsigned int*) wait_seq = 0u;   // said once\n"
            "}\n" + self.LAUNCH % "grid_barrier(ctr, 32u, v), pf_wait(need, flag, wait_seq)")
        self.assertIn("while (maya::gpuport::dev_load((const unsigned long long *)ctr) < target) {", fixed)
        self.assertIn("const unsigned int n = maya::gpuport::dev_load((const unsigned int *)need);", fixed)
        self.assertIn("if ((int) (maya::gpuport::dev_load((const unsigned int *)flag) - n) >= 0) return;", fixed)
        self.assertIn("if (maya::gpuport::dev_load((const unsigned int *)wait_seq) == n) "
                    "maya::gpuport::dev_store((unsigned int *)wait_seq, 0u);   // said once\n", fixed)
        self.assertNotIn("volatile", fixed)
        self.assertTrue(fixed.startswith(self.HEAD + '#include "maya/sycl_doorbell.hpp"\n'), fixed[:120])

    def test_reads_what_the_host_wrote_through_the_uncached_hint(self):
        fixed = self.fixed(
            "__dpct_inline__ void moe_wait(const MoeResponse *r, const unsigned long long *fetch_src,\n"
            "                              int32_t *out, int tid) {\n"
            "    while (((volatile const MoeResponse*) r)->seq != 3u) {\n"
            "    }\n"
            "    const int nu = ((volatile const MoeResponse*) r)->n_upd;\n"
            "    const unsigned long long src = ((volatile const unsigned long long*) fetch_src)[tid];\n"
            "    if (tid < 8) ((volatile int32_t*) out)[tid] = nu;\n"
            "}\n" + self.LAUNCH % "moe_wait(r, fetch_src, out, tid)")
        self.assertIn("while (maya::gpuport::sys_load_mapped(&((const MoeResponse *)r)->seq) != 3u) {", fixed)
        self.assertIn("const int nu = maya::gpuport::sys_load_mapped(&((const MoeResponse *)r)->n_upd);", fixed)
        self.assertIn("const unsigned long long src = maya::gpuport::dev_load(&((const unsigned long long *)fetch_src)[tid]);", fixed)
        self.assertIn("if (tid < 8) maya::gpuport::dev_store(&((int32_t *)out)[tid], nu);", fixed)
        self.assertNotIn("volatile", fixed)

    def test_reads_through_pointers_the_source_declares_volatile(self):
        fixed = self.fixed(
            "__dpct_inline__ void copy_i32_from_mapped_kernel(int32_t *__restrict__ dst,\n"
            "                                                       const volatile int32_t *src, int n) {\n"
            "    for (int i = 0; i < n; ++i) dst[i] = src[i];\n"
            "}\n"
            "__dpct_inline__ void skip_gate_kernel(const volatile int *host_from, int t, int *flag, int scale) {\n"
            "    *flag = *host_from * scale;\n"
            "}\n"
            "inline void wait_gave_up(unsigned int* diag, unsigned int kind) {\n"
            "    if (diag == nullptr) return;\n"
            "    volatile unsigned int* v = diag;\n"
            "    v[1] = kind;\n"
            "}\n"
            "__dpct_inline__ void moe_wait_kernel(unsigned int* diag) { wait_gave_up(diag, 5u); }\n"
            "void copy_i32_from_mapped(int32_t* dst, const int32_t* src, int64_t n, dpct::queue_ptr s) {\n"
            "    s->parallel_for([=](sycl::nd_item<3> item_ct1) {\n"
            "        copy_i32_from_mapped_kernel(dst, (const volatile int32_t *)src, (int)n);\n"
            "        moe_wait_kernel(nullptr);\n"
            "    });\n"
            "}\n"
            "void skip_gate(const volatile int *host_from, int t, int *flag, dpct::queue_ptr s) {\n"
            "    s->parallel_for([=](sycl::nd_item<3> item_ct1) { skip_gate_kernel(host_from, t, flag, 3); });\n"
            "}\n")
        self.assertIn("for (int i = 0; i < n; ++i) dst[i] = maya::gpuport::sys_load_mapped((const int32_t *)&src[i]);", fixed)
        self.assertIn("*flag = maya::gpuport::sys_load_mapped((const int *)host_from) * scale;", fixed)
        self.assertIn("    maya::gpuport::sys_store_mapped((unsigned int *)&v[1], kind);\n", fixed)
        self.assertIn("copy_i32_from_mapped_kernel(dst, (const volatile int32_t *)src, (int)n);", fixed)
        self.assertIn("void skip_gate(const volatile int *host_from, int t, int *flag, dpct::queue_ptr s) {", fixed)
        self.assertNotIn("v[1] = kind", fixed)

    def test_reads_the_payload_the_tool_left_plain_after_it_dropped_the_volatile(self):
        fixed = self.fixed(
            "__dpct_inline__ void copy_from_mapped_kernel(sycl::float4 *__restrict__ dst, const sycl::float4 *src,\n"
            "                                                    int64_t n4) {\n"
            "    for (int64_t i = 0; i < n4; ++i) {\n"
            "        const sycl::float4 v = const_cast<const sycl::float4 *>(src)[i];\n"
            "        dst[i] = v;\n"
            "    }\n"
            "}\n" + self.LAUNCH % "copy_from_mapped_kernel(dst, src, n4)")
        self.assertIn("const sycl::float4 v = maya::gpuport::sys_load_mapped(src + i);", fixed)
        self.assertNotIn("const_cast<const sycl::float4 *>", fixed)

    def test_reads_a_pointer_to_a_host_written_struct_by_its_type(self):
        fixed = self.fixed(
            "__dpct_inline__ void moe_wait(const MoeDev &d, unsigned int s_need) {\n"
            "    const MoeResponse* r = (const MoeResponse*) d.resp;\n"
            "    while (r->seq != s_need) {\n"
            "        if (r->ready[2] >> 1) { wait_gave_up(d.wait_diag, 1u, s_need, r->seq); break; }\n"
            "    }\n"
            "}\n"
            "__dpct_inline__ void stream_copy(const MoeDev &d) {\n"
            "    const volatile MoeResponse *r = (const volatile MoeResponse *)d.resp;\n"
            "    const int rch = r->s_chunks;\n"
            "}\n"
            "void host_side(const MoeDev &d, dpct::queue_ptr s) {\n"
            "    const MoeResponse* r = (const MoeResponse*) d.resp;\n"
            "    while (r->seq != 3u) {}\n"
            "    s->parallel_for([=](sycl::nd_item<3> item_ct1) { moe_wait(d, 3u); stream_copy(d); });\n"
            "}\n")
        self.assertIn("    while (maya::gpuport::sys_load_mapped(&r->seq) != s_need) {\n", fixed)
        self.assertIn("        if (maya::gpuport::sys_load_mapped(&r->ready[2]) >> 1) { wait_gave_up(d.wait_diag, 1u, s_need, maya::gpuport::sys_load_mapped(&r->seq)); break; }\n", fixed)
        self.assertIn("    const int rch = maya::gpuport::sys_load_mapped(&r->s_chunks);\n", fixed)
        self.assertIn("    while (r->seq != 3u) {}\n", fixed)          # the host polls its own memory its own way
        self.assertIn("const volatile MoeResponse *r = (const volatile MoeResponse *)d.resp;", fixed)

    def test_converts_what_nests_in_a_right_hand_side_in_the_next_round(self):
        fixed = self.fixed(
            "__dpct_inline__ void take(const unsigned int *need, unsigned int *wait_seq) {\n"
            "    *(volatile unsigned int*) wait_seq = *(volatile const unsigned int*) need + 1u;\n"
            "}\n" + self.LAUNCH % "take(need, wait_seq)")
        self.assertIn("    maya::gpuport::dev_store((unsigned int *)wait_seq, "
                    "maya::gpuport::dev_load((const unsigned int *)need) + 1u);\n", fixed)
        self.assertNotIn("volatile", fixed)

    def test_leaves_the_volatile_of_host_code_alone(self):
        body = ("void host_poll(dpct::queue_ptr s, unsigned int *h) {\n"
                "    while (*(volatile const unsigned int*) h != 1u) {}\n"
                "    const volatile Answer *a = nullptr;\n"
                "    const int x = *(volatile const int *) a;\n"
                "    s->parallel_for([=](sycl::nd_item<3> item_ct1) { (void) 0; });\n"
                "}\n")
        self.assertEqual(self.fixed(body), self.HEAD + body)

    def test_stops_at_a_type_whose_memory_nobody_named(self):
        self.stopped("__dpct_inline__ void wait_answer(const Answer *a) { if (((volatile const Answer*) a)->seq) return; }\n"
                     + self.LAUNCH % "wait_answer(a)",
                     "say which memory it is in")

    def test_stops_at_a_volatile_pointer_nobody_named(self):
        self.stopped("__dpct_inline__ void new_gate_kernel(const volatile unsigned int *gate) { if (*gate) return; }\n"
                     + self.LAUNCH % "new_gate_kernel(gate)",
                     "is a pointer the source declares volatile and reads through")

    def test_sees_that_an_unmarked_helper_runs_on_the_device(self):
        self.stopped("inline void helper(const volatile unsigned int *gate) { if (*gate) return; }\n"
                     "__dpct_inline__ void caller(const volatile unsigned int *gate) { helper(gate); }\n"
                     + self.LAUNCH % "caller(gate)",
                     "'gate' of 'helper' is a pointer the source declares volatile and reads through")

    def test_stops_where_it_cannot_tell_device_code_from_host_code(self):
        self.stopped("void neither(unsigned int *p) { if (*(volatile const unsigned int*) p) return; }\n",
                     "cannot tell device code from host code")


class GrowthGuard(unittest.TestCase):
    def test_refuses_a_rule_that_doubles_a_twin_and_leaves_it_as_it_was(self):
        twin = "int x = 1;\n" * 10000
        with scratch_sycl(twin) as root:
            (root / "tools/fixups.d/src").mkdir(parents=True)
            (root / "tools/fixups.d/src/x.py").write_text("def apply(edit, sub, replaced, calls):\n    edit(lambda s: s + s)\n")
            r = run_fixups(root)
            self.assertEqual(r.returncode, 1, r.stderr)
            self.assertIn(f"src/x.cpp would grow from {len(twin)} to {2 * len(twin)} bytes", r.stderr)
            self.assertEqual((root / "src/x.cpp").read_text(), twin)

    def test_lets_a_rule_insert_what_a_pass_inserts(self):
        twin = "int x = 1;\n" * 200
        insertion = "int y = 2;\n" * 50
        with scratch_sycl(twin) as root:
            (root / "tools/fixups.d/src").mkdir(parents=True)
            (root / "tools/fixups.d/src/x.py").write_text(
                "def apply(edit, sub, replaced, calls):\n    edit(lambda s: s[:12] + %r + s[12:])\n" % insertion)
            r = run_fixups(root)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual((root / "src/x.cpp").read_text(), twin[:12] + insertion + twin[12:])


if __name__ == "__main__":
    unittest.main()
