#!/usr/bin/env python3
import contextlib, os, pathlib, runpy, shutil, subprocess, sys, tempfile, unittest, warnings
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

    def test_takes_the_platforms_own_blocks_as_live_and_both_sides_of_a_device_only_one(self):
        s = ("#ifdef __linux__   // sysfs is Linux's\nint linux_only;\n#else\nint other_os;\n#endif\n"
             "#if defined(__x86_64__) || defined(_M_X64)\nint x64;\n#endif\n"
             "#ifdef _WIN32\nint windows_only;\n#endif\n"
             "#if defined(__SYCL_DEVICE_ONLY__)\nint device_pass;\n#else\nint host_pass;\n#endif\n"
             "#ifndef __SYCL_DEVICE_ONLY__\nint host_pass_too;\n#endif\n"
             "#ifdef MAYA_USE_HIP   // a comment after a dead name\nint hip_too;\n#endif\n")
        code = "".join(s[a:b] for a, b in helpers["live_code_spans"](s))
        for name in ("linux_only;", "x64;", "device_pass;", "host_pass;", "host_pass_too;"):
            self.assertIn(name, code)
        for name in ("other_os;", "windows_only;", "hip_too;"):
            self.assertNotIn(name, code)

    def test_a_condition_that_calls_a_macro_is_undecided_without_a_warning(self):
        # ds4_main's `#if __has_include("maya_build_id.h")` reached the evaluation as a call on a number, which Python
        # warns about before it fails: nine warning lines in the repair's record of 2026-11-30
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self.assertIsNone(helpers["condition_value"]('__has_include("maya_build_id.h")'))
            self.assertIsNone(helpers["condition_value"]('defined(A) && SOME_MACRO(1, 2)'))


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

    def test_takes_the_tool_s_suffix_off_a_lambda_s_parameter(self):
        # The tool names the parameter jobSYCL_EXTERNAL and leaves the body's job as it was
        s = ("#include <dpct/dpct.hpp>\n"
             "SYCL_EXTERNAL int elsewhere(int x);\n"
             "void h(Pool& pool) {\n"
             "    pool.run(4, [&](int jobSYCL_EXTERNAL) { return job + jobSYCL_EXTERNAL; });\n"
             "}\n")
        with scratch_sycl(s) as root:
            first = run_fixups(root, "src/x.cpp")
            self.assertEqual(first.returncode, 0, first.stderr)
            self.assertEqual((root / "src/x.cpp").read_text(), s.replace("jobSYCL_EXTERNAL", "job"))
            again = run_fixups(root, "src/x.cpp")
            self.assertEqual(again.returncode, 0, again.stderr)
            self.assertIn("fixups: 0 file(s) changed", again.stdout)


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

    def test_stops_when_what_it_writes_is_empty_or_part_of_what_it_reads(self):
        """Such a rule blanks the very text it means to replace, and leaves the twin as it was."""
        for old, new in (("sm + dpct_placeholder) == 0;", "sm"), ("dpct_placeholder /* x */", "")):
            with self.subTest(new=new), self.assertRaises(SystemExit) as stopped:
                helpers["replaced"](old, new)
            self.assertIn("can never apply", str(stopped.exception.code))


class UnitRulesRunFirst(unittest.TestCase):
    def test_no_anchor_holds_the_wait_the_last_pass_writes(self):
        # A unit rule runs first, on the tool's raw output (fixups.py, 1), the general passes after it; the port's
        # stream wait, maya::gpuport::stream_wait_event(), is pass 28's, written from the tool's barrier over an
        # event, so no raw output holds it. An anchor that quotes it matches the committed twin, where that pass has
        # run, and no clean run: the copy lane's three in glm_prefill were written that way on 2026-12-04 and stopped
        # the regeneration of 2026-12-05. A line an earlier pair of the same rule writes is the anchor's to quote.
        def pairs_of(path: pathlib.Path):
            for value in runpy.run_path(str(path)).values():
                if (isinstance(value, tuple) and value
                        and all(isinstance(p, tuple) and len(p) == 2 and all(isinstance(x, str) for x in p) for p in value)):
                    yield value
        for path in sorted((TOOLS / "fixups.d").rglob("*.py")):
            for pairs in pairs_of(path):
                written = ""
                for old, new in pairs:
                    for line in old.splitlines():
                        if "maya::gpuport::stream_wait_event(" in line and line not in written:
                            self.fail(f"{path.relative_to(TOOLS)} anchors on {line.strip()!r}, which only pass 28 writes, "
                                      "after the unit rules run")
                    written += new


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


class DefaultQueueCopiesInTests(unittest.TestCase):
    # 5b: a test that makes a queue of its own launches its kernels there, and a copy back on the device's in-order
    # queue does not wait for them.
    TOOL_OUTPUT = ("#include <dpct/dpct.hpp>\n"
                   "int main() {\n"
                   "    dpct::queue_ptr s = dpct::get_current_device().create_queue(true);\n"
                   "    CU(DPCT_CHECK_ERROR(dpct::get_in_order_queue().memcpy(a, b, 4)));\n"
                   "    CU(DPCT_CHECK_ERROR(dpct::get_in_order_queue()\n"
                   "                            .memset(b, 0, 4)\n"
                   "                            .wait()));\n"
                   "    CU(DPCT_CHECK_ERROR(s->memcpy(c, d, 4).wait()));\n"
                   "}\n")
    DRAINED = "(dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())"

    def test_a_test_with_a_queue_of_its_own_drains_the_device_before_them(self):
        with scratch_sycl(self.TOOL_OUTPUT, twin_path="tests/x_test.dp.cpp") as root:
            first = run_fixups(root, "tests/x_test.dp.cpp")
            self.assertEqual(first.returncode, 0, first.stderr)
            text = (root / "tests/x_test.dp.cpp").read_text()
            again = run_fixups(root, "tests/x_test.dp.cpp")
        self.assertIn("CU(DPCT_CHECK_ERROR(" + self.DRAINED + ".memcpy(a, b, 4)));", text)
        self.assertIn("CU(DPCT_CHECK_ERROR(" + self.DRAINED + "\n                            .memset(b, 0, 4)\n", text)
        self.assertIn("CU(DPCT_CHECK_ERROR(s->memcpy(c, d, 4).wait()));", text)
        self.assertEqual(text.count(self.DRAINED), 2)
        self.assertEqual(again.returncode, 0, again.stderr)
        self.assertIn("fixups: 0 file(s) changed", again.stdout)

    def test_a_test_on_the_device_queue_alone_is_left_as_it_is(self):
        one_queue = self.TOOL_OUTPUT.replace("dpct::get_current_device().create_queue(true)", "&dpct::get_in_order_queue()")
        with scratch_sycl(one_queue, twin_path="tests/x_test.dp.cpp") as root:
            first = run_fixups(root, "tests/x_test.dp.cpp")
            self.assertEqual(first.returncode, 0, first.stderr)
            text = (root / "tests/x_test.dp.cpp").read_text()
        self.assertNotIn(self.DRAINED, text)

    def test_a_parity_program_is_drained_whatever_queue_it_made(self):
        without = self.TOOL_OUTPUT.replace("    dpct::queue_ptr s = dpct::get_current_device().create_queue(true);\n", "")
        with scratch_sycl(without, twin_path="src/kernels/x_parity.cpp") as root:
            first = run_fixups(root, "src/kernels/x_parity.cpp")
            self.assertEqual(first.returncode, 0, first.stderr)
            text = (root / "src/kernels/x_parity.cpp").read_text()
        self.assertEqual(text.count(self.DRAINED), 2)


class VendoredDeviceHeader(unittest.TestCase):
    SIGNATURE = "static void get_version(const sycl::device &dev, int &major, int &minor) {\n"
    SYNC_BARRIER = (
        "\n"
        "inline void sync_barrier(sycl::event *event_ptr,\n"
        "                         sycl::queue *queue = &get_default_queue()) {\n"
        "#ifdef DPCT_PROFILING_ENABLED\n"
        "  *event_ptr = queue->ext_oneapi_submit_barrier();\n"
        "#else\n"
        "  *event_ptr = queue->single_task([=]() {});\n"
        "#endif\n"
        "}\n")
    # The device's queues as the tool library ships them: destroy_queue() takes its owner off the device's list.
    DESTROY_QUEUE = (
        "  void destroy_queue(sycl::queue *&queue) {\n"
        "    std::lock_guard<mutex_type> lock(m_mutex);\n"
        "    _queues.erase(std::remove_if(_queues.begin(), _queues.end(),\n"
        "                                  [=](const std::shared_ptr<sycl::queue> &q) -> bool {\n"
        "                                    return q.get() == queue;\n"
        "                                  }),\n"
        "                   _queues.end());\n"
        "    queue = nullptr;\n"
        "  }\n")
    HEADER = (
        "#include <sycl/sycl.hpp>\n#include <cstdlib>\n#include <string>\nnamespace dpct {\nnamespace detail {\n" + SIGNATURE +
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
        "};\n" + SYNC_BARRIER + DESTROY_QUEUE + "} // namespace dpct\n")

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

    def test_an_event_recorded_again_is_kept_a_while(self):
        # A stream's wait for the old record may still be queued when the event is recorded again (pass 2e): the
        # event recorded before goes to the thread's list of kept events instead of being released there.
        with scratch_sycl("int x;\n", self.HEADER) as root:
            first = run_fixups(root, "src/x.cpp")
            self.assertEqual(first.returncode, 0, first.stderr)
            text = (root / "include/dpct/device.hpp").read_text()
            self.assertIn("#include <cstdlib>\n#include <deque>\n", text)
            self.assertEqual(text.count("inline void keep_recorded_event(sycl::event &&recorded) {"), 1)
            self.assertLess(text.index("inline void keep_recorded_event("), text.index("inline void sync_barrier("))
            self.assertIn(
                "#ifdef DPCT_PROFILING_ENABLED\n"
                "  sycl::event recorded = queue->ext_oneapi_submit_barrier();\n"
                "#else\n"
                "  sycl::event recorded = queue->single_task([=]() {});\n"
                "#endif\n"
                "  dpct::detail::keep_recorded_event(std::move(*event_ptr));\n"
                "  *event_ptr = std::move(recorded);\n", text)
            self.assertNotIn("*event_ptr = queue->", text)

    def test_a_record_notes_its_device(self):
        # A stream's wait has to know which device recorded the event, and the runtime does not say (pass 28): the
        # record notes its stream's device where it is made, after the event object holds the new record.
        with scratch_sycl("int x;\n", self.HEADER) as root:
            first = run_fixups(root, "src/x.cpp")
            self.assertEqual(first.returncode, 0, first.stderr)
            text = (root / "include/dpct/device.hpp").read_text()
            self.assertIn("#include <sycl/sycl.hpp>\n#include \"maya/sycl_event_record.hpp\"\n", text)
            at = text.rindex("inline void sync_barrier(")
            body = text[at:text.index("\n}\n", at) + 3]
            self.assertEqual(body.count("note_event_record"), 1)
            self.assertTrue(body.endswith(
                "  *event_ptr = std::move(recorded);\n"
                "  maya::gpuport::note_event_record(event_ptr, *queue);\n"
                "}\n"))

    def test_the_devices_own_queues_are_nobodys_to_destroy(self):
        # A stream a null one migrates to is the device's in-order queue, and a teardown's `if (s) destroy_queue(s)`
        # met it in every stream no prompt had made (pass 2f): destroying it left every later use of it a jump
        # through freed memory.
        with scratch_sycl("int x;\n", self.HEADER) as root:
            first = run_fixups(root, "src/x.cpp")
            self.assertEqual(first.returncode, 0, first.stderr)
            text = (root / "include/dpct/device.hpp").read_text()
            at = text.index("void destroy_queue(sycl::queue *&queue) {")
            body = text[at:text.index("_queues.erase(", at)]
            statements = [line for line in body.splitlines() if line.strip() and not line.strip().startswith("//")]
            self.assertEqual(statements[-2:], ["    if (queue == _q_in_order || queue == _q_out_of_order)", "      return;"])
            self.assertEqual(text.count("queue = nullptr;"), 1)
            again = run_fixups(root, "src/x.cpp")
            self.assertEqual(again.returncode, 0, again.stderr)
            self.assertIn("fixups: 0 file(s) changed", again.stdout)
            self.assertIn("  if (recorded == sycl::event{})\n    return;\n", text)
            self.assertNotIn("if (!recorded)", text)
            self.assertIn("if (kept.size() > 512)\n    kept.pop_front();\n", text)
            again = run_fixups(root, "src/x.cpp")
            self.assertEqual(again.returncode, 0, again.stderr)
            self.assertIn("fixups: 0 file(s) changed", again.stdout)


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

    OPERAND_CUDA = "__device__ float4 g(const float *x) { return __ldg((const float4 *) (x + 1)); }\n"

    def test_puts_back_the_cast_the_tool_dropped_where_the_operand_is_in_parentheses(self):
        output = self.TOOL_OUTPUT + "__dpct_inline__ sycl::float4 g(const float *x) {\n" + self.NOTE + \
            "    return *(x + 1);\n}\n"
        with scratch_sycl(output, twin_path=self.PATH, cuda=self.CUDA + self.OPERAND_CUDA) as root:
            first = run_fixups(root, self.PATH)
            self.assertEqual(first.returncode, 0, first.stderr)
            self.assertEqual((root / self.PATH).read_text().count("return *((const sycl::float4 *)(x + 1));"), 1)
            again = run_fixups(root, self.PATH)
            self.assertEqual(again.returncode, 0, again.stderr)
            self.assertIn("fixups: 0 file(s) changed", again.stdout)

    def test_stops_on_a_parenthesized_operand_the_twin_does_not_have(self):
        output = self.TOOL_OUTPUT + "__dpct_inline__ sycl::float4 g(const float *x) {\n" + self.NOTE + \
            "    return *(x + 2);\n}\n"
        with scratch_sycl(output, twin_path=self.PATH, cuda=self.CUDA + self.OPERAND_CUDA) as root:
            r = run_fixups(root, self.PATH)
            self.assertEqual(r.returncode, 1, r.stderr)
            self.assertIn("x.dp.cpp: __ldg((const float4 *) (x + 1)) of x.cu is at 0 of 1 sites", r.stderr)

    def test_reads_a_load_through_another_of_cuda_s_caches_the_same_way(self):
        # __ldcg and its kin: the tool rewrites them as it does __ldg, cast and all
        cuda = self.CUDA + "__device__ float4 g(const uint8_t *x) { return __ldcg((const float4 *) (x + 1)); }\n"
        output = self.TOOL_OUTPUT + "__dpct_inline__ sycl::float4 g(const uint8_t *x) {\n" + self.NOTE + \
            "    return *(x + 1);\n}\n"
        with scratch_sycl(output, twin_path=self.PATH, cuda=cuda) as root:
            first = run_fixups(root, self.PATH)
            self.assertEqual(first.returncode, 0, first.stderr)
            self.assertEqual((root / self.PATH).read_text().count("return *((const sycl::float4 *)(x + 1));"), 1)
            again = run_fixups(root, self.PATH)
            self.assertIn("fixups: 0 file(s) changed", again.stdout)

    def test_reads_a_streaming_load_through_a_cast_the_tool_kept_as_it_wrote_it(self):
        # __ldcs: the tool keeps the cast, without the outer parentheses: that is the kept site, counted and left alone
        cuda = self.CUDA + "__device__ int2 g(const uint8_t *x) { return __ldcs((const int2 *) (x + 1)); }\n"
        output = self.TOOL_OUTPUT + "__dpct_inline__ sycl::int2 g(const uint8_t *x) {\n" + self.NOTE + \
            "    return *(const sycl::int2 *)(x + 1);\n}\n"
        with scratch_sycl(output, twin_path=self.PATH, cuda=cuda) as root:
            first = run_fixups(root, self.PATH)
            self.assertEqual(first.returncode, 0, first.stderr)
            self.assertEqual((root / self.PATH).read_text().count("return *(const sycl::int2 *)(x + 1);"), 1)
            again = run_fixups(root, self.PATH)
            self.assertEqual(again.returncode, 0, again.stderr)
            self.assertIn("fixups: 0 file(s) changed", again.stdout)

    def test_stops_on_an_ldg_of_a_shape_it_does_not_read(self):
        cuda = self.CUDA + "__device__ float4 g(const uint8_t *x) { return __ldg((const float4 *) ((const uint8_t *)x + 1)); }\n"
        with scratch_sycl(self.TOOL_OUTPUT, twin_path=self.PATH, cuda=cuda) as root:
            r = run_fixups(root, self.PATH)
            self.assertEqual(r.returncode, 1, r.stderr)
            self.assertIn("x.cu has 1 __ldg(...) of a parenthesized operand in a shape pass 20 does not read", r.stderr)

    OFFSET_CUDA = "__device__ float4 g(const float *x) { return __ldg((const float4*) x + q); }\n"

    def test_leaves_the_cast_the_tool_kept_where_an_offset_follows_the_name(self):
        output = self.TOOL_OUTPUT + "__dpct_inline__ sycl::float4 g(const float *x) {\n" + self.NOTE + \
            "    return *((const sycl::float4 *)x + q);\n}\n"
        with scratch_sycl(output, twin_path=self.PATH, cuda=self.CUDA + self.OFFSET_CUDA) as root:
            first = run_fixups(root, self.PATH)
            self.assertEqual(first.returncode, 0, first.stderr)
            self.assertEqual((root / self.PATH).read_text().count("return *((const sycl::float4 *)x + q);"), 1)
            again = run_fixups(root, self.PATH)
            self.assertEqual(again.returncode, 0, again.stderr)
            self.assertIn("fixups: 0 file(s) changed", again.stdout)

    def test_stops_on_a_cast_with_an_offset_that_the_twin_does_not_keep(self):
        output = self.TOOL_OUTPUT + "__dpct_inline__ sycl::float4 g(const float *x) {\n" + self.NOTE + \
            "    return *(x + q);\n}\n"
        with scratch_sycl(output, twin_path=self.PATH, cuda=self.CUDA + self.OFFSET_CUDA) as root:
            r = run_fixups(root, self.PATH)
            self.assertEqual(r.returncode, 1, r.stderr)
            self.assertIn("x.dp.cpp: __ldg((const float4 *) x + q) of x.cu is kept at 0 of 1 sites", r.stderr)

    def test_counts_a_kept_cast_and_a_kept_cast_with_an_offset_of_one_name_apart(self):
        cuda = self.CUDA + "__device__ int h(const uint8_t *xb) { return __ldg((const unsigned short*) xb + 2); }\n"
        output = self.TOOL_OUTPUT + "__dpct_inline__ int h(const uint8_t *xb) {\n" + self.NOTE + \
            "    return *((const uint16_t *)xb + 2);\n}\n"
        with scratch_sycl(output, twin_path=self.PATH, cuda=cuda) as root:
            r = run_fixups(root, self.PATH)
            self.assertEqual(r.returncode, 0, r.stderr)
            once = (root / self.PATH).read_text()
            self.assertEqual(once.count("*(const uint16_t *)xb * x[1]"), 1)
            self.assertEqual(once.count("*((const uint16_t *)xb + 2)"), 1)


class DeviceClock(unittest.TestCase):
    def test_a_read_of_the_globaltimer_in_any_twin_reads_zeros(self):
        body = ("__dpct_inline__ unsigned long long pull_clock() {\n"
                "    unsigned long long t;\n"
                "    /* DPCT1053: Migration of device assembly code is not supported. */\n"
                "    asm volatile(\"mov.u64 %0, %%globaltimer;\" : \"=l\"(t));\n"
                "    return t;\n"
                "}\n")
        twin = "src/ds4/pcie.dp.hpp"
        with scratch_sycl("#include <dpct/dpct.hpp>\n" + body, twin_path=twin) as root:
            first = run_fixups(root, twin)
            self.assertEqual(first.returncode, 0, first.stderr)
            once = (root / twin).read_text()
            self.assertIn("    t = maya::gpuport::dev_clock64();\n", once)
            self.assertNotIn("%%globaltimer;", once)
            self.assertTrue(once.startswith('#include <dpct/dpct.hpp>\n#include "maya/sycl_math.hpp"\n'), once[:120])
            again = run_fixups(root, twin)
            self.assertEqual(again.returncode, 0, again.stderr)
            self.assertIn("fixups: 0 file(s) changed", again.stdout)


class TemplateListInAnArgument(unittest.TestCase):
    CONVERSION = ("sycl::vec<double, 1>{((double)acc64[i] * 2.3283064365386962890625e-10)}\n"
                  "            .convert<float, sycl::rounding_mode::rte>()[0]")

    def test_a_templates_list_inside_an_argument_is_not_cut(self):
        # The tool's scalar conversion is sycl::vec<double, 1>{x}.convert<...>()[0]. Its comma was taken for the next
        # argument's, and ds4's __fadd_rn lost all of its second argument but "sycl::vec<double".
        add = "    acc[i] = __fadd_rn(\n        acc[i],\n        " + self.CONVERSION + ");\n"
        with scratch_sycl("__dpct_inline__ void k(float* acc, const long long* acc64, int i) {\n" + add + "}\n",
                          twin_path="src/ds4/x.dp.cpp") as root:
            first = run_fixups(root, "src/ds4/x.dp.cpp")
            self.assertEqual(first.returncode, 0, first.stderr)
            fixed = (root / "src/ds4/x.dp.cpp").read_text()
        self.assertEqual(fixed.count("acc[i] = maya::gpuport::fadd_rn(acc[i], " + self.CONVERSION + ");"), 1)
        self.assertNotIn("sycl::vec<double)", fixed)


class MigratedHeaderUnderItsOwnName(unittest.TestCase):
    HEADER = "src/ds4/par.h"

    def test_a_header_the_tool_migrated_under_its_own_name_gets_the_rules(self):
        # ds4_par_exp.h: a .h, so neither a .dp.hpp shadow nor a link, and its device branch names CUDA's rounded
        # operations, which only the rules rewrite
        with scratch_sycl("#define DPCT_PROFILING_ENABLED\n#include <sycl/sycl.hpp>\n#include <dpct/dpct.hpp>\n"
                          "namespace p {\n"
                          "inline float fma(float a, float b, float c) { return __fmaf_rn(a, b, c); }\n"
                          "inline float mul(float a, float b) { return __fmul_rn(a, b); }\n"
                          "}\n", twin_path=self.HEADER) as root:
            first = run_fixups(root, self.HEADER)
            self.assertEqual(first.returncode, 0, first.stderr)
            once = (root / self.HEADER).read_text()
            self.assertIn("return maya::gpuport::fmaf_rn(a, b, c);", once)
            self.assertIn("return maya::gpuport::fmul_rn(a, b);", once)
            self.assertIn('#include <dpct/dpct.hpp>\n#include "maya/sycl_math.hpp"\n', once)
            self.assertNotIn("__fm", once)
            again = run_fixups(root, self.HEADER)
            self.assertEqual(again.returncode, 0, again.stderr)
            self.assertIn("fixups: 0 file(s) changed", again.stdout)


class LinkedHeader(unittest.TestCase):
    HEADER = "src/ds4/compat.dp.hpp"
    MAYA = "#define hipEventDisableTiming cudaEventDisableTiming\n"

    def test_a_rule_that_changes_a_linked_header_gives_the_twin_its_own_copy(self):
        with scratch_sycl(self.MAYA, twin_path=self.HEADER) as root:
            maya = root.parent / "src/ds4/compat.cuh"
            maya.parent.mkdir(parents=True)
            maya.write_text(self.MAYA)
            twin = root / self.HEADER
            twin.unlink()
            twin.symlink_to(maya)
            r = run_fixups(root, self.HEADER)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(maya.read_text(), self.MAYA)
            self.assertFalse(twin.is_symlink())
            self.assertEqual(twin.read_text(), "#define hipEventDisableTiming 0\n")
            again = run_fixups(root, self.HEADER)
            self.assertEqual(again.returncode, 0, again.stderr)
            self.assertIn("fixups: 0 file(s) changed", again.stdout)


class HostRegistrationFlags(unittest.TestCase):
    BODY = ("void f(Dev& d) {\n"
            "    const unsigned pin_fl = copy_pin_flags(cudaHostRegisterPortable | cudaHostRegisterMapped);\n"
            "    bool ok = true;\n"
            "    if (cudaDeviceGetAttribute(\n"
            "            &ok, cudaDevAttrCanUseHostPointerForRegisteredMem, d.id) !=\n"
            "        0) ok = 0;\n"
            "    int v = 0;\n"
            "    if (cudaDeviceGetAttribute(\n"
            "            &v, cudaDevAttrHostRegisterReadOnlySupported, d.id) != 0)\n"
            "        (void)0;\n"
            "    if (all) return pin_fl | cudaHostRegisterReadOnly;\n"
            "}\n")

    def test_each_flag_is_zero_and_each_question_has_the_ports_answer(self):
        # ds4's copy_pin_flags and its two questions on registered memory (ds4_model.cu)
        with scratch_sycl(self.BODY, twin_path="src/ds4/x.cpp") as root:
            first = run_fixups(root, "src/ds4/x.cpp")
            self.assertEqual(first.returncode, 0, first.stderr)
            fixed = (root / "src/ds4/x.cpp").read_text()
            again = run_fixups(root, "src/ds4/x.cpp")
            self.assertEqual(again.returncode, 0, again.stderr)
            self.assertIn("fixups: 0 file(s) changed", again.stdout)
        self.assertIn("copy_pin_flags(0u | 0u)", fixed)
        self.assertIn("ok = maya::gpuport::can_register_host_memory();", fixed)
        self.assertIn("v = 0;", fixed)
        self.assertIn("return pin_fl | 0u;", fixed)
        self.assertNotIn("cuda", fixed)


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
        self.assertIn("while (maya::gpuport::sys_load(&((const MoeResponse *)r)->seq) != 3u) {", fixed)
        self.assertIn("const int nu = maya::gpuport::sys_load_mapped(&((const MoeResponse *)r)->n_upd);", fixed)
        self.assertIn("const unsigned long long src = maya::gpuport::dev_load(&((const unsigned long long *)fetch_src)[tid]);", fixed)
        self.assertIn("if (tid < 8) maya::gpuport::dev_store(&((int32_t *)out)[tid], nu);", fixed)
        self.assertNotIn("volatile", fixed)

    NOTE = "/* DPCT1008: clock64 function is not defined in SYCL. */\n"

    def test_a_wait_bounded_on_the_clock_is_bounded_by_reads_in_its_braces(self):
        # The shape of glm_fast's seven waits: the bound is tested in the loop's braces, the diagnostic written before
        # the break, and the tool's note on the clock above each of the two statements.
        fixed = self.fixed(
            "__dpct_inline__ void moe_wait_kernel(const MoeDev *d, const MoeResponse *r, unsigned int s_need) {\n"
            "    if (item_ct1.get_local_id(2) == 0) {\n"
            "        /* DPCT1008: clock64 function is not defined in SYCL. This is a hardware-specific feature. */\n"
            "        const long long t0 = maya::gpuport::dev_clock64();   // bounded like moe_wait (~60 s)\n"
            "        while (((volatile const MoeResponse*) r)->seq != s_need) {\n"
            "            /* DPCT1008: clock64 function is not defined in SYCL. This is a hardware-specific feature. */\n"
            "            if (maya::gpuport::dev_clock64() - t0 > (1ll << 36)) {\n"
            "                wait_gave_up(d->wait_diag, 1u, s_need, ((volatile const MoeResponse*) r)->seq);\n"
            "                break;\n"
            "            }\n"
            "        }\n"
            "    }\n"
            "}\n" + self.LAUNCH % "moe_wait_kernel(d, r, s_need)")
        self.assertIn("        unsigned int wait_spins = 0;   // bounded like moe_wait (~60 s)\n"
                      "        while (maya::gpuport::sys_load(&((const MoeResponse *)r)->seq) != s_need) {\n"
                      "            if (++wait_spins > maya::gpuport::wait_reads()) {\n"
                      "                wait_gave_up(d->wait_diag, 1u, s_need, "
                      "maya::gpuport::sys_load(&((const MoeResponse *)r)->seq));\n", fixed)
        self.assertNotIn("dev_clock64", fixed)
        self.assertNotIn("DPCT1008", fixed)

    def test_two_waits_in_one_file_each_take_their_own_limit(self):
        # glm_fast has seven waits, and every one calls its clock t0: a limit belongs to the nearest clock before it.
        wait = ("__dpct_inline__ void w%d(const MoeResponse *r, unsigned int s_need) {\n"
                "    /* DPCT1008: clock64 function is not defined in SYCL. */\n"
                "    const long long t0 = maya::gpuport::dev_clock64();\n"
                "    while (((volatile const MoeResponse*) r)->seq != s_need + %du) {\n"
                "        /* DPCT1008: clock64 function is not defined in SYCL. */\n"
                "        if (maya::gpuport::dev_clock64() - t0 > (1ll << 36)) { wait_gave_up(r, %du); break; }\n"
                "    }\n"
                "}\n")
        fixed = self.fixed(wait % (0, 0, 1) + wait % (1, 1, 2) + self.LAUNCH % "w0(r, 3u)")
        for n, need, kind in ((0, 0, 1), (1, 1, 2)):
            self.assertIn("    unsigned int wait_spins = 0;\n"
                          f"    while (maya::gpuport::sys_load(&((const MoeResponse *)r)->seq) != s_need + {need}u) {{\n"
                          f"        if (++wait_spins > maya::gpuport::wait_reads()) {{ wait_gave_up(r, {kind}u); break; }}\n"
                          "    }\n"
                          "}\n", fixed)
        self.assertEqual((fixed.count("unsigned int wait_spins = 0;"), fixed.count("++wait_spins >")), (2, 2))
        self.assertNotIn("dev_clock64", fixed)
        self.assertNotIn("DPCT1008", fixed)

    def test_a_payload_read_once_keeps_the_hinted_reader(self):
        fixed = self.fixed(
            "__dpct_inline__ void add_part(const CpuAnswer *r, float *out, int n_embd, int tid) {\n"
            "    const int nu = ((volatile const CpuAnswer*) r)->n_upd;\n"
            "    for (int e = tid; e < n_embd; e += 256) out[e] += ((volatile const CpuAnswer*) r)->part[e];\n"
            "}\n" + self.LAUNCH % "add_part(r, out, n_embd, tid)")
        self.assertIn("    const int nu = maya::gpuport::sys_load_mapped(&((const CpuAnswer *)r)->n_upd);\n", fixed)
        self.assertIn("    for (int e = tid; e < n_embd; e += 256) "
                      "out[e] += maya::gpuport::sys_load_mapped(&((const CpuAnswer *)r)->part[e]);\n", fixed)
        self.assertNotIn("sys_load(", fixed)

    def test_a_walk_indexed_through_names_set_from_its_counter_is_no_poll(self):
        # ds4's router reads a request's picks: `const int t = j / kPicks, i = j % kPicks;` walks with j
        fixed = self.fixed(
            "__dpct_inline__ void picks(const CpuAnswer *r, float *w, int *ids) {\n"
            "    for (int j = item_ct1.get_local_id(2); j < 32 * 8; j += item_ct1.get_local_range(2)) {\n"
            "        const int t = j / 8, i = j % 8;\n"
            "        if (((volatile const CpuAnswer*) r)->seq != 0u) break;\n"
            "        ids[j] = ((volatile const CpuAnswer*) r)->ids[t][i];\n"
            "        w[j] = ((volatile const CpuAnswer*) r)->w[t][i];\n"
            "    }\n"
            "}\n" + self.LAUNCH % "picks(r, w, ids)")
        self.assertIn("        if (maya::gpuport::sys_load(&((const CpuAnswer *)r)->seq) != 0u) break;\n", fixed)
        self.assertIn("        ids[j] = maya::gpuport::sys_load_mapped(&((const CpuAnswer *)r)->ids[t][i]);\n", fixed)
        self.assertIn("        w[j] = maya::gpuport::sys_load_mapped(&((const CpuAnswer *)r)->w[t][i]);\n", fixed)
        self.assertEqual(fixed.count("sys_load("), 1)

    def test_a_fixed_address_read_in_a_loop_over_something_else_is_a_poll(self):
        fixed = self.fixed(
            "__dpct_inline__ void skip_gate_kernel(const volatile int *host_from, int t, int *out) {\n"
            "    for (int c = 0; c < 16; ++c) out[c] = *host_from <= t ? 1 : 0;\n"
            "}\n" + self.LAUNCH % "skip_gate_kernel(host_from, t, out)")
        self.assertIn("    for (int c = 0; c < 16; ++c) "
                      "out[c] = maya::gpuport::sys_load((const int *)host_from) <= t ? 1 : 0;\n", fixed)

    def test_a_read_in_a_do_loop_and_in_a_for_condition_is_a_poll(self):
        fixed = self.fixed(
            "__dpct_inline__ void polls(const MoeResponse *r, unsigned int s_need, unsigned int *seen) {\n"
            "    do {\n"
            "        *seen = ((volatile const MoeResponse*) r)->seq;\n"
            "    } while (*seen == 0u);\n"
            "    for (int i = 0; ((volatile const MoeResponse*) r)->seq != s_need; ++i) {\n"
            "    }\n"
            "}\n" + self.LAUNCH % "polls(r, s_need, seen)")
        self.assertEqual(fixed.count("maya::gpuport::sys_load(&((const MoeResponse *)r)->seq)"), 2)
        self.assertNotIn("sys_load_mapped", fixed)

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
        self.assertIn("    while (maya::gpuport::sys_load(&r->seq) != s_need) {\n", fixed)
        self.assertIn("        if (maya::gpuport::sys_load(&r->ready[2]) >> 1) { wait_gave_up(d.wait_diag, 1u, s_need, maya::gpuport::sys_load(&r->seq)); break; }\n", fixed)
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

    def test_passes_over_the_brackets_inside_a_message(self):
        # glm_model: two log messages hold a bracket each, and counting them left the matcher one bracket deep for the
        # rest of the file, so the next function's body never closed
        fixed = self.fixed(
            "bool load(int i, std::string &where) {\n"
            "    where += (i ? \", [\" : \"[\") + std::to_string(i) +\n"
            "              \") on CUDA\" + std::to_string(i);\n"
            "    const char close = ')';\n"
            "    return true;\n"
            "}\n"
            "__dpct_inline__ void wait_answer(const unsigned int *flag) { while (*(volatile const unsigned int*) flag) {} }\n"
            + self.LAUNCH % "wait_answer(flag)")
        self.assertIn("while (maya::gpuport::dev_load((const unsigned int *)flag)) {}", fixed)
        self.assertIn('where += (i ? ", [" : "[") + std::to_string(i) +', fixed)

    def test_a_call_rule_reads_arguments_past_what_a_literal_holds(self):
        rule = helpers["calls"]({"f": lambda a: "<" + str(len(a)) + ">"})
        self.assertEqual(rule('x = f(a, ",(", g(\'[\', "\\\""), \');\');'), "x = <4>;")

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

    HOST_RESET = "void reset(const unsigned int *h_flag) { if (h_flag) *(volatile unsigned int*) h_flag = 0u; }\n"

    def host_reset_with(self, source: str) -> subprocess.CompletedProcess[str]:
        with scratch_sycl(self.HEAD + self.HOST_RESET, twin_path=self.PATH, cuda=source) as root:
            return run_fixups(root, self.PATH)

    def test_takes_a_function_mayas_source_never_marks_for_host_code(self):
        with scratch_sycl(self.HEAD + self.HOST_RESET, twin_path=self.PATH,
                          cuda="#include <cuda_runtime.h>\n" + self.HOST_RESET) as root:
            first = run_fixups(root, self.PATH)
            self.assertEqual(first.returncode, 0, first.stderr)
            self.assertEqual((root / self.PATH).read_text(), self.HEAD + self.HOST_RESET)
            again = run_fixups(root, self.PATH)
            self.assertEqual(again.returncode, 0, again.stderr)
            self.assertIn("fixups: 0 file(s) changed", again.stdout)

    def test_still_stops_when_the_source_marks_the_function_device_code(self):
        for source in (self.HOST_RESET.replace("void reset(", "__device__ void reset("),
                       "#define HD __device__\n" + self.HOST_RESET.replace("void reset(", "HD void reset(")):
            r = self.host_reset_with(source)
            self.assertEqual(r.returncode, 1, r.stdout)
            self.assertIn("in a function pass 21 cannot tell device code from host code", r.stderr)

    def test_every_named_function_of_a_host_file_is_host_code(self):
        body = "int before;\n" + self.HOST_RESET
        with scratch_sycl(self.HEAD + body, twin_path="src/core/x.cpp") as root:
            (root.parent / "src/core").mkdir(parents=True)
            (root.parent / "src/core/x.cpp").write_text("int before;\n" + self.HOST_RESET)
            r = run_fixups(root, "src/core/x.cpp")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual((root / "src/core/x.cpp").read_text(), self.HEAD + body)

    def test_reads_through_a_volatile_pointer_into_device_memory_atomically(self):
        # ds4's stream_fetch_kernel: block 0 alone polls the host's pull and copies what it saw into a device flag
        # (dalloc'd) the other blocks wait on
        fixed = self.fixed(
            "__dpct_inline__ void stream_fetch_kernel(Pull *p, unsigned int seq, unsigned int *dflag, int tid) {\n"
            "    const volatile Pull *vp = (const volatile Pull *)p;\n"
            "    volatile unsigned int *df = dflag;\n"
            "    if (tid == 0) {\n"
            "        while (vp->seq != seq) { }\n"
            "        ((volatile Pull *)p)->t_beg = 0ull;\n"
            "        df[0] = seq;\n"
            "    } else {\n"
            "        while (df[0] != seq) { }\n"
            "    }\n"
            "    df[1] = vp->bad[0] != 0u ? ~seq : seq;\n"
            "}\n" + self.LAUNCH % "stream_fetch_kernel(p, 3u, dflag, tid)")
        self.assertIn("while (maya::gpuport::sys_load(&vp->seq) != seq)", fixed)
        self.assertIn("maya::gpuport::sys_store_mapped(&((Pull *)p)->t_beg, 0ull);", fixed)
        self.assertIn("maya::gpuport::dev_store((unsigned int *)&df[0], seq);", fixed)
        self.assertIn("while (maya::gpuport::dev_load((const unsigned int *)&df[0]) != seq)", fixed)
        self.assertIn("maya::gpuport::dev_store((unsigned int *)&df[1], "
                      "maya::gpuport::sys_load_mapped(&vp->bad[0]) != 0u ? ~seq : seq);", fixed)
        # The declarations keep their word; no access through them does.
        self.assertIn("    const volatile Pull *vp = (const volatile Pull *)p;\n"
                      "    volatile unsigned int *df = dflag;\n", fixed)
        self.assertEqual(fixed.count("volatile"), 3)
        self.assertNotIn("sys_load((const unsigned int *)&df", fixed)


class TensorParallelThroughHostMemory(unittest.TestCase):
    """glm_tp: two GPUs' partial sums meet in pinned host memory. Pass 9 gives the publisher's payload the uncached
    store; pass 9c bounds the puller's spin, which the source timed by a device clock, by reads; pass 21 keeps the
    flags in host-mapped memory although their type says device memory, and pass 21b gives the spin's read the fenced
    reader."""
    HEAD = "#include <dpct/dpct.hpp>\n"
    PATH = "src/core/glm_tp.dp.cpp"
    TWIN = (
        "__dpct_inline__ void tp_publish_kernel(const sycl::float4 *__restrict__ src,\n"
        "                                       sycl::float4 *dst, int n4,\n"
        "                                       unsigned *flag, unsigned v) {\n"
        "    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();\n"
        "    for (int i = item_ct1.get_local_id(2); i < n4;\n"
        "         i += item_ct1.get_local_range(2)) dst[i] = src[i];\n"
        "    item_ct1.barrier(sycl::access::fence_space::local_space);\n"
        "    if (item_ct1.get_local_id(2) == 0) {\n"
        "        *(volatile unsigned*) flag = v;\n"
        "    }\n"
        "}\n"
        "__dpct_inline__ void tp_pull_kernel(const unsigned *fin, unsigned v,\n"
        "                                    float *__restrict__ dst, const float *src,\n"
        "                                    int n) {\n"
        "    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();\n"
        "    if (item_ct1.get_local_id(2) == 0) {\n"
        "        /*\n"
        "        DPCT1008: clock64 function is not defined in SYCL. This is a\n"
        "        hardware-specific feature.\n"
        "        */\n"
        "        const long long t0 = maya::gpuport::dev_clock64();\n"
        "        while ((int) (*(const volatile unsigned*) fin - v) < 0)\n"
        "            /* DPCT1008: clock64 function is not defined in SYCL. */\n"
        "            if (maya::gpuport::dev_clock64() - t0 > (1ll << 37)) break;\n"
        "    }\n"
        "    item_ct1.barrier(sycl::access::fence_space::local_space);\n"
        "    const volatile float* s = src;\n"
        "    for (int i = 0; i < n; ++i) dst[i] = s[i];\n"
        "}\n"
        "void Glm5Model::tp_all_reduce(float *buf, dpct::queue_ptr s) {\n"
        "    GlmTpGroup* G = tpg_;\n"
        "    {\n"
        "        s->submit([&](sycl::handler &cgh) {\n"
        "            const unsigned int *G_fin_ct0 = G->fin;\n"
        "            const float *G_sum_ct3 = G->sum;\n"
        "            cgh.parallel_for<dpct_kernel_name<class tp_pull_kernel_db8d42>>(\n"
        "                sycl::nd_range<3>(sycl::range(1, 1, 4) * sycl::range(1, 1, 256),\n"
        "                                  sycl::range(1, 1, 256)),\n"
        "                [=](sycl::nd_item<3> item_ct1) {\n"
        "                    tp_pull_kernel(G_fin_ct0, v, buf, G_sum_ct3, E);\n"
        "                });\n"
        "        });\n"
        "    }\n"
        "}\n")

    def fixed(self, twin: str) -> tuple[subprocess.CompletedProcess[str], str]:
        with scratch_sycl(self.HEAD + twin, twin_path=self.PATH) as root:
            first = run_fixups(root, self.PATH)
            return first, (root / self.PATH).read_text()

    def test_publishes_the_payload_and_flags_as_mapped_memory_and_bounds_the_spin(self):
        first, fixed = self.fixed(self.TWIN)
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertIn("i += item_ct1.get_local_range(2)) maya::gpuport::sys_store_mapped(dst + i, src[i]);", fixed)
        self.assertIn("        maya::gpuport::sys_store_mapped((unsigned *)flag, v);\n", fixed)
        self.assertIn("        unsigned int wait_spins = 0;\n"
                      "        while ((int) (maya::gpuport::sys_load((const unsigned *)fin) - v) < 0)\n"
                      "            if (++wait_spins > maya::gpuport::wait_reads()) break;\n", fixed)
        self.assertIn("    for (int i = 0; i < n; ++i) dst[i] = maya::gpuport::sys_load_mapped((const float *)&s[i]);\n", fixed)
        self.assertIn("void Glm5Model::tp_all_reduce(float *buf, dpct::queue_ptr s) {\n    GlmTpGroup* G = tpg_;\n", fixed)
        self.assertIn("                    tp_pull_kernel(G_fin_ct0, v, buf, G_sum_ct3, E);\n", fixed)
        self.assertNotIn("spin_max", fixed)
        self.assertNotIn("dev_clock64", fixed)
        self.assertNotIn("DPCT1008", fixed)

    def test_is_the_same_again(self):
        with scratch_sycl(self.HEAD + self.TWIN, twin_path=self.PATH) as root:
            first = run_fixups(root, self.PATH)
            self.assertEqual(first.returncode, 0, first.stderr)
            once = (root / self.PATH).read_text()
            again = run_fixups(root, self.PATH)
            self.assertEqual(again.returncode, 0, again.stderr)
            self.assertIn("fixups: 0 file(s) changed", again.stdout)
            self.assertEqual((root / self.PATH).read_text(), once)

    def test_stops_where_a_clock_starts_and_no_limit_follows(self):
        twin = self.TWIN.replace("if (maya::gpuport::dev_clock64() - t0 > (1ll << 37)) break;", "if (v == 0u) break;")
        with scratch_sycl(self.HEAD + twin, twin_path=self.PATH) as root:
            r = run_fixups(root, self.PATH)
            self.assertEqual(r.returncode, 1, r.stdout)
            self.assertIn("'t0' starts and no limit on it follows", r.stderr)


class EngineHostCode(unittest.TestCase):
    """What the engine's host code meets on its way from the tool's output to a twin that compiles (the first compile
    check of sycl/src/core, sycl/src/prefill and sycl/src/program)."""
    HEAD = "#include <dpct/dpct.hpp>\n"
    PATH = "src/core/x.dp.cpp"

    def fixed(self, body: str, twin_path: str = PATH) -> tuple[subprocess.CompletedProcess[str], str]:
        with scratch_sycl(self.HEAD + body, twin_path=twin_path) as root:
            first = run_fixups(root, twin_path)
            return first, (root / twin_path).read_text()

    def assert_made(self, body: str, *expected: str, twin_path: str = PATH) -> str:
        r, fixed = self.fixed(body, twin_path)
        self.assertEqual(r.returncode, 0, r.stderr)
        for text in expected:
            self.assertIn(text, fixed)
        return fixed

    def test_a_stream_cast_takes_its_members_and_a_wait_its_stream(self):
        fixed = self.assert_made(
            "void f(dpct::queue_ptr main_cs, dpct::queue_ptr copy, Model& m, char* a, char* b, int n) {\n"
            "    const dpct::queue_ptr cs = (dpct::queue_ptr) m.cs;\n"
            "    if (DPCT_CHECK_ERROR((cudaStream_t)main_cs->wait()) != 0) return;\n"
            "    if (DPCT_CHECK_ERROR((cudaStream_t)0->wait()) != 0) return;\n"
            "    dpct::get_current_device().destroy_queue((cudaStream_t)cs);\n"
            "    DPCT_CHECK_ERROR((dpct::queue_ptr)copy->memcpy(a, b, n));\n"
            "    DPCT_CHECK_ERROR(m->q->memcpy(a, b, n));\n"
            "}\n",
            "    const dpct::queue_ptr cs = maya::gpuport::q_of(m.cs);\n",
            "    if (DPCT_CHECK_ERROR(maya::gpuport::q_of(main_cs)->wait()) != 0) return;\n",
            "    if (DPCT_CHECK_ERROR(maya::gpuport::q_of(0)->wait()) != 0) return;\n",
            "    maya::gpuport::destroy_queue(cs);\n",
            "    DPCT_CHECK_ERROR(maya::gpuport::q_of(copy)->memcpy(a, b, n));\n",
            "    DPCT_CHECK_ERROR(m->q->memcpy(a, b, n));\n")
        self.assertNotIn("cudaStream_t", fixed)

    def test_a_streams_wait_on_an_event_goes_through_the_port(self):
        # The tool's form of cudaStreamWaitEvent is the queue's barrier over the event, which on two devices puts the
        # second card's engine on the first card's signal (pass 28): every wait goes through stream_wait_event(), with
        # the queue as it was spelled (its own parentheses off) and the event as it was spelled inside the braces.  A
        # record, a bare barrier and a comment quoting the tool's form stay as they are.
        fixed = self.assert_made(
            "void f(FastState* FA, FastState* FB, FastState* F, Part* prev, C& m, R& S, dpct::queue_ptr s, void* stream, "
            "int slot, int sl, int b) {\n"
            "    FA->cs->memcpy(FA->hop_h, FA->state_, 16);\n"
            "    dpct::sync_barrier(FA->ev_hop, FA->cs);\n"
            "    (FB->cs)->ext_oneapi_submit_barrier({*FA->ev_hop});\n"
            "    s->ext_oneapi_submit_barrier({*F->ev_pf_prev});\n"
            "    (F->cs)->ext_oneapi_submit_barrier({*prev->fast_->win.ev_tok[sl]});\n"
            "    if (DPCT_CHECK_ERROR(s->ext_oneapi_submit_barrier({*(dpct::event_ptr)ev_h2d_[slot]})) != 0) return;\n"
            "    if (m.stage_live[sl])(m.copy)->ext_oneapi_submit_barrier(\n"
            "                                    {*m.used[sl]});\n"
            "    DPCT_CHECK_ERROR(dpct::get_in_order_queue().ext_oneapi_submit_barrier( {*R.ev_ready[b]}));\n"
            "    DPCT_CHECK_ERROR(maya::gpuport::q_of(stream)\n"
            "                      ->ext_oneapi_submit_barrier({*m.copied[sl]}));\n"
            "    dpct::sync_barrier(S->ev_xh, FA->cs);\n"
            "    FA->cs->ext_oneapi_submit_barrier();\n"
            "    // fast_mtp pass\n"
            "    (F->cs)->ext_oneapi_submit_barrier({*head->spec_ev_hop_[sl]});\n"
            "    // as the tool wrote it: (FB->cs)->ext_oneapi_submit_barrier({*FA->ev_hop});\n"
            "}\n",
            "#include \"maya/sycl_queue.hpp\"\n",
            "maya::gpuport::stream_wait_event(FB->cs, FA->ev_hop);\n",
            "maya::gpuport::stream_wait_event(s, F->ev_pf_prev);\n",
            "maya::gpuport::stream_wait_event(F->cs, prev->fast_->win.ev_tok[sl]);\n",
            "maya::gpuport::stream_wait_event(s, (dpct::event_ptr)ev_h2d_[slot])) != 0) return;\n",
            "maya::gpuport::stream_wait_event(m.copy, m.used[sl]);\n",
            "maya::gpuport::stream_wait_event(dpct::get_in_order_queue(), R.ev_ready[b]));\n",
            "maya::gpuport::stream_wait_event(maya::gpuport::q_of(stream), m.copied[sl]));\n",
            "dpct::sync_barrier(S->ev_xh, FA->cs);\n",
            "FA->cs->ext_oneapi_submit_barrier();\n",
            "// as the tool wrote it: (FB->cs)->ext_oneapi_submit_barrier({*FA->ev_hop});\n")
        self.assertEqual(fixed.count("ext_oneapi_submit_barrier({"), 1)
        self.assertIn("// fast_mtp pass\n"
                      "    maya::gpuport::stream_wait_event(F->cs, head->spec_ev_hop_[sl]);\n", fixed)

    def test_a_wait_on_several_events_stops_the_pass(self):
        with scratch_sycl(self.HEAD + "void f(dpct::queue_ptr s, dpct::event_ptr a, dpct::event_ptr b) {\n"
                          "    s->ext_oneapi_submit_barrier({*a, *b});\n}\n", twin_path=self.PATH) as root:
            r = run_fixups(root, self.PATH)
            self.assertEqual(r.returncode, 1, r.stdout)
            self.assertIn("a stream's wait on several events, which pass 28 does not know", r.stderr)

    def test_a_wait_on_what_no_pointer_points_to_stops_the_pass(self):
        with scratch_sycl(self.HEAD + "void f(dpct::queue_ptr s, sycl::event ready) {\n"
                          "    s->ext_oneapi_submit_barrier(std::vector<sycl::event>{ready});\n}\n", twin_path=self.PATH) as root:
            r = run_fixups(root, self.PATH)
            self.assertEqual(r.returncode, 1, r.stdout)
            self.assertIn("a stream's wait of a shape pass 28 does not know", r.stderr)

    def test_a_streams_wait_is_made_once(self):
        twin = ("void f(dpct::queue_ptr s, dpct::event_ptr e) {\n"
                "    s->ext_oneapi_submit_barrier({*e});\n}\n")
        with scratch_sycl(self.HEAD + twin, twin_path=self.PATH) as root:
            first = run_fixups(root, self.PATH)
            self.assertEqual(first.returncode, 0, first.stderr)
            once = (root / self.PATH).read_text()
            self.assertIn("maya::gpuport::stream_wait_event(s, e);\n", once)
            again = run_fixups(root, self.PATH)
            self.assertEqual(again.returncode, 0, again.stderr)
            self.assertIn("fixups: 0 file(s) changed", again.stdout)
            self.assertEqual((root / self.PATH).read_text(), once)

    def test_a_copy_whose_stream_was_a_choice_gets_the_whole_choice(self):
        self.assert_made(
            "void g(Experts* gs, dpct::queue_ptr adapt_stream, Cache& xcache, char* b, int nbytes) {\n"
            "    if (nbytes > 0) {\n"
            "    } else if (DPCT_CHECK_ERROR(\n"
            "                   gs ? gs->adapt_stream\n"
            "                      : adapt_stream->memcpy(\n"
            "                            gs ? gs->cache.device_slot(slot)\n"
            "                               : xcache.device_slot(slot),\n"
            "                            b, (size_t)nbytes)) != 0) return;\n"
            "}\n",
            "maya::gpuport::q_of(gs ? gs->adapt_stream : adapt_stream)->memcpy(\n")

    def test_a_copy_whose_stream_was_a_choice_on_a_comparison_gets_the_whole_choice(self):
        # maya's `s != nullptr ? s : d.st` (ds4_model's copy of the penalties' rows, main of 2026-12-02): the choice is
        # from the comparison on, not from nullptr
        self.assert_made(
            "void g(Dev& d, dpct::queue_ptr s, int32_t* d_pen, const int32_t* h_pen, size_t n) {\n"
            "    s != nullptr ? s\n"
            "                 : d.st->memcpy(d_pen, h_pen, n);\n"
            "}\n",
            "maya::gpuport::q_of(s != nullptr ? s : d.st)->memcpy(d_pen, h_pen, n);\n")

    def test_the_device_sync_and_the_attributes_without_a_counterpart(self):
        self.assert_made(
            "void h(float* tab, std::vector<float>& host, int n, int d) {\n"
            "    int e = 0;\n"
            "    if (e == 0) e = DPCT_CHECK_ERROR(nullptr->wait());\n"
            "    int khz = 0, bits = 0;\n"
            "    if (cudaDeviceGetAttribute(&khz, cudaDevAttrMemoryClockRate, d) != 0)\n"
            "        khz = 0;\n"
            "    if (cudaDeviceGetAttribute(&bits, cudaDevAttrGlobalMemoryBusWidth, d) !=\n"
            "        0) bits = 0;\n"
            "    use(tab, host, n, khz, bits);\n"
            "}\n",
            "    if (e == 0) e = DPCT_CHECK_ERROR(dpct::get_current_device().queues_wait_and_throw());\n"
            "    int khz = 0, bits = 0;\n    use(tab, host, n, khz, bits);\n")

    def test_an_upload_nobody_reads_the_status_of_goes(self):
        fixed = self.assert_made(
            "bool build(dpct::queue_ptr cs) {\n"
            "    delete (graph);\n"
            "    // an explicit upload: the first launch's implicit one blocked behind a device-side spin\n"
            "    /*\n"
            "    DPCT1007: Migration of cudaGraphUpload is not supported.\n"
            "    */\n"
            "    cudaGraphUpload(exec, cs);\n"
            "    cs->wait();\n"
            "    return true;\n"
            "}\n",
            "    // an explicit upload: the first launch's implicit one blocked behind a device-side spin\n    cs->wait();\n")
        self.assertNotIn("cudaGraphUpload", fixed)

    def test_a_host_lambda_is_called_before_the_launch_not_in_the_kernel(self):
        fixed = self.assert_made(
            "bool Glm5Model::step(dpct::queue_ptr cs) {\n"
            "    const std::string L = \"1\";\n"
            "    const auto W = [&](const char* suffix) { return w_.at(\"blk.\" + L + \".\" + suffix); };\n"
            "    const float* before = W(\"x\");\n"
            "    {\n"
            "        cs->submit([&](sycl::handler &cgh) {\n"
            "            const float *A_ct0 = A + 1;\n"
            "            cgh.parallel_for<dpct_kernel_name<class rms_norm_kernel_418d16>>(\n"
            "                sycl::nd_range<3>(sycl::range(1, 1, 256), sycl::range(1, 1, 256)),\n"
            "                [=](sycl::nd_item<3> item_ct1) {\n"
            "                    rms_norm_kernel(A_ct0, W(\"attn_norm.weight\"), A_ct0, W(\"attn_norm.weight\"));\n"
            "                });\n"
            "        });\n"
            "    }\n"
            "    return before != nullptr;\n"
            "}\n",
            "    const float* before = W(\"x\");\n",
            "            const float *A_ct0 = A + 1;\n"
            "            const auto W_ct0 = W(\"attn_norm.weight\");\n"
            "            const auto W_ct1 = W(\"attn_norm.weight\");\n"
            "            cgh.parallel_for<dpct_kernel_name<class rms_norm_kernel_418d16>>(\n",
            "                    rms_norm_kernel(A_ct0, W_ct0, A_ct0, W_ct1);\n")
        self.assertEqual(fixed.count('W("attn_norm.weight")'), 2)

    def test_a_host_task_is_the_callbacks_body(self):
        self.assert_made(
            "void publish(Verifier* v, int n) {\n"
            "    FlagSet& fs = v->flag_sets_[0];\n"
            "    v->copy_->submit([&](sycl::handler &cgh) {\n"
            "        cgh.host_task([=]() {\n"
            "            [](void *p) {\n"
            "                FlagSet *s = (FlagSet *)p; raise_flag(s->flag, s->value);\n"
            "            }(&fs);\n"
            "        });\n"
            "    });\n"
            "}\n",
            "        cgh.host_task([=]() {\n"
            "            const void *p = (&fs);\n"
            "                FlagSet *s = (FlagSet *)p; raise_flag(s->flag, s->value);\n"
            "        });\n")

    ARENA = (
        "// ---- The lendable arena (the on-demand vision encoder).  CUDA's virtual memory API.\n"
        "// to the driver, and a new piece mapped at the same address later makes the range whole again.  HIP builds keep\n"
        "// the one allocation (lendable() is false; the engine then lends only memory that is already free).\n"
        "#if !defined(MAYA_USE_HIP)\n"
        "namespace {\n"
        "struct Vmm {\n"
        "    int (*reserve)(dpct::device_ptr *, size_t, size_t, dpct::device_ptr, unsigned long long) = nullptr;\n"
        "};\n"
        "}  // namespace\n"
        "bool LendableArena::open(uint64_t bytes, std::string& err) { return vmm().ok; }\n"
        "#else\n"
        "bool LendableArena::open(uint64_t, std::string& err) { err = \"a HIP build\"; return false; }\n"
        "bool LendableArena::map_piece(Piece&, std::string& err) { err = \"a HIP build\"; return false; }\n"
        "#endif\n"
        "bool ExpertCache::lend_tail() { return arena_.lendable_bytes(0) > 0; }\n")

    def test_a_block_takes_the_branch_the_other_backend_wrote(self):
        with scratch_sycl(self.HEAD + self.ARENA, twin_path="src/core/expert_cache.cpp") as root:
            first = run_fixups(root, "src/core/expert_cache.cpp")
            self.assertEqual(first.returncode, 0, first.stderr)
            fixed = (root / "src/core/expert_cache.cpp").read_text()
            again = run_fixups(root, "src/core/expert_cache.cpp")
            self.assertEqual(again.returncode, 0, again.stderr)
            self.assertIn("fixups: 0 file(s) changed", again.stdout)
        self.assertEqual(fixed, self.HEAD + (
            "// ---- The lendable arena (the on-demand vision encoder).  CUDA's virtual memory API.\n"
            "// to the driver, and a new piece mapped at the same address later makes the range whole again.  HIP builds keep\n"
            "// the one allocation (lendable() is false; the engine then lends only memory that is already free).\n"
            "bool LendableArena::open(uint64_t, std::string& err) { err = \"a build without CUDA's virtual memory API\"; "
            "return false; }\n"
            "bool LendableArena::map_piece(Piece&, std::string& err) { err = \"a build without CUDA's virtual memory API\"; "
            "return false; }\n"
            "bool ExpertCache::lend_tail() { return arena_.lendable_bytes(0) > 0; }\n"))

    def test_stops_when_the_block_no_longer_opens_as_it_did(self):
        with scratch_sycl(self.HEAD + self.ARENA.replace("namespace {\nstruct Vmm {", "struct Vmm {"),
                          twin_path="src/core/expert_cache.cpp") as root:
            r = run_fixups(root, "src/core/expert_cache.cpp")
            self.assertEqual(r.returncode, 1, r.stdout)
            self.assertIn("no longer opens with 'namespace {\\nstruct Vmm {'", r.stderr)

    SPIN = (
        "bool remote_experts(int device, std::string& err) {\n"
        "    // The layer waits for this GPU on the CPU pool's critical path: spin instead of sleeping, whose wake-up\n"
        "    // costs more than a small expert batch takes (measured: ~0.3 ms per round trip on Windows).  Only possible\n"
        "    // before the device's context exists, so first thing; MAYA_REMOTE_SPIN=0 keeps the driver's default.\n"
        "#if !defined(MAYA_USE_HIP)\n"
        "    const char* spin = std::getenv(\"MAYA_REMOTE_SPIN\");\n"
        "    /*\n"
        "    DPCT1007: Migration of cudaInitDevice is not supported.\n"
        "    */\n"
        "    if (!(spin && spin[0] == '0'))\n"
        "        cudaInitDevice(device, cudaDeviceScheduleSpin | cudaDeviceMapHost, 0);\n"
        "#endif\n"
        "    // HIP has no cudaInitDevice equivalent; retain its default scheduling policy.\n"
        "    DeviceScope scope(device);\n"
        "    return true;\n"
        "}\n")

    def test_a_block_that_is_only_a_cuda_call_goes_and_the_comments_say_so(self):
        r, fixed = self.fixed(self.SPIN, twin_path="src/core/remote_experts.cpp")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(fixed, self.HEAD + (
            "bool remote_experts(int device, std::string& err) {\n"
            "    // The layer waits for this GPU on the CPU pool's critical path: a CUDA build spins instead of sleeping here\n"
            "    // (cudaInitDevice, before the device's context exists), whose wake-up costs more than a small expert batch\n"
            "    // takes.  The SYCL port has no such call, as a HIP build has not: the runtime's scheduling policy stays.\n"
            "    DeviceScope scope(device);\n"
            "    return true;\n"
            "}\n"))

    def test_error_text_names_a_success_by_its_name(self):
        self.assert_made(
            "void report(int ue) {\n"
            "    std::fprintf(stderr, \"upload %s\\n\", dpct::get_error_string_dummy(ue));\n"
            "    std::fprintf(stderr, \"sync %s\\n\", get_error_string_dummy(ue));\n"
            "}\n",
            "    std::fprintf(stderr, \"upload %s\\n\", maya::gpuport::error_name(ue));\n",
            "    std::fprintf(stderr, \"sync %s\\n\", maya::gpuport::error_name(ue));\n",
            '#include "maya/sycl_queue.hpp"\n')

    def test_a_cublas_call_the_tool_left_goes_to_its_librarys_wrapper(self):
        T, N = "oneapi::mkl::transpose::trans", "oneapi::mkl::transpose::nontrans"
        F = "dpct::library_data_t::real_float"
        self.assert_made(
            "void f(dpct::blas_descriptor* h, int n, int k, const float* a, float* c, float al, float be) {\n"
            "    const int s1 =\n"
            "        cublasSgemm(h, " + T + ", " + N + ", n, n, k, &al, a, k, a, k, &be, c, n);\n"
            "    const int s2 = cublasGemmEx(h, " + T + ", " + N + ", n, n, k, &al, a, " + F + ", k, a, " + F +
            ", k, &be, c, " + F + ", n, dpct::compute_type::f32, 99);\n"
            "    const int s3 = cublasSgemmStridedBatched(h, " + T + ", " + N + ", n, n, k, &al, a, k,\n"
            "                              (long long) n * k, a, k, (long long) n * k, &be, c, n,\n"
            "                              (long long) n * n, 4);\n"
            "}\n",
            "    const int s1 =\n        DPCT_CHECK_ERROR(dpct::blas::gemm(h, " + T + ", " + N + ", n, n, k, &al, a, " + F +
            ", k, a, " + F + ", k, &be, c, " + F + ", n, " + F + "));\n",
            "    const int s2 = DPCT_CHECK_ERROR(dpct::blas::gemm(h, " + T + ", " + N + ", n, n, k, &al, a, " + F +
            ", k, a, " + F + ", k, &be, c, " + F + ", n, dpct::compute_type::f32));\n",
            "    const int s3 = DPCT_CHECK_ERROR(dpct::blas::gemm_batch(h, " + T + ", " + N + ", n, n, k, &al, a, " + F +
            ", k, (long long) n * k, a, " + F + ", k, (long long) n * k, &be, c, " + F +
            ", n, (long long) n * n, 4, " + F + "));\n")

    def test_an_events_flag_and_a_cards_pci_address_are_answered(self):
        fixed = self.assert_made(
            "void g(char* bus, int dev, dpct::event_ptr& e) {\n"
            "    create_event(e, cudaEventDisableTiming);\n"
            "    if (cudaDeviceGetPCIBusId(bus, (int)sizeof bus, dev) != 0) return;\n"
            "}\n",
            "    create_event(e, 0);\n",
            "    if (maya::gpuport::pci_bus_id(bus, (int)sizeof bus, dev) != 0) return;\n",
            '#include "maya/sycl_queue.hpp"\n')
        self.assertNotIn("cuda", fixed)

    def test_a_host_registration_the_tool_made_a_success_is_a_refusal(self):
        note = ("/* DPCT1027: The call to cudaHostRegister was replaced with 0 because SYCL currently does not support "
                "registering of existing host memory for use by device. Use USM to allocate memory for use by host "
                "and device. */\n")
        self.assert_made(
            "void h(void* tier, size_t bytes, void* pf, void*& dp) {\n"
            "    if (tier != nullptr &&\n"
            "        " + note +
            "        0 == 0) {\n"
            "        R.registered = true;\n"
            "    }\n"
            "    " + note +
            "    if (0 == 0 && DPCT_CHECK_ERROR(dp = (void *)pf) == 0) {\n"
            "        pf_registered_ = true;\n"
            "    }\n"
            "}\n",
            "and device. */\n        (dpct::err0)1 == 0) {\n",
            "and device. */\n    if ((dpct::err0)1 == 0 && DPCT_CHECK_ERROR(dp = (void *)pf) == 0) {\n")

    def test_an_allocation_in_the_cast_form_and_a_stray_error_call(self):
        self.assert_made(
            "float* p = nullptr;\n"
            "    if (cudaHostAlloc((void**) &p, n * sizeof(float), cudaHostAllocPortable) != cudaSuccess) {\n"
            "        cudaGetLastError();\n"
            "        p = new float[n];\n"
            "    }\n",
            "    if (DPCT_CHECK_ERROR(p = sycl::malloc_host(n * sizeof(float), dpct::get_in_order_queue())) != 0) {\n"
            "        (void)0;\n")

    def test_whether_a_device_reads_registered_memory_is_the_ports_answer(self):
        self.assert_made(
            "void* numa_pinned(size_t bytes, int dev) {\n"
            "    int ok_attr = 0;\n"
            "    if (cudaDeviceGetAttribute(\n"
            "            &ok_attr, cudaDevAttrCanUseHostPointerForRegisteredMem, dev) != 0 ||\n"
            "        !ok_attr) {\n"
            "        return nullptr;\n"
            "    }\n"
            "    return allocate(bytes);\n"
            "}\n",
            "    if (!maya::gpuport::can_register_host_memory()) {\n",
            '#include "maya/sycl_queue.hpp"\n')

    def test_the_occupancy_of_a_kernel_with_only_dynamic_shared_memory(self):
        call = ("                dpct::experimental::calculate_max_active_wg_per_xecore(&per, kThreads,\n"
                "                    sm +\n"
                "                        dpct_placeholder /* total share local memory size */) ==\n"
                "                    0;\n")
        # the fragment's other rule needs its text here too: a rule that finds neither its text nor what it becomes
        # stops the tool
        dec4 = ("void dec4(uint32_t w, sycl::half2 sc2, uint32_t& lo, uint32_t& hi) {\n"
                "    const sycl::half2 h0 = *(const sycl::half2 *)&p0 - off * sc2;\n"
                "    const sycl::half2 h1 = *(const sycl::half2 *)&p1 - off * sc2;\n"
                "}\n")
        first, again, fixed = self.with_fragment("void f(int per, int sm) {\n" + call + call + "}\n" + dec4,
                                                 "src/kernels/cuda/glmd_dec.dp.cpp")
        self.assertEqual((first.returncode, again.returncode), (0, 0), first.stderr + again.stderr)
        self.assertEqual(fixed.count("kThreads,\n                    sm) ==\n                    0;"), 2)
        self.assertNotIn("dpct_placeholder", fixed)

    def test_the_latent_records_four_codes_are_less_the_bias_before_they_take_the_scale(self):
        """glm_lat8.dp.hpp: __hmul2(__hsub2(lo, bias), d) came out as `lo - bias * d`, the product binding first."""
        tool = ("__dpct_inline__ sycl::uint2 lat8_q4(uint32_t w, sycl::half2 d) {\n"
                "    const sycl::half2 bias =\n"
                "        sycl::half2(sycl::bit_cast<sycl::half, unsigned short>(0x6480),\n"
                "                    sycl::bit_cast<sycl::half, unsigned short>(0x6480)); // 1152\n"
                "    const sycl::half2 a = *(const sycl::half2 *)&lo - bias * d;\n"
                "    const sycl::half2 b = *(const sycl::half2 *)&hi - bias * d;\n"
                "    return sycl::uint2(*(const unsigned *)&a, *(const unsigned *)&b);\n"
                "}\n")
        header = "src/kernels/cuda/glm_lat8.dp.hpp"
        with scratch_sycl(self.HEAD + tool, twin_path=header) as root:
            into = root / "tools/fixups.d" / (header + ".py")
            into.parent.mkdir(parents=True)
            shutil.copy(TOOLS / "fixups.d" / (header + ".py"), into)
            first, again = run_fixups(root, header), run_fixups(root, header)
            self.assertEqual((first.returncode, again.returncode), (0, 0), first.stderr + again.stderr)
            fixed = (root / header).read_text()
        self.assertEqual(fixed.count("    const sycl::half2 a = (*(const sycl::half2 *)&lo - bias) * d;\n"
                                     "    const sycl::half2 b = (*(const sycl::half2 *)&hi - bias) * d;\n"), 1)
        self.assertNotIn(" - bias * d", fixed)

    def test_the_decoders_four_codes_by_the_same_difference(self):
        """glmd_dec.dp.cpp: dec4's __hmul2(__hsub2(p0, off), sc2), the product binding first in the same way."""
        call = ("                dpct::experimental::calculate_max_active_wg_per_xecore(&per, kThreads,\n"
                "                    sm +\n"
                "                        dpct_placeholder /* total share local memory size */) ==\n"
                "                    0;\n")
        first, again, fixed = self.with_fragment(
            "void f(int per, int sm) {\n" + call + "}\n"
            "void dec4(uint32_t w, sycl::half2 sc2, uint32_t& lo, uint32_t& hi) {\n"
            "    const sycl::half2 h0 = *(const sycl::half2 *)&p0 - off * sc2;\n"
            "    const sycl::half2 h1 = *(const sycl::half2 *)&p1 - off * sc2;\n"
            "    lo = *(const uint32_t *)&h0;\n"
            "    hi = *(const uint32_t *)&h1;\n"
            "}\n", "src/kernels/cuda/glmd_dec.dp.cpp")
        self.assertEqual((first.returncode, again.returncode), (0, 0), first.stderr + again.stderr)
        self.assertEqual(fixed.count("    const sycl::half2 h0 = (*(const sycl::half2 *)&p0 - off) * sc2;\n"
                                     "    const sycl::half2 h1 = (*(const sycl::half2 *)&p1 - off) * sc2;\n"), 1)
        self.assertNotIn(" - off * sc2", fixed)

    def test_a_kernel_question_the_vendored_runtime_cannot_answer(self):
        first, again, fixed = self.with_fragment(
            "void f(int dev, size_t need) {\n"
            "    int optin = dpct::get_device(dev).get_local_mem_size();\n"
            "    dpct::kernel_function_info fa{};\n"
            "    ok = ok && fa.maxDynamicSharedSizeBytes >= (int) need && fa.sharedSizeBytes + need <= (size_t) optin;\n"
            "}\n", "src/kernels/cuda/glmd_batch.dp.cpp")
        self.assertEqual((first.returncode, again.returncode), (0, 0), first.stderr + again.stderr)
        self.assertIn("(int) optin >= (int) need && fa.shared_size_bytes + need <= (size_t) optin;", fixed)
        self.assertNotIn("SharedSizeBytes", fixed)

    def test_a_kernel_template_launched_by_its_pointer_is_named_per_instantiation(self):
        first, again, fixed = self.with_fragment(
            "template <bool KF16> void idx_score_kernel_wrapper(const IdxScore a) {\n"
            "    cgh.parallel_for<dpct_kernel_name<class idx_score_kernel_>>(nr,\n"
            "            [=](sycl::nd_item<3> item_ct1) { idx_score_kernel<KF16>(a); });\n"
            "}\n", "src/kernels/cuda/glmd_mixer.dp.cpp")
        self.assertEqual((first.returncode, again.returncode), (0, 0), first.stderr + again.stderr)
        self.assertEqual(fixed.count("cgh.parallel_for<dpct_kernel_name<class idx_score_kernel_, "
                                     "std::integral_constant<bool, KF16>>>("), 1)

    # kda_rec_split as the tool writes it: the fragment the rule for its door reads.  Both tests of this file's two
    # doors carry both functions: a rule that finds neither its text nor what it writes is stale, by design.
    KDA_REC_SPLIT = ("void kda_rec_split(float *q, float *k, float *v, float *g1_raw,\n"
            "                   const float *dt_bias, const float *ssm_a, float lower_bound,\n"
            "                   const float *beta_raw, float *state, const float *g2_raw,\n"
            "                   const float *norm_w, float eps, int n_head, int T,\n"
            "                   void *out16, dpct::queue_ptr s, int kv_split) {\n"
            "    if (T <= 0) return;\n"
            "#if defined(MAYA_USE_HIP)\n"
            "    kda_prep_hip_kernel<<<1, 128, 0, s>>>(q, k, g1_raw, dt_bias, ssm_a, lower_bound, n_head, T);\n"
            "#else\n"
            "    {\n"
            "        auto exp_props = sycl::ext::oneapi::experimental::properties{\n"
            "            sycl::ext::oneapi::experimental::use_root_sync};\n"
            "\n"
            "        s->parallel_for<dpct_kernel_name<class kda_prep_kernel_95daa3>>(\n"
            "            sycl::nd_range<3>(sycl::range(1, (unsigned)n_head, (unsigned)T) *\n"
            "                                  sycl::range(1, 1, 128),\n"
            "                              sycl::range(1, 1, 128)),\n"
            "            exp_props,\n"
            "            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {\n"
            "                kda_prep_kernel(q, k, g1_raw, dt_bias, ssm_a, lower_bound,\n"
            "                                n_head);\n"
            "            });\n"
            "    }\n"
            "#endif\n"
            "    if (kv_split == 8)\n"
            "    {\n"
            "        auto exp_props = sycl::ext::oneapi::experimental::properties{\n"
            "            sycl::ext::oneapi::experimental::use_root_sync};\n"
            "\n"
            "        s->parallel_for<dpct_kernel_name<class kda_rec_split_kernel_564753,\n"
            "                                         dpct_kernel_scalar<16>>>(\n"
            "            sycl::nd_range<3>(sycl::range(1, 8, (unsigned)n_head) *\n"
            "                                  sycl::range(1, 1, 256),\n"
            "                              sycl::range(1, 1, 256)),\n"
            "            exp_props, [=](sycl::nd_item<3> item_ct1) {\n"
            "                kda_rec_split_kernel<16>(q, k, v, g1_raw, beta_raw, state,\n"
            "                                         n_head, T);\n"
            "            });\n"
            "    } else {\n"
            "        auto exp_props = sycl::ext::oneapi::experimental::properties{\n"
            "            sycl::ext::oneapi::experimental::use_root_sync};\n"
            "\n"
            "        s->parallel_for<dpct_kernel_name<class kda_rec_split_kernel_dd5afd,\n"
            "                                         dpct_kernel_scalar<32>>>(\n"
            "            sycl::nd_range<3>(sycl::range(1, 4, (unsigned)n_head) *\n"
            "                                  sycl::range(1, 1, 256),\n"
            "                              sycl::range(1, 1, 256)),\n"
            "            exp_props, [=](sycl::nd_item<3> item_ct1) {\n"
            "                kda_rec_split_kernel<32>(q, k, v, g1_raw, beta_raw, state,\n"
            "                                         n_head, T);\n"
            "            });\n"
            "    }\n"
            "    {\n"
            "        auto exp_props = sycl::ext::oneapi::experimental::properties{\n"
            "            sycl::ext::oneapi::experimental::use_root_sync};\n"
            "        dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});\n"
            "\n"
            "        s->parallel_for<dpct_kernel_name<class kda_out_kernel_7e346c>>(\n"
            "            sycl::nd_range<3>(sycl::range(1, (unsigned)n_head, (unsigned)T) *\n"
            "                                  sycl::range(1, 1, 128),\n"
            "                              sycl::range(1, 1, 128)),\n"
            "            exp_props,\n"
            "            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {\n"
            "                kda_out_kernel(v, g2_raw, norm_w, eps, n_head,\n"
            "                               (sycl::half *)out16);\n"
            "            });\n"
            "    }\n"
            "    check(\"kda_rec_split\");\n"
            "}\n")

    def test_the_batched_attention_asks_the_port_kernel_before_its_own(self):
        """glm_batch.dp.cpp: mla_attn asks maya::gpuport::prompt_attn_xmx before it launches its plain F32 kernel."""
        first, again, fixed = self.with_fragment(
            "void mla_attn(const float *q_abs, const uint16_t *lat, const int *cells, const int *n_sel, int n_sel_max,\n"
            "              int n_head, int kv_lora, float scale, int T, float *ctx, dpct::queue_ptr s, bool lat_q8) {\n"
            "#endif\n"
            "    {\n"
            "        auto exp_props = sycl::ext::oneapi::experimental::properties{\n"
            "            sycl::ext::oneapi::experimental::use_root_sync};\n"
            "        dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});\n"
            "\n"
            "        s->submit([&](sycl::handler &cgh) {\n"
            "            sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(\n"
            "                sycl::range(kF32Smem), cgh);\n"
            "\n"
            "            cgh.parallel_for<dpct_kernel_name<class mla_attn_kernel_662f63>>(\n"
            "                sycl::nd_range<3>(sycl::range<3>(1, 1, 1), sycl::range<3>(1, 1, 1)),\n"
            "                [=](sycl::nd_item<3> item_ct1) {\n"
            "                    mla_attn_kernel(q_abs, lat, cells, n_sel, n_sel_max, n_head, kv_lora, scale, T, ctx,\n"
            "                                   item_ct1, lat_q8, dpct_local_acc_ct1.get_pointer());\n"
            "                });\n"
            "        });\n"
            "    }\n"
            "    check(\"mla_attn\");\n"
            "}\n" + self.KDA_REC_SPLIT, "src/kernels/cuda/glm_batch.dp.cpp")
        self.assertEqual((first.returncode, again.returncode), (0, 0), first.stderr + again.stderr)
        door = ("    if (maya::gpuport::prompt_attn_xmx(q_abs, lat, cells, n_sel, n_sel_max, T, n_head, scale, ctx, "
                "lat_q8, s)) {\n"
                "        check(\"mla_attn\");\n"
                "        return;\n"
                "    }\n")
        self.assertEqual(fixed.count(door), 1)
        self.assertLess(fixed.index(door), fixed.index("cgh.parallel_for<dpct_kernel_name<class mla_attn_kernel_"))
        self.assertIn("#include \"maya/sycl_attn.hpp\"\n", fixed)

    def test_the_recurrent_split_asks_the_port_kernel_before_its_own(self):
        """glm_batch.dp.cpp: kda_rec_split asks maya::gpuport::kda_rec_chunked after its preparation kernel and before its own."""
        first, again, fixed = self.with_fragment(
            # the head of mla_attn: the rule for its door is to find its text here too
            "void mla_attn(const float *q_abs, const uint16_t *lat, const int *cells, const int *n_sel, int n_sel_max,\n"
            "              int n_head, int kv_lora, float scale, int T, float *ctx, dpct::queue_ptr s, bool lat_q8) {\n"
            "#endif\n    {\n        auto exp_props = sycl::ext::oneapi::experimental::properties{\n"
            "            sycl::ext::oneapi::experimental::use_root_sync};\n    }\n}\n" +
            self.KDA_REC_SPLIT, "src/kernels/cuda/glm_batch.dp.cpp")
        self.assertEqual((first.returncode, again.returncode), (0, 0), first.stderr + again.stderr)
        door = ("    if (maya::gpuport::kda_rec_chunked(q, k, v, g1_raw, beta_raw, state, n_head, T, s)) {\n"
                "        // the port's kernel wrote the raw outputs over the values and the state\n"
                "    } else if (kv_split == 8)\n    {\n")
        self.assertEqual(fixed.count(door), 1)
        self.assertLess(fixed.index("kda_prep_kernel(q, k, g1_raw"), fixed.index(door))
        self.assertLess(fixed.index(door), fixed.index("kda_rec_split_kernel<16>(q, k, v, g1_raw"))
        self.assertLess(fixed.index("kda_rec_split_kernel<32>(q, k, v, g1_raw"), fixed.index("kda_out_kernel(v, g2_raw"))
        self.assertIn("#include \"maya/sycl_kda_chunk.hpp\"\n", fixed)

    def test_a_header_the_tool_cut_out_of_its_guards(self):
        """glmd_rope.dp.hpp: the tool's host and device copies of two functions, their guards left in tatters."""
        tool = ("GLMD_ROPE_HD inline void rope_cs(int pos, float inv_freq, float& c, float& s) {\n"
                "    const float angle = (float) pos * inv_freq;\n"
                "#if defined(DPCT_COMPATIBILITY_TEMP) || defined(__HIP_DEVICE_COMPILE__)\n"
                "    sincosf(angle, &s, &c);\n"
                "#else\n"
                "    c = std::cos(angle);\n"
                "    s = std::sin(angle);\n"
                "#endif\n"
                "}\n"
                "inline GLMD_ROPE_HD inline void rope_cs_host_ct1(int pos, float inv_freq,\n"
                "                                                 float &c, float &s) {\n"
                "    const float angle = (float)pos * inv_freq;\n"
                "#if !defined(DPCT_COMPATIBILITY_TEMP) || defined(__HIP_DEVICE_COMPILE__)\n"
                "    sincosf(angle, &s, &c);\n"
                "#else\n"
                "    c = sycl::cos((float)angle);\n"
                "    s = sycl::sin((float)angle);\n"
                "#endif\n"
                "}\n"
                "GLMD_ROPE_HD inline void rope_pair(float& x0, float& x1, float c, float s) {\n"
                "\n"
                "    const float y0 = __fsub_rn(__fmul_rn(x0, c), __fmul_rn(x1, s));\n"
                "    const float y1 = __fadd_rn(__fmul_rn(x0, s), __fmul_rn(x1, c));\n"
                "#elif defined(__HIP_DEVICE_COMPILE__)\n"
                "    float y0, y1;\n"
                "#else\n"
                "    const float y0 = x0 * c - x1 * s;\n"
                "    const float y1 = x0 * s + x1 * c;\n"
                "\n"
                "    x0 = y0;\n"
                "    x1 = y1;\n"
                "}\n"
                "inline GLMD_ROPE_HD inline void rope_pair_host_ct0(float &x0, float &x1,\n"
                "                                                   float c, float s) {\n"
                "\n"
                "    const float y0 = x0 * c - x1 * s;\n"
                "    const float y1 = x0 * s + x1 * c;\n"
                "\n"
                "    x0 = y0;\n"
                "    x1 = y1;\n"
                "}\n")
        header = "src/kernels/cuda/glmd_rope.dp.hpp"
        with scratch_sycl(self.HEAD + tool, twin_path=header) as root:
            into = root / "tools/fixups.d" / (header + ".py")
            into.parent.mkdir(parents=True)
            shutil.copy(TOOLS / "fixups.d" / (header + ".py"), into)
            first, again = run_fixups(root, header), run_fixups(root, header)
            self.assertEqual((first.returncode, again.returncode), (0, 0), first.stderr + again.stderr)
            fixed = (root / header).read_text()
        self.assertEqual(fixed.count("s = sycl::sin(angle);\n    c = sycl::cos(angle);\n"), 1)
        self.assertEqual(fixed.count("maya::gpuport::fsub_rn(maya::gpuport::fmul_rn(x0, c), maya::gpuport::fmul_rn(x1, s));"), 1)
        self.assertEqual(fixed.count("inline GLMD_ROPE_HD inline void rope_cs_host_ct1(int pos, float inv_freq, "
                                     "float& c, float& s) {\n    rope_cs(pos, inv_freq, c, s);\n}\n"), 1)
        self.assertEqual(fixed.count("inline GLMD_ROPE_HD inline void rope_pair_host_ct0(float& x0, float& x1, "
                                     "float c, float s) {\n    rope_pair(x0, x1, c, s);\n}\n"), 1)
        self.assertIn('#include "maya/sycl_math.hpp"\n', fixed)
        for gone in ("sincosf(", "#elif", "#else", "__fmul_rn", "(float)pos"):
            self.assertNotIn(gone, fixed)

    def with_fragment(self, body: str, twin_path: str) -> tuple[subprocess.CompletedProcess[str], subprocess.CompletedProcess[str], str]:
        """The fixups on a twin with the fragment this port has for it (tools/fixups.d/<the twin>.py): the first run,
        the second one, and the text."""
        fragment = twin_path[:-len(".cpp")] + ".py" if twin_path.endswith(".cpp") else twin_path + ".py"
        with scratch_sycl(self.HEAD + body, twin_path=twin_path) as root:
            into = root / "tools" / "fixups.d" / fragment
            into.parent.mkdir(parents=True)
            shutil.copy(TOOLS / "fixups.d" / fragment, into)
            first, again = run_fixups(root, twin_path), run_fixups(root, twin_path)
            return first, again, (root / twin_path).read_text()

    EXL3 = ("void u(float* v, const unsigned short* f) {\n"
            "    for (int i = 0; i < 4; ++i) {\n"
            "        const float2 d = __half22float2(u2h(f[i]));\n"
            "                v[2 * i] = d.x;\n"
            "                v[2 * i + 1] = d.y;\n"
            "    }\n}\n"
            "bool gate_up(SetArgs sa, const float* x, int ldx, const int* row_idx, unsigned short* h16, int ldh, void* s) {\n"
            "    if (DPCT_CHECK_ERROR(dpct::get_default_queue().parallel_for(\n"
            "                        sycl::nd_range<3>(n, kThreads), kThreads,\n"
            "                        &n, kThreads,\n"
            "                0 + dpct_placeholder /* total share local memory size */) != 0)) return false;\n"
            "    if (wmma_now() && sa.lay.k2[0] == sa.lay.k2[1] && "
            "dispatch<RunWmmaGateUp>(sa.lay.k2[0], sa.lay.cb, sa, x, ldx, row_idx, h16, ldh, s)) {\n"
            "        return true;\n    }\n"
            "    if (wmma_now() && sa.lay.k2[0] == sa.lay.k2[1] && "
            "dispatch<RunWmmaGateUp>(sa.lay.k2[0], sa.lay.cb, sa, x, ldx, row_idx, h16, ldh, s)) {\n"
            "        return true;\n    }\n"
            "    if (wmma_now() && dispatch<RunWmmaDown>(sa.lay.k2[2], sa.lay.cb, sa, h16, ldh, y, ldy, s)) {\n"
            "        return true;\n    }\n"
            "    if (wmma_now() && dispatch<RunWmmaDown>(sa.lay.k2[2], sa.lay.cb, sa, h16, ldh, y, ldy, s)) {\n"
            "        return true;\n    }\n"
            "    if (sa.lay.k2[0] != sa.lay.k2[1] || "
            "!dispatch<RunHipGateUp>(sa.lay.k2[0], sa.lay.cb, sa, x, ldx, row_idx, h16, ldh, s)) {\n"
            "        return false;\n    }\n"
            "    if (sa.lay.k2[0] != sa.lay.k2[1] || "
            "!dispatch<RunHipGateUp>(sa.lay.k2[0], sa.lay.cb, sa, x, ldx, row_idx, h16, ldh, s)) {\n"
            "        return false;\n    }\n"
            "    if (!dispatch<RunHipDown>(sa.lay.k2[2], sa.lay.cb, sa, h16, ldh, y, ldy, s)) {\n"
            "        return false;\n    }\n"
            "    if (!dispatch<RunHipDown>(sa.lay.k2[2], sa.lay.cb, sa, h16, ldh, y, ldy, s)) {\n"
            "        return false;\n    }\n"
            "    return false;\n}\n")
    GATE_UP = ("    if (wmma_now() && sa.lay.k2[0] == sa.lay.k2[1] && "
               "dispatch<RunWmmaGateUp>(sa.lay.k2[0], sa.lay.cb, sa, x, ldx, row_idx, h16, ldh, s)) {\n"
               "        return true;\n    }\n")
    WIN_WAIT = ("void win_experts(const WinArgs& a, dpct::queue_ptr s) {\n"
                "    if (a.wait_ptr != nullptr) {\n"
                "        s->parallel_for<dpct_kernel_name<class win_wait_kernel_f95d06>>(\n"
                "            sycl::nd_range<3>(sycl::range(1, 1, 32), sycl::range(1, 1, 32)),\n"
                "            exp_props, [=](sycl::nd_item<3> item_ct1) {\n"
                "                win_wait_kernel(a.wait_ptr, a.wait_val);\n"
                "            });\n"
                "    }\n}\n")
    NAMED = ("    const auto wait_ptr = a.wait_ptr;\n    const auto wait_val = a.wait_val;\n"
             "    if (a.wait_ptr != nullptr) {\n")

    def test_the_dispatches_to_kernels_this_device_cannot_hold_answer_false_and_instantiate_nothing(self):
        first, again, fixed = self.with_fragment(self.EXL3 + self.WIN_WAIT, "src/kernels/cuda/exl3.dp.cpp")
        self.assertEqual((first.returncode, again.returncode), (0, 0), first.stderr + again.stderr)
        self.assertNotIn("dispatch<Run", fixed)
        for name in ("RunWmmaGateUp", "RunWmmaDown", "RunHipGateUp", "RunHipDown"):
            self.assertEqual(fixed.count(f"maya::gpuport::compiled_out<{name}>()"), 2)
        self.assertIn('#include "maya/sycl_compiled_out.hpp"\n', fixed)

    def test_the_helper_takes_a_kernel_that_is_a_class_template(self):
        # The unit tests read text; this one compiles the header against the shape the real kernels have, since a
        # helper whose parameter was a type cost two builds of the whole port.
        compiler = shutil.which("c++")
        if compiler is None:
            self.skipTest("no C++ compiler named c++ on this machine")
        with tempfile.TemporaryDirectory() as d:
            source = pathlib.Path(d) / "uses.cpp"
            source.write_text('#include "maya/sycl_compiled_out.hpp"\n'
                              "template <int K2, int CB> struct RunWmmaGateUp {};\n"
                              "static_assert(!maya::gpuport::compiled_out<RunWmmaGateUp>());\n")
            built = subprocess.run([compiler, "-std=c++17", "-fsyntax-only", f"-I{TOOLS.parent / 'include'}",
                                    str(source)], capture_output=True, text=True)
        self.assertEqual((built.returncode, built.stderr), (0, ""))

    def test_a_number_of_dispatches_other_than_two_in_a_family_stops_the_rules(self):
        hip = self.EXL3.replace("    return false;\n}\n",
                                self.GATE_UP.replace("RunWmmaGateUp", "RunHipGateUp") + "    return false;\n}\n")
        first, _, _ = self.with_fragment(hip + self.WIN_WAIT, "src/kernels/cuda/exl3.dp.cpp")
        self.assertEqual(first.returncode, 1)
        self.assertIn("exl3.dp.cpp: the tool's dispatches to RunHipGateUp are not two: 3 (the rule is stale)",
                      first.stderr)

    def test_the_window_wait_kernel_takes_the_two_members_it_reads(self):
        first, again, fixed = self.with_fragment(self.EXL3 + self.WIN_WAIT, "src/kernels/cuda/exl3.dp.cpp")
        self.assertEqual((first.returncode, again.returncode), (0, 0), first.stderr + again.stderr)
        self.assertEqual(fixed.count(self.NAMED), 1)
        self.assertEqual(fixed.count("win_wait_kernel(wait_ptr, wait_val);"), 1)
        self.assertNotIn("win_wait_kernel(a.", fixed)

    HC_ROWS = ("void hc_rows(const HcArgs *a, int n, dpct::queue_ptr s) {\n"
               "    if (n <= 0) return;\n"
               "    int cap = 0;\n"
               "    const int mode = hc_mode(a[0], &cap);\n"
               "    const bool one = n > 1 && n <= kMaxMvNt && mode == 3 && a[0].n_embd == 4096 && "
               "cap >= n * (a[0].n_embd / HC2_EB);\n"
               "    if (one) {\n"
               "        HcBatch b;\n"
               "        for (int i = 0; i < n; ++i) b.a[i] = a[i];\n"
               "        s->parallel_for<dpct_kernel_name<class hc3_rows_kernel_1b079b>>(\n"
               "            sycl::nd_range<3>(sycl::range(1, n, a[0].n_embd / HC2_EB) * sycl::range(1, 1, HC_THREADS),\n"
               "                              sycl::range(1, 1, HC_THREADS)),\n"
               "            exp_props, [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {\n"
               "                hc3_rows_kernel(b);\n"
               "            });\n"
               "        launch_check(\"hc3_rows\");\n"
               "        return;\n"
               "    }\n"
               "    for (int i = 0; i < n; ++i) hc(a[i], s);\n}\n")

    def hc_rows_rule(self) -> Any:
        return runpy.run_path(str(TOOLS / "fixups.d/src/kernels/cuda/glm_fast.dp.py"))["hc_rows"]

    def test_the_batched_hyper_connection_launch_the_device_cannot_hold_leaves_the_twin(self):
        rule = self.hc_rows_rule()
        fixed = rule(self.HC_ROWS)
        self.assertEqual(rule(fixed), fixed)
        self.assertEqual(fixed, self.HC_ROWS.replace(
            "    const bool one = n > 1 && n <= kMaxMvNt && mode == 3 && a[0].n_embd == 4096 && "
            "cap >= n * (a[0].n_embd / HC2_EB);\n", "    const bool one = false;\n").replace(
            "    if (one) {\n        HcBatch b;\n        for (int i = 0; i < n; ++i) b.a[i] = a[i];\n"
            "        s->parallel_for<dpct_kernel_name<class hc3_rows_kernel_1b079b>>(\n"
            "            sycl::nd_range<3>(sycl::range(1, n, a[0].n_embd / HC2_EB) * sycl::range(1, 1, HC_THREADS),\n"
            "                              sycl::range(1, 1, HC_THREADS)),\n"
            "            exp_props, [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {\n"
            "                hc3_rows_kernel(b);\n"
            "            });\n"
            "        launch_check(\"hc3_rows\");\n"
            "        return;\n"
            "    }\n", ""))

    def test_a_batched_launch_that_moved_stops_its_rule(self):
        with self.assertRaises(SystemExit) as stopped:
            self.hc_rows_rule()(self.HC_ROWS.replace("        HcBatch b;\n", ""))
        self.assertIn("glm_fast.dp.cpp: hc_rows' batched launch is not where this rule looks (the rule is stale)",
                      str(stopped.exception))

    # maya's hc_rows since its fix of freeze 1447 (2026-12-11): the batched launch by the kernel's pointer, through
    # cudaLaunchCooperativeKernel, as the tool writes it
    HC_ROWS_COOP = ("void hc_rows(const HcArgs *a, int n, dpct::queue_ptr s) {\n"
                    "    if (n <= 0) return;\n"
                    "    int cap = 0;\n"
                    "    const int mode = hc_mode(a[0], &cap);\n"
                    "    const bool one = n > 1 && n <= kMaxMvNt && mode == 3 && a[0].n_embd == 4096 && "
                    "cap >= n * (a[0].n_embd / HC2_EB);\n"
                    "    static std::atomic<bool> said[2] = {false, false};   // (each way said once: which one a run takes)\n"
                    "    if (n > 1 && !said[one ? 1 : 0].exchange(true))\n"
                    "        std::fprintf(stderr, \"glm rows: hc of %d rows %s (hc mode %d, %d blocks resident at most, %d needed) - "
                    "said once\\n\",\n"
                    "                     n, one ? \"in one launch\" : \"one launch a row\", mode, cap, n * (a[0].n_embd / HC2_EB));\n"
                    "    if (one) {\n"
                    "        HcBatch b;\n"
                    "        for (int i = 0; i < n; ++i) b.a[i] = a[i];\n"
                    "        void* args[] = { &b };\n"
                    "        if (coop_barrier_launch(\n"
                    "                (void const *)dpct::wrapper_register(hc3_rows_kernel_wrapper)\n"
                    "                    .get(),\n"
                    "                dpct::dim3(a[0].n_embd / HC2_EB, n), args, s, \"hc3_rows\", true))\n"
                    "            return;   // freeze-1447: refused => fall through to one barrier-free launch a row\n"
                    "    }\n"
                    "    for (int i = 0; i < n; ++i) hc(a[i], s);\n}\n")
    HC_MODE_COOP = ("static int hc_mode(const HcArgs &a) {\n"
                    "    int mode = 0;\n"
                    "    if (mode == 0) {\n"
                    "        int sms = 0, coop = 0, per = 0, per3 = 0;\n"
                    "        sms = dpct::get_device(dev).get_max_compute_units();\n"
                    "        cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, dev);\n"
                    "        mode = (coop != 0 && getenv(\"MAYA_GLM_HC1\") == nullptr && per * sms >= a.n_embd / HC2_EB) ? 2 : 1;\n"
                    "        g_hc_modes[dev].store(mode, std::memory_order_relaxed);\n"
                    "    }\n"
                    "    return mode;\n}\n")

    def test_the_batched_launch_maya_gives_a_cooperative_one_leaves_the_twin_too(self):
        rule = self.hc_rows_rule()
        fixed = rule(self.HC_ROWS_COOP)
        self.assertEqual(rule(fixed), fixed)
        self.assertEqual(fixed, self.HC_ROWS_COOP.replace(
            "    const bool one = n > 1 && n <= kMaxMvNt && mode == 3 && a[0].n_embd == 4096 && "
            "cap >= n * (a[0].n_embd / HC2_EB);\n", "    const bool one = false;\n").replace(
            "    if (one) {\n        HcBatch b;\n        for (int i = 0; i < n; ++i) b.a[i] = a[i];\n"
            "        void* args[] = { &b };\n"
            "        if (coop_barrier_launch(\n"
            "                (void const *)dpct::wrapper_register(hc3_rows_kernel_wrapper)\n"
            "                    .get(),\n"
            "                dpct::dim3(a[0].n_embd / HC2_EB, n), args, s, \"hc3_rows\", true))\n"
            "            return;   // freeze-1447: refused => fall through to one barrier-free launch a row\n"
            "    }\n", ""))

    def test_the_tool_s_wrapper_of_the_rows_kernel_leaves_and_the_kernel_is_inline_again(self):
        glm_fast = runpy.run_path(str(TOOLS / "fixups.d/src/kernels/cuda/glm_fast.dp.py"))
        rule, batch = glm_fast["rows_kernel_inline"], "struct HcBatch {\n    HcArgs a[kMaxMvNt];\n};\n"
        tail = "__dpct_inline__ void hc_post_kernel() {}\n"
        fixed = rule(batch + glm_fast["ROWS_KERNEL_WRAPPED"] + tail)
        self.assertEqual(rule(fixed), fixed)
        self.assertEqual(fixed, batch + glm_fast["ROWS_KERNEL_INLINE"] + tail)
        self.assertEqual(rule(batch + glm_fast["ROWS_KERNEL_INLINE"]), batch + glm_fast["ROWS_KERNEL_INLINE"])
        with self.assertRaises(SystemExit) as stopped:
            rule("void hc3_rows_kernel_wrapper(const HcBatch rb) {}\n")
        self.assertIn("hc3_rows_kernel is in neither form this rule knows", str(stopped.exception))

    def test_the_device_s_cooperative_launch_is_answered_yes_by_the_port(self):
        rule = runpy.run_path(str(TOOLS / "fixups.d/src/kernels/cuda/glm_fast.dp.py"))["coop_attribute"]
        fixed = rule(self.HC_MODE_COOP)
        self.assertEqual(rule(fixed), fixed)
        self.assertEqual(fixed.count("        coop = 1;"), 1)
        self.assertNotIn("cudaDeviceGetAttribute", fixed)
        self.assertIn('mode = (coop != 0 && getenv("MAYA_GLM_HC1") == nullptr', fixed)
        with self.assertRaises(SystemExit) as stopped:
            rule(self.HC_MODE_COOP.replace("cudaDevAttrCooperativeLaunch", "cudaDevAttrConcurrentKernels"))
        self.assertIn("the rule is stale", str(stopped.exception))

    PIN_FREE = ("static void pin_free(void* p, size_t bytes) {\n    free(p);\n"
                "    g_pin_held -= (int64_t) bytes;\n}\n")
    PIN_FREE_BY_THE_RUNTIME = PIN_FREE.replace("    free(p);\n",
                                                "    sycl::free((void *) p, dpct::get_in_order_queue());\n")
    PIN_FREE_HELD = PIN_FREE.replace("    free(p);\n",
                                      "    maya::gpuport::held_free((void *) p, dpct::get_in_order_queue());\n")
    PIN_ALLOC = ("static int64_t g_pin_held = 0;\n"
                 "static dpct::err0 pin_alloc(void **p, size_t bytes, unsigned flags) try {\n"
                 "    static const int64_t cap = getenv(\"MAYA_GLM_PIN_CAP_MB\") ? std::atoll(getenv(\"MAYA_GLM_PIN_CAP_MB\")) << 20 : -1;\n"
                 "    if (cap >= 0 && g_pin_held + (int64_t)bytes > cap) return 2;\n"
                 "    const dpct::err0 e =\n"
                 "        DPCT_CHECK_ERROR(*p = (void *)sycl::malloc_host(\n"
                 "                             bytes, dpct::get_in_order_queue()));\n"
                 "    if (e == 0) g_pin_held += (int64_t)bytes;\n"
                 "    return e;\n"
                 "}\n"
                 "catch (sycl::exception const &exc) {\n"
                 "  std::exit(1);\n"
                 "}\n")
    PIN_PIECES = ("        static const int64_t piece_mb = getenv(\"MAYA_GLM_PIN_PIECE_MB\") ? std::atoll(getenv(\"MAYA_GLM_PIN_PIECE_MB\"))\n"
                  "#ifdef _WIN32\n"
                  "                                                                          : 1024;\n"
                  "#else\n"
                  "                                                                          : 0;\n"
                  "#endif\n")
    PIN_TEARDOWN = ("        else\n"
                    "            for (size_t i = 0; i < R.n_parts(); ++i)\n"
                    "                sycl::free(R.part(i), dpct::get_in_order_queue());\n")
    LINK_TIER = ("                // MAYA_GLM_EXPERT_HELPER=link: the tier in shared memory, which the helper program maps too\n"
                 "                if (maya::core::hlink::wanted()) {\n"
                 "                    const size_t bytes = (size_t) n * R.stride;\n"
                 "                    if ((p = maya::core::hlink::shared_alloc(bytes)) !=\n"
                 "                            nullptr &&\n"
                 "                        /* DPCT1027: The call to cudaHostRegister was replaced with 0 because SYCL currently does not support registering of existing host memory for use by device. Use USM to allocate memory for use by host and device. */\n"
                 "                        (dpct::err0)1 == 0) {\n"
                 "                        R.registered = true;\n"
                 "                        R.per_part = 0;\n"
                 "                        break;\n"
                 "                    }\n"
                 "                    /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */\n"
                 "                    err = \"glm helper link: the shared RAM tier did not \"\n"
                 "                          \"allocate or register\";\n"
                 "                    return false;\n"
                 "                }\n")
    UNPIN_TIER = ("        const auto unpin_tier = [&](FastState::RamClass& R, void* p, int64_t n) {\n"
                 "            if (R.per_part <= 0) {\n"
                 "                pin_free(p, (size_t) n * R.stride);\n"
                 "                return;\n"
                 "            }\n"
                 "        };\n")
    LINK_UNIT = ('#include "maya/core/glm_helper_link.hpp"\n'
                 "\n"
                 "namespace maya::core::hlink {\n"
                 "void* shared_alloc(size_t bytes) {\n"
                 "#ifdef __linux__\n"
                 "    int fd = -1;\n"
                 "    void* p = map_fd(\"maya-glm-tier\", bytes, fd);\n"
                 "    if (p == nullptr) return nullptr;\n"
                 "    return p;\n"
                 "#else\n"
                 "    (void) bytes;\n"
                 "    return nullptr;\n"
                 "#endif\n"
                 "}\n"
                 "}  // namespace maya::core::hlink\n")

    def test_the_ram_tier_is_released_through_what_holds_its_memory(self):
        # The tool wrote free(p) for maya's cudaFreeHost beside an allocation it made sycl::malloc_host: the first run
        # of the real model on the card faulted in the C allocator at the tier's first probe. The runtime's free took it
        # over; the tier's memory is held since 2026-12-01, and the port's function releases it, giving the runtime's
        # own memory to the runtime. A twin the earlier rule already fixed holds the runtime's free, and is brought
        # along; a function that opens otherwise stops the rules.
        rule = runpy.run_path(str(TOOLS / "fixups.d/src/core/glm_fast_path.dp.py"))["pin_free"]
        for before in (self.PIN_FREE, self.PIN_FREE_BY_THE_RUNTIME):
            fixed = rule(before)
            self.assertEqual(rule(fixed), fixed)
            self.assertEqual(fixed, self.PIN_FREE_HELD)
        self.assertEqual(rule(self.PIN_FREE_HELD), self.PIN_FREE_HELD)
        with self.assertRaises(SystemExit) as stopped:
            rule(self.PIN_FREE.replace("pin_free(void* p, size_t bytes)", "pin_free(void* p)"))
        self.assertIn("pin_free no longer opens as it did", str(stopped.exception))

    def test_the_ram_tier_is_taken_from_memory_that_holds_and_pinned_in_held_pieces(self):
        # A host allocation of the runtime is a buffer object the card driver's shrinker backs up, and the processor
        # lane's page faults on the tier then wait for the card's jobs: after a prompt read in batches two of nine
        # starts stood at seconds a token (G008). The tier comes from the port's held_malloc, in pieces of the held
        # size (one import may not be larger than the card's largest allocation).
        first, again, fixed = self.with_fragment(
            self.GRAPH_SAID + self.GRAPH_WANTED + self.PIN_FREE + self.PIN_ALLOC + self.PIN_PIECES + self.PIN_TEARDOWN
            + self.LINK_TIER + self.UNPIN_TIER + self.STALL_LINE + self.WATCHDOG_LINES + self.WAKE,
            "src/core/glm_fast_path.dp.cpp")
        self.assertEqual((first.returncode, again.stdout.count("0 file(s) changed")), (0, 1), first.stderr + again.stderr)
        for text in ("    maya::gpuport::held_free((void *) p, dpct::get_in_order_queue());\n",
                     "                maya::gpuport::held_free(R.part(i), dpct::get_in_order_queue());\n",
                     "        DPCT_CHECK_ERROR(*p = (void *)maya::gpuport::held_malloc(\n"
                     "                             bytes, dpct::get_in_order_queue()));\n",
                     "#else\n"
                     "                                                                          : maya::gpuport::held_piece_mb(dpct::get_in_order_queue());\n"
                     "#endif\n"):
            self.assertEqual(fixed.count(text), 1, text)
        for gone in ("free(p);", "sycl::malloc_host(\n                             bytes", "                                                                          : 0;\n",
                    "sycl::free(R.part(i)"):
            self.assertNotIn(gone, fixed)

    def test_the_link_s_tier_is_taken_in_held_pieces_and_left_unregistered(self):
        # The link's tier is one shared block on maya, registered for the card. On the port the block is held memory and
        # one import is no larger than the card's largest allocation, so the class goes through pieces as a pinned tier
        # does; the flag that would make the teardown release the first piece as the whole tier stays unset.
        first, again, fixed = self.with_fragment(
            self.GRAPH_SAID + self.GRAPH_WANTED + self.PIN_FREE + self.PIN_ALLOC + self.PIN_PIECES + self.PIN_TEARDOWN
            + self.LINK_TIER + self.UNPIN_TIER + self.STALL_LINE + self.WATCHDOG_LINES + self.WAKE,
            "src/core/glm_fast_path.dp.cpp")
        self.assertEqual((first.returncode, again.stdout.count("0 file(s) changed")), (0, 1), first.stderr + again.stderr)
        for text in ("                    if ((p = shared_tier(R, n)) != nullptr) break;\n",
                     "        const auto shared_tier = [&](FastState::RamClass& R, int64_t n) -> void* {\n",
                     "            const int64_t per = R.per_part > 0 ? R.per_part : n;\n",
                     "                void* const q = maya::core::hlink::shared_alloc((size_t) std::min<int64_t>(per, n - s) * "
                     "R.stride);\n",
                     "                if (q == nullptr) return nullptr;\n",
                     "                R.parts.push_back((uint8_t*) q);\n",
                     "            return R.parts.empty() ? nullptr : R.parts[0];\n",
                     "                    err = \"glm helper link: the shared RAM tier did not \"\n"
                     "                          \"allocate or register\";\n"):
            self.assertEqual(fixed.count(text), 1, text)
        self.assertLess(fixed.index("const auto shared_tier ="), fixed.index("const auto unpin_tier ="))
        for gone in ("hlink::shared_alloc(bytes)", "(dpct::err0)1 == 0", "R.registered = true;", "R.per_part = 0;"):
            self.assertNotIn(gone, fixed, gone)

    def test_stops_when_the_link_s_tier_branch_no_longer_opens_as_it_did(self):
        first, _, _ = self.with_fragment(
            self.GRAPH_SAID + self.GRAPH_WANTED + self.PIN_FREE + self.PIN_ALLOC + self.PIN_PIECES + self.PIN_TEARDOWN
            + self.LINK_TIER.replace("hlink::wanted()", "hlink::asked()") + self.UNPIN_TIER + self.STALL_LINE
            + self.WATCHDOG_LINES + self.WAKE,
            "src/core/glm_fast_path.dp.cpp")
        self.assertEqual(first.returncode, 1, first.stdout)
        self.assertIn("the link's tier branch no longer opens as it did", first.stderr)

    def test_the_link_s_shared_tier_is_held_for_the_lead_s_card_and_stays_the_helper_s_to_inherit(self):
        # The lead's card cannot read a memory file's pages by faulting on them under the xe driver: the first expert
        # the MI50 helper was to read in place took the card's job (G006). The block comes from the port's
        # held_shared_malloc, the only way that keeps the file's descriptor for the helper program.
        first, again, fixed = self.with_fragment(self.LINK_UNIT, "src/core/glm_helper_link.cpp")
        self.assertEqual((first.returncode, again.stdout.count("0 file(s) changed")), (0, 1), first.stderr + again.stderr)
        held = "    void* p = maya::gpuport::held_shared_malloc(bytes, dpct::get_in_order_queue(), fd, &why);\n"
        self.assertEqual(fixed.count(held), 1)
        refused = ("        std::fprintf(stderr, \"glm helper link: the shared RAM tier could not be held for the card: %s\\n\", "
                   "why);\n")
        self.assertEqual(fixed.count(refused), 1)
        for text in ('#include <dpct/dpct.hpp>\n#include "maya/sycl_held_memory.hpp"\n',
                     "namespace maya::core::hlink {\n"):
            self.assertIn(text, fixed)
        self.assertNotIn('map_fd("maya-glm-tier"', fixed)

    def test_stops_when_the_link_s_shared_alloc_no_longer_opens_as_it_did(self):
        first, _, _ = self.with_fragment(self.LINK_UNIT.replace('map_fd("maya-glm-tier"', 'map_fd("maya-tier"'),
                                        "src/core/glm_helper_link.cpp")
        self.assertEqual(first.returncode, 1, first.stdout)
        self.assertIn("the rule is stale", first.stderr)

    GRAPH_WANTED = ("static bool kda_graph_wanted() {\n"
                    "    const char* e = getenv(\"MAYA_GLM_KDA_GRAPH\");\n"
                    "    if (e != nullptr && e[0] != '\\0') return std::atoi(e) != 0;\n"
                    "#if defined(MAYA_USE_HIP)\n"
                    "#if defined(_WIN32)\n"
                    "    return false;\n"
                    "#else\n"
                    "    return maya::kernels::glm_hip_hc::enabled();\n"
                    "#endif\n"
                    "#else\n"
                    "    static const bool defer = [] {\n"
                    "        const char* d = getenv(\"MAYA_GLM_DEFER_CPU\");\n"
                    "        return d != nullptr && std::atoi(d) != 0;\n"
                    "    }();\n"
                    "    return !defer;\n"
                    "#endif\n"
                    "}\n")
    GRAPH_SAID = "// needs direct launches); AMD (HIP) builds keep direct launches unless it is 1.\n"

    def test_the_decode_layers_launch_directly_as_in_maya_s_hip_build(self):
        # The port took maya's CUDA default, the decode layers replayed as captured graphs, and after a prompt read in
        # batches its decode stood for a minute a token: the processor lane's page faults on the device-served host tier
        # waited for a replayed layer's execution, whose wait kernel spun for that lane. So the port keeps direct
        # launches as maya's HIP build does; the environment's word is still read at every call.
        pairs = runpy.run_path(str(TOOLS / "fixups.d/src/core/glm_fast_path.dp.py"))
        rule = helpers["replaced"](*pairs["DIRECT_LAUNCHES"])
        fixed = rule(self.GRAPH_WANTED)
        self.assertEqual(rule(fixed), fixed)
        self.assertEqual(fixed.splitlines()[:2], self.GRAPH_WANTED.splitlines()[:2])
        self.assertEqual(fixed.splitlines()[-1], "}")
        for gone in ("#if defined(MAYA_USE_HIP)", "MAYA_GLM_DEFER_CPU", "return false;\n"):
            self.assertNotIn(gone, fixed)
        for kept, n in (("const bool wanted = e != nullptr && e[0] != '\\0' && std::atoi(e) != 0;\n", 1),
                        ("static int said = -1;\n", 1), ("if (said != (int) wanted) {\n", 1),
                        ('"glm KDA graphs: %s (MAYA_GLM_KDA_GRAPH is %s)\\n"', 1), ("\"off, direct launches: the port's "
                         "default, as maya's HIP build\"", 1), ("    return wanted;\n}\n", 1)):
            self.assertEqual(fixed.count(kept), n, kept)
        for line in fixed.splitlines():
            self.assertLessEqual(len(line), 118, line)
        said = helpers["replaced"](*pairs["GRAPH_DEFAULT_SAID"])
        self.assertEqual(said(self.GRAPH_SAID), self.GRAPH_SAID.replace(
            "AMD (HIP) builds keep", "AMD (HIP) builds and the SYCL port keep"))

    MIN_CHUNKS = ("    static const maya::core::PrefillMinChunks set = [] {\n"
                  "        const maya::core::PrefillMinChunks s =\n"
                  "            maya::core::prefill_min_chunks_parse(getenv(\"MAYA_GLM_PREFILL_MIN_CHUNKS\"));\n"
                  "        if (s.n > 1)\n"
                  "            std::fprintf(stderr, \"glm prefill: on a split a prompt-path call is cut into %d chunks at least, "
                  "none under \"\n"
                  "                                 \"%d tokens (MAYA_GLM_PREFILL_MIN_CHUNKS), so the parts pipeline it\\n\", "
                  "s.n, s.min_tokens);\n"
                  "        return s;\n"
                  "    }();\n")


    BLAS_DEV = ("            static int blas_dev[16] = {};   // rows + 1 per device, 0: not looked at yet\n"
                "            int dev = 0;\n"
                "            dev = dpct::get_current_device_id();\n"
                "            if (dev < 0 || dev >= 16) dev = 0;\n"
                "            if (blas_dev[dev] == 0) {\n"
                "                int major = 0, minor = 0;\n"
                "                major = dpct::get_device(dev).get_major_version();\n"
                "                minor = dpct::get_device(dev).get_minor_version();\n"
                "                blas_dev[dev] = (major == 7 && minor == 0 ? 128 : 0) + 1;\n"
                "            }\n"
                "            return blas_dev[dev] - 1;\n")

    # what the copy lane's rules and the FP16 expert path's activation rules (fixups.d/src/core/glm_prefill.dp.py:
    # COPY_LANE, EXPERT_H16) read: every strict rule's text is in the fragments the engine's twin is checked with
    COPY_LANE = "".join(
        old for old, new in runpy.run_path(str(TOOLS / "fixups.d/src/core/glm_prefill.dp.py"))["COPY_LANE"])
    EXPERT_H16 = "".join(
        old for old, new in runpy.run_path(str(TOOLS / "fixups.d/src/core/glm_prefill.dp.py"))["EXPERT_H16"])
    RING_DEPTH = runpy.run_path(str(TOOLS / "fixups.d/src/core/glm_prefill.dp.py"))["RING_DEPTH"][0]

    def test_a_prompts_experts_go_through_fp16_and_blas_by_default(self):
        # maya's FP16 expert path (MAYA_GLM_PREFILL_BLAS): an expert that many rows of a chunk route to is dequantized
        # to FP16 once and multiplied by BLAS, the rest stay on MMQ. maya's default takes it on a device of compute
        # capability 7.0 only, so the port never took it; on the Arc Pro B60 it is the faster path wherever copies are
        # not the limit (one B60 on PCIe x8, the prompt of 8K tokens: 158 tokens/s against 120). The port's default is
        # 128 rows when the setting is unset; the environment's word is maya's.
        pairs = runpy.run_path(str(TOOLS / "fixups.d/src/core/glm_prefill.dp.py"))
        rule = helpers["replaced"](*pairs["BLAS_DEFAULT"])
        fixed = rule(self.BLAS_DEV)
        self.assertEqual(rule(fixed), fixed)
        self.assertNotIn("blas_dev", fixed)
        self.assertNotIn("get_major_version", fixed)

    def test_the_fp16_experts_activation_is_written_fp16_once(self):
        # maya's FP16 expert path writes an expert's activation in place as F32 rows and packs the rows to FP16 in a
        # call of their own; the port's swiglu_rows_h16 writes the FP16 rows themselves where the packing call stood.
        pairs = runpy.run_path(str(TOOLS / "fixups.d/src/core/glm_prefill.dp.py"))["EXPERT_H16"]
        rule = helpers["replaced"](*pairs[0])
        fixed = rule(self.EXPERT_H16)
        self.assertEqual(rule(fixed), fixed)
        self.assertNotIn("gb::swiglu_rows(G2, G2,", fixed)
        self.assertEqual(fixed.count("mmq::to_f16(Ly.d_type, blob + Ly.down_off, S->w16, wdn, s);"),
                         1)
        rule = helpers["replaced"](*pairs[1])
        fixed = rule(fixed)
        self.assertEqual(rule(fixed), fixed)
        self.assertIn(
            "gb::swiglu_rows_h16(G2 + (size_t) c0 * ldg, H16, n, nff, g.swiglu_exp, s, nff);", fixed)
        self.assertNotIn("x3::rows_f16(G2 +", fixed)

    def test_the_prompt_paths_staging_ring_holds_a_layers_staged_experts(self):
        # maya's staging ring holds three groups of four experts, and a group's slot is free only after its kernels; on
        # this stack those stand behind the prestaged experts' kernels, so the copy lane ran out of slots ten
        # milliseconds after each plan and a layer's staged experts waited for their own copies while the bus stood
        # idle. The port's ring is 24 groups: the whole of a layer's staged experts, and no more than maya's landing
        # ring holds.
        pairs = runpy.run_path(str(TOOLS / "fixups.d/src/core/glm_prefill.dp.py"))["RING_DEPTH"]
        rule = helpers["replaced"](*pairs)
        fixed = rule(self.RING_DEPTH)
        self.assertEqual(rule(fixed), fixed)
        self.assertIn("static constexpr int NG = 24, GE = 4;", fixed)
        self.assertNotIn("static constexpr int NG = 3, GE = 4;", fixed)

    def test_the_copy_lane_leaves_the_copy_stream_out_of_the_prestaging(self):
        # Every SYCL queue of a card under the xe driver runs its commands one after another, and a stream left waiting
        # holds the card's one compute queue (include/maya/sycl_copy_lane.hpp). The port's prestaging by the copy lane
        # has the lane wait for the buffer and the compute stream wait for the lane's mark at the batches that read it;
        # the copy stream, made to wait for the lane after every few copies, stood in the next layer's way. The
        # layer-end reader of the copies' time reads only events that have completed (maya::gpuport::elapsed_ms): the
        # tool's read of them waits for the event.  The prestage's buffer is two layers deep (maya's nbuf, 2026-12-10):
        # the lane waits for the one buffer, its copies land in it, and its mark is that buffer's landed event.
        pairs = runpy.run_path(str(TOOLS / "fixups.d/src/core/glm_prefill.dp.py"))["COPY_LANE"]
        first, again, fixed = self.with_fragment(
            self.MIN_CHUNKS + self.BLAS_DEV + self.COPY_LANE + self.EXPERT_H16 + self.RING_DEPTH + self.WARM_GEMM + "".join(self.tool_batch(*p) for p in self.PRODUCTS)
            + self.bf16_calls(), "src/core/glm_prefill.dp.cpp")
        self.assertEqual((first.returncode, again.stdout.count("0 file(s) changed")), (0, 1), first.stderr + again.stderr)
        prestage = "".join(new for old, new in pairs[:2])
        self.assertIn("clane->wait_for(*S->ev_pfree[b]);", prestage)
        self.assertIn("*S->ev_pdone[(size_t) j / PrefillState::kPreEv] = clane->mark();", prestage)
        self.assertIn("*S->ev_pready[b] = clane->mark();", prestage)
        self.assertNotIn("stream_wait_lane", prestage)
        self.assertIn(
            "                maya::gpuport::stream_wait_event(s, S->ev_pready[pb]);", fixed)
        self.assertIn(
            "glmd::mmq_zero_gaps(S->pbuf + (size_t) pb * (S->pbuf_bytes / (size_t) nbuf()), (int) S->pre_e.size(), "
            "P.stride, Ly.blob, S->pbuf_bytes / (size_t) nbuf(), s);", fixed)
        self.assertIn(
            "if (maya::gpuport::elapsed_ms(*S->ev_c0, *S->ev_pready[pre_b], landed) &&\n"
            "                    maya::gpuport::elapsed_ms(*S->ev_c0, *S->ev_c1, pc) &&\n"
            "                    maya::gpuport::elapsed_ms(*S->ev_pstart, *S->ev_pready[pre_b], pt)) {", fixed)
        self.assertNotIn("pready_ok", fixed)
        self.assertNotIn("ev_pready->get_profiling_info<", fixed)
        self.assertNotRegex(fixed, r"S->ev_pready\[pre_b\]\s*->get_profiling_info")
        self.assertIn("S->ms_disk += waited_ms;\n"
                      "                        S->ct_disk_ms += waited_ms;", fixed)
        for kept, n in (("static const int port_rows = [] {\n", 1), ("return 128;\n", 1), ("return port_rows;\n", 1),
                        ("(MAYA_GLM_PREFILL_BLAS unset; 0 is MMQ only)", 1)):
            self.assertEqual(fixed.count(kept), n, kept)
        for line in fixed.splitlines():
            if any(t in line for t in ("BLAS_DEFAULT", "port_rows", "FP16 expert path", "rows of a chunk", "MMQ only")):
                self.assertLessEqual(len(line), 118, line)

    def test_the_state_declares_the_copy_lane_the_prompt_path_asks_for(self):
        # FastState::copy_lane() (glm_fast_state.hpp, the migrated shadow) was written into the twin by hand on
        # 2026-12-04: the twin built until the regeneration of 2026-12-05 took it out, and glm_prefill.dp.cpp, which
        # calls it, did not. The rule writes it on the tool's own text, the state's queues (its kept output of that
        # day); and the tree's two twins are read for it: what one calls, the other declares.
        queues = ("    dpct::queue_ptr\n"
                  "        cs = &dpct::get_in_order_queue(),\n"
                  "        copy = &dpct::get_in_order_queue(),\n"
                  "        ps = &dpct::get_in_order_queue(); // ps: the prefetch side stream\n"
                  "    dpct::queue_ptr cs_bak =\n"
                  "        &dpct::get_in_order_queue(); // MAYA_GLM_KDA_BAK_PARALLEL: the\n"
                  "                                     // recurrent-state backup's side stream\n"
                  "    dpct::event_ptr ev_bak_go = nullptr,\n"
                  "                    ev_bak_done =\n"
                  "                        nullptr; // its ordering against cs (spec_kda_copy)\n"
                  "    dpct::event_ptr ev_hop = nullptr, ev_done = nullptr, ev_pred = nullptr,\n"
                  "                    ev_pf = nullptr, ev_pf_prev = nullptr;\n")
        first, again, fixed = self.with_fragment(queues, "src/core/glm_fast_state.hpp")
        self.assertEqual((first.returncode, again.stdout.count("0 file(s) changed")), (0, 1), first.stderr + again.stderr)
        self.assertEqual(fixed.count("ps: the prefetch side stream\n"), 1)
        self.assertLess(fixed.index("ps: the prefetch side stream"), fixed.index("CopyLane* copy_lane()"))
        self.assertLess(fixed.index("        return lane.get();"), fixed.index("dpct::event_ptr ev_hop"))
        tree = TOOLS.parent
        state = (tree / "src/core/glm_fast_state.hpp").read_text()
        self.assertIn("    std::unique_ptr<maya::gpuport::CopyLane> lane;\n", state)
        self.assertIn("F->copy_lane()", (tree / "src/core/glm_prefill.dp.cpp").read_text())
        self.assertIn("    maya::gpuport::CopyLane* copy_lane() {\n", state)

    STALL_LINE = ("                std::fprintf(stderr, \"glm fast: token %lld waiting > 10 s - CUDA%d last route seq %u, "
                   "last answer %u\\n\",\n"
                   "                             (long long) p, m->dev_, last, (unsigned int) Fm->resp_h->seq);\n")

    def test_the_stall_line_is_followed_by_the_place_of_the_stall(self):
        # A token stood still between two routes on the card and maya's line could not say where: the lines after it
        # name the service thread's route, the host's last CPU-lane answer, the card's waits, and under
        # MAYA_GLM_PROF=1 the first of the token's marked phases that did not complete, with the phases around it.
        pairs = runpy.run_path(str(TOOLS / "fixups.d/src/core/glm_fast_path.dp.py"))
        rule = helpers["replaced"](*pairs["STALL"])
        fixed = rule(self.STALL_LINE)
        self.assertEqual(rule(fixed), fixed)
        self.assertTrue(fixed.startswith(self.STALL_LINE))
        for kept, n in (("Fm->svc_next.load(std::memory_order_relaxed)", 1), ("Fm->wait_diag_h", 1),
                        ("if (Fm->prof_on) {", 1), ("Fm->cpu_ans_h->seq", 1),
                        ("maya::gpuport::event_state(*Fm->pev[i])", 2),
                        ("!= \"complete\") stuck = i;", 1), ("i < stuck + 6", 1)):
            self.assertEqual(fixed.count(kept), n, kept)
        for line in fixed.splitlines()[self.STALL_LINE.count("\n"):]:
            self.assertLessEqual(len(line), 118, line)

    WATCHDOG_LINES = ("    const auto tw = std::chrono::steady_clock::now();\n"
                      "    bool warned = false;\n"
                      "    while ((done = dpct::sycl_event_query(FT->ev_done)) == 1) {\n"
                      "        std::this_thread::yield();\n"
                      "        if (!warned && std::chrono::steady_clock::now() - tw > std::chrono::seconds(10)) {\n"
                      "            warned = true;\n"
                      "        }\n"
                      "    }\n")

    def test_the_stall_report_comes_again_every_minute(self):
        # maya's watchdog speaks once. On this backend a wait that gives up and the next that stands, or a stall that
        # moves, show only in a later report: the first comes at 10 s as before, then one a minute.
        pairs = runpy.run_path(str(TOOLS / "fixups.d/src/core/glm_fast_path.dp.py"))
        named = helpers["replaced"](*pairs["WATCHDOG"])
        timed = helpers["replaced"](*pairs["REPORT_AGAIN"])
        fixed = timed(named(self.WATCHDOG_LINES))
        self.assertEqual(timed(named(fixed)), fixed)
        self.assertEqual(fixed, self.WATCHDOG_LINES.replace(
            "    bool warned = false;\n", "    int reports = 0;\n").replace(
            "        if (!warned && std::chrono::steady_clock::now() - tw > std::chrono::seconds(10)) {\n"
            "            warned = true;\n",
            "        if (std::chrono::steady_clock::now() - tw > std::chrono::seconds(10 + 60 * reports)) {\n"
            "            ++reports;\n"))
        for line in fixed.splitlines():
            self.assertLessEqual(len(line), 118, line)

    PROBE = ("double probe() {\n"
             "    void* h = nullptr;\n"
             "    if (DPCT_CHECK_ERROR(h = (void *)malloc(kBytes)) != 0) return -1.0;\n"
             "    if (DPCT_CHECK_ERROR(d = (void *)sycl::malloc_device(kBytes, dpct::get_in_order_queue())) != 0) {\n"
             "        free(h);\n        return -1.0;\n    }\n"
             "    free(h);\n    return bw;\n}\n")

    def test_the_link_probe_measures_pinned_memory_as_maya_does(self):
        first, again, fixed = self.with_fragment(self.PROBE, "src/program/generate.cpp")
        self.assertEqual((first.returncode, again.returncode), (0, 0), first.stderr + again.stderr)
        self.assertEqual(fixed.count("sycl::malloc_host(kBytes, dpct::get_in_order_queue())"), 1)
        self.assertEqual(fixed.count("sycl::free((void *) h, dpct::get_in_order_queue());"), 2)
        for gone in ("malloc(kBytes)", " free(h);"):
            self.assertNotIn(gone, fixed)

    def test_a_kernel_name_qualified_by_its_namespace_takes_every_level_into_the_name(self):
        for given, made in (("tc::gemm_kernel_2298b6", "tc_gemm_kernel_2298b6"),
                            ("maya::core::axpy_kernel_2e3c44", "maya_core_axpy_kernel_2e3c44")):
            r, fixed = self.fixed(
                "void maya::core::Glm5Model::pool_ensure(float* a, const float* v, int n) {\n"
                "    cs->submit([&](sycl::handler &cgh) {\n"
                "        cgh.parallel_for<dpct_kernel_name<class " + given + ">>(\n"
                "            sycl::nd_range<3>(sycl::range(1, 1, 256), sycl::range(1, 1, 256)),\n"
                "            [=](sycl::nd_item<3> item_ct1) { maya::core::axpy_kernel(a, 1.0f, v, n); });\n"
                "    });\n"
                "}\n", "src/core/glm_model.dp.cpp")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("dpct_kernel_name<class " + made + ">>(", fixed)

    # Three pieces of glm_prefill's twin as the tool writes them, a fragment's rule for each: the tests of that
    # fragment give it all three, since a rule that meets neither its text nor what it becomes stops the tool.
    # The cuBLAS warm-up's first product: the oneMKL call on maya's void* scratch.
    WARM_GEMM = (
        "void warm(PrefillState* S) {\n"
        "    void *wa = nullptr, *wb = nullptr, *wc = nullptr;\n"
        "    const float one = 1.0f, zero = 0.0f;\n"
        "    const int w1 =\n"
        "        DPCT_CHECK_ERROR(oneapi::mkl::blas::column_major::gemm(\n"
        "                    (S->blas)->get_queue(), oneapi::mkl::transpose::nontrans,\n"
        "                    oneapi::mkl::transpose::nontrans, 16, 16, 16, one, wa, 16,\n"
        "                    wb, 16, zero, wc, 16));\n"
        "}\n")

    def tool_batch(self, m, k, b, c, label):
        # A prompt layer's attention product as the tool makes it of cublasSgemmStridedBatched: a batch of g.n_head
        # products W (m x k, by rows) x X (k x tn), X and the product with g.n_head of a head's rows to a token
        T = "dpct::library_data_t::real_float"
        return ("                blas_ck(DPCT_CHECK_ERROR(dpct::blas::gemm_batch(S->blas, oneapi::mkl::transpose::trans, "
                "oneapi::mkl::transpose::nontrans, " + m + ", tn, " + k + ", &one, S->w32, " + T + ", " + k + ", "
                "(long long)" + m + " * " + k + ", " + b + ", " + T + ", g.n_head * " + k + ", " + k + ", &zero, " + c
                + ", " + T + ", g.n_head * " + m + ", " + m + ", g.n_head, " + T + ")),\n"
                "                        \"" + label + "\");\n")

    def port_batch(self, m, k, b, c, label):
        return ("                blas_ck(DPCT_CHECK_ERROR(maya::gpuport::gemm_batch_interleaved((S->blas)->get_queue(),\n"
                "                                oneapi::mkl::transpose::trans, oneapi::mkl::transpose::nontrans, " + m
                + ", tn, " + k + ", one, S->w32,\n"
                "                                " + k + ", (long long) " + m + " * " + k + ", " + b + ", g.n_head * " + k
                + ", " + k + ", zero, " + c + ",\n"
                "                                g.n_head * " + m + ", " + m + ", g.n_head)),\n"
                "                        \"" + label + "\");\n")

    def raw_batch(self, m, k, b, c, label):
        # The same call as the tool leaves it under a DPCT1020 note, the form it writes since maya's 0c3538a1 set the
        # call in a block after an #if: the CUDA name kept, the transpose arguments rewritten
        return ("                /*\n"
                "                DPCT1020:1629: Migration of cublasSgemmStridedBatched, if it is\n"
                "                called from __global__ or __device__ function, is not supported.\n"
                "                */\n"
                "                blas_ck(cublasSgemmStridedBatched(\n"
                "                            S->blas, oneapi::mkl::transpose::trans,\n"
                "                            oneapi::mkl::transpose::nontrans, " + m + ", tn, " + k + ", &one, S->w32, " + k + ",\n"
                "                            (long long)" + m + " * " + k + ", " + b + ", g.n_head * " + k + ", " + k + ", &zero, " + c + ",\n"
                "                            g.n_head * " + m + ", " + m + ", g.n_head),\n"
                "                        \"" + label + "\");\n")

    PRODUCTS = (("g.kv_lora", "g.qk_nope", "B.q", "B.q_abs", "q_abs"),
                ("g.v_head", "g.kv_lora", "B.ctx", "B.attn", "mla out"))
    # Maya's opt-in route MAYA_GLM_PREFILL_BF16_TC (its 0c3538a1): the same two products from BF16 matrices to an F32
    # product, which the tool leaves as it was
    BF16 = "dpct::library_data_t::real_bfloat16"
    BF16_PRODUCTS = (("g.kv_lora", "g.qk_nope", "Ly.k_b", "hp_q", "B.q_abs", "q_abs bf16"),
                     ("g.v_head", "g.kv_lora", "Ly.v_b", "hp_c", "B.attn", "mla out bf16"))
    # Maya's path for Volta (MAYA_GLM_MLA_V100, its 7d036ecb): the same two products from FP16 matrices, cublasGemmStridedBatchedEx
    # again with other arguments
    V100_PRODUCTS = (("g.kv_lora", "g.qk_nope", "mla_w16", "hp_q", "B.q_abs", "q_abs v100 f16"),
                     ("g.v_head", "g.kv_lora", "mla_w16", "hp_c", "B.attn", "mla out v100 f16"))

    def raw_bf16(self, m, k, a, b, c, label, dtype=BF16):
        return ("                    blas_ck(cublasGemmStridedBatchedEx(\n"
                "                                S->blas, oneapi::mkl::transpose::trans,\n"
                "                                oneapi::mkl::transpose::nontrans, " + m + ", tn,\n"
                "                                " + k + ", &one, " + a + ",\n"
                "                                " + dtype + ", " + k + ",\n"
                "                                (long long)" + m + " * " + k + ", " + b + ",\n"
                "                                " + dtype + ", " + k + ",\n"
                "                                (long long)tn * " + k + ", &zero, " + c + ",\n"
                "                                dpct::library_data_t::real_float,\n"
                "                                g.n_head * " + m + ", " + m + ", g.n_head,\n"
                "                                dpct::compute_type::f32, 99),\n"
                "                            \"" + label + "\");\n")

    def port_bf16(self, m, k, a, b, c, label):
        return ("                    blas_ck(DPCT_CHECK_ERROR(maya::gpuport::gemm_batch_interleaved_bf16((S->blas)->get_queue(),\n"
                "                            oneapi::mkl::transpose::trans, oneapi::mkl::transpose::nontrans, " + m + ", tn, " + k
                + ", one, " + a + ",\n"
                "                            " + k + ", (long long) " + m + " * " + k + ", " + b + ", " + k + ", (long long) tn * " + k
                + ", zero, " + c + ",\n"
                "                            g.n_head * " + m + ", " + m + ", g.n_head)),\n"
                "                            \"" + label + "\");\n")

    def bf16_calls(self):
        return "".join(self.raw_bf16(*p) for p in self.BF16_PRODUCTS) + self.v100_calls()

    def v100_calls(self):
        return "".join(self.raw_bf16(*p, dtype="dpct::library_data_t::real_half") for p in self.V100_PRODUCTS)

    def test_mayas_volta_products_are_a_status_the_port_reports(self):
        # No card of the port takes maya's Volta path (glm_v100's stub answers no), and the call the tool leaves as it
        # was would not build: it is BLAS's not-supported status there, and the BF16 route's two calls are told from them
        twin = self.WARM_GEMM + "".join(self.tool_batch(*p) for p in self.PRODUCTS) + self.bf16_calls() + \
            self.MIN_CHUNKS + self.BLAS_DEV + self.COPY_LANE + self.EXPERT_H16 + self.RING_DEPTH
        first, again, fixed = self.with_fragment(twin, "src/core/glm_prefill.dp.cpp")
        self.assertEqual((first.returncode, again.stdout.count("0 file(s) changed")), (0, 1), first.stderr + again.stderr)
        self.assertNotIn("cublasGemmStridedBatchedEx(", fixed)
        self.assertEqual(fixed.count("blas_ck(15 /* CUBLAS_STATUS_NOT_SUPPORTED */, \""), 2)
        self.assertIn("blas_ck(15 /* CUBLAS_STATUS_NOT_SUPPORTED */, \"q_abs v100 f16\");", fixed)
        self.assertIn("blas_ck(15 /* CUBLAS_STATUS_NOT_SUPPORTED */, \"mla out v100 f16\");", fixed)
        for p in self.BF16_PRODUCTS:
            self.assertIn(self.port_bf16(*p), fixed)

    def test_the_opt_in_bf16_products_are_the_ports_batch_too(self):
        twin = self.WARM_GEMM + "".join(self.tool_batch(*p) for p in self.PRODUCTS) + self.bf16_calls() + \
            self.MIN_CHUNKS + self.BLAS_DEV + self.COPY_LANE + self.EXPERT_H16 + self.RING_DEPTH
        first, again, fixed = self.with_fragment(twin, "src/core/glm_prefill.dp.cpp")
        self.assertEqual((first.returncode, again.stdout.count("0 file(s) changed")), (0, 1), first.stderr + again.stderr)
        for p in self.BF16_PRODUCTS:
            self.assertIn(self.port_bf16(*p), fixed)
        self.assertNotIn("cublasGemmStridedBatchedEx(", fixed)

    def test_a_batch_the_tool_left_as_it_was_is_the_ports_too(self):
        # One product in each of the tool's two forms: the port's call is the same for both
        first_product, second_product = self.PRODUCTS
        twin = "#include <dpct/dpct.hpp>\n" + self.raw_batch(*first_product) + self.tool_batch(*second_product) + \
            self.bf16_calls() + self.WARM_GEMM + self.MIN_CHUNKS + self.BLAS_DEV + self.COPY_LANE + self.EXPERT_H16 + self.RING_DEPTH
        first, again, fixed = self.with_fragment(twin, "src/core/glm_prefill.dp.cpp")
        self.assertEqual((first.returncode, again.stdout.count("0 file(s) changed")), (0, 1), first.stderr + again.stderr)
        for product in self.PRODUCTS:
            self.assertIn(self.port_batch(*product), fixed)
        self.assertNotIn("cublasSgemmStridedBatched(S->blas", fixed)
        self.assertNotIn("gemm_batch(S->blas", fixed)

    def test_a_gemm_whose_scratch_is_void_goes_through_the_library_too(self):
        F = "dpct::library_data_t::real_float"
        first, again, fixed = self.with_fragment(
            self.MIN_CHUNKS + self.BLAS_DEV + self.COPY_LANE + self.EXPERT_H16 + self.RING_DEPTH + self.WARM_GEMM + "".join(self.tool_batch(*p) for p in self.PRODUCTS)
            + self.bf16_calls(), "src/core/glm_prefill.dp.cpp")
        self.assertEqual((first.returncode, again.stdout.count("0 file(s) changed")), (0, 1), first.stderr + again.stderr)
        self.assertIn(
            "    const int w1 =\n"
            "        DPCT_CHECK_ERROR(dpct::blas::gemm(\n"
            "                S->blas, oneapi::mkl::transpose::nontrans,\n"
            "                oneapi::mkl::transpose::nontrans, 16, 16, 16, &one, wa,\n"
            "                " + F + ", 16, wb,\n"
            "                " + F + ", 16, &zero, wc,\n"
            "                " + F + ", 16, " + F + "));\n", fixed)

    def test_a_batch_over_heads_that_interleave_is_one_gemm_a_head(self):
        # oneMKL's strided batch refuses a stride shorter than a matrix's span, and a batch over attention heads has
        # it in every head whose rows lie inside one row of the buffer: the tool's gemm_batch of
        # cublasSgemmStridedBatched computed nothing for a prompt of more than one token. The port's
        # gemm_batch_interleaved is the batch, and its header comes in under the tool's own.
        twin = "#include <dpct/dpct.hpp>\n" + self.WARM_GEMM + "".join(self.tool_batch(*p) for p in self.PRODUCTS) + \
            self.bf16_calls() + self.MIN_CHUNKS + self.BLAS_DEV + self.COPY_LANE + self.EXPERT_H16 + self.RING_DEPTH
        first, again, fixed = self.with_fragment(twin, "src/core/glm_prefill.dp.cpp")
        self.assertEqual((first.returncode, again.stdout.count("0 file(s) changed")), (0, 1), first.stderr + again.stderr)
        for p in self.PRODUCTS:
            self.assertIn(self.port_batch(*p), fixed)
        self.assertNotIn("gemm_batch(S->blas", fixed)
        self.assertIn("#include <dpct/dpct.hpp>\n#include \"maya/sycl_queue.hpp\"\n#include \"maya/sycl_blas.hpp\"\n", fixed)

    def test_a_rule_that_meets_no_form_of_its_call_stops_the_tool(self):
        twin = "#include <dpct/dpct.hpp>\n" + self.raw_batch(*self.PRODUCTS[0]) + self.bf16_calls() + self.WARM_GEMM + \
            self.MIN_CHUNKS + self.BLAS_DEV + self.COPY_LANE + self.EXPERT_H16 + self.RING_DEPTH
        first = self.with_fragment(twin, "src/core/glm_prefill.dp.cpp")[0]
        self.assertNotEqual(first.returncode, 0)
        self.assertIn("the rule is stale", first.stderr + first.stdout)

    WAKE = (
        "namespace maya::core {\n"
        "// Keeps the GPU out of its idle P-state for ns nanoseconds.  A consumer card at P8 drops its PCIe link (Gen1 on an\n"
        "// RTX 4070 Ti SUPER / 5070 Ti), and copies alone do not wake it, so a link timed at idle reads 3-8x slower than it\n"
        "// runs during decode (Tesla cards keep the link up, so this never showed there).\n"
        "__dpct_inline__ static void glm_link_wake(unsigned long long ns) {\n"
        "#if defined(MAYA_USE_HIP)\n"
        "    const long long t0 = wall_clock64();\n"
        "#else\n"
        "    unsigned long long t0, t;\n"
        "    /*\n"
        "    DPCT1053: Migration of device assembly code is not supported.\n"
        "    */\n"
        "    asm volatile(\"mov.u64 %0, %%globaltimer;\" : \"=l\"(t0));\n"
        "    do {\n"
        "        asm volatile(\"mov.u64 %0, %%globaltimer;\" : \"=l\"(t));\n"
        "    } while (t - t0 < ns);\n"
        "#endif\n"
        "}\n"
        "\n"
        "static void* numa_pinned(size_t bytes) {\n"
        "    int dev = 0, ok = 0;\n"
        "    dev = dpct::get_current_device_id();\n"
        "    if (cudaDeviceGetAttribute(\n"
        "            &ok, cudaDevAttrCanUseHostPointerForRegisteredMem, dev) != 0 ||\n"
        "        !ok) {\n"
        "        return nullptr;\n"
        "    }\n"
        "    return mmap(nullptr, bytes, 0, 0, -1, 0);\n"
        "}\n"
        "\n"
        "void Glm5Model::link_timing() {\n"
        "    // the link is timed with the GPU awake (see glm_link_wake): 400 ms for the clocks and the link to ramp up, then\n"
        "    // 1.1 s of the kernel left for both measurements below\n"
        "    dpct::queue_ptr wake = &dpct::get_in_order_queue();\n"
        "    /*\n"
        "    DPCT1025: The SYCL queue is created ignoring the flag and priority\n"
        "    options.\n"
        "    */\n"
        "    if (DPCT_CHECK_ERROR(\n"
        "            wake = dpct::get_current_device().create_queue(true)) == 0) {\n"
        "        wake->submit([&](sycl::handler &cgh) {\n"
        "            auto ct0 = 1500ull * 1000000ull;\n"
        "            cgh.parallel_for<dpct_kernel_name<class glm_link_wake_82b52a>>(\n"
        "                sycl::nd_range<3>(sycl::range(1, 1, 1), sycl::range(1, 1, 1)),\n"
        "                exp_props, [=](sycl::nd_item<3> item_ct1) { glm_link_wake(ct0); });\n"
        "        });\n"
        "        std::this_thread::sleep_for(std::chrono::milliseconds(400));\n"
        "    }\n"
        "    for (int rep = 0; rep < 24; ++rep) copy(rep);\n"
        "    if (wake != &dpct::get_in_order_queue()) {\n"
        "        wake->wait();\n"
        "        dpct::get_current_device().destroy_queue(wake);\n"
        "    }\n"
        "}\n"
        "}  // namespace maya::core\n")

    def test_the_link_is_timed_with_the_gpu_busy_on_compute_not_on_a_device_spin(self):
        first, again, fixed = self.with_fragment(
            self.GRAPH_SAID + self.GRAPH_WANTED + self.PIN_FREE + self.PIN_ALLOC + self.PIN_PIECES + self.PIN_TEARDOWN + self.LINK_TIER + self.UNPIN_TIER + self.STALL_LINE + self.WATCHDOG_LINES + self.WAKE,
            "src/core/glm_fast_path.dp.cpp")
        self.assertEqual((first.returncode, again.stdout.count("0 file(s) changed")), (0, 1), first.stderr + again.stderr)
        for text in ("    std::jthread wake_thread;\n",
                     "        wake_thread = std::jthread([wake] {\n"
                     "            maya::gpuport::busy_for(*wake, std::chrono::nanoseconds(1500ull * 1000000ull));\n",
                     "    if (wake_thread.joinable()) wake_thread.join();\n"
                     "    if (wake != &dpct::get_in_order_queue()) {\n        wake->wait();\n"):
            self.assertIn(text, fixed)
        for gone in ("asm volatile", "glm_link_wake", "globaltimer", "cuda", "exp_props"):
            self.assertNotIn(gone, fixed)

    NSYS = (
        "    for (;;) {\n"
        "        if (np == nsys_from) cudaProfilerStart();\n"
        "        if (np == nsys_to) cudaProfilerStop();\n"
        "        int y2 = -1;\n"
        "        lap(5);\n"
        "    }\n")

    def test_maya_s_window_for_nvidia_s_profiler_is_not_opened(self):
        first, again, fixed = self.with_fragment(
            self.GRAPH_SAID + self.GRAPH_WANTED + self.PIN_FREE + self.PIN_ALLOC + self.PIN_PIECES + self.PIN_TEARDOWN + self.LINK_TIER + self.UNPIN_TIER + self.STALL_LINE + self.WATCHDOG_LINES + self.WAKE + self.NSYS,
            "src/core/glm_fast_path.dp.cpp")
        self.assertEqual((first.returncode, again.stdout.count("0 file(s) changed")), (0, 1), first.stderr + again.stderr)
        self.assertNotIn("cudaProfiler", fixed)
        self.assertIn("    for (;;) {\n        int y2 = -1;\n", fixed)

    def test_a_numa_arena_nobody_can_register_for_the_device_is_not_made(self):
        first, _, fixed = self.with_fragment(
            self.GRAPH_SAID + self.GRAPH_WANTED + self.PIN_FREE + self.PIN_ALLOC + self.PIN_PIECES + self.PIN_TEARDOWN + self.LINK_TIER + self.UNPIN_TIER + self.STALL_LINE + self.WATCHDOG_LINES + self.WAKE,
            "src/core/glm_fast_path.dp.cpp")
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertIn("    int dev = 0;\n    dev = dpct::get_current_device_id();\n"
                      "    if (!maya::gpuport::can_register_host_memory()) {\n", fixed)
        self.assertIn('#include "maya/sycl_queue.hpp"\n', fixed)

    PINNED = (
        "namespace maya::core {\n"
        "namespace {\n"
        "\n"
        "// A 2 MB-aligned reservation.  Large pages first.\n"
        "void* reserve(uint64_t bytes, PageBacking& got, std::string& note) {\n"
        "    void* p = mmap(nullptr, bytes, 0, 0, -1, 0);\n"
        "    return p;\n"
        "}\n"
        "\n"
        "void release(void* p, uint64_t bytes) {\n"
        "    if (!p) return;\n"
        "    munmap(p, bytes);\n"
        "}\n"
        "\n"
        "}  // namespace\n"
        "\n"
        "PinnedArena::PinnedArena(uint64_t bytes, const std::vector<uint64_t> &bounds,\n"
        "                         uint64_t max_pinned_bytes) try\n"
        "    : capacity(bytes) {\n"
        "    if (bytes == 0) return;\n"
        "    base = reserve(bytes, backing, note);\n"
        "    const dpct::err0 e =\n"
        "        /* DPCT1027: The call to cudaHostRegister was replaced with 0 because SYCL currently does not support registering of existing host memory for use by device. Use USM to allocate memory for use by host and device. */\n"
        "        0;\n"
        "    note = \"cudaHostRegister PORTABLE ok; \" + note;\n"
        "    registered_bytes = bytes;\n"
        "}\n"
        "catch (sycl::exception const &exc) {\n"
        "  std::exit(1);\n"
        "}\n"
        "\n"
        "PinnedArena::~PinnedArena() {\n"
        "    if (base) {\n"
        "        release(base, capacity);\n"
        "        base = nullptr;\n"
        "    }\n"
        "}\n"
        "}  // namespace maya::core\n")

    def test_the_expert_arena_is_the_runtimes_host_memory(self):
        first, again, fixed = self.with_fragment(self.PINNED, "src/core/pinned.dp.cpp")
        self.assertEqual((first.returncode, again.stdout.count("0 file(s) changed")), (0, 1), first.stderr + again.stderr)
        self.assertIn(
            "    : capacity(bytes) {\n"
            "    if (bytes == 0) return;\n"
            "    base = maya::gpuport::host_arena(bytes, note);\n"
            "    if (base == nullptr) return;\n"
            "    backing = PageBacking::PinnedByCuda;\n"
            "    registered_bytes = bytes;              // every copy goes straight from it, and no slice is needed\n"
            "    (void) bounds;\n"
            "    (void) max_pinned_bytes;\n"
            "}\n"
            "catch (sycl::exception const &exc) {\n", fixed)
        self.assertIn("        maya::gpuport::host_arena_release(base, capacity);\n", fixed)
        self.assertIn('#include "maya/sycl_queue.hpp"\n', fixed)
        for gone in ("reserve(", "munmap", "cudaHostRegister", "DPCT1027"):
            self.assertNotIn(gone, fixed)

    def test_stops_when_the_arenas_constructor_no_longer_opens_as_it_did(self):
        first, _, _ = self.with_fragment(self.PINNED.replace(": capacity(bytes) {", ": capacity(bytes), base(nullptr) {"),
                                         "src/core/pinned.dp.cpp")
        self.assertEqual(first.returncode, 1, first.stdout)
        self.assertIn("PinnedArena's constructor no longer opens as it did", first.stderr)

    def test_stops_when_the_wake_up_no_longer_opens_as_it_did(self):
        first, _, _ = self.with_fragment(
            self.GRAPH_SAID + self.GRAPH_WANTED + self.PIN_FREE + self.PIN_ALLOC + self.PIN_PIECES + self.PIN_TEARDOWN + self.LINK_TIER + self.UNPIN_TIER + self.STALL_LINE + self.WATCHDOG_LINES
            + self.WAKE.replace("create_queue(true)", "create_queue(false)"),
            "src/core/glm_fast_path.dp.cpp")
        self.assertEqual(first.returncode, 1, first.stdout)
        self.assertIn("the link's wake-up no longer opens as it did", first.stderr)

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

    # maya's ds4_peer_vmm.hpp (main, 2026-12-02): CUDA's virtual memory management, looked up in the driver by name
    VMM_PATH = "src/ds4/ds4_peer_vmm.hpp"
    VMM_LOOKUP = (
        "#define DPCT_COMPAT_RT_VERSION 12050\n"
        "#include <dpct/dpct.hpp>\n"
        "#include <mutex>\n"
        "namespace maya::ds4::vmm {\n"
        "struct Api {\n"
        "    int (*create)(dpct::experimental::physical_mem_ptr *, size_t) = nullptr;\n"
        "    bool ok = false;\n"
        "    std::string why;\n"
        "};\n"
        "inline const Api &api() {\n"
        "    static Api a;\n"
        "    static std::once_flag once;\n"
        "    std::call_once(once, [] {\n"
        "        auto get = [](const char* name, void** fn, std::string& why) {\n"
        "            cudaDriverEntryPointQueryResult q = cudaDriverEntryPointSymbolNotFound;\n"
        "#if DPCT_COMPAT_RT_VERSION >= 12050\n"
        "            /*\n"
        "            DPCT1007: Migration of cudaGetDriverEntryPointByVersion is not\n"
        "            supported.\n"
        "            */\n"
        "            const dpct::err0 e = cudaGetDriverEntryPointByVersion(\n"
        "                name, fn, 12000, cudaEnableDefault, &q);\n"
        "#else\n"
        "            const cudaError_t e = cudaGetDriverEntryPoint(name, fn, cudaEnableDefault, &q);\n"
        "#endif\n"
        "            if (e != 0 || q != cudaDriverEntryPointSuccess || *fn == nullptr) {\n"
        "                /*\n"
        "                DPCT1010: SYCL uses exceptions to report errors and does\n"
        "                not use the error codes. The cudaGetLastError function call was\n"
        "                replaced with 0. You need to rewrite this code.\n"
        "                */\n"
        "                (void)0;\n"
        "                if (why.empty()) why = std::string(\"the driver has no \") + name;\n"
        "                return false;\n"
        "            }\n"
        "            return true;\n"
        "        };\n"
        "        a.ok = get(\"cuMemCreate\", (void**) &a.create, a.why);\n"
        "    });\n"
        "    return a;\n"
        "}\n"
        "}\n")

    def test_the_driver_s_virtual_memory_is_not_found_on_this_backend(self):
        # No VMM here: each lookup fails with its reason, as on a CUDA machine whose driver lacks the functions
        first, again, fixed = self.with_fragment(self.VMM_LOOKUP, self.VMM_PATH)
        self.assertEqual((first.returncode, again.stdout.count("0 file(s) changed")), (0, 1), first.stderr + again.stderr)
        self.assertNotIn("cuda", fixed)
        self.assertIn('            if (why.empty()) why = std::string("the driver has no ") + name;\n'
                      "            return false;\n        };\n", fixed)

    # maya's glm_prompt_dsa.cuh (main, 2026-12-02): the prompt's indexer in one pass, for sm_80 cards
    PDSA_NOTE = ("    /* DPCT1027: The call to cudaFuncSetAttribute was replaced with 0 because SYCL currently does not "
                 "support corresponding setting. */\n")
    PDSA_OPTIN = (
        "inline dpct::err0 init(Plan &pl) try {\n"
        "    dpct::err0 e;\n"
        "    const int sm = (int) score_smem(pl.half), ss = (int) select_smem();\n"
        "    const cudaFuncAttribute at = cudaFuncAttributeMaxDynamicSharedMemorySize;\n" + PDSA_NOTE +
        "    if ((e = pl.half ? 0 : 0) != 0)\n"
        "        return e;\n" + (PDSA_NOTE + "    if ((e = 0) != 0) return e;\n") * 4 + PDSA_NOTE +
        "    return 0;\n"
        "}\n"
        "catch (sycl::exception const &exc) {\n"
        "  std::exit(1);\n"
        "}\n"
        "template <int MODE, int NB, bool HALF = false> inline dpct::err0 allow_score() {\n"
        "    return cudaFuncSetAttribute(score_kernel<MODE, NB, HALF>, cudaFuncAttributeMaxDynamicSharedMemorySize,\n"
        "                                (int) score_smem(HALF));\n"
        "}\n"
        "__dpct_inline__ unsigned smem_u32(const void *p) {\n"
        "    return (unsigned)__cvta_generic_to_shared(p);\n"
        "}\n"
        "__dpct_inline__ unsigned f(unsigned k) {\n"
        "    for (int o = 8; o > 0; o >>= 1) k = sycl::max(\n"
        "            k, (int)(dpct::experimental::permute_sub_group_by_xor(\n"
        "                   0xffffffffu,\n"
        "                   sycl::ext::oneapi::this_work_item::get_sub_group(), k, o)));\n"
        "    return k;\n"
        "}\n")
    PDSA_COUNT = (
        "__dpct_inline__ void h(unsigned *s_hist, unsigned bin, bool act) {\n"
        "#if defined(DPCT_COMPATIBILITY_TEMP) && DPCT_COMPATIBILITY_TEMP < 700\n"
        "                if (act) atomicAdd(&s_hist[bin], 1u);\n"
        "#else\n"
        "                dpct::match_any_over_sub_group(sycl::ext::oneapi::this_work_item::get_sub_group(), 0xffffffffu, bin);\n"
        "#endif\n"
        "}\n")

    def test_the_prompt_indexer_s_shared_memory_opt_in_is_taken_out_whole(self):
        first, again, fixed = self.with_fragment(self.PDSA_OPTIN, "src/kernels/cuda/glm_prompt_dsa.dp.hpp")
        self.assertEqual((first.returncode, again.stdout.count("0 file(s) changed")), (0, 1), first.stderr + again.stderr)
        for gone in ("cudaFunc", "DPCT1027", "smem(pl.half)", "cvta_generic_to_shared",
                     "(int)(dpct::experimental::permute"):
            self.assertNotIn(gone, fixed)
        self.assertIn("    dpct::err0 e;\n    return 0;\n}\ncatch", fixed)
        self.assertIn("    return 0;\n}\n__dpct_inline__ unsigned smem_u32", fixed)
        self.assertIn("    return (unsigned) (uintptr_t) p;\n", fixed)
        self.assertIn("k, (unsigned)(dpct::experimental::permute_sub_group_by_xor(", fixed)

    def test_an_opt_in_text_the_twin_has_too_few_of_stops_the_tool(self):
        twin = self.PDSA_OPTIN.replace("    if ((e = 0) != 0) return e;\n", "", 1)
        first = self.with_fragment(twin, "src/kernels/cuda/glm_prompt_dsa.dp.hpp")[0]
        self.assertNotEqual(first.returncode, 0)
        self.assertIn("is at 3 of 4 sites: the rule is stale", first.stderr + first.stdout)

    def test_the_bin_count_of_the_branch_this_backend_compiles_is_an_atomic_of_the_port(self):
        first, again, fixed = self.with_fragment(self.PDSA_COUNT, "src/kernels/cuda/glm_dsa_indexer.dp.hpp")
        self.assertEqual((first.returncode, again.stdout.count("0 file(s) changed")), (0, 1), first.stderr + again.stderr)
        self.assertNotIn("atomicAdd(", fixed)
        self.assertIn("if (act) dpct::atomic_fetch_add<sycl::access::address_space::generic_space>(&s_hist[bin], 1u);\n",
                      fixed)

    # maya's glm_dflash.cu: the lambdas of the draft graph's capture
    DFLASH_LAMBDAS = (
        "        const auto emit_tail = [&](const DraftDyn* dyn, uint8_t *dpct_local) -> bool {\n"
        "            return dyn != nullptr;\n"
        "        };\n"
        "        const auto capture_seg = [&](auto&& fn, int& out_exec) -> bool { return fn(); };\n"
        "        int exec[3] = {};\n"
        "            bool ok = capture_seg([&] { return emit_pre(0, m.dyn_d); }, exec[0]);\n"
        "            ok = ok && capture_seg([&] uint8_t *dpct_local{\n"
        "                     if (!emit_post(1, m.dyn_d)) return false;\n"
        "#pragma unroll\n"
        "                     for (int il = 2; il < m.n_layer; ++il)\n"
        "                         if (!emit_pre(il, m.dyn_d) || !emit_post(il, m.dyn_d)) return false;\n"
        "                     return emit_tail(m.dyn_d, dpct_local);\n"
        "                 }, exec[2]);\n")

    def test_the_draft_graph_s_lambdas_are_maya_s_again(self):
        # The tool gave emit_tail a parameter nothing reads and made its caller declare one: `[&] uint8_t *x{` is no lambda
        first, again, fixed = self.with_fragment(self.DFLASH_LAMBDAS, "src/core/glm_dflash.dp.cpp")
        self.assertEqual((first.returncode, again.stdout.count("0 file(s) changed")), (0, 1), first.stderr + again.stderr)
        self.assertNotIn("dpct_local", fixed)
        self.assertIn("        const auto emit_tail = [&](const DraftDyn* dyn) -> bool {\n", fixed)
        self.assertIn("capture_seg([&] {\n                     if (!emit_post(1, m.dyn_d)) return false;\n", fixed)
        self.assertIn("                     return emit_tail(m.dyn_d);\n", fixed)

    # maya's ds4_pdl.cuh as the tool writes it: the two calls still with the device assembly, and the launch with its
    # argument pack not expanded
    PDL_RAW = ("namespace maya::ds4 {\n\n"
               "__dpct_inline__ void pdl_wait() {\n"
               "#if !defined(MAYA_USE_HIP) && defined(DPCT_COMPATIBILITY_TEMP) &&              \\\n"
               "    DPCT_COMPATIBILITY_TEMP >= 900\n"
               "    /*\n"
               "    DPCT1053:376: Migration of device assembly code is not supported.\n"
               "    */\n"
               "    asm volatile(\"griddepcontrol.wait;\" ::: \"memory\");\n"
               "#endif\n"
               "}\n"
               "__dpct_inline__ void pdl_trigger() {\n"
               "#if !defined(MAYA_USE_HIP) && defined(DPCT_COMPATIBILITY_TEMP) &&              \\\n"
               "    DPCT_COMPATIBILITY_TEMP >= 900\n"
               "    /*\n"
               "    DPCT1053:377: Migration of device assembly code is not supported.\n"
               "    */\n"
               "    asm volatile(\"griddepcontrol.launch_dependents;\" ::: \"memory\");\n"
               "#endif\n"
               "}\n\n"
               "template <typename... P, typename... A>\n"
               "inline void pdl_launch(void (*kernel)(P...), dpct::dim3 grid, dpct::dim3 block,\n"
               "                       size_t smem, dpct::queue_ptr s, A &&...args) {\n"
               "#if !defined(MAYA_USE_HIP)\n"
               "    if (pdl_on()) {\n"
               "        cudaLaunchConfig_t cfg = {};\n"
               "        cfg.stream = s;\n"
               "        (void) cudaLaunchKernelEx(&cfg, kernel, std::forward<A>(args)...);\n"
               "        return;\n"
               "    }\n"
               "#endif\n")
    PDL_PACK = "dpct::kernel_launcher::launch(kernel, grid, block, smem, s, std::forward<A>(args)...);\n"

    def pdl_twin(self, copies: int | None) -> str:
        """The header with the pack written out `copies` times, four to a line as the tool lays it out, or expanded."""
        if copies is None:
            return self.PDL_RAW + "    " + self.PDL_PACK + "}\n\n}  // namespace maya::ds4\n"
        args = ["std::forward<A>(args)"] * copies
        lines = ["    dpct::kernel_launcher::launch(\n",
                 "        kernel, grid, block, smem, s, " + args[0] + ","]
        rest = args[1:]
        for i in range(0, len(rest), 4):
            lines.append("        " + ", ".join(rest[i:i + 4]) + (");" if i + 4 >= len(rest) else ","))
        return self.PDL_RAW + "\n".join(lines) + "\n}\n\n}  // namespace maya::ds4\n"

    def test_the_pdl_launch_takes_the_pack_written_out_any_number_of_times(self):
        twenty = self.with_fragment(self.pdl_twin(20), "src/ds4/ds4_pdl.dp.hpp")
        eighteen = self.with_fragment(self.pdl_twin(18), "src/ds4/ds4_pdl.dp.hpp")
        self.assertEqual([r.returncode for r in twenty[:2] + eighteen[:2]], [0, 0, 0, 0],
                         twenty[0].stderr + eighteen[0].stderr)
        self.assertEqual((twenty[1].stdout + eighteen[1].stdout).count("0 file(s) changed"), 2)
        self.assertEqual(twenty[2], eighteen[2])
        self.assertEqual(twenty[2].count("    " + self.PDL_PACK), 1)
        for gone in ("asm volatile", "pdl_on()) {", "cudaLaunchKernelEx", "std::forward<A>(args),"):
            self.assertNotIn(gone, twenty[2])

    def test_the_pdl_launch_with_its_pack_expanded_is_left_as_it_is(self):
        first, again, fixed = self.with_fragment(self.pdl_twin(None), "src/ds4/ds4_pdl.dp.hpp")
        self.assertEqual((first.returncode, again.stdout.count("0 file(s) changed")), (0, 1),
                         first.stderr + again.stderr)
        self.assertEqual(fixed.count("    " + self.PDL_PACK), 1)

    def test_a_pdl_launch_in_neither_form_stops_the_tool(self):
        twin = self.pdl_twin(20).replace("std::forward<A>(args)", "std::forward<A>(rest)")
        first = self.with_fragment(twin, "src/ds4/ds4_pdl.dp.hpp")[0]
        self.assertEqual(first.returncode, 1)
        self.assertIn("ds4_pdl.dp.hpp: the rule is stale", first.stderr)
    K_AS_THE_TOOL_WROTE = ("constexpr auto K=\n"
                           "        dpct::wrapper_register<decltype(K)>(\n"
                           "            gate_up_kernel_wrapper<T, NE, 1, false, kGuRW, EPI, true>)\n"
                           "            .get();")
    PERSIST = ("template <auto K> unsigned persist_blocks(long long items) try {\n"
               "    int per = 0;\n"
               "    dpct::experimental::calculate_max_active_wg_per_xecore(&per, kThreads, 0);\n"
               "}\n"
               "catch (sycl::exception const &exc) {\n"
               "    std::exit(1);\n"
               "}\n"
               "void launch(const Args &a, dpct::queue_ptr s) {\n"
               "    " + K_AS_THE_TOOL_WROTE + "\n"
               "    pdl_launch(K, persist_blocks<K>((long long) a.x * a.y), kThreads, 0, s, a);\n"
               "}\n")

    def test_the_persistent_grid_s_kernel_is_a_pointer_and_its_blocks_a_plain_function_s(self):
        # The port's occupancy call takes no kernel, and decltype cannot name a variable in its own initializer
        first, again, fixed = self.with_fragment(self.PERSIST, "src/ds4/ds4_iq.dp.cpp")
        self.assertEqual((first.returncode, again.stdout.count("0 file(s) changed")), (0, 1), first.stderr + again.stderr)
        self.assertEqual(fixed, self.HEAD + self.PERSIST.replace("template <auto K> ", "")
                         .replace(self.K_AS_THE_TOOL_WROTE,
                                  "const auto K = dpct::wrapper_register(gate_up_kernel_wrapper<T, NE, 1, false, kGuRW, EPI, true>).get();")
                         .replace("persist_blocks<K>(", "persist_blocks("))


class PlainFetchLaunch(unittest.TestCase):
    """Pass 22: the fetch kernel's launch is plain, as the source's; a launch of the same make beside it keeps the
    property the tool gave it."""
    HEAD = "#include <sycl/sycl.hpp>\n#include <dpct/dpct.hpp>\n"
    PATH = "src/kernels/cuda/x.dp.cpp"

    @staticmethod
    def launch(name: str, arguments: str, call: str) -> str:
        return (
            f"void {name}({arguments}, dpct::queue_ptr s) {{\n"
            "    sycl::range<3> sms(1, 1, 160);\n"
            "    {\n"
            "        auto exp_props = sycl::ext::oneapi::experimental::properties{\n"
            "            sycl::ext::oneapi::experimental::use_root_sync};\n"
            "\n"
            "        s->submit([&](sycl::handler &cgh) {\n"
            "            auto n_ct1 = (n_embd + 15) / 16;\n"
            "\n"
            f"            cgh.parallel_for<dpct_kernel_name<class {name}_kernel_436ec2>>(\n"
            "                sycl::nd_range<3>(sycl::range(1, 1, 1) * sycl::range(1, 1, 256),\n"
            "                                  sycl::range(1, 1, 256)),\n"
            "                exp_props, [=](sycl::nd_item<3> item_ct1) {\n"
            f"                    {call};\n"
            "                });\n"
            "        });\n"
            "    }\n"
            "}\n")

    def fixed(self) -> str:
        twin = (self.launch("moe_wait", "const MoeDev &d, int n_embd", "moe_wait_kernel(d, n_embd)")
                + self.launch("moe_fetch", "const MoeDev &d, int k, size_t blob_bytes",
                              "moe_fetch_kernel(d, k, (blob_bytes + 15) / 16)"))
        with scratch_sycl(self.HEAD + twin, twin_path=self.PATH) as root:
            r = run_fixups(root, self.PATH)
            self.assertEqual(r.returncode, 0, r.stderr)
            return (root / self.PATH).read_text()

    def test_the_fetch_launch_is_plain_and_the_one_before_it_keeps_its_property(self):
        fixed = self.fixed()
        fetch = fixed[fixed.index("void moe_fetch("):]
        self.assertNotIn("exp_props", fetch)
        self.assertNotIn("use_root_sync", fetch)
        self.assertIn("[=](sycl::nd_item<3> item_ct1)", fetch)
        wait = fixed[fixed.index("void moe_wait("):fixed.index("void moe_fetch(")]
        self.assertEqual(wait.count("exp_props"), 2)


class StreamQueryCodes(unittest.TestCase):
    """Pass 23: a queue query whose answer is used is the query itself, in cudaStreamQuery's codes (0 once the queue
    is empty, 1 while it runs), without dpct's DPCT_CHECK_ERROR, which drops the answer; a query thrown away keeps
    the macro; a second run changes nothing."""
    PATH = "src/core/x.dp.cpp"
    RING = ("int a(dpct::queue_ptr cs) {\n"
            "    const dpct::err0 q = DPCT_CHECK_ERROR((cs->ext_oneapi_empty()));\n"
            "    if (q != 1 && q < 3) return 1;\n"
            "    return 0;\n"
            "}\n")
    RING_ON_TWO_LINES = ("int b(dpct::queue_ptr cs_) {\n"
                         "    const dpct::err0 q =\n"
                         "        DPCT_CHECK_ERROR(((cs_)->ext_oneapi_empty()));\n"
                         "    return q;\n"
                         "}\n")
    WINDOW = ("int c(dpct::queue_ptr cs, dpct::queue_ptr fast_cs) {\n"
              "    bool idle = DPCT_CHECK_ERROR(((fast_cs)->ext_oneapi_empty())) == 0;\n"
              "    return idle;\n"
              "}\n")
    FLUSH = ("int f(dpct::queue_ptr cs) {\n"
             "    (void)DPCT_CHECK_ERROR(((cs)->ext_oneapi_empty()));\n"
             "    return 0;\n"
             "}\n")

    def fixed(self, twin: str) -> str:
        with scratch_sycl(PlainFetchLaunch.HEAD + twin, twin_path=self.PATH) as root:
            r = run_fixups(root, self.PATH)
            self.assertEqual(r.returncode, 0, r.stderr)
            fixed = (root / self.PATH).read_text()
            r = run_fixups(root, self.PATH)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual((root / self.PATH).read_text(), fixed)
        return fixed

    def test_the_ring_waits_get_the_original_codes(self):
        fixed = self.fixed(self.RING + self.RING_ON_TWO_LINES)
        self.assertNotIn("DPCT_CHECK_ERROR(", fixed)
        self.assertIn("const dpct::err0 q = (cs->ext_oneapi_empty() ? 0 : 1);", fixed)
        self.assertIn("((cs_)->ext_oneapi_empty() ? 0 : 1);", fixed)
        self.assertIn("if (q != 1 && q < 3) return 1;", fixed)

    def test_the_windows_idle_is_the_queues_emptiness(self):
        fixed = self.fixed(self.WINDOW)
        self.assertIn("bool idle = ((fast_cs)->ext_oneapi_empty() ? 0 : 1) == 0;", fixed)

    MEMBER = ("int m(Dev d) {\n"
              "    dpct::err0 e = 0;\n"
              "    if (e == 0) e = DPCT_CHECK_ERROR(((d.st)->ext_oneapi_empty()));\n"
              "    return e;\n"
              "}\n")
    PUMP = ("int p(dpct::queue_ptr s, Chunk c) {\n"
            "    while (DPCT_CHECK_ERROR((s->ext_oneapi_empty())) == 1) { pump(c); }\n"
            "    DPCT_CHECK_ERROR(s->wait());\n"
            "    return 0;\n"
            "}\n")
    FALLBACK = ("int w(dpct::queue_ptr s, bool rec, dpct::event_ptr ev) {\n"
                "    dpct::err0 q;\n"
                "    while ((q = rec ? dpct::sycl_event_query(ev)\n"
                "                    : DPCT_CHECK_ERROR((s->ext_oneapi_empty()))) == 1 && ticks() < 100)\n"
                "        nap();\n"
                "    return q;\n"
                "}\n")

    def test_a_queue_through_a_member_a_comparison_and_a_fallback_wait_get_the_codes(self):
        # ds4: its health probe (`e = cudaStreamQuery(d.st)`), the flow pump's loop, and the waits that fall back to the stream
        fixed = self.fixed(self.MEMBER + self.PUMP + self.FALLBACK)
        self.assertIn("if (e == 0) e = ((d.st)->ext_oneapi_empty() ? 0 : 1);", fixed)
        self.assertIn("while ((s->ext_oneapi_empty() ? 0 : 1) == 1) { pump(c); }", fixed)
        self.assertIn(": (s->ext_oneapi_empty() ? 0 : 1)) == 1 && ticks() < 100)", fixed)
        self.assertEqual(fixed.count("DPCT_CHECK_ERROR("), 1)       # the wait on the stream itself keeps the macro
        self.assertIn("DPCT_CHECK_ERROR(s->wait());", fixed)

    def test_a_query_thrown_away_stays(self):
        fixed = self.fixed(self.FLUSH)
        self.assertIn(self.FLUSH, fixed)
        self.assertNotIn("? 0 : 1", fixed)


class TypedByDecltype(unittest.TestCase):
    TYPED = ("void f(dpct::queue_ptr s) {\n"
             "    pdl_launch(dpct::wrapper_register<typename dpct::nth_argument_type<\n"
             "                           decltype(pdl_launch), 0>::type>(\n"
             "                           mx_mv_kernel_wrapper<NC, true, false>)\n"
             "                           .get(),\n"
             "                       grid, kThreads, 0, s, J);\n"
             "    pdl_launch(\n"
             "        dpct::wrapper_register<typename dpct::nth_argument_type<\n"
             "            decltype(pdl_launch), 15>::type>(\n"
             "            gate_up_kernel_wrapper<T, NE, 1, false, kGuRW, EPI>)\n"
             "            .get(),\n"
             "        grid, kThreads, 0, s, a, (int)grid.y);\n"
             "    pdl_launch(q8_quant_kernel_wrapper, grid, kThreads, 0, s, x, ldx, k, q, d);\n"
             "            if (mode == 4)\n"
             "                go(dpct::wrapper_register<typename dpct::nth_argument_type<\n"
             "                       decltype((sparse_attn_wmma_kernel<4, 8>, 4)), 3>::type>(\n"
             "                       sparse_attn_wmma_kernel_wrapper<4, 8>)\n"
             "                       .get(),\n"
             "                   4);\n"
             "    fits((const void *)dpct::wrapper_register(mla_attn_mma64_kernel_wrapper).get(), kM64Smem);\n"
             "}\n")
    IN_A_MACRO = ("#define FR_(T) \\\n"
                  "    pdl_launch( \\\n"
                  "        dpct::wrapper_register< \\\n"
                  "            typename dpct::nth_argument_type<decltype(pdl_launch), 10>::type>( \\\n"
                  "            f16_rows_kernel_wrapper<T>) \\\n"
                  "            .get(), \\\n"
                  "        blocks, kThreads, 0, s, w, k, n, dst, ldd)\n")

    def test_a_specialization_goes_to_the_launcher_as_the_tool_passes_every_other_kernel(self):
        # The tool takes the type of pdl_launch's N-th argument by decltype, and pdl_launch is a function template
        with scratch_sycl(self.TYPED, twin_path="src/ds4/x.dp.cpp") as root:
            first, again = run_fixups(root, "src/ds4/x.dp.cpp"), run_fixups(root, "src/ds4/x.dp.cpp")
            fixed = (root / "src/ds4/x.dp.cpp").read_text()
        self.assertEqual((first.returncode, again.stdout.count("0 file(s) changed")), (0, 1), first.stderr + again.stderr)
        self.assertEqual(fixed, self.TYPED.replace(
            "go(dpct::wrapper_register<typename dpct::nth_argument_type<\n"
            "                       decltype((sparse_attn_wmma_kernel<4, 8>, 4)), 3>::type>(\n"
            "                       sparse_attn_wmma_kernel_wrapper<4, 8>)\n"
            "                       .get(),\n"
            "                   4);", "go(sparse_attn_wmma_kernel_wrapper<4, 8>,\n"
            "                   4);").replace(
            "dpct::wrapper_register<typename dpct::nth_argument_type<\n"
            "                           decltype(pdl_launch), 0>::type>(\n"
            "                           mx_mv_kernel_wrapper<NC, true, false>)\n"
            "                           .get(),", "mx_mv_kernel_wrapper<NC, true, false>,").replace(
            "dpct::wrapper_register<typename dpct::nth_argument_type<\n"
            "            decltype(pdl_launch), 15>::type>(\n"
            "            gate_up_kernel_wrapper<T, NE, 1, false, kGuRW, EPI>)\n"
            "            .get(),", "gate_up_kernel_wrapper<T, NE, 1, false, kGuRW, EPI>,"))

    def test_in_a_macro_s_continued_lines_too(self):
        with scratch_sycl(self.IN_A_MACRO, twin_path="src/ds4/x.dp.cpp") as root:
            first, again = run_fixups(root, "src/ds4/x.dp.cpp"), run_fixups(root, "src/ds4/x.dp.cpp")
            fixed = (root / "src/ds4/x.dp.cpp").read_text()
        self.assertEqual((first.returncode, again.stdout.count("0 file(s) changed")), (0, 1), first.stderr + again.stderr)
        self.assertNotIn("nth_argument_type", fixed)
        self.assertIn("f16_rows_kernel_wrapper<T>,", fixed)
        self.assertEqual(fixed.count(chr(92) + chr(10)), 3)


class WrapperKernelNames(unittest.TestCase):
    """Pass 24: a wrapper template names its kernel with the template arguments of the call in its lambda, a type as
    it is and a scalar through the tool's dpct_kernel_scalar, so that no two instantiations answer to one name (the
    ahead-of-time compile refuses the second); a tag that lists them already is left; a call with an argument that is
    not a parameter of the wrapper stops the rules and names it."""
    PATH = "src/ds4/x.dp.cpp"
    KERNEL = "__dpct_inline__ void mx_mv_kernel(float *x) { (void) x; }\n"

    @staticmethod
    def wrapper(params: str, tag: str, call: str) -> str:
        return ("// Auto generated SYCL kernel wrapper used to migration kernel function pointer.\n"
                f"template <{params}> void mx_mv_kernel_wrapper(float *x) {{\n"
                "    sycl::queue queue = *dpct::kernel_launcher::_que;\n"
                "    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;\n"
                f"    queue.parallel_for<{tag}>(\n"
                "        nr, [=](sycl::nd_item<3> item_ct1) {\n"
                f"            {call};\n"
                "        });\n"
                "}\n"
                "void launch(float *x, sycl::queue &q) {\n"
                "    dpct::kernel_launcher::launch(mx_mv_kernel_wrapper<4, true, float>, 1, 1, 0, &q, x);\n"
                "}\n")

    def fixed(self, twin: str) -> tuple[subprocess.CompletedProcess[str], str]:
        with scratch_sycl(PlainFetchLaunch.HEAD + self.KERNEL + twin, twin_path=self.PATH) as root:
            first = run_fixups(root, self.PATH)
            text = (root / self.PATH).read_text()
            again = run_fixups(root, self.PATH)
            self.assertEqual(again.returncode, 0, again.stderr)
        return first, text

    def test_the_bare_tag_takes_the_calls_arguments(self):
        # ds4's 29 wrappers: `template <int NC, bool VEC, class TW> ... mx_mv_kernel<NC, VEC, TW>(x)` under one name
        first, fixed = self.fixed(self.wrapper("int NC, bool VEC, class TW = float", "dpct_kernel_name<class mx_mv_kernel_>",
                                               "mx_mv_kernel<NC, VEC, TW>(x)"))
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertIn("queue.parallel_for<dpct_kernel_name<class mx_mv_kernel_, dpct_kernel_scalar<NC>, "
                      "dpct_kernel_scalar<VEC>, TW>>(\n", fixed)
        self.assertNotIn("dpct_kernel_name<class mx_mv_kernel_>", fixed)

    def test_a_tag_that_lists_its_arguments_already_is_left(self):
        first, fixed = self.fixed(self.wrapper("int QT", "dpct_kernel_name<class index_score_kernel_fae51e, dpct_kernel_scalar<QT>>",
                                               "index_score_kernel<QT>(x)"))
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertIn("dpct_kernel_name<class index_score_kernel_fae51e, dpct_kernel_scalar<QT>>>(", fixed)

    def test_an_argument_that_is_no_parameter_of_the_wrapper_stops_the_rules(self):
        with scratch_sycl(PlainFetchLaunch.HEAD + self.KERNEL + self.wrapper("int NC", "dpct_kernel_name<class mx_mv_kernel_>",
                                                                            "mx_mv_kernel<NC, sizeof(int)>(x)"),
                          twin_path=self.PATH) as root:
            r = run_fixups(root, self.PATH)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("mx_mv_kernel_wrapper calls mx_mv_kernel with NC, sizeof(int)", r.stderr)


class MatrixAKernelsSubGroup(unittest.TestCase):
    """Pass 25: a kernel whose live code loads a joint matrix A operand is launched with a 16-thread sub-group (the
    card's backend compiler lowers such a load in no kernel built for the port's 32); a launch that names 16 already
    is left, and so is a kernel that loads one behind a branch the port never compiles; a kernel that also uses a
    sub-group collective, or whose launch names another size, stops the rules and names it."""
    PATH = "src/ds4/x.dp.cpp"
    LOAD = ("    dpct::experimental::matrix::joint_matrix<dpct::experimental::matrix::%s, 16, 16, 16, sycl::half,\n"
            "        dpct::experimental::matrix::%s> f;\n"
            "    sycl::ext::oneapi::experimental::matrix::joint_matrix_load(\n"
            "        sycl::ext::oneapi::this_work_item::get_sub_group(), f.get(),\n"
            "        sycl::address_space_cast<sycl::access::address_space::generic_space,\n"
            "                             sycl::access::decorated::no, const sycl::half>(x), 40);\n")
    KERNEL_A = "__dpct_inline__ void mx_set_tc_kernel(sycl::half *x) {\n" + (LOAD % ("a", "row_major")) + "}\n"
    KERNEL_B = "__dpct_inline__ void mx_mv_kernel(sycl::half *x) {\n" + (LOAD % ("b", "col_major")) + "}\n"
    ATTRIBUTE = "[[sycl::reqd_sub_group_size(16)]]"

    @staticmethod
    def wrapper(name: str, attribute: str = "") -> str:
        return ("// Auto generated SYCL kernel wrapper used to migration kernel function pointer.\n"
                f"void {name}_wrapper(sycl::half *x) {{\n"
                "    sycl::queue queue = *dpct::kernel_launcher::_que;\n"
                "    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;\n"
                f"    queue.parallel_for<dpct_kernel_name<class {name}_ab12cd>>(\n"
                f"        nr, [=](sycl::nd_item<3> item_ct1){attribute} {{\n"
                f"            {name}(x);\n"
                "        });\n"
                "}\n")

    def fixed(self, twin: str) -> tuple[subprocess.CompletedProcess[str], str, str]:
        with scratch_sycl(PlainFetchLaunch.HEAD + twin, twin_path=self.PATH) as root:
            first = run_fixups(root, self.PATH)
            text = (root / self.PATH).read_text()
            again = run_fixups(root, self.PATH)
            self.assertEqual(again.returncode, 0, again.stderr)
            twice = (root / self.PATH).read_text()
        return first, text, twice

    def stopped(self, twin: str) -> subprocess.CompletedProcess[str]:
        with scratch_sycl(PlainFetchLaunch.HEAD + twin, twin_path=self.PATH) as root:
            return run_fixups(root, self.PATH)

    def test_a_kernel_that_loads_an_a_operand_names_a_16_thread_sub_group(self):
        # ds4's two tensor-core kernels (set_tc_kernel's 207 instantiations and mx_set_tc_kernel's two): the device
        # compile of the port's build ends on them in the undefined reference pass 25 is written for
        first, fixed, twice = self.fixed(self.KERNEL_A + self.KERNEL_B + self.wrapper("mx_set_tc_kernel")
                                        + self.wrapper("mx_mv_kernel"))
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertEqual(fixed.count(self.ATTRIBUTE), 1)
        self.assertIn("item_ct1) " + self.ATTRIBUTE + " {\n            mx_set_tc_kernel(x);", fixed)
        self.assertIn("item_ct1) {\n            mx_mv_kernel(x);", fixed)
        self.assertEqual(twice, fixed)

    def test_a_bracket_quoted_in_a_comment_inside_the_launch_does_not_count(self):
        # maya's comments sit inside a launch: one quotes an opening bracket, which took the search for the body's end
        # past the end of a twin on 2026-11-30, before the pass read the launch through its comments blanked out
        twin = self.KERNEL_A + self.wrapper("mx_set_tc_kernel").replace(
            "            mx_set_tc_kernel(x);\n",
            "            // the warp's rows { 0 .. 15\n            mx_set_tc_kernel(x);\n")
        first, fixed, twice = self.fixed(twin)
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertIn("item_ct1) " + self.ATTRIBUTE + " {\n            // the warp's rows { 0 .. 15", fixed)
        self.assertEqual(twice, fixed)

    def test_a_launch_that_names_16_already_is_left(self):
        first, fixed, _ = self.fixed(self.KERNEL_A + self.wrapper("mx_set_tc_kernel", " " + self.ATTRIBUTE))
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertEqual(fixed.count(self.ATTRIBUTE), 1)

    def test_a_load_behind_a_branch_the_port_never_compiles_is_left(self):
        # GLM's tensor-core kernels: the tool put their matrix code behind compute capability 7.0, which the port
        # sets to 6.1, so they are built with empty bodies and their launches are none of this pass's business
        dead = ("__dpct_inline__ void dsa_score_tc_kernel(sycl::half *x) {\n"
                "#if defined(DPCT_COMPATIBILITY_TEMP) && DPCT_COMPATIBILITY_TEMP >= 700\n" + self.LOAD % ("a", "row_major")
                + "#endif\n}\n")
        first, fixed, _ = self.fixed(dead + self.wrapper("dsa_score_tc_kernel"))
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertNotIn("reqd_sub_group_size", fixed)

    def test_a_launch_that_names_32_threads_stops_the_rules(self):
        r = self.stopped(self.KERNEL_A + self.wrapper("mx_set_tc_kernel", " [[sycl::reqd_sub_group_size(32)]]"))
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("mx_set_tc_kernel loads a matrix A operand and its launch names another sub-group size", r.stderr)

    def test_a_kernel_that_also_uses_a_sub_group_collective_stops_the_rules(self):
        # written for 32-lane warps as the port's other kernels are: 16 lanes would change what the collective does
        both = ("__dpct_inline__ void gemm_kernel(sycl::half *x) {\n"
                "    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();\n"
                + self.LOAD % ("a", "row_major")
                + "    (void) sycl::shift_sub_group<int>(item_ct1.get_sub_group(), 1, 1);\n}\n")
        r = self.stopped(both + self.wrapper("gemm_kernel"))
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("gemm_kernel loads a matrix A operand and also uses shift_sub_group", r.stderr)


class LaneSumsInOrder(unittest.TestCase):
    """Pass 26: after every addition of a lane sum over the port's exchange but the last, the value goes through
    maya::gpuport::opaque(), so that the card's compiler lowers each exchange in the written order. The last addition is
    left, and so are the branches the port never compiles (maya's HIP, its strict switch)."""
    PATH = "src/ds4/x.dp.cpp"
    OPAQUE = ", v = maya::gpuport::opaque(v);"
    WARP_SUM = ("__dpct_inline__ float warp_sum(float v) {\n"
                "    v += maya_lane_xor<16>(v);\n"
                "    v += maya_lane_xor<8>(v);\n"
                "    v += maya_lane_xor<4>(v);\n"
                "    v += maya_lane_xor<2>(v);\n"
                "    v += maya_lane_xor<1>(v);\n"
                "    return v;\n}\n")
    LANES_SUM = ("template <int RW>\n__dpct_inline__ float lanes_sum(float v) {\n"
                 "#if defined(MAYA_USE_HIP) && defined(__gfx906__)\n"
                 "    v += hip_xor16(v);\n"
                 "#else\n"
                 "    if constexpr (RW <= 1) v += maya_lane_xor<16>(v);\n"
                 "    if constexpr (RW <= 2) v += maya_lane_xor<8>(v);\n"
                 "    if constexpr (RW <= 4) v += maya_lane_xor<4>(v);\n"
                 "    if constexpr (RW <= 8) v += maya_lane_xor<2>(v);\n"
                 "    if constexpr (RW <= 16) v += maya_lane_xor<1>(v);\n"
                 "#endif\n"
                 "    return v;\n}\n")

    def fixed(self, twin: str) -> tuple[subprocess.CompletedProcess[str], str, str]:
        with scratch_sycl(PlainFetchLaunch.HEAD + twin, twin_path=self.PATH) as root:
            first = run_fixups(root, self.PATH)
            text = (root / self.PATH).read_text()
            again = run_fixups(root, self.PATH)
            self.assertEqual(again.returncode, 0, again.stderr)
            return first, text, (root / self.PATH).read_text()

    def test_every_sum_but_its_last_addition_passes_through_the_opaque_copy(self):
        # ds4's lanes_sum<2>, a down row of the IQ experts: the card's compiler rewrote its tree of exchanges into a tree
        # of neighbours, and maya's CPU lane, which reproduces the written order, differed from the card (2026-11-30)
        first, fixed, twice = self.fixed(self.WARP_SUM + self.LANES_SUM)
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertEqual(fixed.count(self.OPAQUE + "\n"), 8)
        for distance in (16, 8, 4, 2):
            self.assertIn(f"    v += maya_lane_xor<{distance}>(v){self.OPAQUE}\n", fixed)
            self.assertIn(f"    if constexpr (RW <= {16 // distance}) v += maya_lane_xor<{distance}>(v){self.OPAQUE}\n", fixed)
        self.assertIn("    v += maya_lane_xor<1>(v);\n", fixed)
        self.assertIn("    if constexpr (RW <= 16) v += maya_lane_xor<1>(v);\n", fixed)
        self.assertEqual(twice, fixed)

    def test_an_exchange_in_a_branch_the_port_never_compiles_is_left(self):
        # the same line on both sides of a branch: only the side the port compiles is a sum the card lowers
        both = ("__dpct_inline__ float warp_sum(float v) {\n"
                "#if defined(MAYA_USE_HIP) && defined(__gfx906__)\n"
                "    v += maya_lane_xor<16>(v);\n"
                "#else\n"
                "    v += maya_lane_xor<16>(v);\n"
                "#endif\n"
                "    return v;\n}\n")
        first, fixed, twice = self.fixed(both)
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertEqual(fixed.count(self.OPAQUE), 1)
        self.assertIn("#if defined(MAYA_USE_HIP) && defined(__gfx906__)\n    v += maya_lane_xor<16>(v);\n#else\n"
                      "    v += maya_lane_xor<16>(v)" + self.OPAQUE + "\n#endif\n", fixed)
        self.assertEqual(twice, fixed)

    def test_the_helper_is_an_empty_assembly_on_an_integer_copy_of_the_value(self):
        # on the exchange's operand instead the sum is no sum of the row: neither tree's value in 1600 of 1600 groups
        header = (TOOLS.parent / "include/maya/sycl_math.hpp").read_text()
        self.assertIn("inline float opaque(float v) {\n"
                      "    int u = sycl::bit_cast<int>(v);\n"
                      "    asm volatile(\"\" : \"+r\"(u));\n"
                      "    return sycl::bit_cast<float>(u);\n"
                      "}\n", header)


class HostMemoryFreedByRuntime(unittest.TestCase):
    """Pass 27: a runtime allocation the migration frees with glibc's free is freed with sycl::free on the port's
    queue, with pass 14's void * in the same run. maya's host_allocs are the port's sycl::malloc_host memory: glibc's
    free on one ended the engine's every run with "free(): invalid size". Memory that is glibc's own is left."""
    PATH = "src/ds4/x.dp.cpp"
    DESTRUCTOR = ("Model::Impl::~Impl() try {\n"
                  "    for (auto& w : workers) w->stop();\n"
                  "    if (stage) std::free(stage);\n"
                  "    for (void *p : host_allocs) DPCT_CHECK_ERROR(free(p));\n"
                  "}\n")
    FREED = "    for (void *p : host_allocs) sycl::free((void *) p, dpct::get_in_order_queue());\n"

    def test_the_host_allocations_are_freed_by_the_runtime_and_glibc_s_own_is_left(self):
        # the first start of the engine on the real pack (2026-11-30): it said its error, and its destructor aborted
        with scratch_sycl(PlainFetchLaunch.HEAD + self.DESTRUCTOR, twin_path=self.PATH) as root:
            first = run_fixups(root, self.PATH)
            fixed = (root / self.PATH).read_text()
            again = run_fixups(root, self.PATH)
            self.assertEqual(again.returncode, 0, again.stderr)
            twice = (root / self.PATH).read_text()
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertEqual(fixed.count(self.FREED), 1)
        self.assertNotIn("free(p)", fixed.replace(self.FREED, ""))
        self.assertIn("    if (stage) std::free(stage);\n", fixed)
        self.assertEqual(twice, fixed)


class MultiRowQ6Door(unittest.TestCase):
    MV_NT = ("template <int NT>\n"
             "void mv_nt_launch(const MvJob *jobs, int n, bool typed, bool *done,\n"
             "                  dpct::queue_ptr s) {\n"
             "    constexpr int kTyped[] = {14, 8, 12, 13};\n"
             "    if (typed) {}\n"
             "}\n")

    def test_mv_nt_launch_asks_mv_q6_nt_and_is_idempotent(self):
        rules = []
        glm_fast = runpy.run_path(str(TOOLS / "fixups.d/src/kernels/cuda/glm_fast.dp.py"))
        glm_fast["apply"](rules.append, helpers["sub"], helpers["replaced"], helpers["calls"])
        mv_nt_rule = [r for r in rules if r.__code__.co_freevars and any(
            isinstance(c.cell_contents, str) and "mv_q6_nt" in c.cell_contents for c in (r.__closure__ or ()))][0]
        fixed = mv_nt_rule(self.MV_NT)
        self.assertEqual(mv_nt_rule(fixed), fixed)
        self.assertIn("maya::gpuport::mv_q6_nt(jobs, n, NT, done, s);", fixed)
        with self.assertRaises(SystemExit) as stopped:
            mv_nt_rule(self.MV_NT.replace("kTyped[] = {14, 8, 12, 13}", "kTyped[] = {14}"))
        self.assertIn("the rule is stale", str(stopped.exception))

    def test_bring_headers_includes_sycl_mv_q6_for_mv_q6_nt_alone(self):
        src = "#include <dpct/dpct.hpp>\nvoid f() { maya::gpuport::mv_q6_nt(j, n, 2, d, s); }\n"
        with scratch_sycl(src) as root:
            first = run_fixups(root, "src/x.cpp")
            fixed = (root / "src/x.cpp").read_text()
            again = run_fixups(root, "src/x.cpp")
            twice = (root / "src/x.cpp").read_text()
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertEqual(again.returncode, 0, again.stderr)
        self.assertIn('#include "maya/sycl_mv_q6.hpp"\n', fixed)
        self.assertEqual(twice, fixed)

    def test_pass21_sees_template_launched_kernel(self):
        src = (
            "#include <dpct/dpct.hpp>\n"
            "template <bool F16>\n"
            "void k_dev(unsigned *p) { *(volatile unsigned *)p = 1u; }\n"
            "template <bool F16>\n"
            "void k_wrap(sycl::queue q, unsigned *p) {\n"
            "    q.parallel_for(sycl::nd_range<3>({1,1,1},{1,1,1}),\n"
            "                   [=](sycl::nd_item<3>) { k_dev<F16>(p); });\n"
            "}\n"
        )
        with scratch_sycl(src, twin_path="src/x.dp.cpp") as root:
            first = run_fixups(root, "src/x.dp.cpp")
            fixed = (root / "src/x.dp.cpp").read_text()
            again = run_fixups(root, "src/x.dp.cpp")
            twice = (root / "src/x.dp.cpp").read_text()
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertEqual(again.returncode, 0, again.stderr)
        self.assertIn("maya::gpuport::dev_store(", fixed)
        self.assertEqual(twice, fixed)

    def test_ds4_graphs_takes_hip_noop_stubs(self):
        rules = []
        ds4_mod = runpy.run_path(str(TOOLS / "fixups.d/src/ds4/ds4_model.dp.py"))
        ds4_mod["apply"](rules.append, helpers["sub"], helpers["replaced"], helpers["calls"])
        src = (
            "struct Impl {\n"
            "    struct\n#pragma unroll\n        SeqState { int x; };\n"
            "    bool f() { return sycl::info::event::command_execution_status>()) ==\n"
            "                    1 && true; }\n"
            "    bool graphs_step = false;   // (MAYA_DS4_GRAPHS: this window is a decode step's - step() / verify() - not a prompt's)\n"
            "#if !defined(MAYA_USE_HIP)\n"
            "    void graphs_arm(bool) {}\n"
            "#else\n"
            "    bool graphs_on = false, graphs_armed = false;\n"
            "    void graphs_arm(bool) {}\n"
            "#endif\n"
            "};\n"
            "unsigned Model::graphs_windows() const {\n"
            "#if defined(MAYA_USE_HIP)\n"
            "    return 0;\n"
            "#else\n"
            "    return p_->graphs_launched;\n"
            "#endif\n"
            "}\n"
        )
        fixed = src
        for r in rules:
            fixed = r(fixed)
        twice = fixed
        for r in rules:
            twice = r(twice)
        self.assertIn("#if 0   // (the SYCL port: no CUDA graphs", fixed)
        self.assertIn("#if 1   // (the SYCL port: no CUDA graphs", fixed)
        self.assertEqual(twice, fixed)

    def test_ds4_glmf_hook_passes_const_void_pointer(self):
        rules = []
        dk_mod = runpy.run_path(str(TOOLS / "fixups.d/src/ds4/ds4_kernels.dp.py"))
        dk_mod["apply"](rules.append, helpers["sub"], helpers["replaced"], helpers["calls"])
        src = (
            "from_host ? ld_fresh(src) : *src;\n"
            "from_host ? ld_fresh_byte(src) : *src;\n"
            "void glmf_hook(const void *kernel, dpct::dim3 grid, dpct::dim3 block,\n"
            "               size_t smem, dpct::queue_ptr s, const void *arg, int bytes) {\n"
            "    void (*k)() = nullptr;\n"
            "    std::memcpy(&k, &kernel, sizeof k);\n"
            "    void* vp[1] = {const_cast<void*>(arg)};\n"
            "    const unsigned short sz[1] = {(unsigned short) bytes};\n"
            "    if (!graphs::note(k, grid, block, smem, 1, sz, vp))\n"
            "        (void)DPCT_CHECK_ERROR(dpct::kernel_launcher::launch(\n"
            "            k, grid, block, (void **)vp, smem, s));\n"
            "}\n"
        )
        fixed = src
        for r in rules:
            fixed = r(fixed)
        twice = fixed
        for r in rules:
            twice = r(twice)
        self.assertIn("kernel, grid, block, (void **)vp, smem, s));", fixed)
        self.assertNotIn("            k, grid, block, (void **)vp, smem, s));", fixed)
        self.assertEqual(twice, fixed)


if __name__ == "__main__":
    unittest.main()
