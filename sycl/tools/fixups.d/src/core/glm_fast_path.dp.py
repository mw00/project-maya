import re

WAKE = re.compile(
    r"    // the link is timed with the GPU awake \(see glm_link_wake\): 400 ms for the clocks and the link to ramp up, then\n"
    r"    // 1\.1 s of the kernel left for both measurements below\n"
    r"    dpct::queue_ptr wake = &dpct::get_in_order_queue\(\);\n"
    r"(    /\* DPCT1025: The SYCL queue is created ignoring the flag and priority options\. \*/\n)?"
    r"    if \(DPCT_CHECK_ERROR\(\n            wake = dpct::get_current_device\(\)\.create_queue\(true\)\) == 0\) \{\n"
    r".*?"
    r"        std::this_thread::sleep_for\(std::chrono::milliseconds\(400\)\);\n"
    r"    \}\n", re.S)
WOKE = (
    "    // the link is timed with the GPU awake (maya::gpuport::busy_for, on a thread: compute kernels for the 1.5 s\n"
    "    // its kernel spun): 400 ms for the clocks and the link to ramp up, then 1.1 s of it left for both measurements\n"
    "    // below\n"
    "    dpct::queue_ptr wake = &dpct::get_in_order_queue();\n"
    "    std::jthread wake_thread;\n"
    "\\1"
    "    if (DPCT_CHECK_ERROR(wake = dpct::get_current_device().create_queue(true)) == 0) {\n"
    "        wake_thread = std::jthread([wake] {\n"
    "            maya::gpuport::busy_for(*wake, std::chrono::nanoseconds(1500ull * 1000000ull));\n"
    "        });\n"
    "        std::this_thread::sleep_for(std::chrono::milliseconds(400));\n"
    "    }\n")
SPUN = re.compile(r"// Keeps the GPU out of its idle P-state for ns nanoseconds\..*?"
                  r"__dpct_inline__ static void glm_link_wake\(unsigned long long ns\) \{.*?\n\}\n\n", re.S)


def woke(s):
    if "maya::gpuport::busy_for(*wake" in s:
        return s
    s, n = WAKE.subn(WOKE, s, count=1)
    if n != 1:
        raise SystemExit("fixups: the link's wake-up no longer opens as it did (tools/fixups.d/src/core/glm_fast_path.dp.py)")
    return s


def no_device_spin(s):
    if "glm_link_wake(unsigned long long ns) {" not in s:
        return s
    return SPUN.sub("", s, count=1)


def apply(edit, sub, replaced, calls):
    # The NUMA-bound RAM arena is mapped and bound to its nodes, and on CUDA made device-accessible by registering it.
    # This backend has no such registration (maya::gpuport::can_register_host_memory), so the function answers nullptr
    # at the question it put to the driver, and its callers take the runtime's host memory.
    edit(replaced(
        "    int dev = 0, ok = 0;\n"
        "    dev = dpct::get_current_device_id();\n"
        "    if (cudaDeviceGetAttribute(\n"
        "            &ok, cudaDevAttrCanUseHostPointerForRegisteredMem, dev) != 0 ||\n"
        "        !ok) {\n",
        "    int dev = 0;\n"
        "    dev = dpct::get_current_device_id();\n"
        "    if (!maya::gpuport::can_register_host_memory()) {\n"))
    # The link is timed with the GPU awake: maya's kernel spun one thread on the device clock for 1.5 s. This backend
    # has no device clock to spin on, and a spin that long is what makes the xe driver reset the GT: the GPU is kept
    # busy with compute from a thread instead (maya::gpuport::busy_for), and the device function with its assembly
    # goes. The thread is joined before the queue it submitted to is waited for and destroyed.
    edit(woke)
    edit(no_device_spin)
    edit(replaced("    if (wake != &dpct::get_in_order_queue()) {\n        wake->wait();\n",
                  "    if (wake_thread.joinable()) wake_thread.join();\n"
                  "    if (wake != &dpct::get_in_order_queue()) {\n        wake->wait();\n"))
