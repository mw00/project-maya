// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Project Maya - qwen4moe
//
// Run the real CLI through model loading, auto-selection and serve_options construction. Only the GPU factory
// (delegated to the CPU backend) and the protocol session boundary are replaced: no GPU runtime is linked.
#define main q4_vision_device_main
#define serve_session q4_vision_device_session
#include "../../../src/qwen4moe/q4_main.cpp"
#undef serve_session
#undef main
#include "../q4t_verity.h"

namespace {
std::vector<int> selected;
int backend_calls = 0, session_calls = 0, failures = 0;
int expected_device = 0;
bool expected_gpu = false;
uint64_t expected_keep_free = 512ull << 20;
bool encoding = false;
int encode_calls = 0;
bool helper_launch_expected = false;
int helper_calls = 0;
q4::gpu_backend_options helper_options;

void check(bool ok, const char * why) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", why);
        ++failures;
    }
}

bool unused_runner(const q4::vision_gpu_model &, const q4::vision_gpu_job & job, int device, std::string & err,
                   q4::vision_gpu_report &) {
    check(encoding, "startup must not encode or allocate a vision arena");
    ++encode_calls;
    check(device == expected_device, "standalone vision must preserve selected device order");
    check(job.keep_free == expected_keep_free, "standalone vision must use the selected device reserve");
    err = "CPU-only test runner: exercise real CPU fallback";
    return false;
}
}  // namespace

namespace q4 {
std::vector<q4_dev_info> probe_gpu_devices() {
    std::vector<q4_dev_info> devs(2);
    for (int i = 0; i < 2; ++i) {
        devs[i].index = i;
        devs[i].backend = "cuda";
        devs[i].cc = 70;
        devs[i].mem_free = devs[i].mem_total = (i == 0 ? 2ull : 24ull) << 30;
    }
    return devs;
}

std::unique_ptr<backend> make_gpu_backend(const model & m, const gpu_backend_options & opt) {
    ++backend_calls;
    selected = opt.devices;
    cpu_backend_options c;
    c.n_threads = 1;
    c.n_ctx = opt.n_ctx;
    c.n_seq_max = opt.n_seq_max;
    c.mtp = opt.mtp;
    return make_cpu_backend(m, c);
}

// This harness replaces the GPU process boundary as well as the GPU factory.
// A helper must never be launched by ordinary vision startup.
void run_gpu_rhelper_serve(const model &, const gpu_backend_options & opt, const std::string &) {
    ::check(helper_launch_expected, "ordinary vision startup must not enter the helper role");
    ++helper_calls;
    helper_options = opt;
}

void register_vision_gpu() { set_vision_gpu(unused_runner); }

struct q4_vision_device_session::impl {};
q4_vision_device_session::q4_vision_device_session(backend &, const serve_options & opt, std::istream &,
                                                 std::ostream &, std::ostream &) {
    ++session_calls;
    ::check(opt.vision_proj != nullptr, "projector must load before the vision handoff");
    ::check(opt.vision_device == expected_device, "vision must use the first effective text device, not CLI default 0");
    ::check(opt.vision_gpu == expected_gpu, "backend/repeatable/default guards must remain effective");
    ::check(opt.vision_keep_free == expected_keep_free, "vision reserve must follow the first effective device in engine order");
}
q4_vision_device_session::~q4_vision_device_session() = default;
int q4_vision_device_session::run() { return 0; }
}  // namespace q4

int main() {
    const std::string model = "bench/qwen4moe/q4tiny-full.gguf";
    const std::string proj = "tests/qwen4moe/vision/mmproj-q4vis-tiny-f32.gguf";
    if (!std::filesystem::exists(model) || !std::filesystem::exists(proj)) {
        std::puts("SKIP: generate the tiny text/vision fixtures");
        return 77;
    }
    // Same real selection contract as test_tiers: a small display card at physical index 0 is excluded.
    check(q4_auto_select_devices(q4::probe_gpu_devices(), 20ull << 30, 512ull << 20) == std::vector<int>{1},
          "20 GiB demand on a 2+24 GiB rig must select {1}");
#if defined(Q4_WITH_CUDA)
    const std::string gpu = "cuda";
#elif defined(Q4_WITH_HIP)
    const std::string gpu = "hip";
#elif defined(Q4_WITH_SYCL)
    const std::string gpu = "sycl";
#else
    const std::string gpu = "metal";
#endif
    const bool supports_vision = gpu == "cuda" || gpu == "hip";
    // Register a runner even for the unsupported builds: the CLI, not a missing pointer, must guard them.
    q4::set_vision_gpu(unused_runner);
    auto run_case = [&](const char * name, const std::string & backend, std::vector<std::string> flags,
                        std::vector<int> devices, int vision_device, bool vision_gpu) {
        selected.clear();
        backend_calls = session_calls = 0;
        expected_device = vision_device;
        expected_gpu = vision_gpu;
        std::vector<std::string> args = {"vision-device-test", "--model", model, "--mmproj", proj,
            "--serve", "--drafting", "off", "--ignore-cal", "--max-context", "32", "--cpu-threads", "1",
            "--backend", backend};
        args.insert(args.end(), flags.begin(), flags.end());
        std::vector<char *> argv;
        for (auto & arg : args) argv.push_back(&arg[0]);
        argv.push_back(nullptr);
        check(::run((int) args.size(), argv.data()) == 0, "CLI startup failed");  // bypass main's Windows OS argv rewrite
        check(session_calls == 1, "CLI must reach the serving handoff exactly once");
        check(backend_calls == (backend == "cpu" ? 0 : 1), "no extra GPU backend may be opened for vision");
        check(selected == devices, "effective text selection must preserve the backend contract");
        std::printf("vision device: %s (%s)\n", name, gpu.c_str());
    };
    run_case("automatic selection excludes display 0", gpu, {"--vision-gpu", "on"}, {1}, 1, supports_vision);
    run_case("explicit device order", gpu, {"--vision-gpu", "on", "--gpus", "1,0"}, {1,0}, 1, supports_vision);
    run_case("explicit display device", gpu, {"--vision-gpu", "on", "--gpus", "0"}, {0}, 0, supports_vision);
    run_case("all-device layer split", gpu, {"--vision-gpu", "on", "--layer-split", "auto"}, {}, 0, supports_vision);
    run_case("off by default", gpu, {}, {1}, 1, false);
    run_case("repeatable", gpu, {"--vision-gpu", "on", "--repeatable"}, {1}, 1, false);
    run_case("CPU guard", "cpu", {"--vision-gpu", "on"}, {}, 0, false);
    expected_keep_free = 8ull << 30;
    run_case("8,0 reordered devices", gpu,
             {"--vision-gpu", "on", "--gpus", "1,0", "--reserve-gb", "8,0"}, {1,0}, 1, supports_vision);
    run_case("8,0 natural devices", gpu,
             {"--vision-gpu", "on", "--gpus", "0,1", "--reserve-gb", "8,0"}, {0,1}, 0, supports_vision);
    expected_keep_free = 0;
    run_case("0,8 reordered devices", gpu,
             {"--vision-gpu", "on", "--gpus", "1,0", "--reserve-gb", "0,8"}, {1,0}, 1, supports_vision);
    expected_keep_free = 2ull << 30;
    run_case("scalar automatic device", gpu,
             {"--vision-gpu", "on", "--reserve-gb", "2"}, {1}, 1, supports_vision);
    // The existing serving-only override still takes priority over an explicit zero list entry.
#if defined(_WIN32)
    _putenv_s("MAYA_Q4_VISION_KEEP_FREE_MIB", "2048");
#else
    setenv("MAYA_Q4_VISION_KEEP_FREE_MIB", "2048", 1);
#endif
    run_case("transient override", gpu,
             {"--vision-gpu", "on", "--gpus", "1,0", "--reserve-gb", "0,8"}, {1,0}, 1, supports_vision);
#if defined(_WIN32)
    _putenv_s("MAYA_Q4_VISION_KEEP_FREE_MIB", "");
#else
    unsetenv("MAYA_Q4_VISION_KEEP_FREE_MIB");
#endif
    expected_keep_free = 512ull << 20;
    if (supports_vision) {
        encoding = true;
        auto encode_case = [&](const char * devices, const char * reserve, int device, uint64_t keep_free) {
            expected_device = device;
            expected_keep_free = keep_free;
            encode_calls = 0;
            const auto dump = std::filesystem::temp_directory_path() / ("q4-vision-reserve-" + gpu + ".bin");
            std::vector<std::string> args = {"vision-device-test", "--mmproj", proj,
                "--encode-image", "tests/qwen4moe/vision/square.rgb", "--size", "64x64",
                "--dump-image", dump.string(), "--cpu-threads", "1",
                "--vision-gpu", "on", "--backend", gpu, "--gpus", devices, "--reserve-gb", reserve};
            std::vector<char *> argv;
            for (auto & arg : args) argv.push_back(&arg[0]);
            argv.push_back(nullptr);
            check(::run((int) args.size(), argv.data()) == 0, "standalone CLI encode failed");
            check(encode_calls > 0, "standalone must reach the registered runner");
            std::filesystem::remove(dump);
        };
        encode_case("1,0", "8,0", 1, 8ull << 30);
        encode_case("0,1", "8,0", 0, 8ull << 30);
        encode_case("1,0", "0,8", 1, 0);
        encode_case("1", "2", 1, 2ull << 30);
        encode_case("1", "0", 1, 512ull << 20);
        encoding = false;
    }
    std::printf("vision device selection: %d failures\n", failures);
#if defined(Q4T_HAS_VERITY)
    if (q4t::verity_enabled()) {
        q4t::verity_fixture fixture(model);
        setenv("MAYA_Q4_RHELPER_VERITY", "1", 1);
        setenv("MAYA_Q4_GPU_EXPERTS_RAM", "0", 1);
        helper_launch_expected = true;
        for (const std::string reserve : {"3", "8,0", "0,8"}) {
            helper_calls = 0;
            std::vector<std::string> args = {"helper-reserve-cli-test", "--model", fixture.path,
                "--rhelper-serve", "cli-reserve-test", "--repeatable", "--drafting", "off",
                "--parallel", "1", "--ignore-cal", "--backend", gpu, "--gpus", "1",
                "--reserve-gb", reserve};
            std::vector<char *> argv;
            for (auto & arg : args) argv.push_back(&arg[0]);
            argv.push_back(nullptr);
            check(::run((int)args.size(), argv.data()) == 0, "helper CLI startup failed");
            check(helper_calls == 1, "helper CLI must reach helper boundary exactly once");
            check(helper_options.devices == std::vector<int>{1}, "helper CLI lost explicit singleton 1");
            check(helper_options.vram_reserve == (reserve == "3" ? 3ull << 30 : 512ull << 20),
                  "helper CLI changed scalar reserve semantics");
            const std::vector<uint64_t> expected = reserve == "3" ? std::vector<uint64_t>{} :
                reserve == "8,0" ? std::vector<uint64_t>{8ull << 30, 0} : std::vector<uint64_t>{0, 8ull << 30};
            check(helper_options.vram_reserve_each == expected, "helper CLI dropped or reordered reserve list");
        }
        helper_launch_expected = false;
        unsetenv("MAYA_Q4_RHELPER_VERITY");
        unsetenv("MAYA_Q4_GPU_EXPERTS_RAM");
    }
#endif
    return failures ? 1 : 0;
}
