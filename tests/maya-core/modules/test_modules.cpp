// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
#include "modules.h"

#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace {
namespace fs = std::filesystem;
using namespace maya::loader;

void check(bool ok, const char *what) {
    if (!ok) throw std::runtime_error(what);
}

template<class F>
void refuses(const std::string &why, F action) {
    try {
        action();
    } catch (const std::runtime_error &e) {
        if (std::string(e.what()).find(why) == std::string::npos) throw;
        return;
    }
    throw std::runtime_error("expected refusal: " + why);
}

#ifdef _WIN32
const char *library = "maya-model-sample.dll";
bool loaded(const fs::path &path) {
    return GetModuleHandleW(path.c_str()) != nullptr;
}
#else
const char *library = "maya-model-sample.so";
bool loaded(const fs::path &path) {
    auto *handle = dlopen(path.c_str(), RTLD_NOLOAD | RTLD_NOW);
    if (!handle) return false;
    dlclose(handle);
    return true;
}
#endif

constexpr char minimal[] = R"({
  "schema":1, "id":"sample", "display_name":"Sample", "module_abi":{"major":1,"minor":0},
  "formats":["gguf"], "gguf_architecture":["sample-net"]
})";

maya_module_v1 supplied;
const maya_module_v1 *entry(uint32_t major) {
    return major == MAYA_MODULE_ABI_MAJOR ? &supplied : nullptr;
}

void boundaries(const Module &real) {
    Registry registry;
    registry.builtin(minimal, entry);
    supplied = *real;
    supplied.struct_size = MAYA_MODULE_REQUIRED_SIZE;
    supplied.info = [](maya_arch *, maya_kv_sink *) { return 1; };
    check(!registry.open("sample")->info, "read beyond old prefix");
    supplied.struct_size--;
    refuses("short module table", [&] { registry.open("sample"); });
    supplied.struct_size = sizeof supplied + 8;
    check(registry.open("sample")->info != nullptr, "oversized table refused");
    supplied.abi_minor++;
    refuses("needs ABI 1.1", [&] { registry.open("sample"); });
    supplied = *real;
    supplied.id = "different";
    refuses("identity mismatch", [&] { registry.open("sample"); });
    supplied.id = "sample";
    supplied.forward = nullptr;
    refuses("incomplete", [&] { registry.open("sample"); });
    registry.builtin(minimal, entry);
    refuses("duplicate module id", [&] { registry.open("sample"); });
    supplied = {};
}

void scores(Registry &registry, const Module &real, const maya_file_view &view) {
    std::string other = minimal;
    other.replace(other.find("\"sample\""), 8, "\"runner-up\"");
    Registry candidates = registry;
    candidates.builtin(other, entry);
    supplied = *real;
    supplied.id = "runner-up";
    supplied.probe = [](const maya_file_view *, maya_probe_result *result) {
        result->score = 2;
        return 0;
    };
    check(std::string(candidates.select(view)->id) == "sample", "wrong probe ranking");
    supplied.probe = real->probe;
    refuses("ambiguous", [&] { candidates.select(view); });
    supplied = {};
}

void exercise(Registry &registry, const fs::path &path, bool monolith) {
    check(!loaded(path), "loaded before lookup");
    const auto &manifest = registry.manifest("sample");
    check(manifest.display_name == "Test module", "wrong display name");
    const auto *caps = manifest.fields.get("capabilities");
    check(caps && caps->get("vision") && !caps->get("vision")->b, "metadata lost");
    refuses("needs ABI 2.0", [&] { registry.open("obsolete"); });
    refuses("not installed", [&] { registry.open("unknown"); });

    maya_file_view view{sizeof view, "gguf", "sample-net", nullptr, nullptr};
    refuses("no module for sample-net", [&] { registry.select(view); });
    check(!loaded(path), "manifest scan executed a module");
    view.metadata = [](const void *, const char *key) -> const char * {
        return std::strcmp(key, "flavour") == 0 ? "tiny" : nullptr;
    };
    auto module = registry.select(view);
    check(loaded(path) != monolith, "unexpected shared library state");
    check(std::string(module->module_version) == "1.0", "wrong version");
    check(std::strlen(module->build_info) > 0, "missing build info");
    check(!module->blobs && !module->drafter && !module->vision, "unexpected hook");
    boundaries(module);
    scores(registry, module, view);

    refuses("sample expects no files", [&] {
        create(module, nullptr, reinterpret_cast<const maya_model_files *>(&view));
    });
    auto instance = create(module, nullptr, nullptr);
    auto *a = instance.get();
    maya_ops_v1 ops{};
    ops.abi_major = MAYA_OPS_ABI_MAJOR;
    ops.abi_minor = MAYA_OPS_ABI_MINOR;
    ops.struct_size = sizeof ops;
    check(module->geometry(a, nullptr) == 0, "geometry failed");
    check(module->forward(a, nullptr, &ops) != 0, "forward allowed before bind");
    check(module->bind(a, nullptr) == 0 && module->state(a, nullptr) == 0, "setup failed");
    check(module->forward(a, nullptr, &ops) == 0, "forward failed");
    ops.abi_major++;
    check(module->forward(a, nullptr, &ops) != 0, "wrong operations ABI accepted");
    module.reset();
    check(loaded(path) != monolith, "instance lost library");
    instance.reset();
    check(!loaded(path), "library still mapped after last instance");
    view.format = "fitq";
    view.architecture = "sample_net";
    check(registry.select(view) != nullptr, "model type or reload failed");
}

struct Scratch {
    fs::path root;
    explicit Scratch(const fs::path &parent) {
        fs::create_directories(parent);
        root = parent / ("module-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        check(fs::create_directory(root), "cannot create test directory");
    }
    ~Scratch() { std::error_code ec; fs::remove_all(root, ec); }
};

void packages(const fs::path &stage, bool monolith) {
    Scratch temp(stage.parent_path());
    auto folder = temp.root / "modules" / "sample" / "1";
    fs::create_directories(folder);
    const auto file = folder / "manifest.json";
    const auto binary = folder / library;
    const Paths paths{temp.root, {}, {}};
    std::string wrong = minimal;
    wrong.replace(wrong.find("\"minor\":0"), 9, "\"minor\":1");
    std::ofstream(file) << wrong;
    Registry mismatch;
    mismatch.scan(paths);
    refuses("needs ABI 1.1", [&] { mismatch.open("sample"); });
    std::ofstream(file) << minimal;
    Registry registry;
    registry.scan(paths);
    check(registry.manifest("sample").major == 1, "cannot read manifest alone");
    refuses("missing module file", [&] { registry.open("sample"); });
    std::ofstream(binary) << "broken";
    refuses("cannot load", [&] { registry.open("sample"); });
    if (!monolith) {
        fs::copy_file(stage / "sample" / library, binary, fs::copy_options::overwrite_existing);
        check(registry.open("sample") != nullptr, "installed module failed to load");
        check(!loaded(binary), "installed library still loaded");
    }
    fs::create_directory(folder.parent_path() / "2");
    const auto second = folder.parent_path() / "2" / "manifest.json";
    fs::copy_file(file, second);
    Registry duplicates;
    duplicates.scan(paths);
    refuses("duplicate module id", [&] { duplicates.open("sample"); });
    std::ofstream(second) << "{";
    Registry recovered;
    recovered.scan(paths);
    check(!recovered.warnings().empty() && recovered.manifest("sample").major == 1, "damaged manifest not isolated");
    refuses("absolute", [&] { recovered.scan({"relative", {}, {}}); });
    refuses("invalid module id", [] {
        Manifest::parse(R"({"schema":1,"id":"../escape"})");
    });
}
} // namespace

int run_model_modules(int argc, char **) {
    try {
        check(argc == 1, "model_modules takes no arguments");
        const bool monolith = std::string(Q4_TEST_MONOLITH) == "ON";
        const fs::path stage = fs::u8path(Q4_STAGE_MODELS);
        auto registry = discover(monolith ? Paths{} : Paths{{}, fs::u8path(Q4_FIXTURE_MODELS), stage});
        exercise(registry, stage / "sample" / library, monolith);
        packages(stage, monolith);
        std::cout << "Module checks passed (" << (monolith ? "built in" : "shared") << ")\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
