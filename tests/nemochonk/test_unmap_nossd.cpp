// Project Maya - nemochonk
//
// Unit tests for releasing GGUF file mappings when 0 experts are on the SSD tier (issue #1883).
#include "nc_backend.h"
#include "nc_cuda.h"
#include "nc_gguf.h"
#include "nc_model.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char * name, const std::string & detail = "") {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::cerr << "FAIL: " << name << (detail.empty() ? "" : (" (" + detail + ")")) << "\n";
    }
}

void set_env_var(const char * key, const char * val) {
#ifdef _WIN32
    _putenv_s(key, val ? val : "");
#else
    if (val) {
        ::setenv(key, val, 1);
    } else {
        ::unsetenv(key);
    }
#endif
}

struct BufWriter {
    std::vector<uint8_t> b;
    template <typename T>
    void pod(T v) {
        const uint8_t * p = reinterpret_cast<const uint8_t *>(&v);
        b.insert(b.end(), p, p + sizeof(T));
    }
    void str(const std::string & s) {
        pod<uint64_t>((uint64_t) s.size());
        b.insert(b.end(), s.begin(), s.end());
    }
    void kv_str(const std::string & k, const std::string & v) {
        str(k);
        pod<uint32_t>(8u);  // gv::str
        str(v);
    }
    void kv_str_arr(const std::string & k, const std::vector<std::string> & v) {
        str(k);
        pod<uint32_t>(9u);  // gv::arr
        pod<uint32_t>(8u);  // gv::str
        pod<uint64_t>((uint64_t) v.size());
        for (const auto & s : v) { str(s); }
    }
    void align(size_t a) {
        while (b.size() % a != 0) { b.push_back(0); }
    }
};

std::filesystem::path write_tiny_gguf(const std::filesystem::path & dir) {
    BufWriter w;
    w.pod<uint32_t>(0x46554747u);  // "GGUF"
    w.pod<uint32_t>(3u);           // version 3
    w.pod<uint64_t>(1u);           // 1 tensor
    w.pod<uint64_t>(2u);           // 2 KVs

    w.kv_str("general.name", "unmap-unit-test");
    w.kv_str_arr("tokenizer.ggml.tokens", {"<unk>", "hello", "world"});

    // Tensor "w": f32 [4, 2]
    w.str("w");
    w.pod<uint32_t>(2u);   // n_dims
    w.pod<int64_t>(4);     // ne[0]
    w.pod<int64_t>(2);     // ne[1]
    w.pod<uint32_t>(0u);   // T_F32
    w.pod<uint64_t>(0u);   // offset

    w.align(32);
    for (int i = 0; i < 8; ++i) {
        w.pod<float>((float) (i + 1) * 0.5f);
    }

    const auto p = dir / "tiny_unmap.gguf";
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char *>(w.b.data()), (std::streamsize) w.b.size());
    out.close();
    return p;
}

void test_gguf_unmap_basic() {
    const auto tmp = std::filesystem::temp_directory_path() / "nc_test_unmap_nossd";
    std::error_code ec;
    std::filesystem::create_directories(tmp, ec);
    const auto path = write_tiny_gguf(tmp);

    auto f = nc::gguf_model_file::open(path.string());
    check(f->is_mapped(), "gguf initially mapped");
    check(f->mapped_part_count() == 1, "gguf mapped_part_count == 1");
    check(f->part_data(0) != nullptr, "gguf part_data(0) non-null");
    check(f->part_size(0) > 0, "gguf part_size(0) > 0");

    const nc::gguf_tensor * t = f->tensor("w");
    check(t != nullptr && t->data != nullptr, "tensor w mapped");
    const std::vector<float> vals = nc::tensor_f32(*t);
    check(vals.size() == 8 && std::fabs(vals[0] - 0.5f) < 1e-6f && std::fabs(vals[7] - 4.0f) < 1e-6f,
          "tensor_f32 reads values before unmap");
    const nc::wmat wm = nc::wmat_of(*t);
    check(wm.data != nullptr && wm.n_in == 4 && wm.n_out == 2, "wmat_of works before unmap");

    // Release file mappings
    f->unmap_files();
    check(!f->is_mapped(), "gguf not mapped after unmap_files");
    check(f->mapped_part_count() == 0, "gguf mapped_part_count == 0 after unmap");
    check(f->part_data(0) == nullptr, "gguf part_data(0) null after unmap");
    check(f->part_size(0) == 0, "gguf part_size(0) == 0 after unmap");
    check(t->data == nullptr, "tensor w data pointer nulled after unmap");

    // Idempotent second call
    f->unmap_files();
    check(!f->is_mapped(), "unmap_files is idempotent");

    // Metadata and file accounting remain intact after unmap
    std::string gname;
    check(f->get("general.name", gname) && gname == "unmap-unit-test", "KV string readable after unmap");
    std::vector<std::string> toks;
    check(f->get_arr("tokenizer.ggml.tokens", toks) && toks.size() == 3 && toks[1] == "hello",
          "KV string array readable after unmap");
    check(f->n_parts() == 1 && f->file_bytes() > 0 && f->data_bytes() == 32,
          "part count and byte stats preserved after unmap");

    // Re-reading tensor data throws cleanly instead of dereferencing null/unmapped memory
    bool threw_f32 = false;
    try { (void) nc::tensor_f32(*t); } catch (const nc::error &) { threw_f32 = true; }
    check(threw_f32, "tensor_f32 throws nc::error after unmap");

    bool threw_wmat = false;
    try { (void) nc::wmat_of(*t); } catch (const nc::error &) { threw_wmat = true; }
    check(threw_wmat, "wmat_of throws nc::error after unmap");

    // File handles are closed (on Windows, remove() fails if file or view handle is still open)
    const bool removed = std::filesystem::remove(path, ec);
    check(removed && !ec, "unmapped GGUF file can be removed while gguf_model_file is still alive");

    f.reset();
    std::filesystem::remove_all(tmp, ec);
}

void test_model_backends(const std::string & model_path) {
    auto m = nc::model::load(model_path);
    check(m->has_file_mappings(), "model initially has file mappings");

    // CPU backend always reads mapped tensor bytes directly
    nc::cpu_backend_options copt;
    copt.n_threads = 2;
    copt.n_ctx     = 64;
    copt.n_seq_max = 1;
    copt.kv        = "f32";
    auto cpu_be = nc::make_cpu_backend(*m, copt);
    check(cpu_be->needs_file_mappings(), "cpu backend reports needs_file_mappings == true");

    const std::vector<int32_t> prompt = {1, 2, 3};
    std::vector<float> cpu_logits;
    {
        const int32_t seq = cpu_be->seq_new();
        nc::seq_input in;
        in.n      = (int64_t) prompt.size();
        in.tokens = prompt.data();
        nc::append_options ao;
        ao.logits     = nc::logits_mode::last;
        ao.logits_out = &cpu_logits;
        cpu_be->append(seq, in, ao);
        cpu_be->seq_free(seq);
    }
    cpu_be.reset();

#if defined(NC_WITH_CUDA) || defined(NC_WITH_HIP) || defined(NC_WITH_SYCL)
    auto run_gpu_once = [&](nc::backend & be, std::vector<float> & out_logits) {
        const int32_t seq = be.seq_new();
        nc::seq_input in;
        in.n      = (int64_t) prompt.size();
        in.tokens = prompt.data();
        nc::append_options ao;
        ao.logits     = nc::logits_mode::last;
        ao.logits_out = &out_logits;
        be.append(seq, in, ao);
        // Also run one decode step after unmap
        int32_t best = 0;
        for (size_t i = 1; i < out_logits.size(); ++i) {
            if (out_logits[i] > out_logits[(size_t) best]) { best = (int32_t) i; }
        }
        std::vector<float> dec_logits;
        nc::seq_input one;
        one.n      = 1;
        one.tokens = &best;
        ao.logits_out = &dec_logits;
        be.append(seq, one, ao);
        be.seq_free(seq);
        bool finite = !dec_logits.empty();
        for (float x : dec_logits) {
            if (!std::isfinite(x)) { finite = false; break; }
        }
        check(finite, "gpu decode logits finite after mapping check");
    };

    // Case A: 0 SSD experts -> mapping released, inference succeeds with finite matching logits
    set_env_var("MAYA_NC_KEEP_MMAP", nullptr);
    set_env_var("MAYA_NC_GPU_EXPERTS_VRAM", nullptr);
    set_env_var("MAYA_NC_GPU_EXPERTS_RAM", nullptr);
    {
        nc::cuda_backend_options gopt;
        gopt.devices   = {0};
        gopt.n_ctx     = 64;
        gopt.n_seq_max = 1;
        gopt.kv        = "f32";
        auto gpu_be = nc::make_cuda_backend(*m, gopt);
        const auto bi = gpu_be->info();
        const bool is_uma_direct = bi.description.find("UMA direct-read") != std::string::npos;
        const bool zero_ssd = (bi.experts_vram + bi.experts_ram >= bi.experts_total);
        if (zero_ssd && !is_uma_direct) {
            check(!gpu_be->needs_file_mappings(), "gpu 0-SSD reports needs_file_mappings == false");
            m->release_file_mappings();
            check(!m->has_file_mappings(), "model mappings released when 0 SSD experts");
            std::vector<float> gpu_logits;
            run_gpu_once(*gpu_be, gpu_logits);
            float max_diff = 0.0f;
            for (size_t i = 0; i < std::min(cpu_logits.size(), gpu_logits.size()); ++i) {
                max_diff = std::max(max_diff, std::fabs(cpu_logits[i] - gpu_logits[i]));
            }
            check(max_diff < 5e-2f, "gpu 0-SSD unmapped logits match cpu ref",
                  "max_diff=" + std::to_string(max_diff));
        }
    }

    // Case A2: 0 SSD experts with MAYA_NC_DIRECT_IO=0 (mmap + drop_clean_pages fallback) matches CPU logits
    {
        auto m_nodio = nc::model::load(model_path);
        set_env_var("MAYA_NC_KEEP_MMAP", nullptr);
        set_env_var("MAYA_NC_DIRECT_IO", "0");
        nc::cuda_backend_options gopt;
        gopt.devices   = {0};
        gopt.n_ctx     = 64;
        gopt.n_seq_max = 1;
        gopt.kv        = "f32";
        auto gpu_be = nc::make_cuda_backend(*m_nodio, gopt);
        const auto bi = gpu_be->info();
        const bool is_uma_direct = bi.description.find("UMA direct-read") != std::string::npos;
        const bool zero_ssd = (bi.experts_vram + bi.experts_ram >= bi.experts_total);
        if (zero_ssd && !is_uma_direct) {
            check(!gpu_be->needs_file_mappings(), "gpu 0-SSD (MAYA_NC_DIRECT_IO=0) reports needs_file_mappings == false");
            m_nodio->release_file_mappings();
            check(!m_nodio->has_file_mappings(), "model mappings released when 0 SSD experts (MAYA_NC_DIRECT_IO=0)");
            std::vector<float> gpu_logits;
            run_gpu_once(*gpu_be, gpu_logits);
            float max_diff = 0.0f;
            for (size_t i = 0; i < std::min(cpu_logits.size(), gpu_logits.size()); ++i) {
                max_diff = std::max(max_diff, std::fabs(cpu_logits[i] - gpu_logits[i]));
            }
            check(max_diff < 5e-2f, "gpu 0-SSD (MAYA_NC_DIRECT_IO=0) unmapped logits match cpu ref",
                  "max_diff=" + std::to_string(max_diff));
        }
        set_env_var("MAYA_NC_DIRECT_IO", nullptr);
    }

    // Case B: MAYA_NC_KEEP_MMAP=1 opt-out keeps mappings open
    {
        auto m2 = nc::model::load(model_path);
        set_env_var("MAYA_NC_KEEP_MMAP", "1");
        nc::cuda_backend_options gopt;
        gopt.devices   = {0};
        gopt.n_ctx     = 64;
        gopt.n_seq_max = 1;
        gopt.kv        = "f32";
        auto gpu_be = nc::make_cuda_backend(*m2, gopt);
        check(gpu_be->needs_file_mappings(), "MAYA_NC_KEEP_MMAP=1 keeps needs_file_mappings == true");
        check(m2->has_file_mappings(), "MAYA_NC_KEEP_MMAP=1 keeps model mapped");
        set_env_var("MAYA_NC_KEEP_MMAP", nullptr);
    }

    // Case C: >0 SSD experts keeps mappings open
    {
        auto m3 = nc::model::load(model_path);
        set_env_var("MAYA_NC_GPU_EXPERTS_VRAM", "0");
        set_env_var("MAYA_NC_GPU_EXPERTS_RAM", "0");
        nc::cuda_backend_options gopt;
        gopt.devices   = {0};
        gopt.n_ctx     = 64;
        gopt.n_seq_max = 1;
        gopt.kv        = "f32";
        auto gpu_be = nc::make_cuda_backend(*m3, gopt);
        const auto bi = gpu_be->info();
        if (bi.experts_total > bi.experts_vram + bi.experts_ram) {
            check(gpu_be->needs_file_mappings(), "gpu >0-SSD keeps needs_file_mappings == true");
            check(m3->has_file_mappings(), "gpu >0-SSD keeps model mapped");
            std::vector<float> gpu_logits;
            run_gpu_once(*gpu_be, gpu_logits);
        }
        set_env_var("MAYA_NC_GPU_EXPERTS_VRAM", nullptr);
        set_env_var("MAYA_NC_GPU_EXPERTS_RAM", nullptr);
    }
#endif
}

}  // namespace

int main(int argc, char ** argv) {
    std::string model_path;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--model") {
            model_path = argv[++i];
        }
    }
    test_gguf_unmap_basic();
    if (!model_path.empty()) {
        test_model_backends(model_path);
    }
    std::cout << "nc_test_unmap_nossd: " << g_pass << " passed, " << g_fail << " failed\n";
    return g_fail == 0 ? 0 : 1;
}
