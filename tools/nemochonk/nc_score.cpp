// Teacher-forced comparison. Each line of --ids starts a fresh sequence.
// --kv f16 creates --reference exclusively. Other profiles read it in lockstep.
// Keep references local to the same build and immutable GGUF shards.
#include "nc_cuda.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace {

void require(bool ok, const std::string & message) {
    if (!ok) { throw std::runtime_error(message); }
}

int number(const std::string & s) {
    int n = 0;
    const auto r = std::from_chars(s.data(), s.data() + s.size(), n);
    require(r.ec == std::errc() && r.ptr == s.data() + s.size() && n >= 0, "expected unsigned integer");
    return n;
}

struct options {
    std::string model, ids, reference, backend = "cuda", gpus, streaming = "auto";
    int ctx = 8192, block = 512;
    nc::kv_config kv;
};

options parse(int argc, char ** argv) {
    options o;
    nc::kv_options kv;
    require(argc % 2 == 1, "expected flag/value pairs");
    for (int i = 1; i < argc; i += 2) {
        std::string f = argv[i], v = argv[i + 1];
        if (f == "--model") { o.model = v; }
        else if (f == "--reference") { o.reference = v; }
        else if (f == "--ids") { o.ids = v; }
        else if (f == "--backend") { o.backend = v; }
        else if (f == "--gpus") { o.gpus = v; }
        else if (f == "--kv-streaming") { o.streaming = v; }
        else if (f == "--max-context") { o.ctx = number(v); }
        else if (f == "--prefill-chunk") { o.block = number(v); }
        else {
            auto err = kv.set(f, v);
            require(err.empty(), err);
        }
    }
    require(!o.model.empty() && !o.ids.empty() && !o.reference.empty(), "need --model, --ids and --reference");
    require(o.ctx >= 2 && o.block >= 1 && o.block <= 4096, "need context >= 2 and block in 1..4096");
    require(o.backend == "cpu" || o.backend == "cuda", "expected cpu or cuda");
    require(o.streaming == "auto" || o.streaming == "on" || o.streaming == "off", "invalid KV streaming");
    const auto err = kv.resolve(o.ctx, o.backend, o.kv);
    require(err.empty(), err);
    require(o.kv.base != "auto" && o.kv.base != "f32", "use f16, q8 or KVarN");
    require(!o.kv.extended() || nc::cuda_kv_extended_available, "extended CUDA profiles unavailable");
    return o;
}

std::unique_ptr<nc::backend> backend(const nc::model & m, const options & o) {
    if (o.backend == "cpu") {
        nc::cpu_backend_options c;
        c.n_ctx = o.ctx;
        c.n_ubatch = o.block;
        c.n_seq_max = c.n_threads = 1;
        c.kv = o.kv.base;
        return nc::make_cpu_backend(m, c);
    }
#ifdef NC_WITH_CUDA
    nc::cuda_backend_options c;
    std::istringstream devices(o.gpus);
    for (std::string id; std::getline(devices, id, ',');) { c.devices.push_back(number(id)); }
    c.n_ctx = o.ctx;
    c.n_ubatch = o.block;
    c.kv = o.kv.tail && !o.kv.packed() ? "q8+pt" : o.kv.base;
    c.kv_cfg = o.kv;
    c.kv_streaming = o.streaming;
    c.vram_reserve = uint64_t(0.4 * (1ull << 30));
    c.repeatable = true;
    return nc::make_cuda_backend(m, c);
#else
    throw std::runtime_error("CUDA unavailable");
#endif
}

// Shift each distribution independently before exponentiation.
double divergence(const float * ref, const float * test, size_t vocab) {
    const double a = *std::max_element(ref, ref + vocab);
    const double b = *std::max_element(test, test + vocab);
    double z = 0, w = 0, diff = 0;
    for (size_t i = 0; i < vocab; ++i) {
        const double x = ref[i] - a, y = test[i] - b;
        const double p = std::exp(x);
        z += p;
        w += std::exp(y);
        diff += p * (x - y);
    }
    const double kl = diff / z + std::log(w / z);
    require(std::isfinite(kl) && kl >= -1e-9, "invalid KL");
    return std::max(0.0, kl);
}

struct stats {
    uint64_t count = 0;
    double sum = 0;
    void add(double x) { ++count; sum += x; }
    double mean() const { return sum / count; }
};

// The metadata and exact IDs precede each chunk's FP32 blocks. Require a
// completion marker so interrupted reference runs cannot score a shorter file.
struct reference_file {
    bool writing;
    std::unique_ptr<FILE, decltype(&std::fclose)> file;

    explicit reference_file(const options & o)
        : writing(o.kv.base == "f16"),
          file(std::fopen(o.reference.c_str(), writing ? "wbx" : "rb"), std::fclose) {
        require(bool(file), "cannot open reference (f16 requires a new path)");
    }
    void match(const std::string & s) {
        if (writing) {
            require(std::fwrite(s.data(), 1, s.size(), file.get()) == s.size(), "reference write failed");
        } else {
            std::string got(s.size(), ' ');
            require(std::fread(got.data(), 1, s.size(), file.get()) == s.size() && s == got,
                    "reference header, IDs or chunk count mismatch");
        }
    }
    void finish() {
        match("END\n");
        if (!writing) {
            require(std::fgetc(file.get()) == EOF && std::feof(file.get()), "trailing data or read error");
        }
        require(std::fclose(file.release()) == 0, "reference close failed");
    }
};

void finite(const std::vector<float> & values) {
    for (float x : values) {
        if (!std::isfinite(x)) { throw std::runtime_error("non-finite logits"); }
    }
}

void run(const options & o) {
    std::ifstream input(o.ids);
    require(bool(input), "cannot read IDs");
    auto m = nc::model::load(o.model);
    const auto err = nc::kv_validate_shape(o.kv, m->hp);
    require(err.empty(), err);
    auto be = backend(*m, o);
    if (!be->needs_file_mappings()) { m->release_file_mappings(); }
    const size_t vocab = be->info().n_vocab;
    require(vocab > 0 && !be->info().mtp, "invalid vocabulary or drafting enabled");
    reference_file ref(o);
    std::ostringstream header;
    header << "NC-F16-1 " << std::filesystem::canonical(o.model) << ' ' << o.backend << ' ' << o.gpus
           << ' ' << o.streaming << ' ' << vocab << ' ' << o.ctx << ' ' << o.block << '\n';
    ref.match(header.str());
    stats total, suffix;
    nc::backend_memory memory;
    int chunks = 0;
    std::vector<float> test, baseline;
    std::cout << std::setprecision(17);
    for (std::string line; std::getline(input, line); ++chunks) {
        std::istringstream row(line);
        std::vector<int32_t> ids;
        for (std::string token; row >> token;) {
            const int id = number(token);
            require(size_t(id) < vocab && ids.size() < size_t(o.ctx), "invalid ID or excess tokens");
            ids.push_back(id);
        }
        require(ids.size() == size_t(o.ctx), "expected one context per line");
        ref.match(line + "\n");
        const int seq = be->seq_new();
        nc::append_options ao;
        ao.logits = nc::logits_mode::all;
        ao.logits_out = &test;
        ao.chunk = o.block;
        stats chunk;
        std::vector<double> scores;
        for (int pos = 0; pos < o.ctx;) {
            const int n = std::min(o.block, o.ctx - pos);
            test.clear();
            const auto result = be->append(seq, {n, ids.data() + pos}, ao);
            require(result.n_done == n && be->seq_len(seq) == pos + n && test.size() == vocab * n,
                    "incomplete forward pass");
            finite(test);
            if (ref.writing) {
                require(std::fwrite(test.data(), sizeof(float), test.size(), ref.file.get()) == test.size(),
                        "logit write failed");
            } else {
                baseline.resize(test.size());
                require(std::fread(baseline.data(), sizeof(float), test.size(), ref.file.get()) == test.size(),
                        "short reference block");
                finite(baseline);
            }
            // Exclude only the final query, which has no next token in this sequence.
            for (int i = 0; i < n && pos + i < o.ctx - 1; ++i) {
                const double kl = ref.writing ? 0 : divergence(baseline.data() + i*vocab, test.data() + i*vocab, vocab);
                chunk.add(kl);
                scores.push_back(kl);
                total.add(kl);
                if (pos + i >= 2048) { suffix.add(kl); }
            }
            pos += n;
        }
        memory = be->memory();
        for (const auto & line : be->vram_report(o.ctx)) { std::cerr << line << '\n'; }
        be->seq_free(seq);
        std::sort(scores.begin(), scores.end());
        std::cout << "{\"chunk\":" << chunks << ",\"count\":" << chunk.count << ",\"mean\":" << chunk.mean()
                  << ",\"p99\":" << scores[(99 * scores.size() - 1) / 100] << ",\"max\":" << scores.back() << "}\n";
    }
    require(input.eof() && !input.bad() && chunks, "missing or unreadable input");
    ref.finish();
    std::cout << "{\"kv\":\"" << o.kv.identity() << "\",\"count\":" << total.count << ",\"mean\":" << total.mean()
              << ",\"post_2048_count\":" << suffix.count;
    if (suffix.count) { std::cout << ",\"post_2048_mean\":" << suffix.mean(); }
    std::cout << ",\"sequences\":" << memory.sequences << ",\"vram_used\":" << memory.vram_used << "}\n";
}
}  // namespace

int main(int argc, char ** argv) {
    try { run(parse(argc, argv)); }
    catch (const std::exception & e) {
        std::cerr << "nc-score: " << e.what() << '\n';
        return 1;
    }
}
