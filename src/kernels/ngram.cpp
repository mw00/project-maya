// src/kernels/ngram.cpp - P2.S4: the PLE n-gram hash and the IQ4_NL table read.
//
// See include/maya/kernels/ngram.hpp for the semantics, the rival readings, and the note on MADV_RANDOM.
#include "maya/kernels/ngram.hpp"
#include "maya/artifact/gguf_reader.hpp"
#include "maya/kernels/f16_bits.hpp"
#include "maya/ngram/ple_reader.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <vector>
#include <stdexcept>

#if defined(_WIN32)
// `PrefetchVirtualMemory` (memoryapi.h, Windows 8+) is the whole point of the change in `gather` below.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

namespace maya::kernels {

namespace {
/// The A/B arm.  Host-token-path only, so it needs no atomics; see the note on `ple_prefetch_enable`.
bool g_ple_prefetch = true;
}  // namespace

void ple_prefetch_enable(bool on) { g_ple_prefetch = on; }
bool ple_prefetch_enabled() { return g_ple_prefetch; }

PleConsts ple_artifact_consts() {
    // docs/gguf-dump-shard1.txt, verbatim.  Written once here rather than derived, because `head_offsets` is
    // ALSO in the metadata as its own array - and deriving one from the other would hide a mismatch between
    // them instead of surfacing it.  The parity test checks the two agree.
    PleConsts c{};
    c.mult[0] = 23703573157769ull;
    c.mult[1] = 20109073645365ull;
    c.mult[2] = 8052911324071ull;
    const uint64_t vocab[PLE_N_HEADS] = {
        20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077,
        20000081, 20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171};
    const uint64_t offset[PLE_N_HEADS] = {
        0,        20000003, 40000026, 60000059, 80000106, 100000165, 120000228, 140000297,
        160000374, 180000455, 200000548, 220000655, 240000802, 260000955, 280001114, 300001275};
    for (int i = 0; i < PLE_N_HEADS; ++i) {
        c.vocab[i] = vocab[i];
        c.offset[i] = offset[i];
    }
    return c;
}

bool ple_load_consts(const std::string& path, int head_dim, uint64_t rows, PleConsts& out, std::string& err,
                     bool pack_with_table_only) {
    try {
        GgufFile f(path);
        const auto* arch = f.get("general.architecture");
        const auto* split = f.get("split.no");
        if (!arch && pack_with_table_only && split && split->u > 0) {
            std::string first = path;
            const size_t at = first.rfind("-of-");
            if (at != std::string::npos && at >= 6 && first[at - 6] == '-') {
                first.replace(at - 5, 5, "00001");
                if (first != path && std::filesystem::exists(first))
                    return ple_load_consts(first, head_dim, rows, out, err);
            }
            // The original canonical pack distributes just its IQ4_NL table shard.
            const auto* t = f.find("per_layer_token_embd.weight");
            if (head_dim == PLE_HEAD_DIM && rows == PLE_TABLE_ROWS && t && t->type == 20 &&
                f.tensors().size() == 1 && split->u == 1 && f.get("split.count") && f.get("split.count")->u == 2) {
                out = ple_artifact_consts();
                return true;
            }
        }
        if (!arch || arch->s.empty()) throw std::runtime_error("missing general.architecture; need metadata shard");
        const auto prefix = arch->s + ".";
        const auto integer = [](MetaType type) {
            return type <= MetaType::I32 || type == MetaType::U64 || type == MetaType::I64;
        };
        auto scalar = [&](const char* key) {
            const auto* v = f.get(prefix + key);
            if (!v || !integer(v->type)) throw std::runtime_error("missing or non-integer " + prefix + key);
            return v->u;
        };
        auto array = [&](const char* key, uint64_t* values, size_t count) {
            const auto* v = f.get(prefix + key);
            if (!v || v->type != MetaType::ARRAY || !integer(v->elem) || v->items.size() != count || v->count != count)
                throw std::runtime_error("invalid " + prefix + key + "; expected " + std::to_string(count) + " integers");
            for (size_t i = 0; i < count; ++i) values[i] = v->items[i].u;
        };
        if (scalar("embedding_length_per_layer_input") != (uint64_t) head_dim ||
            scalar("ple.ngram_size") != NGRAM_SIZE || scalar("ple.heads_per_ngram") != HEADS_PER_NGRAM ||
            scalar("ple.conv_kernel") != PLE_CONV_KERNEL)
            throw std::runtime_error("incompatible PLE width, n-gram, head count or convolution kernel");
        PleConsts c{};
        uint64_t layer;
        array("ple.layers", &layer, 1);
        const uint64_t eos = scalar("ple.eos_token_id");
        if (layer > INT32_MAX || eos > INT32_MAX) throw std::runtime_error("invalid PLE layer or EOS");
        c.layer = static_cast<int64_t>(layer);
        c.eos = static_cast<int32_t>(eos);
        array("ple.layer_multipliers", c.mult, NGRAM_SIZE);
        array("ple.head_offsets", c.offset, PLE_N_HEADS);
        array("ple.head_vocab_sizes", c.vocab, PLE_N_HEADS);
        for (int h = 0; h < PLE_N_HEADS; ++h)
            if (c.vocab[h] == 0 || c.offset[h] >= rows || c.vocab[h] > rows - c.offset[h])
                throw std::runtime_error("PLE head " + std::to_string(h) + " range does not fit the table");
        out = c;
        return true;
    } catch (const std::exception& e) {
        err = path + ": " + e.what();
        return false;
    }
}

uint64_t ngram_mixed(const int64_t* ctx, const uint64_t* mult, int n) {
    // The first term is an ASSIGNMENT and the rest are XORed into it, which is how the source writes it
    // (`uint64_t mixed = ctx[0]*m[0]; for j=1.. mixed ^= ctx[j]*m[j];`).  Every product wraps mod 2^64,
    // which is what the `(uint64_t)` casts in the source make explicit.
    uint64_t mixed = (uint64_t) ctx[0] * mult[0];
    for (int j = 1; j < n; ++j) mixed ^= (uint64_t) ctx[j] * mult[j];
    return mixed;
}

void ngram_rows(const int32_t* tokens, const int32_t* prev, int n_tokens, const PleConsts& c, uint32_t* out) {
    const int n_prev = NGRAM_SIZE - 1;
    for (int i = 0; i < n_tokens; ++i) {
        int64_t ctx[NGRAM_SIZE];
        ctx[0] = tokens[i];
        bool cut = false;
        for (int s = 1; s < NGRAM_SIZE; ++s) {
            // `prev` is OLDEST FIRST, so predecessor `s` positions back is entry (n_prev - s): s=1 reads the
            // NEWEST.  Reading index (s-1) instead walks the window backwards, which still produces indices
            // in range and so cannot be caught by a range check - only by an oracle.
            const int32_t t = cut ? TOKEN_NULL : prev[i * n_prev + (n_prev - s)];
            // The cut is evaluated BEFORE the value is stored, so the position whose predecessor was EOS is
            // itself EOS.  Storing first and then cutting would leave position s holding the real token while
            // position s+1 became EOS - one token of history too much.
            cut = cut || t < 0 || t == c.eos;
            ctx[s] = cut ? c.eos : t;
        }
        for (int n = 2; n <= NGRAM_SIZE; ++n) {
            const uint64_t mixed = ngram_mixed(ctx, c.mult, n);
            const int base = (n - 2) * HEADS_PER_NGRAM;
            for (int g = 0; g < HEADS_PER_NGRAM; ++g) {
                const int h = base + g;
                out[i * PLE_N_HEADS + h] = (uint32_t) (mixed % c.vocab[h] + c.offset[h]);
            }
        }
    }
}

namespace {
const int8_t kIq4Nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
}

int iq4nl_code(int code) { return kIq4Nl[code & 15]; }

void iq4nl_dequant_row(const uint8_t* row, float* out, int width) {
    for (int b = 0; b < width / 32; ++b) {
        const uint8_t* blk = row + (size_t) b * 18;
        uint16_t dbits;
        std::memcpy(&dbits, blk, 2);
        const float d = f32_from_f16(dbits);
        const uint8_t* qs = blk + 2;
        // SPLIT HALVES: qs[j] holds elements j and j+16, not 2j and 2j+1.
        for (int j = 0; j < 16; ++j) {
            out[b * 32 + j] = d * (float) kIq4Nl[qs[j] & 0x0F];
            out[b * 32 + j + 16] = d * (float) kIq4Nl[qs[j] >> 4];
        }
    }
}

// ---------------------------------------------------------------------------------------------------
struct PleTable::Impl {
    GgufFile* file = nullptr;
    const uint8_t* data = nullptr;
    uint64_t n_rows = 0;
    int width = 0;
    uint32_t row_bytes = 0;
    uint32_t type = 0;
    mutable uint64_t bytes_read = 0;
    // Direct mode (plan v0.3 P2): the mapping above is released after the header parse and every row comes
    // from an unbuffered SSD read into `raw`.
    PleIo mode = PleIo::Mmap;
    maya::ngram::PleReader reader;
    maya::ngram::PleReader::Ticket ticket;
    bool pending = false;
    uint32_t rows[PLE_N_HEADS] = {};
    std::vector<uint8_t> raw;

    void dequant(uint32_t index, const uint8_t* row, float* out) const {
        if (index >= n_rows) {
            std::fill_n(out, width, 0.f);
            return;
        }
        if (type == 20) {
            iq4nl_dequant_row(row, out, width);
            return;
        }
        for (int start = 0; start < width; start += 32, row += 34) {
            uint16_t scale;
            std::memcpy(&scale, row, sizeof(scale));
            const float d = f32_from_f16(scale);
            const auto* values = reinterpret_cast<const int8_t*>(row + 2);
            for (int j = 0; j < 32; ++j) out[start + j] = d * values[j];
        }
    }
};

PleTable::PleTable() : impl_(new Impl) {}
PleTable::~PleTable() { close(); delete impl_; }

bool PleTable::open(const std::string& gguf_path, std::string& err) {
    return open(gguf_path, err, PleIoOptions{});
}

bool PleTable::open(const std::string& gguf_path, std::string& err, const PleIoOptions& io) {
    close();
    try {
        impl_->file = new GgufFile(gguf_path);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    const TensorInfo* t = impl_->file->find("per_layer_token_embd.weight");
    if (t == nullptr) {
        err = "per_layer_token_embd.weight is not in " + gguf_path;
        close();
        return false;
    }
    if (t->shape.size() != 2 || !t->shape[0] || t->shape[0] % 32 || t->shape[0] > INT32_MAX / PLE_N_HEADS ||
        !t->shape[1] || t->shape[1] > UINT32_MAX) {
        err = "per_layer_token_embd.weight has an unexpected shape";
        close();
        return false;
    }
    if (t->type != 8 && t->type != 20) {
        err = std::string("per_layer_token_embd.weight is ") + t->type_name() + "; expected Q8_0 or IQ4_NL";
        close();
        return false;
    }
    impl_->width = static_cast<int>(t->shape[0]);
    impl_->type = t->type;
    impl_->row_bytes = (impl_->width / 32) * (t->type == 8 ? 34 : 18);
    impl_->n_rows = t->shape[1];
    uint64_t end = impl_->file->file_size() - impl_->file->data_start();
    for (const auto& other : impl_->file->tensors())
        if (&other != t && other.offset >= t->offset) end = std::min(end, other.offset);
    if (t->offset > end || impl_->n_rows > (end - t->offset) / impl_->row_bytes) {
        err = "per_layer_token_embd.weight exceeds its GGUF data range";
        close();
        return false;
    }
    impl_->data = impl_->file->tensor_data(*t);
    if (io.mode == PleIo::Direct) {
        // The parse above is the validated source of the offset; the mapping itself is not kept, so no page of
        // the table can enter this process's working set or the file cache through it.
        const uint64_t table_offset = impl_->file->data_start() + t->offset;
        const uint64_t n_rows = impl_->n_rows;
        delete impl_->file;
        impl_->file = nullptr;
        impl_->data = nullptr;
        if (!impl_->reader.open(gguf_path, table_offset, n_rows, io.max_inflight, io.cache_rows, err, io.io_thread,
                                impl_->row_bytes)) {
            close();
            return false;
        }
        impl_->raw.resize((size_t) PLE_N_HEADS * impl_->row_bytes);
    }
    impl_->mode = io.mode;
    return true;
}

void PleTable::close() {
    impl_->reader.close();
    impl_->pending = false;
    impl_->mode = PleIo::Mmap;
    delete impl_->file;
    impl_->file = nullptr;
    impl_->data = nullptr;
    impl_->n_rows = 0;
    impl_->width = 0;
    impl_->type = 0;
    impl_->bytes_read = 0;
}

bool PleTable::is_open() const { return impl_->data != nullptr || impl_->reader.is_open(); }
PleIo PleTable::mode() const { return impl_->mode; }
uint64_t PleTable::rows() const { return impl_->n_rows; }
int PleTable::head_dim() const { return impl_->width; }
uint32_t PleTable::type() const { return impl_->type; }
uint64_t PleTable::bytes_read() const { return impl_->bytes_read; }

void PleTable::read_row(uint32_t row, float* out) const {
    if (!is_open()) throw std::runtime_error("PleTable::read_row: table is closed");
    if (row >= impl_->n_rows) { std::fill_n(out, impl_->width, 0.f); return; }
    if (impl_->mode == PleIo::Direct && impl_->reader.is_open()) {
        std::vector<uint8_t> raw(impl_->row_bytes);
        std::string err;
        const auto t = impl_->reader.issue(&row, 1, raw.data());
        if (!impl_->reader.collect(t, err)) throw std::runtime_error(err);
        impl_->dequant(row, raw.data(), out);
        impl_->bytes_read += impl_->row_bytes;
        return;
    }
    impl_->dequant(row, impl_->data + (size_t) row * impl_->row_bytes, out);
    impl_->bytes_read += impl_->row_bytes;
}

bool PleTable::issue(const uint32_t* rows16) {
    if (!is_open() || impl_->pending) return false;
    std::memcpy(impl_->rows, rows16, sizeof impl_->rows);
    if (impl_->mode == PleIo::Direct) {
        impl_->ticket = impl_->reader.issue(impl_->rows, PLE_N_HEADS, impl_->raw.data());
        impl_->pending = true;
        return true;
    }
#if defined(_WIN32)
    if (impl_->data != nullptr && g_ple_prefetch) {
        WIN32_MEMORY_RANGE_ENTRY ranges[PLE_N_HEADS];
        ULONG_PTR n = 0;
        for (int h = 0; h < PLE_N_HEADS; ++h) {
            if (rows16[h] >= impl_->n_rows) continue;
            ranges[n].VirtualAddress = (PVOID) (impl_->data + (size_t) rows16[h] * impl_->row_bytes);
            ranges[n].NumberOfBytes = impl_->row_bytes;
            ++n;
        }
        if (n > 0) (void) PrefetchVirtualMemory(GetCurrentProcess(), n, ranges, 0);
    }
#endif
    impl_->pending = true;
    return true;
}

bool PleTable::collect(float* out, std::string& err) {
    if (!impl_->pending) { err = "PleTable::collect without issue"; return false; }
    impl_->pending = false;
    if (impl_->mode == PleIo::Direct) {
        if (!impl_->reader.collect(impl_->ticket, err)) return false;
        for (int h = 0; h < PLE_N_HEADS; ++h)
            impl_->dequant(impl_->rows[h], impl_->raw.data() + (size_t) h * impl_->row_bytes,
                           out + (size_t) h * impl_->width);
        impl_->bytes_read += (uint64_t) PLE_N_HEADS * impl_->row_bytes;
        return true;
    }
    for (int h = 0; h < PLE_N_HEADS; ++h) read_row(impl_->rows[h], out + (size_t) h * impl_->width);
    return true;
}

bool PleTable::gather_batch(const uint32_t* rows, size_t n_tokens, float* out, std::string& err) {
    if (!is_open()) { err = "PleTable::gather_batch: table is closed"; return false; }
    if (impl_->pending) { err = "PleTable::gather_batch while a token is in flight"; return false; }
    if (n_tokens > SIZE_MAX / PLE_N_HEADS / impl_->width / sizeof(float)) {
        err = "PleTable::gather_batch: batch exceeds addressable size"; return false;
    }
    const size_t n = n_tokens * (size_t) PLE_N_HEADS;
    if (impl_->mode == PleIo::Direct) {
        std::vector<uint8_t> raw(n * impl_->row_bytes);
        const auto ticket = impl_->reader.issue(rows, n, raw.data());
        if (!impl_->reader.collect(ticket, err)) return false;
        for (size_t i = 0; i < n; ++i)
            impl_->dequant(rows[i], raw.data() + i * impl_->row_bytes, out + i * impl_->width);
        impl_->bytes_read += (uint64_t) n * impl_->row_bytes;
        return true;
    }
    for (size_t i = 0; i < n; ++i) read_row(rows[i], out + i * impl_->width);
    return true;
}

void PleTable::set_injected_delay_us(double us) { impl_->reader.set_injected_delay_us(us); }

std::string PleTable::io_report() const {
    if (impl_->mode != PleIo::Direct || !impl_->reader.is_open()) return {};
    const maya::ngram::ReaderStats& s = impl_->reader.stats();
    char buf[320];
    std::snprintf(buf, sizeof buf,
                  "ple io: %llu rows, %.1f%% row-cache hits, %llu SSD reads (%.1f MB), read p50 %.0f us p99 %.0f us, "
                  "blocked %.3f ms total (submit %.3f ms), cache %llu/%llu rows",
                  (unsigned long long) s.requests, s.requests ? 100.0 * (double) s.cache_hits / (double) s.requests : 0.0,
                  (unsigned long long) s.reads, (double) s.bytes / 1e6, s.percentile(0.5), s.percentile(0.99),
                  s.wait_us / 1000.0, s.submit_us / 1000.0, (unsigned long long) impl_->reader.cache_size(),
                  (unsigned long long) impl_->reader.cache_capacity());
    return buf;
}

void PleTable::gather(const uint32_t* rows, float* out) const {
    auto* self = const_cast<PleTable*>(this);
    std::string err;
    if (!self->issue(rows)) throw std::runtime_error("PleTable::gather: closed or pending table");
    if (!self->collect(out, err)) throw std::runtime_error(err);
}

}  // namespace maya::kernels
