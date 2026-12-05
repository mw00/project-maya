// Host-only: link session.cpp and layer.cpp with -ffunction-sections -Wl,--gc-sections, without cudart.
// The session and QSA carvers are real. This device allows one live slab and moves it on replacement.
#ifndef MAYA_USE_HIP
#include "maya/core/session.hpp"
#include "maya/kernels/kv_q8.hpp"
#include "maya/kernels/qsa_decode_attn.hpp"
#include "maya/kernels/rope.hpp"
#include "maya/kernels/shared_expert.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <new>
#include <stdexcept>
#include <vector>

namespace {

std::vector<uint8_t> backing;
uint8_t* slab = nullptr;
size_t capacity = 0;
int allocations = 0;
enum class Failure { none, allocate, upload, rope };
Failure failure = Failure::none;
std::map<void*, int> pinned;
int current_device = 0, slab_device = -1;
int uploads = 0, syncs = 0;
int fail_upload = -1, fail_sync = -1;

struct FailedFree {
    void* target = nullptr;
    int failures = 0, calls = 0;
    bool rejects(void* ptr) {
        if (ptr != target) return false;
        ++calls;
        return failures < 0 || calls <= failures;
    }
};
FailedFree host_free, device_free;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

size_t offset(const void* ptr) {
    const auto address = reinterpret_cast<uintptr_t>(ptr);
    const auto start = reinterpret_cast<uintptr_t>(slab);
    require(slab && address >= start && address - start < capacity, "view outside the live slab");
    return address - start;
}

void check_stage(const maya::core::ModelGeometry& g, maya::core::QsaRange range) {
    using namespace maya::core;
    constexpr int64_t cells = 19, k = 8;   // partial last page and non-aligned per-layer strides
    SessionState s;
    void* base = nullptr;
    const uint64_t full = session_bytes(g, cells, k);
    require(cudaMalloc(&base, full) == cudaSuccess, "initial allocation");
    const uint64_t used = session_init(g, cells, k, base, s);
    require(used && used <= full, "initial carve exceeds session_bytes");
    const uint64_t full_span = offset(s.qsa_buf_arena) - offset(s.qsa_state_arena);
    const uint64_t ple_offset = offset(s.ple_hist), gdn_offset = offset(s.gdn_state);
    const int initial_allocations = allocations;
    int32_t* const step = s.qsa_states[0].host_step;
    s.ple.hist = s.ple_hist;
    s.ple.prev = s.ple_prev;
    s.ple.token = &s.ple_token;
    Doorbell db;
    s.db = &db;
    QsaState draft;
    int8_t draft_k = 1;
    draft.k_q = &draft_k;
    draft.cos_tab = s.qsa_states[0].cos_tab;
    draft.sin_tab = s.qsa_states[0].sin_tab;
    std::string err;
    QsaStageCleanup cleanup(current_device);
    const uint64_t allocated = session_compact_qsa(g, range, base, s, &draft, cleanup, err);
    require(allocated != 0, err.c_str());
    require(cleanup.empty(), "successful compaction left pending cleanup");
    require(base == slab && allocated == capacity, "reported allocation differs from actual allocation");
    const uint64_t owner = qsa_state_bytes(g, cells, true), shared = qsa_state_bytes(g, cells, false);
    const uint64_t span = (owner + (range.count - 1) * shared + 255) / 256 * 256;
    require(offset(s.qsa_buf_arena) - offset(s.qsa_state_arena) == span, "wrong local QSA carve");
    require(allocated == full - (full_span - span), "allocation did not release exactly the unused span");
    require(offset(s.ple_hist) + (used - ple_offset) == used - (full - allocated), "carved end differs from allocation delta");
    require(offset(s.gdn_state) == gdn_offset && s.R == s.block.R && s.db == &db, "changed non-QSA state");
    require(s.ple.hist == s.ple_hist && s.ple.prev == s.ple_prev && s.ple.token == &s.ple_token, "stale PLE binding");
    const QsaState& first = s.qsa_at(range.first);
    require(first.host_step == step && pinned.size() == (size_t) range.count * 2, "wrong pinned staging");
    require(allocations == initial_allocations + (range.count != g.n_qsa_layers()), "full-range fallback reallocated");
    require(draft.cos_tab == first.cos_tab && draft.sin_tab == first.sin_tab && draft.k_q == &draft_k, "wrong draft binding");
    require(offset(first.cos_tab) < offset(first.sin_tab) && offset(first.sin_tab) < offset(first.step),
            "first local QSA does not own its RoPE");
    for (int64_t i = 0; i < range.count; ++i) {
        QsaState& q = s.qsa_at(range.first + i);
        const uint64_t start = offset(s.qsa_state_arena) + (i ? owner + (i - 1) * shared : 0);
        require(offset(q.k_q) == start && offset(q.pos_dev) + g.n_head * 4 <= start + (i ? shared : owner),
                "local device state outside its stride");
        require(q.kv_int8 && q.kv_mode == 0 && q.max_cells == cells && q.page_table[q.n_pages - 1] == q.n_pages - 1,
                "lost resident INT8 metadata or identity table");
        require(q.cos_tab == first.cos_tab && q.sin_tab == first.sin_tab, "stage RoPE not shared");
        *q.k_q = 1;
        *q.idx_tail = 1;
    }
    session_zero(s, g, nullptr, nullptr);
    for (int64_t i = 0; i < range.count; ++i) {
        const QsaState& q = s.qsa_states[i];
        require(*q.k_q == 0 && *q.idx_tail == 0, "local state was not reset");
        cudaFreeHost(q.host_step);
        cudaFreeHost(q.host_pos);
    }
    delete[] s.qsa_states;
    require(cudaFree(base) == cudaSuccess && pinned.empty(), "leaked test allocation");
}

void check_fresh_staging(const maya::core::ModelGeometry& g) {
    using namespace maya::core;
    constexpr int64_t cells = 7;
    void* base = nullptr;
    const uint64_t bytes = qsa_state_bytes(g, cells);
    require(cudaMalloc(&base, bytes) == cudaSuccess, "QSA allocation");
    QsaState q;
    int32_t previous_step[maya::kernels::kStepCount + 1]{}, previous_pos[1]{};
    q.host_step = previous_step;
    q.host_pos = previous_pos;
    require(qsa_state_init(g, cells, base, q) != 0, "fresh QSA initialization");
    require(q.host_step != previous_step && q.host_pos != previous_pos, "ordinary init reused unknown staging capacity");
    cudaFreeHost(q.host_step);
    cudaFreeHost(q.host_pos);
    cudaFree(base);
}

void init_full_session(const maya::core::ModelGeometry& g, void*& base, maya::core::SessionState& s,
                       maya::core::QsaState* draft = nullptr) {
    using namespace maya::core;
    constexpr int64_t cells = 7, k = 8;
    require(cudaMalloc(&base, session_bytes(g, cells, k)) == cudaSuccess, "initial allocation");
    require(session_init(g, cells, k, base, s) != 0, "full session init");
    if (draft) {
        s.ple.hist = s.ple_hist;
        draft->cos_tab = s.qsa_states[0].cos_tab;
        draft->sin_tab = s.qsa_states[0].sin_tab;
    }
}

void check_replacement_failure(const maya::core::ModelGeometry& g, Failure injected) {
    using namespace maya::core;
    void* base = nullptr;
    SessionState s;
    QsaState draft;
    init_full_session(g, base, s, &draft);
    failure = injected;
    std::string err;
    QsaStageCleanup cleanup(current_device);
    require(!session_compact_qsa(g, qsa_stage_range(g, 22, 40), base, s, &draft, cleanup, err) && !err.empty(),
            "replacement failure was not reported");
    require(!base && !slab && !s.qsa_states && !s.R && !s.ple.hist && !draft.cos_tab && !draft.sin_tab &&
            pinned.empty() && cleanup.empty(), "replacement failure leaked staging or published released pointers");
}

void check_failed_cleanup(const maya::core::ModelGeometry& g, int host_failures, int device_failures) {
    using namespace maya::core;
    cudaSetDevice(1);
    QsaStageCleanup cleanup(1);
    void* base = nullptr;
    SessionState s;
    QsaState draft;
    init_full_session(g, base, s, &draft);
    host_free = {s.qsa_states[0].host_pos, host_failures};
    device_free = {nullptr, device_failures};  // select the replacement slab when its upload fails
    failure = Failure::upload;
    std::string err;
    require(!session_compact_qsa(g, qsa_stage_range(g, 22, 40), base, s, &draft, cleanup, err), "failed rebuild succeeded");
    require(!base && !s.qsa_states && !s.R && !s.ple.hist && !draft.cos_tab && !draft.sin_tab,
            "failed cleanup left the slab published as the live session");
    require(!cleanup.empty() && slab == device_free.target && pinned.size() == 1 && pinned.count(host_free.target),
            "teardown did not isolate the failed releases");
    require(err.find("initializing the stage session arena failed") != std::string::npos &&
            err.find("free QSA staging: host release error") != std::string::npos &&
            err.find("free QSA session arena: device release error") != std::string::npos,
            "teardown masked a CUDA failure");
    const std::string original = err;
    cudaSetDevice(0);
    const bool released = cleanup.release(err);
    require(released == (host_failures == 1 && device_failures == 1) && released == cleanup.empty(),
            "wrong final cleanup result");
    require(host_free.calls == 2 && device_free.calls == 2 && current_device == 0, "wrong retry count or device");
    const std::string retry = err.substr(original.size());
    require(err.compare(0, original.size(), original) == 0 &&
            (retry.find("host release error") != std::string::npos) == (host_failures < 0) &&
            (retry.find("device release error") != std::string::npos) == (device_failures < 0),
            "final cleanup masked the original or persistent failure");
    require(pinned.size() == (size_t) (host_failures < 0) && (slab != nullptr) == (device_failures < 0),
            "final cleanup did not keep precisely the failed handles");
    // Test teardown only: remove persistent faults after observing the startup abort.
    host_free.failures = device_free.failures = 0;
    require(cleanup.release(err) && cleanup.empty() && !slab && pinned.empty(), "lost a release handle");
    host_free = {};
    device_free = {};
}

void check_discard_compacted_primary(const maya::core::ModelGeometry& g) {
    using namespace maya::core;
    void* base = nullptr;
    SessionState s;
    init_full_session(g, base, s);
    QsaStageCleanup primary(0);
    std::string err;
    require(session_compact_qsa(g, qsa_stage_range(g, 0, 22), base, s, nullptr, primary, err), "compact primary");
    cudaSetDevice(1);   // later stage aborted
    primary.detach(base, s, nullptr);
    device_free = {slab, 1};
    require(!primary.release(err) && !base && !s.qsa_states && !s.R && pinned.empty(), "primary discard failed");
    require(primary.release(err) && primary.empty() && !slab && current_device == 1, "primary retry failed");
    device_free = {};
    cudaSetDevice(0);
}

void check_original_release_failure(const maya::core::ModelGeometry& g, bool fail_slab) {
    using namespace maya::core;
    SessionState s;
    void* base = nullptr;
    init_full_session(g, base, s);
    const auto range = qsa_stage_range(g, 22, 40);
    host_free = {s.qsa_states[range.count].host_pos, 1};   // outside the compact descriptor range
    if (fail_slab) device_free = {base, 1};
    QsaStageCleanup cleanup(current_device);
    std::string err;
    const int before = allocations;
    require(!session_compact_qsa(g, range, base, s, nullptr, cleanup, err), "failed full-session release succeeded");
    require(!base && !s.qsa_states && !s.R && allocations == before && (slab != nullptr) == fail_slab &&
            pinned.size() == 1 && pinned.count(host_free.target), "wrong ownership before replacement allocation");
    require(cleanup.release(err) && cleanup.empty() && !slab && pinned.empty() && host_free.calls == 2,
            "lost an original allocation handle");
    host_free = {};
    device_free = {};
}

// Zero selects the final synchronization; positive values select one of the three resident uploads.
void check_init_status(const maya::core::ModelGeometry& g, bool draft_ring, int bad_upload, bool reuse = false) {
    using namespace maya::core;
    constexpr int64_t cells = 19;
    const int64_t ring = draft_ring ? 4 : 0;
    qsa_set_kv_resident(ring);
    void* base = nullptr;
    require(cudaMalloc(&base, qsa_state_bytes(g, cells, !draft_ring, ring)) == cudaSuccess, "QSA allocation");
    QsaState q, rope;
    if (reuse) require(qsa_state_init(g, cells, base, q), "initial resident QSA state");
    const int before_uploads = uploads, before_syncs = syncs;
    if (bad_upload) fail_upload = uploads + bad_upload;
    else fail_sync = syncs + 1;
    const auto used = qsa_state_init(g, cells, base, q, draft_ring ? &rope : nullptr, ring, reuse);
    if (reuse) require(!used, "compact rebuild ignored a transfer or sync failure");
    else require(used && uploads == before_uploads + (draft_ring ? 0 : 3) && syncs == before_syncs + 1,
                 "legacy initialization treated a transfer or sync status as a pin failure");
    if (draft_ring) {
        require(q.kv_mode == 2 && pinned.size() == 3, "draft did not retain its pinned ring");
        cudaFreeHost(q.host.k_q);
    }
    cudaFreeHost(q.host_step);
    cudaFreeHost(q.host_pos);
    cudaFree(base);
    qsa_set_kv_resident(0);
}

}  // namespace

cudaError_t cudaMalloc(void** out, size_t bytes) {
    require(!slab, "overlapping full and compact allocations");
    if (failure == Failure::allocate) {
        failure = Failure::none;
        *out = nullptr;
        return cudaErrorMemoryAllocation;
    }
    backing.resize(std::max(backing.size(), bytes + 256));
    slab = backing.data() + (allocations++ % 2) * 256;
    slab_device = current_device;
    capacity = bytes;
    *out = slab;
    return cudaSuccess;
}
cudaError_t cudaFree(void* ptr) {
    require(ptr && ptr == slab && current_device == slab_device, "free of interior or foreign device pointer");
    if (device_free.rejects(ptr)) return cudaErrorInvalidDevicePointer;
    slab = nullptr;
    capacity = 0;
    return cudaSuccess;
}
cudaError_t cudaHostAlloc(void** out, size_t bytes, unsigned int) {
    *out = std::malloc(bytes);
    require(*out && pinned.emplace(*out, current_device).second, "invalid pin");
    return cudaSuccess;
}
cudaError_t cudaFreeHost(void* ptr) {
    require(pinned.count(ptr) && pinned.at(ptr) == current_device, "free of unowned host staging or wrong device");
    if (host_free.rejects(ptr)) return cudaErrorInvalidHostPointer;
    pinned.erase(ptr);
    std::free(ptr);
    return cudaSuccess;
}
cudaError_t cudaMemcpy(void* dst, const void* src, size_t n, cudaMemcpyKind kind) {
    require(kind == cudaMemcpyHostToDevice && n <= capacity - offset(dst), "invalid upload");
    if (++uploads == fail_upload || failure == Failure::upload) {
        if (device_free.failures) device_free.target = slab;
        failure = Failure::none;
        return cudaErrorInvalidValue;
    }
    std::memcpy(dst, src, n);
    return cudaSuccess;
}
cudaError_t cudaMemsetAsync(void* dst, int value, size_t n, cudaStream_t) {
    require(n <= capacity - offset(dst), "invalid state reset");
    std::memset(dst, value, n);
    return cudaSuccess;
}
cudaError_t cudaDeviceSynchronize() { return ++syncs == fail_sync ? cudaErrorInvalidValue : cudaSuccess; }
cudaError_t cudaGetDevice(int* out) { *out = current_device; return cudaSuccess; }
cudaError_t cudaSetDevice(int device) { current_device = device; return cudaSuccess; }
const char* cudaGetErrorString(cudaError_t error) {
    if (error == cudaErrorInvalidHostPointer) return "host release error";
    if (error == cudaErrorInvalidDevicePointer) return "device release error";
    return "test device error";
}
cudaError_t cudaHostGetDevicePointer(void** out, void* host, unsigned int) {
    require(pinned.count(host) == 1, "mapping unowned host allocation");
    *out = host;
    return cudaSuccess;
}
cudaError_t cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t) { std::abort(); }

namespace maya::kernels {
// Scratch sizes are deliberately unremarkable: only the persistent QSA span may change.
uint64_t shared_expert_scratch_bytes(int64_t) { return 144; }
uint64_t qsa_decode_attn_scratch_floats(int64_t, const QsaShapes&) { return 256; }
size_t gr_workspace_init(const GrShapes&, void*, GrWorkspace&) { return 128; }
void build_rope_table(int rot, double, int cells, float* cos, float* sin) {
    if (failure == Failure::rope) {
        failure = Failure::none;
        throw std::bad_alloc();
    }
    std::fill_n(cos, cells * (rot / 2), 1.0f);
    std::fill_n(sin, cells * (rot / 2), 0.0f);
}
uint64_t kv_block_bytes(const QsaShapes& s, int fmt) {
    require(fmt == kKvInt8, "unexpected ring format");
    return s.page_size * kv_q8_bytes_per_cell(s);
}
void kv_ring_table(int32_t* table, int64_t pages, int64_t slots, void*) {
    for (int64_t i = 0; i < pages; ++i) table[i] = i % slots;
}
void kv_stream_reset(const KvStreamMap&, void*) { std::abort(); }
}  // namespace maya::kernels

int main() try {
    using namespace maya::core;
    ModelGeometry g;
    g.n_embd = 2048;
    g.n_layers = 40;
    g.n_head = 16;
    g.n_expert = 256;
    g.ssm_v_heads = 32;
    g.ssm_value_dim = g.ssm_state_size * g.ssm_v_heads;
    g.ssm_conv_channels = g.ssm_state_size * 2 * g.ssm_k_heads + g.ssm_value_dim;
    qsa_set_kv_int8(true);
    require(unsetenv("MAYA_KV_RING_OFF") == 0, "cannot enable the test draft ring");
    check_init_status(g, true, 0);
    for (int bad_upload : {0, 1, 2, 3})
        for (bool reuse : {false, true}) check_init_status(g, false, bad_upload, reuse);
    check_fresh_staging(g);
    for (const int k : {2, 3, 4, 22, 39}) {
        check_stage(g, qsa_stage_range(g, 0, k));
        check_stage(g, qsa_stage_range(g, k, g.n_layers));
    }
    check_stage(g, qsa_stage_range(g, 0, g.n_layers));
    check_replacement_failure(g, Failure::allocate);
    check_replacement_failure(g, Failure::upload);
    check_replacement_failure(g, Failure::rope);
    for (int host_failures : {1, -1})
        for (int device_failures : {1, -1}) check_failed_cleanup(g, host_failures, device_failures);
    check_discard_compacted_primary(g);
    for (bool fail_slab : {false, true}) check_original_release_failure(g, fail_slab);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
#endif
