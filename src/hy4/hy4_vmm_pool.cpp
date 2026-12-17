// 内置 CUDA VMM 显存池（hy4 引擎）— 复审修正版
// 开关：--vram-vmm-reserve-mb N（CLI，setenv 到 MAYA_HY4_VMM_RESERVE_MB）或直接设 env；
//       0/不设 = 关闭（所有调用回退真实 cudaMalloc/cudaFree/cudaMemGetInfo）。
// 口径：每卡池 = free − reserve_mb（向下 granularity 对齐，cuMemCreate 失败按 granularity 递减重试）。
// 按需建池：只在某卡第一次被 cudaMalloc/cudaMemGetInfo 触达时建该卡 arena，不碰引擎不用的卡。
// 链接：-Wl,--wrap=cudaMalloc -Wl,--wrap=cudaFree -Wl,--wrap=cudaMemGetInfo（仅 UNIX CUDA 构建）
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdarg>
#include <cstdint>
#include <mutex>
#include <vector>
#include <unordered_map>
#include <algorithm>

extern "C" cudaError_t __real_cudaMalloc(void**, size_t);
extern "C" cudaError_t __real_cudaFree(void*);
extern "C" cudaError_t __real_cudaMemGetInfo(size_t*, size_t*);

namespace {

constexpr size_t kAlign = 256;   // 子分配对齐

struct FreeBlock { size_t off, size; };
struct Pool {
    CUdeviceptr base = 0;
    size_t size = 0;
    size_t bump = 0;
    std::vector<FreeBlock> fr;   // 按 off 升序
    std::unordered_map<size_t, size_t> allocs;   // off -> size（host 元数据；device 内存 CPU 不可写）
    bool on = false;
    std::mutex mu;
    size_t used = 0, peak = 0;
    unsigned long n_alloc = 0, n_free = 0, n_oom = 0;
};

Pool* g_pools = nullptr;
size_t g_np = 0;
std::once_flag g_once;
std::mutex g_ens_mu;
std::vector<uint8_t> g_state;   // 0=未建, 1=on, 2=failed（按需建池）
long long g_reserve_mb = 0;
FILE* g_log = nullptr;

void logf(const char* fmt, ...) {
    FILE* f = g_log ? g_log : stderr;
    va_list ap;
    va_start(ap, fmt);
    vfprintf(f, fmt, ap);
    va_end(ap);
    fflush(f);
}

void config() {
    const char* rv = std::getenv("MAYA_HY4_VMM_RESERVE_MB");
    g_reserve_mb = rv && *rv ? std::atoll(rv) : 0;
    const char* lv = std::getenv("MAYA_HY4_VMM_LOG");
    if (lv && *lv) g_log = std::fopen(lv, "w");
    if (g_reserve_mb <= 0) return;
    if (g_reserve_mb < 192)
        logf("VMM pool: warning: reserve %lld MB < 192 (the engine needs ~150-160 MB beside the pool)\n", g_reserve_mb);
    if (cuInit(0) != CUDA_SUCCESS) { logf("VMM pool: cuInit failed\n"); g_reserve_mb = 0; return; }
    int n = 0;
    if (cuDeviceGetCount(&n) != CUDA_SUCCESS || n <= 0) { g_reserve_mb = 0; return; }
    try {
        g_pools = new Pool[(size_t) n];
        g_np = (size_t) n;
        g_state.assign((size_t) n, 0);
    } catch (...) {
        g_pools = nullptr; g_np = 0; g_reserve_mb = 0;
    }
}

// 只在该卡第一次被触达时建 arena（按需；引擎不用的卡不碰）
bool ensure(int d) {
    std::call_once(g_once, config);
    if (g_reserve_mb <= 0 || g_pools == nullptr || d < 0 || (size_t) d >= g_np) return false;
    std::lock_guard<std::mutex> lk(g_ens_mu);
    if (g_state[(size_t) d] == 1) return true;
    if (g_state[(size_t) d] == 2) return false;
    g_state[(size_t) d] = 2;   // 先置失败，成功后改 1（防重入/递归）
    int cur = 0;
    cudaGetDevice(&cur);
    cudaSetDevice(d);
    __real_cudaFree(0);   // 该卡的 primary context
    size_t freeb = 0, tot = 0;
    if (__real_cudaMemGetInfo(&freeb, &tot) != cudaSuccess) { cudaSetDevice(cur); return false; }
    const size_t reserve = (size_t) g_reserve_mb << 20;
    size_t want = freeb > reserve ? freeb - reserve : freeb;
    CUmemAllocationProp prop;
    std::memset(&prop, 0, sizeof prop);
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = d;
    prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_NONE;
    size_t gran = 0;
    if (cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || gran == 0)
        gran = 2u << 20;
    size_t sz = (want / gran) * gran;   // 用查出来的 granularity 向下对齐
    if (sz == 0) { logf("VMM pool: gpu %d size 0\n", d); cudaSetDevice(cur); return false; }
    CUdeviceptr addr = 0;
    CUmemGenericAllocationHandle h;
    CUresult r = CUDA_ERROR_OUT_OF_MEMORY;
    const size_t tried = sz;
    for (int tries = 0; tries < 64 && sz >= gran; ++tries) {
        r = cuMemCreate(&h, sz, &prop, 0);
        if (r == CUDA_SUCCESS) break;
        sz -= gran;
    }
    if (r != CUDA_SUCCESS) {
        logf("VMM pool: gpu %d create failed (tried %zu -> %zu) %d\n", d, tried, sz, (int) r);
        cudaSetDevice(cur);
        return false;
    }
    r = cuMemAddressReserve(&addr, sz, gran, 0, 0);
    if (r != CUDA_SUCCESS) { logf("VMM pool: gpu %d reserve failed %d\n", d, (int) r); cuMemRelease(h); cudaSetDevice(cur); return false; }
    r = cuMemMap(addr, sz, 0, h, 0);
    if (r != CUDA_SUCCESS) { logf("VMM pool: gpu %d map failed %d\n", d, (int) r); cuMemRelease(h); cuMemAddressFree(addr, sz); cudaSetDevice(cur); return false; }
    CUmemAccessDesc ad;
    std::memset(&ad, 0, sizeof ad);
    ad.location = prop.location;
    ad.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    r = cuMemSetAccess(addr, sz, &ad, 1);
    if (r != CUDA_SUCCESS) { logf("VMM pool: gpu %d setaccess failed %d\n", d, (int) r); cuMemUnmap(addr, sz); cuMemRelease(h); cuMemAddressFree(addr, sz); cudaSetDevice(cur); return false; }
    cuMemRelease(h);
    g_pools[(size_t) d].base = addr;
    g_pools[(size_t) d].size = sz;
    g_pools[(size_t) d].on = true;
    g_state[(size_t) d] = 1;
    logf("VMM pool: gpu %d arena base=0x%llx size=%zu (%.1f MB) free_before=%zu reserve=%lld MB\n", d,
         (unsigned long long) addr, sz, (double) sz / 1048576.0, freeb, g_reserve_mb);
    cudaSetDevice(cur);
    return true;
}

bool in_pool(const Pool& P, uintptr_t u) {
    return P.on && u >= (uintptr_t) P.base && u < (uintptr_t) P.base + P.size;
}

}  // namespace

extern "C" cudaError_t __wrap_cudaMalloc(void** p, size_t s) {
    if (p) *p = nullptr;   // 失败时不留陈旧指针
    std::call_once(g_once, config);
    int d = 0;
    cudaGetDevice(&d);
    if (!ensure(d)) return __real_cudaMalloc(p, s);
    Pool& P = g_pools[(size_t) d];
    std::lock_guard<std::mutex> lk(P.mu);
    if (s > P.size) { P.n_oom++; logf("VMM pool: OOM gpu %d need=%zu size=%zu\n", d, s, P.size); return cudaErrorMemoryAllocation; }
    size_t need = (s + kAlign - 1) & ~(kAlign - 1);
    if (need == 0) need = kAlign;
    for (size_t i = 0; i < P.fr.size(); ++i) {
        if (P.fr[i].size < need) continue;
        size_t off = P.fr[i].off;
        if (P.fr[i].size - need >= kAlign) {
            P.fr[i].off += need;
            P.fr[i].size -= need;
        } else {
            need = P.fr[i].size;
            P.fr.erase(P.fr.begin() + (long) i);
        }
        P.allocs[off] = need;
        *p = reinterpret_cast<void*>(P.base + off);
        P.used += need;
        P.n_alloc++;
        if (P.used > P.peak) P.peak = P.used;
        return cudaSuccess;
    }
    if (P.bump + need > P.size) {
        P.n_oom++;
        logf("VMM pool: OOM gpu %d need=%zu used=%zu size=%zu\n", d, need, P.used, P.size);
        return cudaErrorMemoryAllocation;
    }
    size_t off = P.bump;
    P.bump += need;
    P.allocs[off] = need;
    *p = reinterpret_cast<void*>(P.base + off);
    P.used += need;
    P.n_alloc++;
    if (P.used > P.peak) P.peak = P.used;
    return cudaSuccess;
}

extern "C" cudaError_t __wrap_cudaFree(void* p) {
    std::call_once(g_once, config);
    if (p == nullptr || g_pools == nullptr) return __real_cudaFree(p);
    const uintptr_t u = (uintptr_t) p;
    for (size_t d = 0; d < g_np; ++d) {
        Pool& P = g_pools[d];
        if (!in_pool(P, u)) continue;
        std::lock_guard<std::mutex> lk(P.mu);
        const size_t off = u - P.base;
        auto a = P.allocs.find(off);
        if (a == P.allocs.end()) {
            logf("VMM pool: free of unknown pool pointer %p (gpu %zu)\n", p, d);
            return cudaErrorInvalidValue;
        }
        const size_t need = a->second;
        P.allocs.erase(a);
        P.used -= need;
        P.n_free++;
        // 按地址插入 free list 并合并相邻
        size_t at = 0;
        while (at < P.fr.size() && P.fr[at].off < off) ++at;
        P.fr.insert(P.fr.begin() + (long) at, FreeBlock{off, need});
        if (at + 1 < P.fr.size() && P.fr[at].off + P.fr[at].size == P.fr[at + 1].off) {
            P.fr[at].size += P.fr[at + 1].size;
            P.fr.erase(P.fr.begin() + (long) (at + 1));
        }
        if (at > 0 && P.fr[at - 1].off + P.fr[at - 1].size == P.fr[at].off) {
            P.fr[at - 1].size += P.fr[at].size;
            P.fr.erase(P.fr.begin() + (long) at);
            at--;
        }
        // bump 顶端的空闲块回退（吸收相邻的 free 块）
        if (P.fr[at].off + P.fr[at].size == P.bump) {
            P.bump = P.fr[at].off;
            P.fr.erase(P.fr.begin() + (long) at);
            while (!P.fr.empty() && P.fr.back().off + P.fr.back().size == P.bump) {
                P.bump = P.fr.back().off;
                P.fr.pop_back();
            }
        }
        return cudaSuccess;
    }
    return __real_cudaFree(p);
}

extern "C" cudaError_t __wrap_cudaMemGetInfo(size_t* freeb, size_t* total) {
    std::call_once(g_once, config);
    int d = 0;
    cudaGetDevice(&d);
    if (!ensure(d)) return __real_cudaMemGetInfo(freeb, total);   // 该卡没池：回退真实值（不在池里报 0）
    Pool& P = g_pools[(size_t) d];
    std::lock_guard<std::mutex> lk(P.mu);
    size_t avail = P.size - P.bump;
    for (const FreeBlock& f : P.fr) avail += f.size;
    if (freeb) *freeb = avail;
    if (total) *total = P.size;
    return cudaSuccess;
}

// 进程退出时打印池统计（可移植的静态对象析构；SIGKILL 不会触发）
static struct PoolStatAtExit {
    ~PoolStatAtExit() {
        if (g_reserve_mb <= 0 || g_pools == nullptr) return;
        for (size_t d = 0; d < g_np; ++d) {
            const Pool& P = g_pools[d];
            if (!P.on) continue;
            logf("STAT gpu %zu used=%zu peak=%zu size=%zu allocs=%lu frees=%lu oom=%lu\n", d, P.used, P.peak,
                 P.size, P.n_alloc, P.n_free, P.n_oom);
        }
    }
} g_pool_stat_at_exit;
