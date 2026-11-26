// src/kernels/cuda/glm_kv_stream.cu - see include/maya/kernels/glm_kv_stream.hpp.
#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "maya/kernels/glm_kv_stream.hpp"

#include <cstdio>

namespace maya::kernels::glmf {
namespace {

constexpr int RT = kKvResolveBlock;

// Block-wide exclusive prefix sum of one int per thread (RT threads); `total` is the sum over the block.
inline int block_scan(int v, int *warp_sums, int &total) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int lane = item_ct1.get_local_id(2) & 31,
              w = item_ct1.get_local_id(2) >> 5;
    int x = v;
    for (int o = 1; o < 32; o <<= 1) {
        /*
        DPCT1108: '__shfl_up_sync' was migrated with the experimental feature
        masked sub_group function which may not be supported by all compilers or
        runtimes. You may need to adjust the code.
        */
        const int y = dpct::experimental::shift_sub_group_right(
            0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(), x,
            o);
        if (lane >= o) x += y;
    }
    if (lane == 31) warp_sums[w] = x;
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    if (w == 0) {
        int t = warp_sums[lane];
        for (int o = 1; o < 32; o <<= 1) {
            /*
            DPCT1108: '__shfl_up_sync' was migrated with the experimental
            feature masked sub_group function which may not be supported by all
            compilers or runtimes. You may need to adjust the code.
            */
            const int y = dpct::experimental::shift_sub_group_right(
                0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                t, o);
            if (lane >= o) t += y;
        }
        warp_sums[lane] = t;
    }
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    total = warp_sums[31];
    const int excl = x - v + (w > 0 ? warp_sums[w - 1] : 0);
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    return excl;
}

__dpct_inline__ void resolve_block(const KvStreamMap &m,
                                   const int *__restrict__ cells, int n_sel,
                                   int page, int *__restrict__ slot_cells);
// L1-6: the live count from the device (glm-dsa's decode graphs), else resolve_kernel's code
__dpct_inline__ void
resolve_dev_kernel(KvStreamMap m, const int *__restrict__ cells, int n_sel,
                   const int *__restrict__ n_sel_dev, int page,
                   int *__restrict__ slot_cells) {
    const int n = *n_sel_dev;
    resolve_block(m, cells, n < n_sel ? n : n_sel, page, slot_cells);
}
__dpct_inline__ void copy_block(const KvStreamMap &m,
                                const uint8_t *__restrict__ host,
                                uint8_t *__restrict__ slots, int len, int bx,
                                int nbx);
__dpct_inline__ void resolve_kernel(KvStreamMap m,
                                    const int *__restrict__ cells, int n_sel,
                                    int page, int *__restrict__ slot_cells) {
    resolve_block(m, cells, n_sel, page, slot_cells);
}
// several rows' resolves (each its own sequence's map) in one launch: a block a row, resolve_kernel's own code
__dpct_inline__ void resolve_rows_kernel(const KvResolveRows a, int page) {
    const int r =
        sycl::ext::oneapi::this_work_item::get_nd_item<3>().get_group(2);
    if (a.n_sel[r] <= 0) return;
    resolve_block(a.m[r], a.cells[r], a.n_sel[r], page, a.slot_cells[r]);
}
__dpct_inline__ void resolve_block(const KvStreamMap &m,
                                   const int *__restrict__ cells, int n_sel,
                                   int page, int *__restrict__ slot_cells) {
    /*
    DPCT1115: The sycl::ext::oneapi::group_local_memory_for_overwrite is
    used to allocate group-local memory at the none kernel functor scope of a
    work-group data parallel kernel. You may need to adjust the code.
    */
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &s_nmiss = *sycl::ext::oneapi::group_local_memory_for_overwrite<int>(
    sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_lookups = *sycl::ext::oneapi::group_local_memory_for_overwrite<int>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_cut = *sycl::ext::oneapi::group_local_memory_for_overwrite<int>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    /*
    DPCT1115: The sycl::ext::oneapi::group_local_memory_for_overwrite is
    used to allocate group-local memory at the none kernel functor scope of a
    work-group data parallel kernel. You may need to adjust the code.
    */
    auto &warp_sums =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<int[32]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int epoch = m.ctl[0] + 1;
    if (item_ct1.get_local_id(2) == 0) { s_nmiss = 0; s_lookups = 0; }
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    // 1. hits take this epoch and their reference bit; a missing block is claimed exactly once (-1 -> -2)
    int lookups = 0;
    for (int i = item_ct1.get_local_id(2); i < n_sel; i += RT) {
        const int c = cells[i];
        if (c < 0) continue;
        const int b = c / page;
        if (i > 0 && cells[i - 1] >= 0 && cells[i - 1] / page == b) continue;   // a pool's cells are adjacent: one lookup
        ++lookups;
        const int sl = m.page_table[b];
        if (sl >= 0) {
            m.slot_stamp[sl] = epoch;
            m.slot_ref[sl] = 1;
        } else if (sl == -1 && dpct::atomic_compare_exchange_strong<
                                   sycl::access::address_space::generic_space>(
                                   &m.page_table[b], -1, -2) == -1) {
            m.miss_block[dpct::atomic_fetch_add<
                sycl::access::address_space::generic_space>(&s_nmiss, 1)] = b;
        }
    }
    if (lookups > 0)
        dpct::atomic_fetch_add<sycl::access::address_space::generic_space>(
            &s_lookups,
            lookups); // most threads see none: skip the shared atomic
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    // 2. one victim per miss: a clock sweep from the hand. A slot this call uses (stamp == epoch) is never taken;
    //    a referenced one loses its bit as the hand passes it and is taken on the next pass.
    const int need = s_nmiss, n = (int) m.n_slots;
    int hand = m.ctl[1], got = 0;
    for (int scanned = 0; got < need && scanned < 3 * n; scanned += RT) {
        const int j = (int)(((long long)hand + item_ct1.get_local_id(2)) % n);
        const bool mine = m.slot_stamp[j] == epoch;
        const bool cand = !mine && (m.slot_block[j] < 0 || m.slot_ref[j] == 0);
        int total = 0;
        const int rank = block_scan(cand ? 1 : 0, warp_sums, total);
        const int want = need - got;
        if (item_ct1.get_local_id(2) == 0) s_cut = RT;
        /*
        DPCT1118: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
        if (cand && rank == want - 1) s_cut =
            item_ct1.get_local_id(2) +
            1; // the hand stops just past the last slot taken
        /*
        DPCT1118: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
        const int cut = s_cut;
        if (cand && rank < want) {
            m.miss_slot[got + rank] = j;
            m.slot_stamp[j] = epoch;   // taken: a sweep that wraps around must not take it twice
        } else if (item_ct1.get_local_id(2) < cut && !mine) {
            m.slot_ref[j] = 0;
        }
        got += total < want ? total : want;
        hand = (int) (((long long) hand + cut) % n);
        /*
        DPCT1118: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
    }
    // 3. re-point the table; the copy kernel fills the slots
    const int placed = got < need ? got : need;
    for (int k = item_ct1.get_local_id(2); k < need; k += RT) {
        const int b = m.miss_block[k];
        if (k >= placed) { m.page_table[b] = -1; continue; }   // overflow: never happens with a legal n_slots
        const int sl = m.miss_slot[k];
        const int old = m.slot_block[sl];
        if (old >= 0) m.page_table[old] = -1;
        m.slot_block[sl] = b;
        m.slot_stamp[sl] = epoch;
        m.slot_ref[sl] = 1;
        m.page_table[b] = sl;
    }
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    // 4. the selection in slot rows (a block an overflow left out reads as padding)
    for (int i = item_ct1.get_local_id(2); i < n_sel; i += RT) {
        const int c = cells[i];
        const int sl = c < 0 ? -1 : m.page_table[c / page];
        slot_cells[i] = sl < 0 ? -1 : sl * page + c % page;
    }
    if (item_ct1.get_local_id(2) == 0) {
        m.ctl[0] = epoch;
        m.ctl[1] = hand;
        m.ctl[2] = placed;
        if (placed < need) m.ctl[3] = 1;
        unsigned long long* c = reinterpret_cast<unsigned long long*>(m.ctl + 4);
        c[0] += (unsigned long long) placed;
        c[1] += (unsigned long long) s_lookups;
        c[2] += 1ull;
    }
}

// One block per missed block (grid-stride): its rows from the host copy into its slot, 16 B per thread.
__dpct_inline__ void copy_kernel(KvStreamMap m,
                                 const uint8_t *__restrict__ host,
                                 uint8_t *__restrict__ slots, int len) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    copy_block(m, host, slots, len, item_ct1.get_group(2),
               item_ct1.get_group_range(2));
}
// the rows' copies in one launch: blockIdx.y the row (its copy_kernel's blocks; none for a row that resolved nothing)
__dpct_inline__ void copy_rows_kernel(const KvResolveRows a, int len) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int r = item_ct1.get_group(1);
    if (a.n_sel[r] <= 0) return;
    copy_block(a.m[r], a.host[r], a.slots[r], len, item_ct1.get_group(2),
               item_ct1.get_group_range(2));
}
__dpct_inline__ void copy_block(const KvStreamMap &m,
                                const uint8_t *__restrict__ host,
                                uint8_t *__restrict__ slots, int len, int bx,
                                int nbx) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int need = m.ctl[2];
    for (int k = bx; k < need; k += nbx) {
        const long long b = m.miss_block[k], sl = m.miss_slot[k];
        const sycl::uint4 *src =
            reinterpret_cast<const sycl::uint4 *>(host + b * len);
        sycl::uint4 *dst = reinterpret_cast<sycl::uint4 *>(slots + sl * len);
#pragma unroll
        for (int i = item_ct1.get_local_id(2); i < len / 16;
             i += item_ct1.get_local_range(2)) dst[i] = src[i];
    }
}

}  // namespace

void glm_kv_resolve_rows(const KvResolveRows &a, int n, int row_bytes, int page,
                         dpct::queue_ptr s) {
    if (n < 1) return;
    /*
    DPCT1049: The work-group size passed to the SYCL kernel may exceed the
    limit. To get the device limit, query info::device::max_work_group_size.
    Adjust the work-group size if needed.
    */
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class resolve_rows_kernel_60206b>>(
            sycl::nd_range<3>(sycl::range(1, 1, n) * sycl::range(1, 1, RT),
                              sycl::range(1, 1, RT)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                resolve_rows_kernel(a, page);
            });
    }
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->submit([&](sycl::handler &cgh) {
            auto page_row_bytes_ct1 = page * row_bytes;

            cgh.parallel_for<dpct_kernel_name<class copy_rows_kernel_bf4c0f>>(
                sycl::nd_range<3>(sycl::range(1, (unsigned)n, 96) *
                                      sycl::range(1, 1, 128),
                                  sycl::range(1, 1, 128)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    copy_rows_kernel(a, page_row_bytes_ct1);
                });
        });
    }
    /*
    DPCT1010: SYCL uses exceptions to report errors and does not use the
    error codes. The cudaGetLastError function call was replaced with 0. You
    need to rewrite this code.
    */
    const dpct::err0 e = 0;
    /*
    DPCT1009: SYCL reports errors using exceptions and does not use error
    codes. Please replace the "get_error_string_dummy(...)" with a real
    error-handling function.
    */
}

void glm_kv_resolve(const KvStreamMap &m, const uint8_t *host, uint8_t *slots,
                    int row_bytes, int page, const int *cells, int n_sel,
                    int *slot_cells, dpct::queue_ptr s) {
    if (n_sel <= 0) return;
    /*
    DPCT1049: The work-group size passed to the SYCL kernel may exceed the
    limit. To get the device limit, query info::device::max_work_group_size.
    Adjust the work-group size if needed.
    */
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class resolve_kernel_68a57f>>(
            sycl::nd_range<3>(sycl::range(1, 1, RT), sycl::range(1, 1, RT)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                resolve_kernel(m, cells, n_sel, page, slot_cells);
            });
    }
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->submit([&](sycl::handler &cgh) {
            auto page_row_bytes_ct3 = page * row_bytes;

            cgh.parallel_for<dpct_kernel_name<class copy_kernel_c7ff62>>(
                sycl::nd_range<3>(sycl::range(1, 1, 96) *
                                      sycl::range(1, 1, 128),
                                  sycl::range(1, 1, 128)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    copy_kernel(m, host, slots, page_row_bytes_ct3);
                });
        });
    }
    /*
    DPCT1010: SYCL uses exceptions to report errors and does not use the
    error codes. The cudaGetLastError function call was replaced with 0. You
    need to rewrite this code.
    */
    const dpct::err0 e = 0;
    /*
    DPCT1009: SYCL reports errors using exceptions and does not use error
    codes. Please replace the "get_error_string_dummy(...)" with a real
    error-handling function.
    */
}

void glm_kv_resolve_dev(const KvStreamMap &m, const uint8_t *host,
                        uint8_t *slots, int row_bytes, int page,
                        const int *cells, int n_sel, const int *n_sel_dev,
                        int *slot_cells, dpct::queue_ptr s) {
    if (n_sel <= 0) return;
    /*
    DPCT1049: The work-group size passed to the SYCL kernel may exceed the
    limit. To get the device limit, query info::device::max_work_group_size.
    Adjust the work-group size if needed.
    */
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class resolve_dev_kernel_f60d2e>>(
            sycl::nd_range<3>(sycl::range(1, 1, RT), sycl::range(1, 1, RT)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                resolve_dev_kernel(m, cells, n_sel, n_sel_dev, page,
                                   slot_cells);
            });
    }
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->submit([&](sycl::handler &cgh) {
            auto page_row_bytes_ct3 = page * row_bytes;

            cgh.parallel_for<dpct_kernel_name<class copy_kernel_71e03c>>(
                sycl::nd_range<3>(sycl::range(1, 1, 96) *
                                      sycl::range(1, 1, 128),
                                  sycl::range(1, 1, 128)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    copy_kernel(m, host, slots, page_row_bytes_ct3);
                });
        });
    }
    /*
    DPCT1010: SYCL uses exceptions to report errors and does not use the
    error codes. The cudaGetLastError function call was replaced with 0. You
    need to rewrite this code.
    */
    const dpct::err0 e = 0;
    /*
    DPCT1009: SYCL reports errors using exceptions and does not use error
    codes. Please replace the "get_error_string_dummy(...)" with a real
    error-handling function.
    */
}
namespace {
__dpct_inline__ void pull_kernel(sycl::uint4 *__restrict__ dst,
                                 const sycl::uint4 *__restrict__ src,
                                 size_t n) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
#pragma unroll
    for (size_t i =
             (size_t)item_ct1.get_group(2) * item_ct1.get_local_range(2) +
             item_ct1.get_local_id(2);
         i < n;
         i += (size_t)item_ct1.get_group_range(2) * item_ct1.get_local_range(2))
        dst[i] = src[i];
}
}  // namespace
void glm_kv_pull(uint8_t *dst, const uint8_t *src_mapped, size_t bytes,
                 dpct::queue_ptr s) {
    if (bytes < 16) return;
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->submit([&](sycl::handler &cgh) {
            auto bytes_ct2 = bytes / 16;

            cgh.parallel_for<dpct_kernel_name<class pull_kernel_276cc4>>(
                sycl::nd_range<3>(sycl::range(1, 1, 320) *
                                      sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    pull_kernel((sycl::uint4 *)dst,
                                (const sycl::uint4 *)src_mapped, bytes_ct2);
                });
        });
    }
    /*
    DPCT1010: SYCL uses exceptions to report errors and does not use the
    error codes. The cudaGetLastError function call was replaced with 0. You
    need to rewrite this code.
    */
    const dpct::err0 e = 0;
    /*
    DPCT1009: SYCL reports errors using exceptions and does not use error
    codes. Please replace the "get_error_string_dummy(...)" with a real
    error-handling function.
    */
}
void glm_kv_copy_misses(const KvStreamMap &m, const uint8_t *host,
                        uint8_t *slots, int row_bytes, int page,
                        dpct::queue_ptr s) {
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->submit([&](sycl::handler &cgh) {
            auto page_row_bytes_ct3 = page * row_bytes;

            cgh.parallel_for<dpct_kernel_name<class copy_kernel_f1e72c>>(
                sycl::nd_range<3>(sycl::range(1, 1, 96) *
                                      sycl::range(1, 1, 128),
                                  sycl::range(1, 1, 128)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    copy_kernel(m, host, slots, page_row_bytes_ct3);
                });
        });
    }
    /*
    DPCT1010: SYCL uses exceptions to report errors and does not use the
    error codes. The cudaGetLastError function call was replaced with 0. You
    need to rewrite this code.
    */
    const dpct::err0 e = 0;
    /*
    DPCT1009: SYCL reports errors using exceptions and does not use error
    codes. Please replace the "get_error_string_dummy(...)" with a real
    error-handling function.
    */
}
}  // namespace maya::kernels::glmf
