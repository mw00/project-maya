// src/ds4/ds4_fitq_pack.hpp - FITQ 1.0 pack metadata loader & TP4 sharding helpers for maya-ds4.
//
// Reads <pack>/fitq.txt (produced by tools/ds4/pack_fitq.py) and provides:
//   - Zero-copy lookup of FITQ matrix entries (packed t2..t6 and plain8)
//   - Exact TP4 slicing along output rows (cols=true) OR input K-columns (cols=false)
//   - Routed expert contiguous blob assembly & TP4 member blob extraction (gate/up row-slice, down K-col-slice)
#pragma once

#include "ds4_fitq_format.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace maya::ds4::fitq {

struct PackEntry {
    int8_t   code          = kPlain8;
    int      file          = 0;
    int32_t  n             = 0;
    int32_t  k             = 0;
    int32_t  rot_in        = 1;
    int32_t  rot_out       = 1;
    float    unit          = 1.0f;
    int32_t  centre256     = 32768;
    uint64_t off_streams   = 0;
    uint64_t bytes_streams = 0;
    uint64_t off_s_row     = 0;
    uint64_t bytes_s_row   = 0;
    uint64_t off_out_signs = 0;
    uint64_t bytes_out_signs = 0;
    uint64_t off_in_signs  = 0;
    uint64_t bytes_in_signs = 0;
    int32_t  in_bit_off    = 0;
    int32_t  out_bit_off   = 0;
};

struct FitqPackIndex {
    std::unordered_map<std::string, PackEntry> entries;

    bool load(const std::string& path, std::string& err) {
        std::FILE* f = std::fopen(path.c_str(), "r");
        if (!f) {
            err = path + ": not found";
            return false;
        }
        std::vector<char> buf(1 << 16);
        while (std::fgets(buf.data(), (int) buf.size(), f) != nullptr) {
            char* s = buf.data();
            if (s[0] != 'f' || s[1] != ' ') continue;
            char name[512];
            int code_i = 0, file = 0, N = 0, K = 0, rin = 1, rout = 1, c256 = 32768, ibo = 0, obo = 0;
            double unit_d = 1.0;
            unsigned long long ost = 0, nst = 0, osr = 0, nsr = 0, oos = 0, nos = 0, ois = 0, nis = 0;
            const int got = std::sscanf(
                s + 2,
                "%511s %d %d %d %d %d %d %lf %d %llu %llu %llu %llu %llu %llu %llu %llu %d %d",
                name, &code_i, &file, &N, &K, &rin, &rout, &unit_d, &c256,
                &ost, &nst, &osr, &nsr, &oos, &nos, &ois, &nis, &ibo, &obo);
            if (got < 17) continue;
            if (code_i < -128 || code_i > 127 || !code_known((int8_t) code_i)) {
                err = path + ": " + name + ": FITQ code id " + std::to_string(code_i) +
                      " is not one this build reads (-1 plain8, 0..6 t2..t6)";
                std::fclose(f);
                return false;
            }
            if (code_i >= 0 && c256 != code_spec((int8_t) code_i)->centre256) {
                err = path + ": " + name + ": centre256 " + std::to_string(c256) + " does not match code " +
                      code_name((int8_t) code_i) + " (" + std::to_string(code_spec((int8_t) code_i)->centre256) + ")";
                std::fclose(f);
                return false;
            }
            PackEntry e{};
            e.code            = (int8_t) code_i;
            e.file            = file;
            e.n               = N;
            e.k               = K;
            e.rot_in          = rin;
            e.rot_out         = rout;
            e.unit            = (float) unit_d;
            e.centre256       = c256;
            e.off_streams     = (uint64_t) ost;
            e.bytes_streams   = (uint64_t) nst;
            e.off_s_row       = (uint64_t) osr;
            e.bytes_s_row     = (uint64_t) nsr;
            e.off_out_signs   = (uint64_t) oos;
            e.bytes_out_signs = (uint64_t) nos;
            e.off_in_signs    = (uint64_t) ois;
            e.bytes_in_signs  = (uint64_t) nis;
            e.in_bit_off      = got >= 18 ? ibo : 0;
            e.out_bit_off     = got >= 19 ? obo : 0;
            entries.emplace(name, e);
        }
        std::fclose(f);
        return true;
    }

    const PackEntry* get(const std::string& name) const {
        auto it = entries.find(name);
        return it == entries.end() ? nullptr : &it->second;
    }
};

// Explicit TP ranges use the routed FFN split. Match mat()'s lookup order for each projection:
// plain8 and packed matrices live in fitq.txt, exact weights in tensors.txt.
template <class Pack>
inline bool shared_expert_fits(const Pack& pack, const std::string& prefix, int ff, int dim) {
    const auto* gate = pack.fitq_idx.get(prefix + "w1");
    const auto* down = pack.fitq_idx.get(prefix + "w2");
    const auto* up   = pack.fitq_idx.get(prefix + "w3");
    if (!gate && !down && !up) {
        // Preserve the original width check for dense-only packs.
        const auto* w = pack.get(prefix + "w1.weight");
        return w && w->shape.size() == 2 && w->shape[0] == ff;
    }
    auto matches = [&](const PackEntry* entry, const char* name, int n, int k) {
        if (entry) return entry->n == n && entry->k == k;
        const auto* w = pack.get(prefix + name);
        return w && w->shape.size() == 2 && w->shape[0] == n && w->shape[1] == k;
    };
    return matches(gate, "w1.weight", ff, dim) && matches(down, "w2.weight", dim, ff) &&
           matches(up, "w3.weight", ff, dim);
}

// Build a zero-copy host FitqMatDesc directly from an mmap'd file base pointer and PackEntry.
inline FitqMatDesc entry_host_desc(const PackEntry& e, const uint8_t* file_base) {
    FitqMatDesc d{};
    d.streams     = file_base + e.off_streams;
    d.s_row       = reinterpret_cast<const uint16_t*>(file_base + e.off_s_row);
    d.out_signs   = e.bytes_out_signs > 0 ? reinterpret_cast<const uint32_t*>(file_base + e.off_out_signs) : nullptr;
    d.in_signs    = e.bytes_in_signs > 0 ? reinterpret_cast<const uint32_t*>(file_base + e.off_in_signs) : nullptr;
    d.n           = e.n;
    d.k           = e.k;
    d.rot_in      = e.rot_in;
    d.rot_out     = e.rot_out;
    d.code        = e.code;
    d.unit        = e.unit;
    d.centre256   = e.centre256;
    d.in_bit_off  = e.in_bit_off;
    d.out_bit_off = e.out_bit_off;
    return d;
}

// Copy K-column slice [k0, k0 + kn) from packed/plain8 streams [N, K] into dst (size streams_bytes(code, N, kn)).
// Requires k0, kn multiples of 16 (and multiples of rot_in for exactness).
inline void slice_streams_k(int8_t code, const uint8_t* src, int32_t N, int32_t K, int32_t k0, int32_t kn,
                            uint8_t* dst) {
    if (code == kPlain8) {
        for (int32_t r = 0; r < N; ++r) {
            std::memcpy(dst + (size_t) r * (size_t) kn, src + (size_t) r * (size_t) K + (size_t) k0, (size_t) kn);
        }
        return;
    }
    const size_t tb      = tile_bytes(code);
    const size_t src_str = (size_t) (K / 16) * tb;
    const size_t dst_str = (size_t) (kn / 16) * tb;
    const size_t t_off   = (size_t) (k0 / 16) * tb;
    const int32_t n_strips = N / 16;
    for (int32_t s = 0; s < n_strips; ++s) {
        std::memcpy(dst + (size_t) s * dst_str, src + (size_t) s * src_str + t_off, dst_str);
    }
}

// Assemble one full routed FITQ expert blob (layout `lay`) directly from mmap'd file base pointers + 3 PackEntries.
// Optional metadata pointers in RAM/THP (avoids reading dropped .fitq mmap pages for s_row/out_signs/down.in_signs!)
struct MetaOv {
    const uint16_t* s_row[3]     = {nullptr, nullptr, nullptr};
    const uint32_t* out_signs[3] = {nullptr, nullptr, nullptr};
    const uint32_t* d_in_signs   = nullptr;
};

// Optional streams_ov[4] = {gate, up, down_lo, down_hi} reads streams from RAM (e.g. NUMA-split arenas) instead of mmap.
inline void pack_expert_blob_from_mmap(const FitqExpertLayout& lay, const PackEntry* e[3],
                                       const uint8_t* file_base[3], uint8_t* dst,
                                       const uint8_t* const streams_ov[4] = nullptr,
                                       const MetaOv* meta_ov = nullptr) {
    auto zero_pad = [&](size_t end) {
        const size_t aligned = align64(end);
        if (aligned > end) std::memset(dst + end, 0, aligned - end);
    };
    for (int r = 0; r < 3; ++r) {
        const PackEntry& pe = *e[r];
        const uint8_t* fb   = file_base[r];
        if (r < 2 && streams_ov != nullptr && streams_ov[r] != nullptr) {
            std::memcpy(dst + lay.off_streams[r], streams_ov[r], (size_t) pe.bytes_streams);
        } else if (r == 2 && streams_ov != nullptr && streams_ov[2] != nullptr && streams_ov[3] != nullptr) {
            const size_t sd = strip_bytes(pe.code, pe.k);
            const size_t d0_b = (size_t) (((pe.n / 128) / 2) * 8) * sd;
            std::memcpy(dst + lay.off_streams[2], streams_ov[2], d0_b);
            std::memcpy(dst + lay.off_streams[2] + d0_b, streams_ov[3], (size_t) pe.bytes_streams - d0_b);
        } else {
            std::memcpy(dst + lay.off_streams[r], fb + pe.off_streams, (size_t) pe.bytes_streams);
        }
        zero_pad(lay.off_streams[r] + (size_t) pe.bytes_streams);
        const void* sr_src = (meta_ov != nullptr && meta_ov->s_row[r] != nullptr)
                                 ? (const void*) meta_ov->s_row[r]
                                 : (const void*) (fb + pe.off_s_row);
        std::memcpy(dst + lay.off_s_row[r], sr_src, (size_t) pe.bytes_s_row);
        zero_pad(lay.off_s_row[r] + (size_t) pe.bytes_s_row);
        if (lay.off_out_signs[r] != ~size_t{0} && pe.bytes_out_signs > 0) {
            const void* os_src = (meta_ov != nullptr && meta_ov->out_signs[r] != nullptr)
                                     ? (const void*) meta_ov->out_signs[r]
                                     : (const void*) (fb + pe.off_out_signs);
            std::memcpy(dst + lay.off_out_signs[r], os_src, (size_t) pe.bytes_out_signs);
            zero_pad(lay.off_out_signs[r] + (size_t) pe.bytes_out_signs);
        }
        if (lay.off_in_signs[r] != ~size_t{0} && pe.bytes_in_signs > 0) {
            const void* is_src = (r == 2 && meta_ov != nullptr && meta_ov->d_in_signs != nullptr)
                                     ? (const void*) meta_ov->d_in_signs
                                     : (const void*) (fb + pe.off_in_signs);
            std::memcpy(dst + lay.off_in_signs[r], is_src, (size_t) pe.bytes_in_signs);
            zero_pad(lay.off_in_signs[r] + (size_t) pe.bytes_in_signs);
        }
    }
}

// Extract TP rank's FFN slice [ff0, ff0 + ffn) from a full expert blob (full_lay, D, FF)
// into a member blob (part_lay, D, ffn). Both ff0 and ffn must be multiples of 128!
//   - gate (role 0) & up (role 1): contiguous row slice [ff0, ff0 + ffn)
//   - down (role 2): K-column slice [ff0, ff0 + ffn) + in_signs words [ff0/32 .. (ff0+ffn)/32)
inline void slice_expert_blob_tp(const FitqExpertLayout& full_lay, const uint8_t* full_blob, int32_t D, int32_t FF,
                                 const FitqExpertLayout& part_lay, int32_t ff0, int32_t ffn, uint8_t* part_blob) {
    // Roles 0 (gate) and 1 (up): output row slice [ff0, ff0 + ffn)
    for (int r = 0; r < 2; ++r) {
        const size_t sstr = strip_bytes(full_lay.code[r], D);
        const size_t off_st = (size_t) (ff0 / 16) * sstr;
        const size_t nb_st  = (size_t) (ffn / 16) * sstr;
        std::memcpy(part_blob + part_lay.off_streams[r], full_blob + full_lay.off_streams[r] + off_st, nb_st);
        std::memcpy(part_blob + part_lay.off_s_row[r],
                    full_blob + full_lay.off_s_row[r] + (size_t) ff0 * sizeof(uint16_t),
                    (size_t) ffn * sizeof(uint16_t));
        if (part_lay.off_out_signs[r] != ~size_t{0}) {
            std::memcpy(part_blob + part_lay.off_out_signs[r],
                        full_blob + full_lay.off_out_signs[r] + (size_t) (ff0 / 32) * sizeof(uint32_t),
                        (size_t) (ffn / 32) * sizeof(uint32_t));
        }
        if (part_lay.off_in_signs[r] != ~size_t{0}) {
            std::memcpy(part_blob + part_lay.off_in_signs[r], full_blob + full_lay.off_in_signs[r],
                        (size_t) (D / 32) * sizeof(uint32_t));
        }
    }
    // Role 2 (down [D, FF]): input K-column slice [ff0, ff0 + ffn)
    slice_streams_k(full_lay.code[2], full_blob + full_lay.off_streams[2], D, FF, ff0, ffn,
                    part_blob + part_lay.off_streams[2]);
    std::memcpy(part_blob + part_lay.off_s_row[2], full_blob + full_lay.off_s_row[2],
                (size_t) D * sizeof(uint16_t));
    if (part_lay.off_out_signs[2] != ~size_t{0}) {
        std::memcpy(part_blob + part_lay.off_out_signs[2], full_blob + full_lay.off_out_signs[2],
                    (size_t) (D / 32) * sizeof(uint32_t));
    }
    if (part_lay.off_in_signs[2] != ~size_t{0}) {
        std::memcpy(part_blob + part_lay.off_in_signs[2],
                    full_blob + full_lay.off_in_signs[2] + (size_t) (ff0 / 32) * sizeof(uint32_t),
                    (size_t) (ffn / 32) * sizeof(uint32_t));
    }
}

// Extract TP rank's FFN slice directly from mmap'd file pointers (zero full-blob staging!)
// Optional streams_ov[4] = {gate, up, down_lo, down_hi} and meta_ov read from RAM/THP arenas instead of mmap.
inline void pack_expert_part_from_mmap(const FitqExpertLayout& part_lay, const PackEntry* e[3],
                                       const uint8_t* file_base[3], int32_t D, int32_t FF,
                                       int32_t ff0, int32_t ffn, uint8_t* part_blob,
                                       const uint8_t* const streams_ov[4] = nullptr,
                                       const MetaOv* meta_ov = nullptr) {
    auto zero_pad = [&](size_t end) {
        const size_t aligned = align64(end);
        if (aligned > end) std::memset(part_blob + end, 0, aligned - end);
    };
    for (int r = 0; r < 2; ++r) {
        const PackEntry& pe = *e[r];
        const uint8_t* fb   = file_base[r];
        const uint8_t* src_s = (streams_ov != nullptr && streams_ov[r] != nullptr) ? streams_ov[r] : (fb + pe.off_streams);
        const size_t sstr   = strip_bytes(pe.code, D);
        const size_t nb_st  = (size_t) (ffn / 16) * sstr;
        std::memcpy(part_blob + part_lay.off_streams[r], src_s + (size_t) (ff0 / 16) * sstr, nb_st);
        zero_pad(part_lay.off_streams[r] + nb_st);
        const size_t nb_sr  = (size_t) ffn * sizeof(uint16_t);
        const uint8_t* sr_base = (meta_ov != nullptr && meta_ov->s_row[r] != nullptr)
                                     ? reinterpret_cast<const uint8_t*>(meta_ov->s_row[r])
                                     : (fb + pe.off_s_row);
        std::memcpy(part_blob + part_lay.off_s_row[r], sr_base + (size_t) ff0 * sizeof(uint16_t), nb_sr);
        zero_pad(part_lay.off_s_row[r] + nb_sr);
        if (part_lay.off_out_signs[r] != ~size_t{0} && pe.bytes_out_signs > 0) {
            const size_t nb = (size_t) (ffn / 32) * sizeof(uint32_t);
            const uint8_t* os_base = (meta_ov != nullptr && meta_ov->out_signs[r] != nullptr)
                                         ? reinterpret_cast<const uint8_t*>(meta_ov->out_signs[r])
                                         : (fb + pe.off_out_signs);
            std::memcpy(part_blob + part_lay.off_out_signs[r],
                        os_base + (size_t) (ff0 / 32) * sizeof(uint32_t), nb);
            zero_pad(part_lay.off_out_signs[r] + nb);
        }
        if (part_lay.off_in_signs[r] != ~size_t{0} && pe.bytes_in_signs > 0) {
            const size_t nb = (size_t) (D / 32) * sizeof(uint32_t);
            std::memcpy(part_blob + part_lay.off_in_signs[r], fb + pe.off_in_signs, nb);
            zero_pad(part_lay.off_in_signs[r] + nb);
        }
    }
    const PackEntry& pd = *e[2];
    const uint8_t* fbd  = file_base[2];
    const size_t nb_d_st = streams_bytes(pd.code, D, ffn);
    if (streams_ov != nullptr && streams_ov[2] != nullptr && streams_ov[3] != nullptr) {
        const int32_t d0_rows = ((D / 128) / 2) * 128;
        slice_streams_k(pd.code, streams_ov[2], d0_rows, FF, ff0, ffn, part_blob + part_lay.off_streams[2]);
        slice_streams_k(pd.code, streams_ov[3], D - d0_rows, FF, ff0, ffn,
                        part_blob + part_lay.off_streams[2] + streams_bytes(pd.code, d0_rows, ffn));
    } else {
        slice_streams_k(pd.code, fbd + pd.off_streams, D, FF, ff0, ffn, part_blob + part_lay.off_streams[2]);
    }
    zero_pad(part_lay.off_streams[2] + nb_d_st);
    const size_t nb_d_sr = (size_t) D * sizeof(uint16_t);
    const void* dsr_src = (meta_ov != nullptr && meta_ov->s_row[2] != nullptr)
                              ? (const void*) meta_ov->s_row[2]
                              : (const void*) (fbd + pd.off_s_row);
    std::memcpy(part_blob + part_lay.off_s_row[2], dsr_src, nb_d_sr);
    zero_pad(part_lay.off_s_row[2] + nb_d_sr);
    if (part_lay.off_out_signs[2] != ~size_t{0} && pd.bytes_out_signs > 0) {
        const size_t nb = (size_t) (D / 32) * sizeof(uint32_t);
        const void* dos_src = (meta_ov != nullptr && meta_ov->out_signs[2] != nullptr)
                                  ? (const void*) meta_ov->out_signs[2]
                                  : (const void*) (fbd + pd.off_out_signs);
        std::memcpy(part_blob + part_lay.off_out_signs[2], dos_src, nb);
        zero_pad(part_lay.off_out_signs[2] + nb);
    }
    if (part_lay.off_in_signs[2] != ~size_t{0} && pd.bytes_in_signs > 0) {
        const size_t nb = (size_t) (ffn / 32) * sizeof(uint32_t);
        const uint8_t* dis_base = (meta_ov != nullptr && meta_ov->d_in_signs != nullptr)
                                      ? reinterpret_cast<const uint8_t*>(meta_ov->d_in_signs)
                                      : (fbd + pd.off_in_signs);
        std::memcpy(part_blob + part_lay.off_in_signs[2],
                    dis_base + (size_t) (ff0 / 32) * sizeof(uint32_t), nb);
        zero_pad(part_lay.off_in_signs[2] + nb);
    }
}

}  // namespace maya::ds4::fitq
