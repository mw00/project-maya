// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
// Spec: docs/maya-core/SPEC.md
// Project Maya - Maya-Core
//
// Loader of vision projector (mmproj) GGUFs across all 6 vision-capable model families
// (qwen3vl_merger, inkling2v, pixtral/nemochonk, glm4v/glm5next, moonvit, hy_v4_flash)
// plus DeepSeek-V4.1 vision.json + sibling vision.bin companions. See q4_mmproj.h.

#include "q4_mmproj.h"

#include "q4_check.h"
#include "q4_quant.h"

#include <algorithm>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <limits>
#include <map>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(_WIN32)
#    include <windows.h>
#else
#    include <cerrno>
#    include <fcntl.h>
#    include <sys/mman.h>
#    include <sys/stat.h>
#    include <unistd.h>
#endif

namespace q4 {

const char * mmproj_family_name(mmproj_family f) {
    switch (f) {
        case mmproj_family::qwen3vl_merger: return "qwen3vl_merger";
        case mmproj_family::inkling2v:      return "inkling2v";
        case mmproj_family::pixtral:        return "pixtral";
        case mmproj_family::glm4v:          return "glm4v";
        case mmproj_family::moonvit:        return "moonvit";
        case mmproj_family::hy_v4_flash:    return "hy_v4_flash";
    }
    return "unknown";
}

namespace {

std::string fmt(const char * f, ...) {
    char    buf[1024];
    va_list ap;
    va_start(ap, f);
    std::vsnprintf(buf, sizeof(buf), f, ap);
    va_end(ap);
    return buf;
}

std::string shape_of(const gguf_tensor & t) {
    std::string s = "[";
    for (uint32_t d = 0; d < t.n_dims; ++d) {
        s += fmt("%s%lld", d ? ", " : "", (long long) t.ne[d]);
    }
    return s + "]";
}

std::string blk(uint32_t il, const char * what) { return fmt("v.blk.%u.%s", il, what); }
std::string nc_blk(uint32_t il, const char * what) {
    return fmt("vision_encoder.transformer.layers.%u.%s", il, what);
}

bool parse_projector_family(const std::string & proj, mmproj_family & out) {
    if (proj == "qwen3vl_merger") {
        out = mmproj_family::qwen3vl_merger;
        return true;
    }
    if (proj == "hy_v4_flash") {
        out = mmproj_family::hy_v4_flash;
        return true;
    }
    if (proj == "inkling2v" || proj == "ik2_merger") {
        out = mmproj_family::inkling2v;
        return true;
    }
    if (proj == "pixtral" || proj == "nemochonk" || proj == "patch_merge") {
        out = mmproj_family::pixtral;
        return true;
    }
    if (proj == "glm4v" || proj == "glm53_merger" || proj == "siglip_merger" ||
        proj == "glm5next" || proj == "glm5-next" || proj == "glm53" || proj == "glm-dsa") {
        out = mmproj_family::glm4v;
        return true;
    }
    if (proj == "moonvit" || proj == "deepseek_vl" || proj == "ds4_merger" || proj == "deepseek41v") {
        out = mmproj_family::moonvit;
        return true;
    }
    return false;
}

bool ends_with_ascii_ci(const std::string & s, const char * suffix) {
    const size_t n = std::strlen(suffix);
    if (s.size() < n) return false;
    const size_t off = s.size() - n;
    for (size_t i = 0; i < n; ++i) {
        const unsigned char a = static_cast<unsigned char>(s[off + i]);
        const unsigned char b = static_cast<unsigned char>(suffix[i]);
        if (std::tolower(a) != std::tolower(b)) return false;
    }
    return true;
}

bool check_vision_path_safe(const std::string & raw_path, std::string & err_out) {
    err_out.clear();
    if (raw_path.empty()) {
        err_out = "empty vision companion path";
        return false;
    }
    for (unsigned char ch : raw_path) {
        if (ch == '\0' || ch < 0x20u || ch == 0x7fu) {
            err_out = "control or NUL byte in vision companion path";
            return false;
        }
    }
    size_t pos = 0;
    while (pos <= raw_path.size()) {
        size_t sep = raw_path.find_first_of("/\\", pos);
        if (sep == std::string::npos) sep = raw_path.size();
        const std::string seg = raw_path.substr(pos, sep - pos);
        if (seg == "..") {
            err_out = "path traversal segment '..' is not allowed in vision companion path";
            return false;
        }
        if (sep == raw_path.size()) break;
        pos = sep + 1u;
    }
    return true;
}

bool check_no_duplicate_json_keys(const check::json & v, int depth, std::string & err_out) {
    if (depth > 32) {
        err_out = "vision.json exceeds maximum nesting depth";
        return false;
    }
    if (v.kind == check::json::obj_v) {
        std::unordered_set<std::string> seen;
        seen.reserve(v.o.size());
        for (const auto & kv : v.o) {
            if (!seen.insert(kv.first).second) {
                err_out = "vision.json contains duplicate JSON key '" + kv.first + "'";
                return false;
            }
            if (!check_no_duplicate_json_keys(kv.second, depth + 1, err_out)) {
                return false;
            }
        }
    } else if (v.kind == check::json::arr_v) {
        for (const auto & elem : v.a) {
            if (!check_no_duplicate_json_keys(elem, depth + 1, err_out)) {
                return false;
            }
        }
    }
    return true;
}

struct vision_json_tensor_entry {
    std::string          name;
    uint32_t             ggml_type = T_BF16;
    uint64_t             offset    = 0;
    uint64_t             nbytes    = 0;
    std::vector<int64_t> shape;  // PyTorch row-major order as recorded in vision.json
};

struct parsed_vision_json {
    uint32_t n_layer          = 0;
    uint32_t n_embd           = 0;
    uint32_t n_head           = 0;
    uint32_t d_head           = 0;
    uint32_t n_ff             = 0;
    uint32_t patch_size       = 0;
    uint32_t n_merge          = 3;
    uint32_t n_out            = 0;
    float    rope_theta       = 10000.0f;
    float    eps              = 1e-6f;
    uint32_t max_image_tokens = 1024;
    uint32_t min_pixels       = 0;
    int32_t  image_token_id   = -1;

    std::vector<vision_json_tensor_entry>   entries;
    std::unordered_map<std::string, size_t> index;
};

bool json_read_u64_exact(const check::json & v, uint64_t & out) {
    if (v.kind != check::json::int_v) return false;
    if (!v.big && v.i < 0) return false;
    out = v.u64();
    return true;
}

bool json_read_f32_finite(const check::json & v, float & out) {
    if (v.kind != check::json::int_v && v.kind != check::json::num_v) return false;
    if (v.kind == check::json::int_v && v.big) return false;
    const double d = (v.kind == check::json::int_v) ? static_cast<double>(v.i) : v.d;
    if (!std::isfinite(d)) return false;
    out = static_cast<float>(d);
    return std::isfinite(out);
}

bool parse_vision_json_manifest(const std::string &  json_body,
                                uint64_t             vision_bin_bytes,
                                parsed_vision_json & out,
                                std::string &        err_out) {
    out = parsed_vision_json{};
    err_out.clear();
    constexpr size_t kMaxManifestBytes = 8u * 1024u * 1024u;
    if (json_body.empty() || json_body.size() > kMaxManifestBytes) {
        err_out = "vision.json is empty or exceeds 8 MiB limit";
        return false;
    }
    if (vision_bin_bytes == 0u) {
        err_out = "sibling vision.bin is empty";
        return false;
    }

    check::json root;
    try {
        root = check::parse_json(json_body);
    } catch (const std::exception & e) {
        err_out = std::string("malformed vision.json: ") + e.what();
        return false;
    }
    if (!check_no_duplicate_json_keys(root, 0, err_out)) {
        return false;
    }
    if (root.kind != check::json::obj_v) {
        err_out = "vision.json root must be a JSON object";
        return false;
    }
    const check::json * cfg = root.find("config");
    const check::json * tarr = root.find("tensors");
    if (!cfg || cfg->kind != check::json::obj_v) {
        err_out = "vision.json is missing object field 'config'";
        return false;
    }
    if (!tarr || tarr->kind != check::json::arr_v || tarr->a.empty()) {
        err_out = "vision.json is missing non-empty array field 'tensors'";
        return false;
    }
    if (tarr->a.size() > 65536u) {
        err_out = "vision.json declares too many tensors";
        return false;
    }

    auto req_cfg_u32 = [&](const char * key, uint32_t lo, uint32_t hi, uint32_t & dst) -> bool {
        const check::json * v = cfg->find(key);
        uint64_t u = 0;
        if (!v || !json_read_u64_exact(*v, u) || u < lo || u > hi) {
            err_out = fmt("vision.json config.%s must be an integer in [%u, %u]", key, lo, hi);
            return false;
        }
        dst = static_cast<uint32_t>(u);
        return true;
    };
    auto opt_cfg_u32 = [&](const char * key, uint32_t lo, uint32_t hi, uint32_t def, uint32_t & dst) -> bool {
        const check::json * v = cfg->find(key);
        if (!v) {
            dst = def;
            return true;
        }
        uint64_t u = 0;
        if (!json_read_u64_exact(*v, u) || u < lo || u > hi) {
            err_out = fmt("vision.json config.%s must be an integer in [%u, %u]", key, lo, hi);
            return false;
        }
        dst = static_cast<uint32_t>(u);
        return true;
    };

    if (!req_cfg_u32("vision.num_hidden_layers", 1u, 256u, out.n_layer) ||
        !req_cfg_u32("vision.hidden_size", 4u, 65536u, out.n_embd) ||
        !req_cfg_u32("vision.num_attention_heads", 1u, 1024u, out.n_head) ||
        !req_cfg_u32("vision.intermediate_size", 1u, 262144u, out.n_ff) ||
        !req_cfg_u32("vision.patch_size", 1u, 128u, out.patch_size) ||
        !opt_cfg_u32("vision.downsample_ratio", 1u, 16u, 3u, out.n_merge) ||
        !opt_cfg_u32("vision.max_image_tokens", 1u, 65536u, 1024u, out.max_image_tokens)) {
        return false;
    }
    if (const check::json * v = cfg->find("vision.min_pixels")) {
        uint64_t u = 0;
        if (!json_read_u64_exact(*v, u) || u == 0u || u > static_cast<uint64_t>(INT32_MAX)) {
            err_out = "vision.json config.vision.min_pixels must be a positive 32-bit integer";
            return false;
        }
        out.min_pixels = static_cast<uint32_t>(u);
    }
    if (const check::json * v = cfg->find("image_token_id")) {
        uint64_t u = 0;
        if (!json_read_u64_exact(*v, u) || u > static_cast<uint64_t>(INT32_MAX)) {
            err_out = "vision.json config.image_token_id must be a non-negative 32-bit integer";
            return false;
        }
        out.image_token_id = static_cast<int32_t>(u);
    }
    if (const check::json * v = cfg->find("vision.rope_theta")) {
        if (!json_read_f32_finite(*v, out.rope_theta) || out.rope_theta <= 0.0f) {
            err_out = "vision.json config.vision.rope_theta must be a finite positive number";
            return false;
        }
    }
    if (const check::json * v = cfg->find("vision.rms_norm_eps")) {
        if (!json_read_f32_finite(*v, out.eps) || out.eps < 0.0f) {
            err_out = "vision.json config.vision.rms_norm_eps must be a finite non-negative number";
            return false;
        }
    } else if (const check::json * v2 = cfg->find("vision.layer_norm_eps")) {
        if (!json_read_f32_finite(*v2, out.eps) || out.eps < 0.0f) {
            err_out = "vision.json config.vision.layer_norm_eps must be a finite non-negative number";
            return false;
        }
    }

    if (out.n_embd % out.n_head != 0u) {
        err_out = fmt("vision.json hidden_size %u is not divisible by num_attention_heads %u", out.n_embd, out.n_head);
        return false;
    }
    out.d_head = out.n_embd / out.n_head;
    if (out.d_head < 4u || (out.d_head % 2u) != 0u) {
        err_out = fmt("vision.json head_dim %u must be even and at least 4", out.d_head);
        return false;
    }

    out.entries.reserve(tarr->a.size());
    out.index.reserve(tarr->a.size());
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    ranges.reserve(tarr->a.size());

    for (size_t idx = 0; idx < tarr->a.size(); ++idx) {
        const check::json & item = tarr->a[idx];
        if (item.kind != check::json::arr_v || item.a.size() != 5u) {
            err_out = fmt("vision.json tensors[%zu] must be a 5-element array [name, dtype, offset, bytes, shape]", idx);
            return false;
        }
        const check::json & j_name  = item.a[0];
        const check::json & j_dtype = item.a[1];
        const check::json & j_off   = item.a[2];
        const check::json & j_nb    = item.a[3];
        const check::json & j_shape = item.a[4];

        if (j_name.kind != check::json::str_v || j_name.s.empty() || j_name.s.size() > 256u) {
            err_out = fmt("vision.json tensors[%zu] has invalid tensor name", idx);
            return false;
        }
        for (unsigned char ch : j_name.s) {
            if (ch < 0x20u || ch == 0x7fu || ch == '/' || ch == '\\') {
                err_out = "vision.json tensor name contains disallowed character: " + j_name.s;
                return false;
            }
        }
        if (j_name.s.find("..") != std::string::npos) {
            err_out = "vision.json tensor name contains disallowed '..': " + j_name.s;
            return false;
        }
        if (out.index.count(j_name.s) != 0u) {
            err_out = "vision.json contains duplicate tensor name '" + j_name.s + "'";
            return false;
        }

        if (j_dtype.kind != check::json::str_v) {
            err_out = "vision.json tensor '" + j_name.s + "' dtype must be a string";
            return false;
        }
        uint32_t gtype = T_BF16;
        uint64_t elem_bytes = 0;
        if (j_dtype.s == "BF16") {
            gtype = T_BF16;
            elem_bytes = 2u;
        } else if (j_dtype.s == "F32") {
            gtype = T_F32;
            elem_bytes = 4u;
        } else {
            err_out = "vision.json tensor '" + j_name.s + "' has unsupported dtype '" + j_dtype.s +
                      "' (expected BF16 or F32)";
            return false;
        }

        uint64_t off = 0, nb = 0;
        if (!json_read_u64_exact(j_off, off) || !json_read_u64_exact(j_nb, nb) || nb == 0u) {
            err_out = "vision.json tensor '" + j_name.s + "' has invalid offset or byte length";
            return false;
        }
        if (j_shape.kind != check::json::arr_v || j_shape.a.empty() || j_shape.a.size() > 4u) {
            err_out = "vision.json tensor '" + j_name.s + "' shape must have 1 to 4 dimensions";
            return false;
        }
        vision_json_tensor_entry entry;
        entry.name      = j_name.s;
        entry.ggml_type = gtype;
        entry.offset    = off;
        entry.nbytes    = nb;
        entry.shape.reserve(j_shape.a.size());

        uint64_t nelems = 1u;
        for (const check::json & jd : j_shape.a) {
            uint64_t d = 0;
            if (!json_read_u64_exact(jd, d) || d == 0u || d > (1ULL << 30)) {
                err_out = "vision.json tensor '" + j_name.s + "' has invalid shape dimension";
                return false;
            }
            if (nelems > std::numeric_limits<uint64_t>::max() / d) {
                err_out = "vision.json tensor '" + j_name.s + "' shape overflows element count";
                return false;
            }
            nelems *= d;
            entry.shape.push_back(static_cast<int64_t>(d));
        }
        if (nelems > std::numeric_limits<uint64_t>::max() / elem_bytes || nelems * elem_bytes != nb) {
            err_out = fmt("vision.json tensor '%s' byte length %llu does not match dtype/shape",
                          j_name.s.c_str(), static_cast<unsigned long long>(nb));
            return false;
        }
        if (off > vision_bin_bytes || nb > vision_bin_bytes - off) {
            err_out = fmt("vision.json tensor '%s' byte range [%llu, +%llu) exceeds vision.bin size %llu",
                          j_name.s.c_str(), static_cast<unsigned long long>(off),
                          static_cast<unsigned long long>(nb), static_cast<unsigned long long>(vision_bin_bytes));
            return false;
        }

        ranges.emplace_back(off, off + nb);
        out.index[entry.name] = out.entries.size();
        out.entries.push_back(std::move(entry));
    }

    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i) {
        if (ranges[i].first < ranges[i - 1u].second) {
            err_out = "vision.json contains overlapping byte ranges in vision.bin";
            return false;
        }
    }

    auto find_entry = [&](const std::string & name) -> const vision_json_tensor_entry * {
        auto it = out.index.find(name);
        return it == out.index.end() ? nullptr : &out.entries[it->second];
    };
    auto req_shape = [&](const std::string & name, std::initializer_list<int64_t> want) -> bool {
        const vision_json_tensor_entry * e = find_entry(name);
        if (!e) {
            err_out = "vision.json is missing required tensor '" + name + "'";
            return false;
        }
        if (e->shape.size() != want.size()) {
            err_out = "vision.json tensor '" + name + "' has unexpected rank";
            return false;
        }
        size_t d = 0;
        for (int64_t w : want) {
            if (e->shape[d] != w) {
                err_out = "vision.json tensor '" + name + "' shape does not match config geometry";
                return false;
            }
            ++d;
        }
        return true;
    };

    const int64_t D  = static_cast<int64_t>(out.n_embd);
    const int64_t I  = static_cast<int64_t>(out.n_ff);
    const int64_t P  = static_cast<int64_t>(out.patch_size);
    const int64_t M  = static_cast<int64_t>(out.n_merge);
    const int64_t MM = D * M * M;

    const vision_json_tensor_entry * pw = find_entry("vision.patch_embed.proj.weight");
    if (!pw) {
        err_out = "vision.json is missing required tensor 'vision.patch_embed.proj.weight'";
        return false;
    }
    const bool pw_2d = (pw->shape.size() == 2u && pw->shape[0] == D && pw->shape[1] == 3 * P * P);
    const bool pw_4d = (pw->shape.size() == 4u && pw->shape[0] == D && pw->shape[1] == 3 &&
                        pw->shape[2] == P && pw->shape[3] == P);
    if (!pw_2d && !pw_4d) {
        err_out = "vision.json tensor 'vision.patch_embed.proj.weight' shape does not match config geometry";
        return false;
    }
    if (!req_shape("vision.patch_embed.proj.bias", { D }) ||
        !req_shape("vision.norm.weight", { D })) {
        return false;
    }

    const vision_json_tensor_entry * al1 = find_entry("aligner.w1.weight");
    if (!al1 || al1->shape.size() != 2u || al1->shape[0] <= 0 || al1->shape[1] != MM ||
        al1->shape[0] > static_cast<int64_t>(UINT32_MAX)) {
        err_out = "vision.json tensor 'aligner.w1.weight' missing or incompatible with hidden_size * downsample_ratio^2";
        return false;
    }
    const int64_t O = al1->shape[0];
    out.n_out = static_cast<uint32_t>(O);
    if (!req_shape("aligner.w1.bias", { O }) ||
        !req_shape("aligner.w2.weight", { O, O }) ||
        !req_shape("aligner.w2.bias", { O })) {
        return false;
    }

    for (uint32_t il = 0; il < out.n_layer; ++il) {
        const std::string p = fmt("vision.blocks.%u.", il);
        if (!req_shape(p + "norm1.weight", { D }) ||
            !req_shape(p + "norm2.weight", { D }) ||
            !req_shape(p + "attn.wqkv.weight", { 3 * D, D }) ||
            !req_shape(p + "attn.wqkv.bias", { 3 * D }) ||
            !req_shape(p + "attn.wo.weight", { D, D }) ||
            !req_shape(p + "attn.wo.bias", { D }) ||
            !req_shape(p + "mlp.w1.weight", { 2 * I, D }) ||
            !req_shape(p + "mlp.w2.weight", { D, I })) {
            return false;
        }
    }

    for (const char * mark : { "image_start", "image_newline", "image_end" }) {
        const vision_json_tensor_entry * me = find_entry(mark);
        if (me && (me->shape.size() != 1u || me->shape[0] != O)) {
            err_out = std::string("vision.json marker tensor '") + mark + "' shape does not match aligner output dim";
            return false;
        }
    }
    return true;
}

bool read_regular_file_nofollow(const std::filesystem::path & p,
                                size_t                        max_bytes,
                                std::string &                 out,
                                std::string &                 err_out) {
    out.clear();
    err_out.clear();
#if defined(_WIN32)
    const std::wstring wp = p.wstring();
    HANDLE h = CreateFileW(wp.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        err_out = "cannot open file: " + p.string();
        return false;
    }
    BY_HANDLE_FILE_INFORMATION info{};
    if (!GetFileInformationByHandle(h, &info)) {
        CloseHandle(h);
        err_out = "cannot inspect file: " + p.string();
        return false;
    }
    if ((info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0 ||
        (info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0) {
        CloseHandle(h);
        err_out = "refusing symlink, junction, or directory: " + p.string();
        return false;
    }
    const uint64_t fsz = (static_cast<uint64_t>(info.nFileSizeHigh) << 32) |
                         static_cast<uint64_t>(info.nFileSizeLow);
    if (fsz == 0u || fsz > static_cast<uint64_t>(max_bytes)) {
        CloseHandle(h);
        err_out = "file is empty or exceeds size limit: " + p.string();
        return false;
    }
    out.resize(static_cast<size_t>(fsz));
    size_t got = 0;
    while (got < out.size()) {
        const DWORD want = static_cast<DWORD>(std::min<size_t>(out.size() - got, 1u << 20));
        DWORD nread = 0;
        if (!ReadFile(h, &out[got], want, &nread, nullptr) || nread == 0) {
            CloseHandle(h);
            err_out = "short read on file: " + p.string();
            return false;
        }
        got += static_cast<size_t>(nread);
    }
    CloseHandle(h);
    return true;
#else
    const std::string sp = p.string();
    const int fd = ::open(sp.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) {
        err_out = (errno == ELOOP) ? ("refusing symlink: " + sp) : ("cannot open file '" + sp + "': " + std::strerror(errno));
        return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        ::close(fd);
        err_out = "refusing non-regular file: " + sp;
        return false;
    }
    if (st.st_size <= 0 || static_cast<uint64_t>(st.st_size) > static_cast<uint64_t>(max_bytes)) {
        ::close(fd);
        err_out = "file is empty or exceeds size limit: " + sp;
        return false;
    }
    out.resize(static_cast<size_t>(st.st_size));
    size_t got = 0;
    while (got < out.size()) {
        const ssize_t n = ::read(fd, &out[got], out.size() - got);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) {
            ::close(fd);
            err_out = "short read on file: " + sp;
            return false;
        }
        got += static_cast<size_t>(n);
    }
    ::close(fd);
    return true;
#endif
}

class checker {
public:
    checker(const gguf_model_file & f, const std::string & path) : f_(f), path_(path) {}

    // A tensor with exactly these dimensions (ggml order); nullptr when absent and optional.
    const gguf_tensor * get(const std::string & name, std::initializer_list<int64_t> ne, bool required = true) const {
        const gguf_tensor * t = f_.tensor(name);
        if (!t) {
            if (required) {
                throw error(path_ + ": the mmproj has no tensor " + name + " (not a Qwen3-VL vision projector?)");
            }
            return nullptr;
        }
        bool ok = t->n_dims == ne.size();
        size_t d = 0;
        for (int64_t want : ne) {
            ok = ok && t->ne[d] == want;
            ++d;
        }
        if (!ok) {
            std::string want = "[";
            d = 0;
            for (int64_t v : ne) {
                want += fmt("%s%lld", d++ ? ", " : "", (long long) v);
            }
            throw error(path_ + ": tensor " + name + " has shape " + shape_of(*t) + ", the tower needs " + want + "]");
        }
        if (!quant_can_dequantize(t->type)) {
            throw error(path_ + ": tensor " + name + " has type " + type_name(t->type) +
                        ", which this engine cannot read");
        }
        return t;
    }

    const gguf_tensor * get_either(const std::string & a, const std::string & b,
                                   std::initializer_list<int64_t> ne, bool required = true) const {
        if (f_.tensor(a)) return get(a, ne, required);
        if (!b.empty() && f_.tensor(b)) return get(b, ne, required);
        if (required) {
            throw error(path_ + ": the mmproj has no tensor " + a + (b.empty() ? "" : (" or " + b)));
        }
        return nullptr;
    }

    uint32_t u32(const std::string & key) const {
        uint32_t v = 0;
        if (!f_.get(key, v)) {
            throw error(path_ + ": the mmproj has no key " + key + " (not a Qwen3-VL vision projector?)");
        }
        return v;
    }

    uint32_t u32_either(const std::string & k1, const std::string & k2, bool required = true, uint32_t def = 0) const {
        uint32_t v = 0;
        if (f_.get(k1, v)) return v;
        if (!k2.empty() && f_.get(k2, v)) return v;
        if (required) {
            throw error(path_ + ": the mmproj has no key " + k1);
        }
        return def;
    }

private:
    const gguf_model_file & f_;
    const std::string &     path_;
};

}  // namespace

struct mmproj::vision_bin_backing {
    const uint8_t *         data                 = nullptr;
    uint64_t                size                 = 0;
    uint64_t                logical_weight_bytes = 0;
    std::map<uint32_t, uint64_t> type_bytes;
    std::deque<gguf_tensor> tensors;
#if defined(_WIN32)
    HANDLE h_file = INVALID_HANDLE_VALUE;
    HANDLE h_map  = nullptr;
#endif

    ~vision_bin_backing() {
#if defined(_WIN32)
        if (data) UnmapViewOfFile(data);
        if (h_map) CloseHandle(h_map);
        if (h_file != INVALID_HANDLE_VALUE) CloseHandle(h_file);
#else
        if (data && size > 0u) {
            ::munmap(const_cast<uint8_t *>(data), static_cast<size_t>(size));
        }
#endif
    }

    bool open_and_map(const std::filesystem::path & bin_path, std::string & err_out) {
        err_out.clear();
#if defined(_WIN32)
        const std::wstring wp = bin_path.wstring();
        h_file = CreateFileW(wp.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                             FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
        if (h_file == INVALID_HANDLE_VALUE) {
            err_out = "cannot open sibling vision.bin: " + bin_path.string();
            return false;
        }
        BY_HANDLE_FILE_INFORMATION info{};
        if (!GetFileInformationByHandle(h_file, &info)) {
            err_out = "cannot inspect sibling vision.bin: " + bin_path.string();
            return false;
        }
        if ((info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0 ||
            (info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0) {
            err_out = "refusing symlink, junction, or directory for sibling vision.bin: " + bin_path.string();
            return false;
        }
        size = (static_cast<uint64_t>(info.nFileSizeHigh) << 32) |
               static_cast<uint64_t>(info.nFileSizeLow);
        if (size == 0u) {
            err_out = "sibling vision.bin is empty: " + bin_path.string();
            return false;
        }
        h_map = CreateFileMappingW(h_file, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!h_map) {
            err_out = "CreateFileMappingW failed for sibling vision.bin: " + bin_path.string();
            return false;
        }
        void * p = MapViewOfFile(h_map, FILE_MAP_READ, 0, 0, 0);
        if (!p) {
            err_out = "MapViewOfFile failed for sibling vision.bin: " + bin_path.string();
            return false;
        }
        data = static_cast<const uint8_t *>(p);
        return true;
#else
        const std::string sp = bin_path.string();
        const int fd = ::open(sp.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
        if (fd < 0) {
            err_out = (errno == ELOOP) ? ("refusing symlink for sibling vision.bin: " + sp)
                                       : ("cannot open sibling vision.bin '" + sp + "': " + std::strerror(errno));
            return false;
        }
        struct stat st{};
        if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
            ::close(fd);
            err_out = "refusing non-regular sibling vision.bin: " + sp;
            return false;
        }
        if (st.st_size <= 0) {
            ::close(fd);
            err_out = "sibling vision.bin is empty: " + sp;
            return false;
        }
        const uint64_t fsz = static_cast<uint64_t>(st.st_size);
        if (fsz > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
            ::close(fd);
            err_out = "sibling vision.bin exceeds addressable memory: " + sp;
            return false;
        }
        void * p = ::mmap(nullptr, static_cast<size_t>(fsz), PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (p == MAP_FAILED) {
            err_out = "mmap failed for sibling vision.bin '" + sp + "': " + std::strerror(errno);
            return false;
        }
        data = static_cast<const uint8_t *>(p);
        size = fsz;
        return true;
#endif
    }

    const gguf_tensor * add_view(const std::string & name,
                                 uint32_t            ggml_type,
                                 std::initializer_list<int64_t> ne_ggml,
                                 uint64_t            offset,
                                 uint64_t            nbytes) {
        gguf_tensor t;
        t.name        = name;
        t.n_dims      = static_cast<uint32_t>(ne_ggml.size());
        size_t d      = 0;
        for (int64_t v : ne_ggml) {
            t.ne[d++] = v;
        }
        t.type        = ggml_type;
        t.offset      = offset;
        t.file_offset = offset;
        t.part        = 0;
        t.data        = data + offset;
        t.nbytes      = nbytes;
        tensors.push_back(std::move(t));
        return &tensors.back();
    }
};

mmproj::~mmproj() = default;

bool validate_vision_json_manifest(const std::string & json_body,
                                   uint64_t            vision_bin_bytes,
                                   std::string &       err_out) {
    parsed_vision_json parsed;
    return parse_vision_json_manifest(json_body, vision_bin_bytes, parsed, err_out);
}

std::filesystem::path fs_path_from_utf8(const std::string & s) {
#if defined(__cpp_char8_t)
    return std::filesystem::path(std::u8string(reinterpret_cast<const char8_t *>(s.data()), s.size()));
#else
    return std::filesystem::u8path(s);
#endif
}

std::unique_ptr<mmproj> mmproj::load(const std::string & path, const mmproj_options & opt) {
    std::error_code ec;
    std::string trimmed_path = path;
    while (trimmed_path.size() > 1u &&
           (trimmed_path.back() == '/' || trimmed_path.back() == '\\') &&
           trimmed_path[trimmed_path.size() - 2u] != ':') {
        trimmed_path.pop_back();
    }
    const std::filesystem::path raw_fs = fs_path_from_utf8(trimmed_path);
    const auto st = std::filesystem::symlink_status(raw_fs, ec);
    const bool is_json_suffix = ends_with_ascii_ci(trimmed_path, ".json");
    const bool is_dir         = (!ec && std::filesystem::exists(st) && std::filesystem::is_directory(st) &&
                                 !std::filesystem::is_symlink(st));
    bool is_bin_with_json = false;
    if (!is_json_suffix && !is_dir && ends_with_ascii_ci(trimmed_path, ".bin")) {
        std::error_code jec;
        const auto jst = std::filesystem::symlink_status(raw_fs.parent_path() / "vision.json", jec);
        if (!jec && (std::filesystem::exists(jst) || std::filesystem::is_symlink(jst))) {
            is_bin_with_json = true;
        }
    }
    if (is_json_suffix || is_dir || is_bin_with_json) {
        std::string perr;
        if (!check_vision_path_safe(path, perr)) {
            throw error(path + ": " + perr);
        }
        const std::filesystem::path json_path =
            is_dir ? (raw_fs / "vision.json")
                   : (is_bin_with_json ? (raw_fs.parent_path() / "vision.json") : raw_fs);
        const std::filesystem::path bin_path =
            is_bin_with_json ? raw_fs : (json_path.parent_path() / "vision.bin");

        std::string json_body, rerr;
        if (!read_regular_file_nofollow(json_path, 8u * 1024u * 1024u, json_body, rerr)) {
            throw error(path + ": " + rerr);
        }
        auto backing = std::make_unique<vision_bin_backing>();
        std::string berr;
        if (!backing->open_and_map(bin_path, berr)) {
            throw error(path + ": " + berr);
        }
        parsed_vision_json parsed;
        std::string verr;
        if (!parse_vision_json_manifest(json_body, backing->size, parsed, verr)) {
            throw error(path + ": " + verr);
        }

        std::unique_ptr<mmproj> m(new mmproj());
        mmproj_hparams & hp = m->hp_;
        mmproj_tensors & w  = m->w_;

        hp.projector      = "moonvit";
        hp.family         = mmproj_family::moonvit;
        hp.n_layer        = parsed.n_layer;
        hp.n_embd         = parsed.n_embd;
        hp.n_head         = parsed.n_head;
        hp.d_head         = parsed.d_head;
        hp.n_ff           = parsed.n_ff;
        hp.patch_size     = parsed.patch_size;
        hp.n_merge        = parsed.n_merge;
        hp.projection_dim = parsed.n_out;
        hp.n_mm_hidden    = parsed.n_out;
        hp.n_out          = parsed.n_out;
        hp.eps            = parsed.eps;
        hp.rope_theta     = parsed.rope_theta;
        for (int i = 0; i < 3; ++i) {
            hp.image_mean[i] = 0.5f;
            hp.image_std[i]  = 0.5f;
        }
        hp.n_pos_side     = 0;
        hp.n_deepstack    = 0;
        hp.use_rms_norm   = true;
        hp.use_swiglu_ffn = true;
        hp.use_2d_rope    = true;
        hp.use_erf_gelu   = true;
        hp.image_token_id = parsed.image_token_id;

        const int64_t patch_area = static_cast<int64_t>(hp.patch_size) * hp.patch_size * hp.n_merge * hp.n_merge;
        const int64_t min_tok    = opt.image_min_tokens > 0 ? opt.image_min_tokens : 8;
        const int64_t max_tok    = opt.image_max_tokens > 0 ? opt.image_max_tokens
                                                            : static_cast<int64_t>(parsed.max_image_tokens);
        if (min_tok * patch_area > INT32_MAX || max_tok * patch_area > INT32_MAX) {
            throw error(path + ": the picture token budget does not fit 32-bit pixel counts");
        }
        hp.image_min_pixels = (opt.image_min_tokens <= 0 && parsed.min_pixels > 0)
                                  ? static_cast<int32_t>(parsed.min_pixels)
                                  : static_cast<int32_t>(min_tok * patch_area);
        hp.image_max_pixels = static_cast<int32_t>(max_tok * patch_area);
        if (hp.image_min_pixels <= 0 || hp.image_max_pixels <= 0) {
            throw error(path + fmt(": the picture pixel budget [%d, %d] is empty",
                                   hp.image_min_pixels, hp.image_max_pixels));
        }
        if (opt.n_embd_text > 0 && hp.n_mmproj_embd() != opt.n_embd_text) {
            throw error(path + fmt(": the mmproj's rows are %u wide, the text model's n_embd is %u: wrong mmproj for "
                                   "this model; pictures are off",
                                   hp.n_mmproj_embd(), opt.n_embd_text));
        }

        for (const auto & e : parsed.entries) {
            backing->logical_weight_bytes += e.nbytes;
            backing->type_bytes[e.ggml_type] += e.nbytes;
        }

        auto entry_of = [&](const std::string & name) -> const vision_json_tensor_entry & {
            return parsed.entries[parsed.index.at(name)];
        };
        auto opt_entry = [&](const std::string & name) -> const vision_json_tensor_entry * {
            auto it = parsed.index.find(name);
            return it == parsed.index.end() ? nullptr : &parsed.entries[it->second];
        };

        const int64_t D  = static_cast<int64_t>(hp.n_embd);
        const int64_t I  = static_cast<int64_t>(hp.n_ff);
        const int64_t P  = static_cast<int64_t>(hp.patch_size);
        const int64_t M  = static_cast<int64_t>(hp.n_merge);
        const int64_t O  = static_cast<int64_t>(hp.n_out);

        {
            const auto & pe = entry_of("vision.patch_embed.proj.weight");
            if (pe.shape.size() == 4u) {
                w.patch_w0 = backing->add_view(pe.name, pe.ggml_type, { P, P, 3, D }, pe.offset, pe.nbytes);
            } else {
                w.patch_w0 = backing->add_view(pe.name, pe.ggml_type, { 3 * P * P, D }, pe.offset, pe.nbytes);
            }
        }
        {
            const auto & pb = entry_of("vision.patch_embed.proj.bias");
            w.patch_b = backing->add_view(pb.name, pb.ggml_type, { D }, pb.offset, pb.nbytes);
        }
        {
            const auto & nw = entry_of("vision.norm.weight");
            w.post_ln_w = backing->add_view(nw.name, nw.ggml_type, { D }, nw.offset, nw.nbytes);
        }
        {
            const auto & al1w = entry_of("aligner.w1.weight");
            const auto & al1b = entry_of("aligner.w1.bias");
            const auto & al2w = entry_of("aligner.w2.weight");
            const auto & al2b = entry_of("aligner.w2.bias");
            w.mm0_w = backing->add_view(al1w.name, al1w.ggml_type, { D * M * M, O }, al1w.offset, al1w.nbytes);
            w.mm0_b = backing->add_view(al1b.name, al1b.ggml_type, { O }, al1b.offset, al1b.nbytes);
            w.mm2_w = backing->add_view(al2w.name, al2w.ggml_type, { O, O }, al2w.offset, al2w.nbytes);
            w.mm2_b = backing->add_view(al2b.name, al2b.ggml_type, { O }, al2b.offset, al2b.nbytes);
        }
        if (const auto * ms = opt_entry("image_start")) {
            w.image_start = backing->add_view(ms->name, ms->ggml_type, { O }, ms->offset, ms->nbytes);
        }
        if (const auto * mn = opt_entry("image_newline")) {
            w.image_newline = backing->add_view(mn->name, mn->ggml_type, { O }, mn->offset, mn->nbytes);
        }
        if (const auto * me = opt_entry("image_end")) {
            w.image_end = backing->add_view(me->name, me->ggml_type, { O }, me->offset, me->nbytes);
        }

        w.layers.resize(hp.n_layer);
        for (uint32_t il = 0; il < hp.n_layer; ++il) {
            mmproj_layer & L = w.layers[il];
            const std::string p = fmt("vision.blocks.%u.", il);
            const auto & n1   = entry_of(p + "norm1.weight");
            const auto & n2   = entry_of(p + "norm2.weight");
            const auto & qkvw = entry_of(p + "attn.wqkv.weight");
            const auto & qkvb = entry_of(p + "attn.wqkv.bias");
            const auto & ow   = entry_of(p + "attn.wo.weight");
            const auto & ob   = entry_of(p + "attn.wo.bias");
            const auto & m1   = entry_of(p + "mlp.w1.weight");
            const auto & m2   = entry_of(p + "mlp.w2.weight");

            L.ln1_w = backing->add_view(n1.name, n1.ggml_type, { D }, n1.offset, n1.nbytes);
            L.ln2_w = backing->add_view(n2.name, n2.ggml_type, { D }, n2.offset, n2.nbytes);
            L.qkv_w = backing->add_view(qkvw.name, qkvw.ggml_type, { D, 3 * D }, qkvw.offset, qkvw.nbytes);
            L.qkv_b = backing->add_view(qkvb.name, qkvb.ggml_type, { 3 * D }, qkvb.offset, qkvb.nbytes);
            L.o_w   = backing->add_view(ow.name, ow.ggml_type, { D, D }, ow.offset, ow.nbytes);
            L.o_b   = backing->add_view(ob.name, ob.ggml_type, { D }, ob.offset, ob.nbytes);
            // Fused SwiGLU [2*I, D]: first I rows are gate, second I rows are up.
            const uint64_t half_bytes = m1.nbytes / 2u;
            L.gate_w = backing->add_view(m1.name + ".gate", m1.ggml_type, { D, I }, m1.offset, half_bytes);
            L.up_w   = backing->add_view(m1.name + ".up", m1.ggml_type, { D, I }, m1.offset + half_bytes, half_bytes);
            L.down_w = backing->add_view(m2.name, m2.ggml_type, { I, D }, m2.offset, m2.nbytes);
        }

        m->bin_backing_ = std::move(backing);
        return m;
    }
    return load_from_opened(gguf_model_file::open(path), opt);
}

std::unique_ptr<mmproj> mmproj::load_from_opened(std::unique_ptr<gguf_model_file> file, const mmproj_options & opt) {
    if (!file) {
        throw error("mmproj::load_from_opened: null gguf_model_file");
    }
    std::unique_ptr<mmproj> m(new mmproj());
    m->file_ = std::move(file);
    const gguf_model_file & f    = *m->file_;
    const std::string &     path = f.path();
    mmproj_hparams &        hp   = m->hp_;
    mmproj_tensors &        w    = m->w_;
    const checker           c(f, path);

    // --- what the file is ------------------------------------------------------------------------------------------
    std::string arch;
    if (f.get("general.architecture", arch) && arch != "clip") {
        throw error(path + ": not a vision projector (general.architecture is \"" + arch + "\", an mmproj says \"clip\")");
    }
    bool has_vision = false;
    f.get("clip.has_vision_encoder", has_vision);
    if (!has_vision) {
        throw error(path + ": the mmproj has no vision encoder (clip.has_vision_encoder is not true)");
    }
    // mtmd: clip.projector_type, else clip.vision.projector_type (files with several encoders)
    if (!f.get("clip.projector_type", hp.projector) || hp.projector.empty()) {
        f.get("clip.vision.projector_type", hp.projector);
    }
    if (!parse_projector_family(hp.projector, hp.family)) {
        throw error(path + ": projector \"" + hp.projector +
                    "\" is not a supported vision projector (qwen3vl_merger, inkling2v, pixtral, glm4v, moonvit, "
                    "hy_v4_flash)");
    }
    const bool is_qwen3vl  = (hp.family == mmproj_family::qwen3vl_merger);
    const bool is_hy4      = (hp.family == mmproj_family::hy_v4_flash);
    const bool is_inkling  = (hp.family == mmproj_family::inkling2v);
    const bool is_pixtral  = (hp.family == mmproj_family::pixtral);
    const bool is_glm4v    = (hp.family == mmproj_family::glm4v);
    const bool is_moonvit  = (hp.family == mmproj_family::moonvit);

    // --- hyperparameters (load_hparams) ------------------------------------------------------------------------------
    hp.n_embd         = c.u32_either("clip.vision.embedding_length",
                                     is_pixtral ? "nemochonk.vision_encoder.hidden_size" : "");
    hp.n_head         = c.u32_either("clip.vision.attention.head_count",
                                     is_pixtral ? "nemochonk.vision_encoder.num_attention_heads" : "");
    hp.n_ff           = c.u32_either("clip.vision.feed_forward_length",
                                     is_pixtral ? "nemochonk.vision_encoder.intermediate_size" : "");
    hp.n_layer        = c.u32_either("clip.vision.block_count",
                                     is_pixtral ? "nemochonk.vision_encoder.num_hidden_layers" : "");
    hp.projection_dim = c.u32_either("clip.vision.projection_dim", "", !is_pixtral, 0);
    hp.image_size     = c.u32_either("clip.vision.image_size",
                                     is_pixtral ? "nemochonk.vision_encoder.max_image_size" : "",
                                     is_qwen3vl || is_hy4, 0);
    hp.patch_size     = c.u32_either("clip.vision.patch_size",
                                     is_pixtral ? "nemochonk.vision_encoder.patch_size" : "");
    if (!f.get("clip.vision.attention.layer_norm_epsilon", hp.eps)) {
        if (is_qwen3vl || is_hy4) {
            throw error(path + ": the mmproj has no key clip.vision.attention.layer_norm_epsilon");
        }
        hp.eps = 1e-5f;
    }
    if (!f.get("clip.vision.rope.freq_base", hp.rope_theta)) {
        f.get("nemochonk.vision_encoder.rope_theta", hp.rope_theta);
    }
    if (!std::isfinite(hp.rope_theta) || hp.rope_theta <= 0.0f) {
        hp.rope_theta = 10000.0f;
    }
    if (f.get("clip.vision.ffn_clamp", hp.ffn_clamp)) {
        if (!std::isfinite(hp.ffn_clamp) || hp.ffn_clamp < 0.0f) {
            throw error(path + ": clip.vision.ffn_clamp must be a finite non-negative number");
        }
    }
    uint32_t head_dim = 0;
    f.get("clip.vision.attention.head_dim", head_dim);
    if (hp.n_embd == 0 || hp.n_head == 0 || hp.n_layer == 0 || hp.n_ff == 0 || hp.patch_size == 0) {
        throw error(path + fmt(": implausible vision sizes (width %u, %u heads, %u layers, ffn %u, patch %u)", hp.n_embd,
                               hp.n_head, hp.n_layer, hp.n_ff, hp.patch_size));
    }
    hp.d_head = head_dim > 0 ? head_dim : hp.n_embd / hp.n_head;
    if (hp.d_head * hp.n_head != hp.n_embd || hp.d_head % 2 != 0 || hp.d_head < 4) {
        throw error(path + fmt(": %u heads of %u do not make the vision width %u (the head size must be even and at "
                               "least 4)",
                               hp.n_head, hp.d_head, hp.n_embd));
    }
    if (!(hp.eps >= 0.0f) || !std::isfinite(hp.eps)) {
        throw error(path + ": the LayerNorm epsilon is not a finite non-negative number");
    }

    // FFN activation check: strict for Qwen3-VL / Hy4 (matches converter & existing refusal tests).
    bool use_gelu = false, use_silu = false;
    f.get("clip.use_gelu", use_gelu);
    f.get("clip.use_silu", use_silu);
    if (is_qwen3vl || is_hy4) {
        if (!use_gelu || use_silu) {
            throw error(path + fmt(": the ViT's FFN activation is %s; the Qwen3-VL converter writes clip.use_gelu (GELU)",
                                   use_gelu ? "both GELU and SiLU" : (use_silu ? "SiLU" : "quick GELU")));
        }
    }

    std::vector<float> mean, stdv;
    const bool has_mean = f.get_arr("clip.vision.image_mean", mean);
    const bool has_std  = f.get_arr("clip.vision.image_std", stdv);
    if ((has_mean && mean.size() < 3) || (has_std && stdv.size() < 3)) {
        throw error(path + fmt(": image_mean/image_std must have at least 3 elements when present, got %zu and %zu",
                               mean.size(), stdv.size()));
    }
    if ((!has_mean || !has_std) && (is_qwen3vl || is_hy4)) {
        throw error(path + fmt(": image_mean/image_std must have at least 3 elements, got %zu and %zu", mean.size(),
                               stdv.size()));
    }
    constexpr float kClipMean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
    constexpr float kClipStd[3]  = {0.26862954f, 0.26130258f, 0.27577711f};
    for (int i = 0; i < 3; ++i) {
        hp.image_mean[i] = has_mean ? mean[(size_t) i] : (is_pixtral ? kClipMean[i] : 0.5f);
        hp.image_std[i]  = has_std  ? stdv[(size_t) i] : (is_pixtral ? kClipStd[i]  : 0.5f);
        if (!std::isfinite(hp.image_mean[i]) || !std::isfinite(hp.image_std[i]) || hp.image_std[i] <= 0.0f) {
            throw error(path + ": image_mean/image_std hold a non-finite value or a non-positive deviation");
        }
    }

    hp.n_merge = 2;
    if (!f.get("clip.vision.spatial_merge_size", hp.n_merge) && is_pixtral) {
        f.get("nemochonk.vision_encoder.spatial_merge_size", hp.n_merge);
    }
    if (hp.n_merge != 2) {
        throw error(path + fmt(": spatial_merge_size (%u) must be 2", hp.n_merge));
    }

    // Family arithmetic flags
    const bool glm_rms_norm =
        is_glm4v && f.tensor("v.blk.0.ln1.weight") != nullptr && f.tensor("v.blk.0.ln1.bias") == nullptr;
    const bool glm5next_merger =
        is_glm4v && f.tensor("mm.0.weight") == nullptr && f.tensor("mm.patch_merger.weight") != nullptr;
    hp.use_rms_norm = glm_rms_norm ||
                      (is_pixtral && (f.tensor("vision_encoder.ln_pre.weight") != nullptr ||
                                      f.tensor("vision_encoder.transformer.layers.0.attention_norm.weight") != nullptr));
    hp.use_2d_rope  = is_qwen3vl || is_pixtral || is_glm4v || is_moonvit;
    bool meta_gelu_tanh = false;
    const bool has_proj_gelu_tanh =
        is_pixtral && f.get("nemochonk.vision_encoder.projector_gelu_tanh_approximate", meta_gelu_tanh);
    const bool is_nc_pixtral = is_pixtral &&
        (hp.projector == "nemochonk" || hp.projector == "pixtral" ||
         f.tensor("vision_encoder.patch_conv.weight") != nullptr ||
         f.tensor("vision_encoder.ln_pre.weight") != nullptr ||
         f.tensor("vision_encoder.transformer.layers.0.attention_norm.weight") != nullptr ||
         has_proj_gelu_tanh);
    const bool use_tanh_gelu = has_proj_gelu_tanh ? meta_gelu_tanh : is_nc_pixtral;
    hp.use_erf_gelu = is_hy4 || (is_pixtral && !use_tanh_gelu) || glm5next_merger;
    if (is_pixtral) {
        if (is_nc_pixtral) {
            hp.image_token_id       = 10;
            hp.image_break_token_id = 12;
            hp.image_end_token_id   = 13;
        }
        auto read_tok_id = [&](const char *key, int32_t &dst) {
            int32_t iv = 0;
            uint32_t uv = 0;
            if (f.get(key, iv)) {
                if (iv < 0) {
                    throw error(path + ": token id metadata " + key + " must be non-negative (got " +
                                std::to_string(iv) + ")");
                }
                dst = iv;
            } else if (f.get(key, uv)) {
                if (uv > static_cast<uint32_t>(INT32_MAX)) {
                    throw error(path + ": token id metadata " + key + " exceeds INT32_MAX");
                }
                dst = static_cast<int32_t>(uv);
            }
        };
        read_tok_id("nemochonk.vision_encoder.image_token_id", hp.image_token_id);
        read_tok_id("nemochonk.vision_encoder.image_break_token_id", hp.image_break_token_id);
        read_tok_id("nemochonk.vision_encoder.image_end_token_id", hp.image_end_token_id);
    }

    // Pixel budget
    const int64_t patch_area = (int64_t) hp.patch_size * hp.patch_size * hp.n_merge * hp.n_merge;
    const int64_t min_tok    = opt.image_min_tokens > 0 ? opt.image_min_tokens : 8;
    const int64_t max_tok    = opt.image_max_tokens > 0 ? opt.image_max_tokens : 4096;
    if (min_tok * patch_area > INT32_MAX || max_tok * patch_area > INT32_MAX) {
        throw error(path + ": the picture token budget does not fit 32-bit pixel counts");
    }
    hp.image_min_pixels = (int32_t) (min_tok * patch_area);
    hp.image_max_pixels = (int32_t) (max_tok * patch_area);
    if (is_hy4) {
        uint32_t kv_min = 0, kv_max = 0;
        if (opt.image_min_tokens <= 0 && f.get("clip.vision.image_min_pixels", kv_min) && kv_min > 0 && kv_min <= INT32_MAX) {
            hp.image_min_pixels = (int32_t) kv_min;
        }
        if (opt.image_max_tokens <= 0 && f.get("clip.vision.image_max_pixels", kv_max) && kv_max > 0 && kv_max <= INT32_MAX) {
            hp.image_max_pixels = (int32_t) kv_max;
        }
    } else if (is_glm4v) {
        uint32_t kv_min_tok = 0, kv_max_tok = 0;
        if (opt.image_min_tokens <= 0 && f.get("clip.vision.image_min_tokens", kv_min_tok) && kv_min_tok > 0 &&
            static_cast<int64_t>(kv_min_tok) * patch_area <= INT32_MAX) {
            hp.image_min_pixels = static_cast<int32_t>(static_cast<int64_t>(kv_min_tok) * patch_area);
        }
        if (opt.image_max_tokens <= 0 && f.get("clip.vision.image_max_tokens", kv_max_tok) && kv_max_tok > 0 &&
            static_cast<int64_t>(kv_max_tok) * patch_area <= INT32_MAX) {
            hp.image_max_pixels = static_cast<int32_t>(static_cast<int64_t>(kv_max_tok) * patch_area);
        }
    }
    if (hp.image_min_pixels <= 0 || hp.image_max_pixels <= 0) {
        throw error(path + fmt(": the picture pixel budget [%d, %d] is empty", hp.image_min_pixels, hp.image_max_pixels));
    }

    // --- tensors ------------------------------------------------------------------------------------------------------
    const int64_t E  = hp.n_embd;
    const int64_t ps = hp.patch_size;
    const int64_t F  = hp.n_ff;

    if (is_qwen3vl || is_hy4) {
        if (f.tensor("v.class_embd")) {
            throw error(path + ": the mmproj has a class embedding; this vision tower has none");
        }
    } else {
        w.class_embd     = c.get("v.class_embd", { E }, false);
        w.class_pos_embd = c.get("v.class_position_embd.weight", { E }, false);
    }

    // Patch embedding
    const bool nc_naming = is_pixtral && f.tensor("vision_encoder.patch_conv.weight") != nullptr;
    if (nc_naming) {
        const gguf_tensor * pc = f.tensor("vision_encoder.patch_conv.weight");
        if (pc && pc->n_dims == 2) {
            w.patch_w0 = c.get("vision_encoder.patch_conv.weight", { 3 * ps * ps, E });
        } else {
            w.patch_w0 = c.get("vision_encoder.patch_conv.weight", { ps, ps, 3, E });
        }
        w.patch_w1 = nullptr;
        w.patch_b  = c.get("vision_encoder.patch_conv.bias", { E }, false);
    } else {
        const gguf_tensor * pw = f.tensor("v.patch_embd.weight");
        if (!is_qwen3vl && !is_hy4 && pw && pw->n_dims == 2) {
            w.patch_w0 = c.get("v.patch_embd.weight", { 3 * ps * ps, E });
        } else {
            w.patch_w0 = c.get("v.patch_embd.weight", { ps, ps, 3, E });
        }
        w.patch_w1 = is_qwen3vl ? c.get("v.patch_embd.weight.1", { ps, ps, 3, E })
                                : (is_hy4 ? nullptr : c.get("v.patch_embd.weight.1", { ps, ps, 3, E }, false));
        w.patch_b  = c.get("v.patch_embd.bias", { E }, is_qwen3vl || is_hy4);
    }

    // Position embeddings (required for Qwen3-VL / Hy4, optional for rotary-only Pixtral)
    const gguf_tensor * pe = f.tensor("v.position_embd.weight");
    if (!pe) {
        if (is_qwen3vl || is_hy4) {
            throw error(path + ": the mmproj has no tensor v.position_embd.weight");
        }
        hp.n_pos_side = 0;
        w.pos_embd    = nullptr;
    } else {
        if (pe->n_dims != 2 || pe->ne[0] != E) {
            throw error(path + ": tensor v.position_embd.weight has shape " + shape_of(*pe) +
                        fmt(", the tower needs [%lld, n]", (long long) E));
        }
        hp.n_pos_side = (uint32_t) std::sqrt((double) pe->ne[1]);
        while ((int64_t) (hp.n_pos_side + 1) * (hp.n_pos_side + 1) <= pe->ne[1]) {
            ++hp.n_pos_side;
        }
        if ((int64_t) hp.n_pos_side * hp.n_pos_side != pe->ne[1] || hp.n_pos_side == 0) {
            throw error(path + fmt(": the %lld position embeddings do not form a square grid", (long long) pe->ne[1]));
        }
        w.pos_embd = c.get("v.position_embd.weight", { E, pe->ne[1] });
    }

    if (nc_naming) {
        w.pre_ln_w      = c.get("vision_encoder.ln_pre.weight", { E }, false);
        w.pre_ln_b      = nullptr;
        w.mm_pre_norm_w = c.get("pre_mm_projector_norm.weight", { E }, false);
    } else {
        w.pre_ln_w      = c.get("v.pre_ln.weight", { E }, false);
        w.pre_ln_b      = c.get("v.pre_ln.bias", { E }, false);
        w.post_ln_w     = c.get("v.post_ln.weight", { E }, false);
        w.post_ln_b     = c.get("v.post_ln.bias", { E }, false);
        w.mm_pre_norm_w = c.get("mm.pre_norm.weight", { E }, is_hy4);
    }

    w.layers.resize(hp.n_layer);
    for (uint32_t il = 0; il < hp.n_layer; ++il) {
        mmproj_layer & L = w.layers[il];
        if (nc_naming) {
            L.ln1_w  = c.get(nc_blk(il, "attention_norm.weight"), { E });
            L.q_w    = c.get(nc_blk(il, "attention.wq.weight"), { E, E });
            L.k_w    = c.get(nc_blk(il, "attention.wk.weight"), { E, E });
            L.v_w    = c.get(nc_blk(il, "attention.wv.weight"), { E, E });
            L.o_w    = c.get(nc_blk(il, "attention.wo.weight"), { E, E });
            L.ln2_w  = c.get(nc_blk(il, "ffn_norm.weight"), { E });
            L.gate_w = c.get(nc_blk(il, "feed_forward.w1.weight"), { E, F });
            L.down_w = c.get(nc_blk(il, "feed_forward.w2.weight"), { F, E });
            L.up_w   = c.get(nc_blk(il, "feed_forward.w3.weight"), { E, F });
            hp.use_swiglu_ffn = true;
            continue;
        }
        L.ln1_w = c.get(blk(il, "ln1.weight"), { E }, is_hy4);
        L.ln1_b = c.get(blk(il, "ln1.bias"), { E }, is_hy4);
        const bool has_split = is_hy4 || is_inkling || (f.tensor(blk(il, "attn_q.weight")) != nullptr);
        if (has_split && !is_qwen3vl) {
            L.q_w = c.get(blk(il, "attn_q.weight"), { E, E });
            L.q_b = c.get(blk(il, "attn_q.bias"), { E }, is_hy4);
            L.k_w = c.get(blk(il, "attn_k.weight"), { E, E });
            L.k_b = c.get(blk(il, "attn_k.bias"), { E }, is_hy4);
            L.v_w = c.get(blk(il, "attn_v.weight"), { E, E });
            L.v_b = c.get(blk(il, "attn_v.bias"), { E }, is_hy4);
        } else {
            L.qkv_w = c.get(blk(il, "attn_qkv.weight"), { E, 3 * E });
            L.qkv_b = c.get(blk(il, "attn_qkv.bias"), { 3 * E }, is_qwen3vl);
        }
        L.q_norm_w = c.get(blk(il, "attn_q_norm.weight"), { static_cast<int64_t>(hp.d_head) }, false);
        L.k_norm_w = c.get(blk(il, "attn_k_norm.weight"), { static_cast<int64_t>(hp.d_head) }, false);
        L.o_w   = c.get(blk(il, "attn_out.weight"), { E, E });
        L.o_b   = c.get(blk(il, "attn_out.bias"), { E }, is_hy4);
        L.ls1_w = c.get(blk(il, "ls1.weight"), { E }, false);
        L.ln2_w = c.get(blk(il, "ln2.weight"), { E }, is_hy4);
        L.ln2_b = c.get(blk(il, "ln2.bias"), { E }, is_hy4);
        L.up_w  = c.get(blk(il, "ffn_up.weight"), { E, F });
        L.up_b  = c.get(blk(il, "ffn_up.bias"), { F }, is_hy4);
        L.down_w = c.get(blk(il, "ffn_down.weight"), { F, E });
        L.down_b = c.get(blk(il, "ffn_down.bias"), { E }, is_hy4);
        L.ls2_w  = c.get(blk(il, "ls2.weight"), { E }, false);
        if (f.tensor(blk(il, "ffn_gate.weight"))) {
            if (is_qwen3vl || is_hy4) {
                throw error(path + fmt(": layer %u has a gated FFN; this ViT's FFN has no gate", il));
            }
            L.gate_w = c.get(blk(il, "ffn_gate.weight"), { E, F });
            L.gate_b = c.get(blk(il, "ffn_gate.bias"), { F }, false);
            hp.use_swiglu_ffn = true;
        }
        if (f.tensor(fmt("v.deepstack.%u.fc1.weight", il))) {
            ++hp.n_deepstack;
        }
    }

    // --- projector / merger tensors ----------------------------------------------------------------------------------
    if (is_hy4) {
        const gguf_tensor * mm0 = f.tensor("mm.0.weight");
        const gguf_tensor * mm2 = f.tensor("mm.2.weight");
        if (!mm0 || !mm2) {
            throw error(path + ": the hy_v4_flash mmproj has no projector (mm.0.weight, mm.2.weight)");
        }
        if (mm0->n_dims == 4) {
            hp.n_mm_hidden = (uint32_t) mm0->ne[3];
            w.mm0_w = c.get("mm.0.weight", { 2, 2, E, (int64_t) hp.n_mm_hidden });
        } else {
            hp.n_mm_hidden = (uint32_t) mm0->ne[1];
            w.mm0_w = c.get("mm.0.weight", { 4 * E, (int64_t) hp.n_mm_hidden });
        }
        w.mm0_b = c.get("mm.0.bias", { (int64_t) hp.n_mm_hidden });
        if (mm2->n_dims == 4) {
            hp.n_out = (uint32_t) mm2->ne[3];
            w.mm2_w = c.get("mm.2.weight", { 1, 1, (int64_t) hp.n_mm_hidden, (int64_t) hp.n_out });
        } else {
            hp.n_out = (uint32_t) mm2->ne[1];
            w.mm2_w = c.get("mm.2.weight", { (int64_t) hp.n_mm_hidden, (int64_t) hp.n_out });
        }
        w.mm2_b         = c.get("mm.2.bias", { (int64_t) hp.n_out });
        w.image_newline = c.get("v.image_newline", { (int64_t) hp.n_out });
    } else if (nc_naming) {
        w.patch_merger_w = c.get("patch_merger.merging_layer.weight", { 4 * E, E });
        const gguf_tensor * win  = f.tensor("vision_language_adapter.w_in.weight");
        const gguf_tensor * wout = f.tensor("vision_language_adapter.w_out.weight");
        if (!win || !wout || win->n_dims != 2 || wout->n_dims != 2) {
            throw error(path + ": pixtral/nemochonk mmproj missing vision_language_adapter.w_in/w_out.weight");
        }
        hp.n_mm_hidden = (uint32_t) win->ne[1];
        hp.n_out       = (uint32_t) wout->ne[1];
        w.mm0_w = c.get("vision_language_adapter.w_in.weight", { E, (int64_t) hp.n_mm_hidden });
        w.mm0_b = c.get("vision_language_adapter.w_in.bias", { (int64_t) hp.n_mm_hidden }, false);
        w.mm2_w = c.get("vision_language_adapter.w_out.weight", { (int64_t) hp.n_mm_hidden, (int64_t) hp.n_out });
        w.mm2_b = c.get("vision_language_adapter.w_out.bias", { (int64_t) hp.n_out }, false);
    } else if (glm5next_merger) {
        // GLM-5.3-Flash (glm5next) merger: 2x2 downsample conv -> linear -> LayerNorm -> GELU -> SwiGLU MLP.
        const gguf_tensor * pm = f.tensor("mm.patch_merger.weight");
        if (!pm || (pm->n_dims != 4 && pm->n_dims != 2)) {
            throw error(path + ": glm5next mmproj tensor mm.patch_merger.weight must be 2D or 4D");
        }
        const int64_t out_dim = (pm->n_dims == 4) ? pm->ne[3] : pm->ne[1];
        if (out_dim <= 0) {
            throw error(path + ": glm5next mmproj mm.patch_merger.weight has invalid output dimension");
        }
        if (pm->n_dims == 4) {
            w.patch_merger_w = c.get("mm.patch_merger.weight",
                                     { static_cast<int64_t>(hp.n_merge), static_cast<int64_t>(hp.n_merge), E, out_dim });
        } else {
            w.patch_merger_w = c.get("mm.patch_merger.weight",
                                     { static_cast<int64_t>(hp.n_merge) * hp.n_merge * E, out_dim });
        }
        w.patch_merger_b = c.get("mm.patch_merger.bias", { out_dim }, false);
        w.mm_fc_w        = c.get("mm.model.fc.weight", { out_dim, out_dim });
        w.mm_post_norm_w = c.get("mm.post_norm.weight", { out_dim }, false);
        w.mm_post_norm_b = c.get("mm.post_norm.bias", { out_dim }, false);
        const gguf_tensor * mm_up   = f.tensor("mm.up.weight");
        const gguf_tensor * mm_down = f.tensor("mm.down.weight");
        if (!mm_up || !mm_down || mm_up->n_dims != 2 || mm_down->n_dims != 2) {
            throw error(path + ": glm5next mmproj missing SwiGLU merger weights (mm.up.weight, mm.down.weight)");
        }
        if (mm_up->ne[1] <= 0 || mm_down->ne[1] <= 0) {
            throw error(path + ": glm5next mmproj SwiGLU merger weights have invalid dimensions");
        }
        hp.n_mm_hidden = static_cast<uint32_t>(mm_up->ne[1]);
        hp.n_out       = static_cast<uint32_t>(mm_down->ne[1]);
        w.mm_gate_w    = c.get("mm.gate.weight", { out_dim, static_cast<int64_t>(hp.n_mm_hidden) });
        w.mm_up_w      = c.get("mm.up.weight", { out_dim, static_cast<int64_t>(hp.n_mm_hidden) });
        w.mm_down_w    = c.get("mm.down.weight", { static_cast<int64_t>(hp.n_mm_hidden), static_cast<int64_t>(hp.n_out) });
        w.mm0_w        = w.mm_up_w;
        w.mm2_w        = w.mm_down_w;
    } else {
        // qwen3vl_merger, inkling2v, glm4v, moonvit, or v.*-named pixtral
        const char * mm0_name = f.tensor("mm.0.weight") ? "mm.0.weight" : (is_inkling ? "mm.1.weight" : "mm.0.weight");
        const char * mm0_bias = f.tensor("mm.0.weight") ? "mm.0.bias"   : (is_inkling ? "mm.1.bias"   : "mm.0.bias");
        const gguf_tensor * mm0 = f.tensor(mm0_name);
        const gguf_tensor * mm2 = f.tensor("mm.2.weight");
        if (!mm0 || !mm2) {
            throw error(path + ": the mmproj has no merger (mm.0.weight, mm.2.weight)");
        }
        if (mm0->n_dims != 2 || mm2->n_dims != 2) {
            throw error(path + ": the merger weights mm.0 / mm.2 must be matrices");
        }
        w.patch_merger_w = c.get("patch_merger.merging_layer.weight", { 4 * E, E }, false);
        const int64_t mm0_in = w.patch_merger_w ? E : (4 * E);
        hp.n_mm_hidden = (uint32_t) mm0->ne[1];
        hp.n_out       = (uint32_t) mm2->ne[1];
        w.mm0_w        = c.get(mm0_name, { mm0_in, (int64_t) hp.n_mm_hidden });
        w.mm0_b        = c.get(mm0_bias, { (int64_t) hp.n_mm_hidden }, is_qwen3vl);
        w.mm2_w        = c.get("mm.2.weight", { (int64_t) hp.n_mm_hidden, (int64_t) hp.n_out });
        w.mm2_b        = c.get("mm.2.bias", { (int64_t) hp.n_out }, is_qwen3vl);
        (void) is_glm4v;
        (void) is_moonvit;
    }

    // --- the width check (mtmd.cpp; plan 2.2c) -------------------------------------------------------------------------
    if (hp.n_deepstack > 0) {
        if (opt.n_embd_text > 0 && hp.n_mmproj_embd() == opt.n_embd_text) {
            throw error(path + fmt(": the mmproj's rows are %u wide (merger %u x (1 + %u deepstack layers)); the width "
                                   "matches n_embd, but Qwen4 takes no deepstack input (llama.cpp would take the file "
                                   "and read the deepstack features as embedding values); pictures are off",
                                   hp.n_mmproj_embd(), hp.n_out, hp.n_deepstack));
        }
        if (opt.n_embd_text > 0) {
            throw error(path + fmt(": the mmproj's rows are %u wide (merger %u x (1 + %u deepstack layers)), the text "
                                   "model's n_embd is %u: a deepstack mmproj does not fit Qwen4 (llama.cpp refuses it "
                                   "too); pictures are off",
                                   hp.n_mmproj_embd(), hp.n_out, hp.n_deepstack, opt.n_embd_text));
        }
        throw error(path + fmt(": the mmproj has %u deepstack layers (rows %u wide); Qwen4 takes no deepstack input",
                               hp.n_deepstack, hp.n_mmproj_embd()));
    }
    if (opt.n_embd_text > 0 && hp.n_mmproj_embd() != opt.n_embd_text) {
        throw error(path + fmt(": the mmproj's rows are %u wide, the text model's n_embd is %u: wrong mmproj for this "
                               "model; pictures are off",
                               hp.n_mmproj_embd(), opt.n_embd_text));
    }
    return m;
}

uint64_t mmproj::weight_bytes() const {
    uint64_t total = 0;
    if (file_) {
        for (const auto & t : file_->tensors()) {
            total += t.nbytes;
        }
    } else if (bin_backing_) {
        total = bin_backing_->logical_weight_bytes;
    }
    return total;
}

std::vector<std::string> mmproj::describe() const {
    const mmproj_hparams & h = hp_;
    std::vector<std::string> out;
    out.push_back(fmt("mmproj: %s (%s), %u layers, width %u, %u heads x %u, ffn %u, eps %g", h.projector.c_str(),
                      mmproj_family_name(h.family), h.n_layer, h.n_embd, h.n_head, h.d_head, h.n_ff, (double) h.eps));
    const uint32_t merge_in = h.n_merge * h.n_merge * h.n_embd;
    out.push_back(fmt("mmproj: patch %u, merge %u (factor %u), position grid %ux%u, merger %u -> %u -> %u", h.patch_size,
                      h.n_merge, h.factor(), h.n_pos_side, h.n_pos_side, merge_in, h.n_mm_hidden, h.n_out));
    const int64_t area = (int64_t) h.factor() * h.factor();
    out.push_back(fmt("mmproj: pixels %d to %d (%lld to %lld tokens)", h.image_min_pixels, h.image_max_pixels,
                      (long long) (h.image_min_pixels / area), (long long) (h.image_max_pixels / area)));
    out.push_back("mmproj: types " + type_summary());
    return out;
}

std::string mmproj::type_summary() const {
    std::map<std::string, uint64_t> bytes;
    if (file_) {
        for (const auto & t : file_->tensors()) {
            bytes[type_name(t.type)] += t.nbytes;
        }
    } else if (bin_backing_) {
        for (const auto & kv : bin_backing_->type_bytes) {
            bytes[type_name(kv.first)] += kv.second;
        }
    }
    std::string s;
    for (const auto & kv : bytes) {
        s += fmt("%s%s:%.1fM", s.empty() ? "" : " ", kv.first.c_str(), (double) kv.second / 1e6);
    }
    return s;
}

}  // namespace q4
