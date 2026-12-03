// Project Maya - qwen4moe
//
// GGUF reader for the qwen4moe engine. It maps a model file (and the other parts of a split model), parses the
// key/value metadata and the tensor directory, and checks every size and offset against the file, so a damaged
// or truncated file is reported as an error instead of being read out of bounds.
//
// Self-contained: the C++ standard library and the operating system's file mapping (POSIX mmap, Win32 file mapping).

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace q4 {

// Every load or format problem is thrown as q4::error with a message meant for the user.
struct error : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// GGUF metadata value types, numbered as in the file format.
enum class gv : uint32_t {
    u8 = 0, i8 = 1, u16 = 2, i16 = 3, u32 = 4, i32 = 5, f32 = 6, boolean = 7,
    str = 8, arr = 9, u64 = 10, i64 = 11, f64 = 12,
};

const char * gv_name(gv t);

// ggml tensor type ids, numbered as in GGUF files. Only the layout facts live here (block size, block bytes);
// the dequantisers are in q4_quant.
enum ggml_type_id : uint32_t {
    T_F32 = 0, T_F16 = 1, T_Q4_0 = 2, T_Q4_1 = 3, T_Q5_0 = 6, T_Q5_1 = 7, T_Q8_0 = 8, T_Q8_1 = 9,
    T_Q2_K = 10, T_Q3_K = 11, T_Q4_K = 12, T_Q5_K = 13, T_Q6_K = 14, T_Q8_K = 15,
    T_IQ2_XXS = 16, T_IQ2_XS = 17, T_IQ3_XXS = 18, T_IQ1_S = 19, T_IQ4_NL = 20, T_IQ3_S = 21, T_IQ2_S = 22,
    T_IQ4_XS = 23, T_I8 = 24, T_I16 = 25, T_I32 = 26, T_I64 = 27, T_F64 = 28, T_IQ1_M = 29, T_BF16 = 30,
    T_TQ1_0 = 34, T_TQ2_0 = 35, T_MXFP4 = 39, T_NVFP4 = 40, T_Q1_0 = 41, T_Q2_0 = 42, T_F8_E4M3 = 43,
    T_COUNT = 44,
};

struct type_info {
    const char * name;
    int64_t      block;  // elements per block
    int64_t      bytes;  // bytes per block
};

// nullptr for an id that is unknown or was removed from the format
const type_info * get_type_info(uint32_t type);
const char *      type_name(uint32_t type);
// bytes of one row of ne0 elements; throws if ne0 is not a whole number of blocks
uint64_t          row_bytes(uint32_t type, int64_t ne0);

struct gguf_kv {
    std::string key;
    gv          type     = gv::u8;
    gv          arr_type = gv::u8;  // element type when type == arr
    uint64_t    n        = 0;       // element count when type == arr

    // scalar value, kept in the widest form of its kind
    uint64_t u = 0;     // u8 u16 u32 u64 boolean
    int64_t  i = 0;     // i8 i16 i32 i64
    double   f = 0.0;   // f32 f64
    std::string s;      // str

    std::vector<uint8_t>     raw;   // numeric array: its little-endian elements as stored
    std::vector<std::string> strs;  // string array
};

struct gguf_tensor {
    std::string     name;
    uint32_t        n_dims = 0;
    int64_t         ne[4]  = {1, 1, 1, 1};  // ggml order: ne[0] is the contiguous dimension
    uint32_t        type   = 0;             // ggml type id
    uint64_t        offset = 0;             // offset in its part's data section
    uint32_t        part   = 0;             // which file of a split model holds it
    const uint8_t * data   = nullptr;       // mapped bytes
    uint64_t        nbytes = 0;

    int64_t nelements() const { return ne[0] * ne[1] * ne[2] * ne[3]; }
    int64_t nrows() const { return ne[1] * ne[2] * ne[3]; }
    std::string shape_str() const;
};

class mapped_file;

class gguf_model_file {
public:
    // Opens a GGUF file. When it is part 1 of a split model (split.count > 1), the other parts are opened from the
    // same directory with the standard "<prefix>-NNNNN-of-MMMMM.gguf" names. Throws q4::error.
    static std::unique_ptr<gguf_model_file> open(const std::string & path);
    ~gguf_model_file();

    gguf_model_file(const gguf_model_file &) = delete;
    gguf_model_file & operator=(const gguf_model_file &) = delete;

    uint32_t            version() const { return version_; }
    const std::string & path() const { return path_; }
    size_t              n_parts() const { return parts_.size(); }
    uint64_t            data_bytes() const { return data_bytes_; }  // all tensor bytes, all parts
    uint64_t            file_bytes() const { return file_bytes_; }  // all parts

    const std::vector<gguf_kv> & kvs() const { return kvs_; }
    const gguf_kv *              kv(const std::string & key) const;
    bool                         has(const std::string & key) const { return kv(key) != nullptr; }

    // Typed getters: false when the key is absent; q4::error when it is present with a type that cannot convert
    // without loss (integers convert between widths when the value fits; f32 and f64 convert to each other).
    bool get(const std::string & key, uint32_t & out) const;
    bool get(const std::string & key, int32_t & out) const;
    bool get(const std::string & key, uint64_t & out) const;
    bool get(const std::string & key, int64_t & out) const;
    bool get(const std::string & key, float & out) const;
    bool get(const std::string & key, bool & out) const;
    bool get(const std::string & key, std::string & out) const;

    // Arrays: any integer element type (and bool) converts to the requested integer vector when every value fits.
    bool get_arr(const std::string & key, std::vector<uint32_t> & out) const;
    bool get_arr(const std::string & key, std::vector<uint64_t> & out) const;
    bool get_arr(const std::string & key, std::vector<int32_t> & out) const;
    bool get_arr(const std::string & key, std::vector<float> & out) const;
    bool get_arr(const std::string & key, std::vector<std::string> & out) const;
    // number of elements of an array key (0 and false when absent or not an array)
    bool arr_len(const std::string & key, uint64_t & n) const;

    // A per-layer key that may be a scalar (broadcast to n entries) or an array of exactly n entries.
    bool get_key_or_arr(const std::string & key, std::vector<uint32_t> & out, size_t n) const;
    bool get_key_or_arr(const std::string & key, std::vector<float> & out, size_t n) const;

    const std::vector<gguf_tensor> & tensors() const { return tensors_; }
    const gguf_tensor *              tensor(const std::string & name) const;

private:
    gguf_model_file() = default;
    void parse_part(uint32_t part_no, const std::string & path, bool first);

    std::string                                  path_;
    uint32_t                                     version_    = 0;
    uint64_t                                     data_bytes_ = 0;
    uint64_t                                     file_bytes_ = 0;
    std::vector<std::unique_ptr<mapped_file>>    parts_;
    std::vector<gguf_kv>                         kvs_;
    std::unordered_map<std::string, size_t>      kv_index_;
    std::vector<gguf_tensor>                     tensors_;
    std::unordered_map<std::string, size_t>      tensor_index_;
};

}  // namespace q4
