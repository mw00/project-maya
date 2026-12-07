// Project Maya - qwen4moe
//
// GGUF reader for the qwen4moe engine. It maps a model file (and the other parts of a split model, and any extra
// files given with it), parses the key/value metadata and the tensor directory, and checks every size and offset
// against the file, so a damaged or truncated file is reported as an error instead of being read out of bounds.
//
// Specification: llama.cpp PR #33626 (commit c1ba741d), MIT - the file set rules of src/llama-model-loader.cpp
// (the llama_model_loader constructor: numbered parts, extra shards, the PLE table file), described in
// docs/qwen4moe/SPEC.md 1.6.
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

// FITQ weights (q4_fitq.h, docs/qwen4moe/FITQ.md): not GGUF types, so their ids lie above the GGUF range (and away
// from the EXL3 ids 0x100 .. 0x118). T_FITQ is a matrix of packed / plain8 records, each slice (routed expert) its own
// record with its own code type; T_FITQ_TABLE a lookup table of int8row / packedrow rows. Neither has a fixed row size:
// their bytes are reached through gguf_tensor::fq.
constexpr uint32_t T_FITQ       = 0x120;
constexpr uint32_t T_FITQ_TABLE = 0x121;
// Fast-mode device-only group-128 symmetric INT8 weight layout (quantized from BF16 at VRAM upload when
// repeatable is off): per row of n_in elements (n_in % 128 == 0), n_in contiguous int8 weights followed by
// (n_in / 128) FP32 scales, padded up to 16-byte alignment.
constexpr uint32_t T_I8G128     = 0x122;
inline bool     is_fitq_type(uint32_t t) { return t == T_FITQ; }
inline bool     is_fitq_table_type(uint32_t t) { return t == T_FITQ_TABLE; }
inline uint64_t i8g128_row_bytes(int64_t n_in) {
    return (uint64_t) (((n_in + (n_in / 128) * 4) + 15) & ~int64_t(15));
}
// EXL3 trellis weights (q4_exl3.h, docs/qwen4moe/EXL3.md): not GGUF types, so their ids lie above the GGUF range.
// T_EXL3_BASE + K is a matrix of K bits a weight (1..8): every 16 inputs of an output cost 2K bytes, so row_bytes()
// times the outputs is a slice's trellis. T_EXL3_RING + K is an n-gram table of trellis rings: a row of ne0 values is
// an FP16 scale and ne0 * K bits.
constexpr uint32_t T_EXL3_BASE = 0x100;
constexpr uint32_t T_EXL3_RING = 0x110;
inline bool is_exl3_type(uint32_t t) { return t > T_EXL3_BASE && t <= T_EXL3_BASE + 8; }
inline bool is_exl3_ring_type(uint32_t t) { return t > T_EXL3_RING && t <= T_EXL3_RING + 8; }
inline int  exl3_bits(uint32_t t) { return is_exl3_type(t) ? (int) (t - T_EXL3_BASE) : (int) (t - T_EXL3_RING); }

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

struct fitq_side;  // q4_fitq.h
struct exl3_side;  // q4_exl3.h

struct gguf_tensor {
    std::string     name;
    uint32_t        n_dims = 0;
    int64_t         ne[4]  = {1, 1, 1, 1};  // ggml order: ne[0] is the contiguous dimension
    uint32_t        type   = 0;             // ggml type id
    uint64_t        offset = 0;             // offset in its part's data section
    uint64_t        file_offset = UINT64_MAX;  // absolute byte offset in part_path(part), or UINT64_MAX if synthesized
    uint32_t        part   = 0;             // which file holds it: an index for gguf_model_file::part_path()
    const uint8_t * data   = nullptr;       // mapped bytes
    uint64_t        nbytes = 0;
    const fitq_side * fq = nullptr;  // a FITQ tensor's side data (q4_fitq.h), else null
    const exl3_side * x3 = nullptr;  // an EXL3 tensor's side data (q4_exl3.h), else null

    int64_t nelements() const { return ne[0] * ne[1] * ne[2] * ne[3]; }
    int64_t nrows() const { return ne[1] * ne[2] * ne[3]; }
    std::string shape_str() const;
};

class mapped_file;

// the tensor a PLE table file (convert_hf_to_gguf.py --ple-only) holds, and nothing else
extern const char * const k_ple_table_tensor;  // "per_layer_token_embd.weight"

class gguf_model_file {
public:
    // Opens a GGUF file. When it is part 1 of a split model (split.count > 1), the other parts are opened from the
    // same directory with the standard "<prefix>-NNNNN-of-MMMMM.gguf" names. Throws q4::error.
    static std::unique_ptr<gguf_model_file> open(const std::string & path);

    // Opens a model given as several files, by the rules of llama.cpp's loader (-m with --shard / --ple):
    //  - paths[0] is the model, or part 1 of a split model. Its numbered parts are found beside it by name; a given
    //    path with the same file name as one of them replaces it (the parts may be in different directories). When
    //    part 1's own name is not numbered, the paths must be exactly its parts, in order.
    //  - Every other path is an extra file whose tensors join the model. A tensor name may not repeat, except that
    //    an extra file holding only per_layer_token_embd.weight (a PLE table file) replaces the model's table.
    //  - When such a PLE table file is given, one numbered part may be missing or hold only the table: it is then
    //    taken to have held only the table, provided the other parts hold all the other tensors.
    // The same path given twice counts once. Metadata comes from the first file only. Throws q4::error.
    static std::unique_ptr<gguf_model_file> open(const std::vector<std::string> & paths);
    // Opens one file on its own: split keys are not followed (a part of a split model reads as that part alone).
    static std::unique_ptr<gguf_model_file> open_file(const std::string & path);
    // Opens a FITQ model folder (one *.fitq file beside the checkpoint's config.json and tokenizer files; q4_fitq.h)
    // as the qwen4exp GGUF it stands for: the metadata llama.cpp's converter would write, and the tensors under their
    // GGUF names - exact tensors in place or converted to F32, packed and plain8 matrices as FITQ tensors. open() and
    // open_file() take such a folder too (or its .fitq file, or its config.json). Throws q4::error.
    static std::unique_ptr<gguf_model_file> open_fitq(const std::string & dir);
    bool is_fitq() const { return fitq_; }  // a model folder read through open_fitq()
    // Opens an EXL3 model directory (exllamav3's safetensors; q4_exl3.h) as the qwen4exp GGUF it stands for: the
    // metadata llama.cpp's converter would write, and the tensors under their GGUF names - those it stores
    // unquantized as they are or converted to F32, the trellis matrices as EXL3 tensors. open() and open_file() take
    // such a directory too (or its config.json). Throws q4::error.
    static std::unique_ptr<gguf_model_file> open_exl3(const std::string & dir);
    bool is_exl3() const { return exl3_; }  // a model directory read through open_exl3()
    ~gguf_model_file();

    gguf_model_file(const gguf_model_file &) = delete;
    gguf_model_file & operator=(const gguf_model_file &) = delete;

    uint32_t            version() const { return version_; }
    const std::string & path() const { return path_; }
    size_t              n_parts() const { return fitq_ || exl3_ ? part_paths_.size() : parts_.size(); }  // files
                                                         // read (a skipped part is not one; FITQ: its .fitq
                                                         // file; EXL3: its safetensors files)
    const std::string & part_path(size_t i) const { return part_paths_.at(i); }
    size_t              n_skipped() const { return n_skipped_; }  // numbered parts skipped for a given PLE table
    // what the loader did beyond reading one file (an extra file, a replaced table, a skipped part), one line each
    const std::vector<std::string> & notes() const { return notes_; }
    uint64_t            data_bytes() const { return data_bytes_; }  // the bytes of the tensors in use, all files
    uint64_t            file_bytes() const { return file_bytes_; }  // all files read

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

    std::string                                  path_;
    uint32_t                                     version_    = 0;
    uint64_t                                     data_bytes_ = 0;
    uint64_t                                     file_bytes_ = 0;
    size_t                                       n_skipped_  = 0;
    std::vector<std::unique_ptr<mapped_file>>    parts_;
    std::vector<std::string>                     part_paths_;
    std::vector<std::string>                     notes_;
    std::vector<gguf_kv>                         kvs_;
    std::unordered_map<std::string, size_t>      kv_index_;
    std::vector<gguf_tensor>                     tensors_;
    std::unordered_map<std::string, size_t>      tensor_index_;
    bool                                         fitq_ = false;
    bool                                         exl3_ = false;
    std::shared_ptr<void>                        keep_;  // what open_fitq's / open_exl3's tensors point into
};

// The names of the regular files in a directory (UTF-8 on every OS), sorted; empty when it cannot be read.
std::vector<std::string> list_files(const std::string & dir);
// whether a regular file exists at path
bool file_exists(const std::string & path);

}  // namespace q4
