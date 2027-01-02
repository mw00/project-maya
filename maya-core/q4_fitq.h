// Project Maya - Maya-Core
// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/SPEC.md
// Spec: docs/maya-core/spec/gguf-quant-blocks.md
//
// FITQ 1.0 format foundation: trellis code parameters, exact ring/tile decoders, Hadamard rotation,
// SHA-256 integrity verification, strict JSON parser, FITQ container reader, and backend-agnostic
// tensor/table descriptors used by the CPU lane and GPU backends.
//
// Self-contained: portable C++17 and OS file mapping only (POSIX mmap, Win32 file mapping).

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace q4 {

class thread_pool;

// ---------------------------------------------------------------------------------------------------------------
// Code types (FITQ 1.0: seven trellis codes plus plain8)

enum fitq_code : int8_t {
    FITQ_PLAIN8 = -1,
    FITQ_T2     = 0,
    FITQ_T2P5   = 1,
    FITQ_T3     = 2,
    FITQ_T3P5   = 3,
    FITQ_T4     = 4,
    FITQ_T5     = 5,
    FITQ_T6     = 6,
    FITQ_N_CODES = 7,
};

struct fitq_code_info {
    const char * name;
    int          bits_x2;        // 2 * nominal bits per weight (4, 5, 6, 7, 8, 10, 12)
    int          V;              // values per step (4)
    int          L;              // state window bits (32 or 24)
    int          kS;             // total bits per step
    int          W;              // u32 words per 256-value tile
    int32_t      centre256;      // centre * 256 (exact integer)
    int32_t      centre_s8_256;  // (centre - 128) * 256 for signed-int8 lowered kernels
    float        centre;         // centre256 / 256.0f (exact in FP32)
    int          kS_c;           // coarse bits per step (0 for monolithic)
    int          fine_bits;      // uncoded fine bits per weight (0 for monolithic)
    bool         is_q2;          // true for Q2 coarse (t3p5), false for Q3 (t4..t6)
    uint32_t     sc;             // coarse scale multiplier (0 for monolithic)
    uint32_t     delta;          // fine scale multiplier (0 for monolithic)
};

// Returns code info for FITQ_T2..FITQ_T6, or nullptr if out of range.
const fitq_code_info * fitq_code_spec(int8_t code);
// Looks up a code type by its case-sensitive name ("t2".."t6"); returns false if unknown.
bool                   fitq_find_code(const std::string & name, int8_t & out_code);
// Number of u32 words in a ring of n_vals values (n_vals > 0, multiple of 32).
uint32_t               fitq_ring_words(int8_t code, int32_t n_vals);
// Number of u32 words per row of a packedrow table of width d (d > 0, multiple of 32).
uint32_t               fitq_packedrow_stride_words(int8_t code, int32_t d);

// ---------------------------------------------------------------------------------------------------------------
// Exact trellis decoding & Hadamard rotation (FITQ 1.0)

// Returns true iff n_vals is a positive multiple of 32 and all unused pad bits in the ring are zero.
bool fitq_check_pad_bits(int8_t code, const uint32_t * words, int32_t n_vals);

// Decodes one ring of n_vals values (positive multiple of 32; 256 for a 16x16 tile) into uint8_t q[0..n_vals-1].
void fitq_decode_ring_u8(int8_t code, const uint32_t * words, int32_t n_vals, uint8_t * out_q);

// Decodes one 16x16 tile (256 values, row-major tile order) into out_q[256].
void fitq_decode_tile_u8(int8_t code, const uint32_t * words, uint8_t out_q[256]);

// Decodes one packedrow table row of width d (multiple of 32) into FP32 dst[0..d-1] using left-to-right FP32 arithmetic.
void fitq_decode_packedrow_f32(int8_t code, const uint32_t * row_words, uint16_t scale_f16, float unit, int32_t d,
                               float * dst);

// Decodes one int8row table row of width d into FP32 dst[0..d-1].
void fitq_decode_int8row_f32(const uint8_t * row_u8, uint16_t scale_f16, int32_t d, float * dst);

// Orthonormal Sylvester-order Walsh-Hadamard transform in place over consecutive blocks of `block` (power of 2).
void fitq_fwht_f32(float * x, int64_t n, int32_t block);
void fitq_fwht_f64(double * x, int64_t n, int32_t block);

// Multiplies x[i] by -1 where bit (i & 31) of signs[i >> 5] is 1.
void fitq_apply_signs_f32(float * x, int64_t n, const uint32_t * signs);
void fitq_apply_signs_f64(double * x, int64_t n, const uint32_t * signs);

// Input rotation: optional in_perm, then in_signs, then had_{rot_in}. src and dst may alias only when in_perm == nullptr.
void fitq_rotate_in_f32(const float * src, float * dst, int64_t K, int32_t rot_in, const uint32_t * in_signs,
                        const int32_t * in_perm);

// Output inverse rotation: had_{rot_out}, then out_signs (starting at bit sign_bit_offset, multiple of 32).
void fitq_rotate_out_inv_f32(float * y, int64_t N, int32_t rot_out, const uint32_t * out_signs,
                             int64_t sign_bit_offset = 0);

// ---------------------------------------------------------------------------------------------------------------
// Backend-agnostic matrix and table views (attached to gguf_tensor for CPU and future GPU backends)

struct fitq_matrix_desc {
    int8_t           code          = FITQ_PLAIN8;  // FITQ_PLAIN8 (-1) or FITQ_T2..FITQ_T6 (0..6)
    int32_t          rot_in        = 1;            // power of 2 dividing n_in (1..4096)
    int32_t          rot_out       = 1;            // power of 2 dividing n_out (1..128)
    int64_t          n_in          = 0;            // K (multiple of 16)
    int64_t          n_out         = 0;            // N (logical output rows, multiple of 16)
    int64_t          raw_n_out     = 0;            // stored output rows in the underlying FITQ record
    float            unit          = 1.0f;         // record unit (1.0f for plain8)
    int32_t          centre256     = 32768;        // code centre * 256 (32768 for plain8)

    // Mapped pointers into the FITQ payload (zero-copy).
    const uint8_t *  streams       = nullptr;      // packed tiles (u32) or plain8 row-major u8
    uint64_t         streams_bytes = 0;
    const uint16_t * s_row         = nullptr;      // fp16[raw_n_out]
    const uint32_t * in_signs      = nullptr;      // ceil(n_in / 32) u32 words; nullptr iff rot_in == 1
    const uint32_t * out_signs     = nullptr;      // ceil(raw_n_out / 32) u32 words; nullptr iff rot_out == 1

    // Contiguous mapped byte span covering this matrix's own parts (out_signs + s_row + streams/u8),
    // for variable-span device staging/tiering without hardware constants.
    const uint8_t *  span_base     = nullptr;
    uint64_t         span_bytes    = 0;
    uint64_t         off_streams   = 0;
    uint64_t         off_s_row     = 0;
    uint64_t         off_out_signs = UINT64_MAX;   // UINT64_MAX when out_signs == nullptr

    // Optional zero-copy layout adapters:
    //   rows_map: (n_out / row_block) entries mapping logical output block b -> stored block rows_map[b],
    //             where row_block is a positive multiple of both 16 and rot_out.
    //   in_perm:  n_in entries such that rotated input reads x_logical[in_perm[i]] before in_signs & had_in.
    const int32_t *  rows_map      = nullptr;
    int32_t          row_block     = 0;
    const int32_t *  in_perm       = nullptr;
};

struct fitq_tensor_desc {
    std::vector<fitq_matrix_desc> slices;
    bool                          shared_in_signs = false;

    int64_t                  n_slices() const { return (int64_t) slices.size(); }
    const fitq_matrix_desc & slice(int64_t i = 0) const { return slices[(size_t) i]; }
};

struct fitq_table_shard {
    int8_t           code       = FITQ_PLAIN8;  // -2 = exact, -1 = int8row, 0..6 = packedrow t2..t6
    uint32_t         exact_type = 0;            // ggml type id when code == -2
    uint64_t         row_start  = 0;
    uint64_t         n_rows     = 0;
    int32_t          head_dim   = 0;
    float            unit       = 1.0f;
    int32_t          centre256  = 32768;
    uint32_t         row_words  = 0;
    uint64_t         row_bytes  = 0;
    const uint8_t *  data       = nullptr;      // streams / u8 / exact bytes
    uint64_t         data_off   = 0;            // byte offset of data in file_path (0 when unknown)
    const uint16_t * scale      = nullptr;      // fp16[n_rows]; nullptr for exact
    uint64_t         scale_off  = 0;            // byte offset of scale in file_path (0 when unknown)
};

struct fitq_table_desc {
    int32_t                       head_dim       = 0;
    uint64_t                      total_rows     = 0;
    uint64_t                      max_row_bytes  = 0;
    uint64_t                      uniform_stride = 0;  // non-zero when all shards except possibly the last share this row count
    std::string                   file_path;          // the container file (for direct reads of the row cache)
    std::vector<fitq_table_shard> shards;

    // Locates the shard index and local row index for global row r; throws q4::error if out of range.
    void locate(uint64_t r, uint32_t & shard_idx, uint64_t & local_row) const;
    // Lazily decodes global row r directly from the mapped file into FP32 dst[0..head_dim-1].
    void decode_row(uint64_t r, float * dst) const;
    // Decodes a shard row from explicit scale_f16 and data bytes (used by the PLE row cache).
    void decode_shard_row(uint32_t shard_idx, uint16_t scale_f16, const uint8_t * row_bytes, float * dst) const;
};

// Exact FP32 canonical rotated-basis matmul (for --repeatable / MAYA_Q4_CPU_LANE=off and reference verification).
void fitq_matmul_f32(thread_pool * pool, const fitq_matrix_desc & m, const float * x, int64_t xs, int64_t T,
                     float * y, int64_t ys);

// Reconstructs original-basis weight W [n_out, n_in] in FP64 from FP32 W~ and rounds once to FP32.
void fitq_dequant_orig_f32(const fitq_matrix_desc & m, float * dst_f32);

// ---------------------------------------------------------------------------------------------------------------
// SHA-256 (FIPS 180-4, self-contained)

struct sha256_state {
    uint32_t h[8]  = {};
    uint8_t  buf[64] = {};
    uint64_t total = 0;
    size_t   len   = 0;

    sha256_state();
    void        update(const void * data, size_t n);
    void        finish(uint8_t digest[32]);
    std::string finish_hex();
};

std::string fitq_sha256_hex(const void * data, size_t n);

// ---------------------------------------------------------------------------------------------------------------
// Strict JSON DOM (with duplicate-key detection and raw source byte spans)

struct fitq_json_member;  // one key and its value of an object, in source order (defined below)

struct fitq_json {
    enum class kind : uint8_t { null_v, bool_v, int_v, real_v, str_v, arr_v, obj_v };

    kind                                      type = kind::null_v;
    bool                                      b    = false;
    int64_t                                   i    = 0;
    double                                    f    = 0.0;
    std::string                               s;
    std::vector<fitq_json>                    arr;
    std::vector<fitq_json_member>             obj;
    std::unordered_map<std::string, size_t>   obj_idx;
    size_t                                    raw_begin = 0;  // byte offset in source JSON text
    size_t                                    raw_end   = 0;

    bool              is_null() const { return type == kind::null_v; }
    bool              is_bool() const { return type == kind::bool_v; }
    bool              is_int() const { return type == kind::int_v; }
    bool              is_real() const { return type == kind::real_v; }
    bool              is_number() const { return type == kind::int_v || type == kind::real_v; }
    bool              is_str() const { return type == kind::str_v; }
    bool              is_arr() const { return type == kind::arr_v; }
    bool              is_obj() const { return type == kind::obj_v; }
    double            as_double() const { return type == kind::int_v ? (double) i : f; }
    const fitq_json * get(const std::string & key) const;
};

// Not std::pair<std::string, fitq_json>: std::pair's constructor constraints need fitq_json complete inside its own
// definition, which clang with libstdc++ 15 rejects.
struct fitq_json_member {
    std::string first;
    fitq_json   second;

    fitq_json_member(std::string key, fitq_json value) : first(std::move(key)), second(std::move(value)) {}
};

// Parses a JSON document strictly (rejects duplicate keys, trailing garbage, NaN/Inf).
fitq_json fitq_parse_json(const char * data, size_t len, const std::string & ctx);

// ---------------------------------------------------------------------------------------------------------------
// FITQ 1.0 Container Reader

enum class fitq_kind : uint8_t {
    packed = 0,
    plain8,
    int8row,
    packedrow,
    exact,
    signs,
    unknown,
};

enum class fitq_dtype : uint8_t {
    none = 0,
    BOOL, U8, I8, U16, I16, U32, I32, U64, I64,
    F16, BF16, F32, F64, F8_E4M3, F8_E5M2,
};

size_t fitq_dtype_size(fitq_dtype dt);
bool   fitq_parse_dtype(const std::string & name, fitq_dtype & out);

struct fitq_part {
    uint64_t        offset = 0;
    uint64_t        nbytes = 0;
    const uint8_t * ptr    = nullptr;
};

struct fitq_record {
    std::string              name;
    fitq_kind                kind     = fitq_kind::unknown;
    std::string              unknown_reason;
    std::string              role;
    int64_t                  layer    = -1;
    std::vector<int64_t>     shape;

    // Kind-specific metadata
    int8_t                   code     = FITQ_PLAIN8;
    float                    unit     = 1.0f;
    double                   centre   = 0.0;
    int32_t                  rot_in   = 1;
    int32_t                  rot_out  = 1;
    std::string              sign_in;
    fitq_dtype               dtype    = fitq_dtype::none;
    int64_t                  sign_n   = 0;
    int32_t                  sign_blk = 1;

    // Raw parts map (part name -> {offset, nbytes, ptr})
    std::vector<std::pair<std::string, fitq_part>> parts;

    const fitq_part * part(const std::string & pname) const;
    // Contiguous byte span of all parts of this record inside the mapped payload.
    void              span(const uint8_t *& base, uint64_t & nbytes) const;
};

struct fitq_names {
    std::string embedding;
    std::string experts;
    std::string head;
    std::string layers;
};

struct fitq_source_file {
    std::string name;
    uint64_t    bytes = 0;
    std::string sha256;
};

struct fitq_open_options {
    bool verify_payload_sha  = false;  // verify every tensor's payload sha256 + gap zero bytes + payload value rules
    bool verify_source_files = true;   // validate meta.source_files schema (and check files opened by the loader)
    bool allow_partial       = false;  // refuse non-null meta.partial unless true
};

class fitq_mmap;

class fitq_file {
  public:
    // Opens a FITQ file or a model folder containing exactly one *.fitq file.
    static std::unique_ptr<fitq_file> open(const std::string & path, const fitq_open_options & opt = {});
    // P1-01: Opens a FITQ container directly from a duplicated verified OS handle (zero pathname reopen).
    static std::unique_ptr<fitq_file> open_verified_handle(const std::string & display_path,
                                                           const std::string & dir_path,
                                                           intptr_t dup_handle,
                                                           uint64_t expected_dev_or_vol,
                                                           uint64_t expected_ino_or_idx,
                                                           uint64_t expected_size,
                                                           const fitq_open_options & opt = {});
    ~fitq_file();

    fitq_file(const fitq_file &)             = delete;
    fitq_file & operator=(const fitq_file &) = delete;

    const std::string & path() const { return file_path_; }
    const std::string & dir() const { return dir_path_; }
    uint64_t            file_bytes() const { return file_bytes_; }
    uint64_t            payload_offset() const { return payload_off_; }
    uint64_t            payload_bytes() const { return payload_bytes_; }
    const std::string & signature() const { return signature_; }
    const std::string & weights_sha256() const { return weights_sha256_; }
    const std::string & snapshot() const { return snapshot_; }
    const fitq_names &  names() const { return names_; }
    const fitq_json &   meta() const { return meta_; }

    const std::vector<fitq_record> & records() const { return records_; }
    const fitq_record *              record(const std::string & name) const;

    // Validates a needed record's kind/shape/rotation/value rules; throws q4::error naming the record on failure.
    // Also refuses unknown records by name and reason (FITQ 1.0 §11.1).
    void validate_record(const fitq_record & rec, bool check_payload_values = true) const;

    // Checks a sibling file against meta.source_files if listed; returns false if absent from source_files.
    bool verify_sibling_file(const std::string & filename, const std::string & full_path) const;
    // P1-01: Verifies already-read verified sibling bytes against meta.source_files without pathname I/O.
    bool verify_sibling_bytes(const std::string & filename, const std::string & bytes) const;

    // Verifies that this file (as a drafter) pairs cleanly with a target fitq_file (FITQ 1.0 §4.2.4).
    void check_drafter_for(const fitq_file & target) const;

    // Records skipped as unknown during open (name + reason).
    const std::vector<std::string> & skipped_unknown() const { return skipped_unknown_; }

    // Builds a fitq_matrix_desc for a validated packed or plain8 record.
    fitq_matrix_desc make_matrix_desc(const fitq_record & rec) const;

  private:
    fitq_file() = default;
    static std::unique_ptr<fitq_file> open_from_mmap(std::unique_ptr<fitq_mmap> mm,
                                                     const std::string & fpath,
                                                     const std::string & dpath,
                                                     const fitq_open_options & opt);

    std::string                               file_path_;
    std::string                               dir_path_;
    std::unique_ptr<fitq_mmap>                mmap_;
    uint64_t                                  file_bytes_    = 0;
    uint64_t                                  payload_off_   = 0;
    uint64_t                                  payload_bytes_ = 0;
    std::string                               signature_;
    std::string                               weights_sha256_;
    std::string                               snapshot_;
    fitq_names                                names_;
    fitq_json                                 meta_;
    std::vector<fitq_record>                  records_;
    std::unordered_map<std::string, size_t>   rec_index_;
    std::unordered_map<std::string, fitq_source_file> source_files_;
    std::vector<std::string>                  skipped_unknown_;
};

// Resolves a folder (must contain exactly one *.fitq) or file path to its *.fitq file path and directory.
// Returns false if path is neither a *.fitq file nor a directory holding a *.fitq file (throws on 2+ *.fitq files).
bool fitq_resolve_path(const std::string & path, std::string & out_file, std::string & out_dir);

}  // namespace q4
