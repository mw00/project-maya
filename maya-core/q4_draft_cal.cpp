// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
// Project Maya - Maya-Core
//
// What a start decides about drafting, and its measurement (q4_draft_cal.h).
// Phase 5B H4 + C1: cross-process file locking shared with q4_cal.cpp, exclusive
// atomic writes with parent-dir fsync, strict schema/uniqueness/CRC verification,
// generation ordering with negative precedence, immediate latch on first mismatch,
// fail-closed handling of corrupt/uncertain stores, and empty-safe C1 off_tps.

#include "q4_draft_cal.h"

#include "q4_cal.h"
#include "q4_check.h"
#include "q4_sampler.h"
#include "src/exec/runtime_policy.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <ostream>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace q4 {

namespace {

using clk = std::chrono::steady_clock;

struct negative_cache_state {
    std::mutex mu;
    std::unordered_map<std::string, std::string> by_full_key;
    std::unordered_map<std::string, std::string> by_identity_key;
};

negative_cache_state & neg_cache() {
    static negative_cache_state st;
    return st;
}

double secs_since(clk::time_point a) {
    return std::chrono::duration<double>(clk::now() - a).count();
}

std::string fmt(const char * f, double v) {
    char b[64];
    std::snprintf(b, sizeof b, f, v);
    return b;
}

std::string slug_field(const std::string & s) {
    std::string out;
    out.reserve(s.size());
    for (const char ch : s) {
        out.push_back(ch == ' ' || ch == '\t' || ch == '=' || ch == '|' || ch == '\r' || ch == '\n' ? '_' : ch);
    }
    return out;
}

bool is_uncertain_identity(const std::string & model_key, const std::string & gpu, const std::string & driver) {
    return model_key.find(":uncertain:") != std::string::npos ||
           gpu.find("uncertain-") != std::string::npos ||
           driver.find("uncertain-") != std::string::npos;
}

std::string canonical_path_key(const std::string & path) {
    if (path.empty()) return {};
    std::error_code ec;
    const auto p = std::filesystem::weakly_canonical(std::filesystem::u8path(path), ec);
    if (ec) return path;
    const auto u8 = p.u8string();
    return std::string(u8.begin(), u8.end());
}

std::string make_identity_key(const std::string & model_key, const std::string & backend_name,
                              const std::string & engine, const std::string & host_key) {
    return slug_field(model_key) + "|" + slug_field(backend_name) + "|" + slug_field(engine) + "|" + host_key;
}

std::string make_full_key(const std::string & path, const std::string & model_key, const std::string & backend_name,
                          const std::string & engine, const std::string & host_key) {
    return canonical_path_key(path) + "|" + make_identity_key(model_key, backend_name, engine, host_key);
}

std::string neg_sidecar_path(const std::string & path) {
    return path.empty() ? std::string() : (path + ".neg");
}

std::string tx_commit_path(const std::string & path) {
    return path.empty() ? std::string() : (path + ".tx");
}

std::string make_tx_commit_lookup_key(const std::string & model_slug,
                                      const std::string & backend_slug,
                                      const std::string & engine_slug,
                                      const std::string & host_key,
                                      uint64_t gen,
                                      const std::string & tx_tok) {
    return model_slug + "|" + backend_slug + "|" + engine_slug + "|" + host_key + "|" +
           std::to_string(static_cast<unsigned long long>(gen)) + "|" + tx_tok;
}

bool is_lower_hex_16(const std::string & s) {
    if (s.size() != 16u) return false;
    for (char c : s) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return true;
}

bool parse_u64_strict(const std::string & s, uint64_t & out) {
    if (s.empty() || s.size() > 20u) return false;
    uint64_t v = 0;
    for (char c : s) {
        if (c < '0' || c > '9') return false;
        const uint64_t d = static_cast<uint64_t>(c - '0');
        if (v > (std::numeric_limits<uint64_t>::max() - d) / 10u) return false;
        v = v * 10u + d;
    }
    out = v;
    return true;
}

// Strict parser: rejects empty/missing values and duplicate field keys.
bool parse_record_line(const std::string & line, cal_record & out, std::string * err = nullptr) {
    std::istringstream is(line);
    std::string        w;
    if (!(is >> w)) {
        if (err) *err = "empty calibration line";
        return false;
    }
    out.kind = w;
    out.fields.clear();
    std::unordered_set<std::string> seen_keys;
    while (is >> w) {
        const size_t eq = w.find('=');
        if (eq == std::string::npos || eq == 0 || eq + 1 == w.size()) {
            if (err) *err = "malformed key=value token in calibration record";
            return false;
        }
        const std::string key = w.substr(0, eq);
        const std::string val = w.substr(eq + 1);
        if (!seen_keys.insert(key).second) {
            if (err) *err = "duplicate field '" + key + "' in calibration record";
            return false;
        }
        out.fields.emplace_back(key, val);
    }
    if (out.fields.empty()) {
        if (err) *err = "calibration record has no fields";
        return false;
    }
    return true;
}

bool same_drafting_key(const cal_record & r, const std::string & model_slug, const std::string & backend_slug,
                       const std::string & engine_slug, const std::string & host_key) {
    return r.kind == "drafting" && r.str("model") == model_slug && r.str("backend") == backend_slug &&
           r.str("engine") == engine_slug && r.str("host") == host_key;
}

std::string record_crc_of(const cal_record & r) {
    std::string payload = r.kind;
    for (const auto & kv : r.fields) {
        if (kv.first == "crc") continue;
        payload += " " + kv.first + "=" + kv.second;
    }
    return check::sha256_hex(payload.data(), payload.size()).substr(0, 16);
}

bool is_record_negative(const cal_record & r) {
    return r.str("negative") == "1" || r.str("reason") == "mismatch";
}

bool record_generation(const cal_record & r, uint64_t & out_gen) {
    out_gen = 0;
    const std::string * g = r.find("gen");
    if (!g) return false;
    return parse_u64_strict(*g, out_gen);
}

bool verify_record_integrity(const cal_record & r, bool is_sidecar, std::string * why) {
    const std::string * model_p   = r.find("model");
    const std::string * backend_p = r.find("backend");
    const std::string * engine_p  = r.find("engine");
    const std::string * host_p    = r.find("host");
    const std::string * choice_p  = r.find("choice");
    if (!model_p || !backend_p || !engine_p || !host_p || !choice_p) {
        if (why) *why = "missing required key/choice field in calibration record";
        return false;
    }
    const std::string & choice = *choice_p;
    if (choice != "off" && choice != "mtp" && choice != "lookup" && choice != "mtp+lookup" &&
        choice != "dflash2" && choice != "dflash2+lookup") {
        if (why) *why = "invalid choice '" + choice + "' in calibration record";
        return false;
    }

    const bool is_v2_key = (model_p->rfind("v2:", 0) == 0);
    const std::string * schema = r.find("schema");
    const std::string * crc    = r.find("crc");
    // Require exact schema=v2 AND verified 16-hex CRC on ALL v2: keys (even if both were omitted),
    // on all sidecar records, and whenever either schema or crc is present.
    if (is_v2_key || is_sidecar || schema != nullptr || crc != nullptr) {
        if (!schema || *schema != "v2") {
            if (why) *why = "missing or unsupported schema (expected schema=v2)";
            return false;
        }
        if (!crc || !is_lower_hex_16(*crc)) {
            if (why) *why = "missing or malformed 16-hex crc field on versioned calibration record";
            return false;
        }
        const std::string want = record_crc_of(r);
        if (*crc != want) {
            if (why) *why = "crc mismatch on calibration record (corrupt or tampered)";
            return false;
        }
        if (!r.find("spec_window") || !r.find("spec_min_p") || !r.find("tok_s") || !r.find("off_tok_s")) {
            if (why) *why = "missing required measurement field on v2 calibration record";
            return false;
        }
    }

    if (const std::string * neg_p = r.find("negative")) {
        if (*neg_p != "0" && *neg_p != "1") {
            if (why) *why = "invalid negative flag '" + *neg_p + "' (expected 0 or 1)";
            return false;
        }
    }
    if (const std::string * gen_p = r.find("gen")) {
        uint64_t gen_val = 0;
        if (!parse_u64_strict(*gen_p, gen_val) || gen_val == 0) {
            if (why) *why = "invalid gen field in calibration record";
            return false;
        }
    }
    if (const std::string * tx_p = r.find("tx")) {
        if (!is_lower_hex_16(*tx_p)) {
            if (why) *why = "invalid 16-hex tx token in calibration record";
            return false;
        }
    }

    const bool neg = is_record_negative(r);
    if (is_sidecar && !neg) {
        if (why) *why = "sidecar .neg file contains non-negative calibration record";
        return false;
    }
    if (neg && choice != "off") {
        if (why) *why = "contradictory negative calibration record with choice=" + choice + " (expected off)";
        return false;
    }

    int64_t win = 0;
    if (r.find("spec_window") != nullptr) {
        if (!r.integer("spec_window", win) || win < 1 || win > SPEC_MAX) {
            if (why) *why = "invalid spec_window in calibration record";
            return false;
        }
    }
    double p = 0.0;
    if (r.find("spec_min_p") != nullptr) {
        if (!r.number("spec_min_p", p) || p < 0.0 || p > 1.0) {
            if (why) *why = "invalid spec_min_p in calibration record";
            return false;
        }
    }
    double tps = 0.0, off_tps = 0.0;
    if (r.find("tok_s") != nullptr && (!r.number("tok_s", tps) || tps < 0.0)) {
        if (why) *why = "invalid tok_s in calibration record";
        return false;
    }
    if (r.find("off_tok_s") != nullptr && (!r.number("off_tok_s", off_tps) || off_tps < 0.0)) {
        if (why) *why = "invalid off_tok_s in calibration record";
        return false;
    }
    return true;
}

bool read_raw_file_lines(const std::string & path,
                         std::vector<std::string> & lines,
                         bool & ends_with_nl,
                         bool & has_nul,
                         bool & exists,
                         std::string * warn) {
    lines.clear();
    ends_with_nl = true;
    has_nul      = false;
    exists       = false;
    std::error_code ec;
    const auto p = std::filesystem::u8path(path);
    const auto st = std::filesystem::symlink_status(p, ec);
    if (ec) {
        if (ec == std::errc::no_such_file_or_directory) {
            return true;  // Absent file is a clean miss.
        }
        if (warn) *warn = "cannot stat calibration file " + path + ": " + ec.message();
        return false;
    }
    if (!std::filesystem::exists(st)) {
        return true;
    }
    if (st.type() != std::filesystem::file_type::regular) {
        if (warn) *warn = "refusing symlink or non-regular calibration file: " + path;
        return false;
    }
#if defined(_WIN32)
    const DWORD attrs = GetFileAttributesW(p.c_str());
    if (attrs == INVALID_FILE_ATTRIBUTES || (attrs & FILE_ATTRIBUTE_REPARSE_POINT) != 0) {
        if (warn) *warn = "refusing Windows reparse-point calibration file: " + path;
        return false;
    }
#endif
    exists = true;
    std::ifstream f(p, std::ios::binary);
    if (!f) {
        if (warn) *warn = "cannot read " + path;
        return false;
    }
    std::string raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (f.bad()) {
        if (warn) *warn = "read error on " + path;
        return false;
    }
    if (raw.find('\0') != std::string::npos) {
        has_nul = true;
        if (warn) *warn = path + ": contains NUL bytes (corrupt calibration file)";
        return false;
    }
    if (!raw.empty()) {
        ends_with_nl = (raw.back() == '\n');
    }
    size_t pos = 0;
    while (pos < raw.size()) {
        const size_t nl = raw.find('\n', pos);
        std::string line = (nl == std::string::npos) ? raw.substr(pos) : raw.substr(pos, nl - pos);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        lines.push_back(std::move(line));
        if (nl == std::string::npos) break;
        pos = nl + 1;
    }
    return true;
}

struct committed_tx_table {
    bool                            uncertain = false;
    uint64_t                        max_gen   = 0;
    std::unordered_set<std::string> committed_keys;
    std::string                     warn;
};

// P1-05: Reads the append-only durable commit log (`<path>.tx`).
// - Absent or empty 0-byte `.tx` is valid (zero committed transactions).
// - Symlink/reparse/unreadable/NUL `.tx` fails closed (`uncertain = true`).
// - A partial/torn trailing line (e.g. crash mid-append) is ignored rather than admitting
//   an uncommitted transaction or invalidating earlier CRC-verified commits for unrelated keys!
committed_tx_table scan_tx_commit_log_locked(const std::string & tx_path) {
    committed_tx_table tbl;
    std::vector<std::string> lines;
    bool ends_nl = true, has_nul = false, exists = false;
    if (!read_raw_file_lines(tx_path, lines, ends_nl, has_nul, exists, &tbl.warn)) {
        tbl.uncertain = true;
        return tbl;
    }
    if (!exists) return tbl;

    for (size_t idx = 0; idx < lines.size(); ++idx) {
        const std::string & l = lines[idx];
        if (l.empty() || l[0] == '#') continue;
        if ((idx + 1u == lines.size()) && !ends_nl) {
            continue;  // Torn trailing append: never matches any transaction.
        }
        cal_record r;
        if (!parse_record_line(l, r) || r.kind != "commit") continue;
        const std::string * model_p   = r.find("model");
        const std::string * backend_p = r.find("backend");
        const std::string * engine_p  = r.find("engine");
        const std::string * host_p    = r.find("host");
        const std::string * schema_p  = r.find("schema");
        const std::string * gen_p     = r.find("gen");
        const std::string * tx_p      = r.find("tx");
        const std::string * crc_p     = r.find("crc");
        if (!model_p || !backend_p || !engine_p || !host_p || !schema_p || !gen_p || !tx_p || !crc_p) {
            continue;
        }
        if (*schema_p != "v2" || !is_lower_hex_16(*tx_p) || !is_lower_hex_16(*crc_p)) continue;
        uint64_t g = 0;
        if (!parse_u64_strict(*gen_p, g) || g == 0) continue;
        if (*crc_p != record_crc_of(r)) continue;
        if (g > tbl.max_gen) tbl.max_gen = g;
        tbl.committed_keys.insert(
            make_tx_commit_lookup_key(*model_p, *backend_p, *engine_p, *host_p, g, *tx_p));
    }
    return tbl;
}

struct scan_result {
    bool       found_valid   = false;
    bool       found_neg     = false;
    bool       uncertain     = false;
    bool       has_best_gen  = false;
    uint64_t   best_gen      = 0;
    bool       has_neg_gen   = false;
    uint64_t   neg_gen       = 0;
    uint64_t   max_file_gen  = 0;
    cal_record best_record;
    cal_record neg_record;
    int        damaged_count = 0;
    std::string warn;
};

scan_result scan_drafting_file_locked(const std::string & path,
                                      const std::string & model_slug,
                                      const std::string & backend_slug,
                                      const std::string & engine_slug,
                                      const std::string & host_key,
                                      bool is_sidecar,
                                      const committed_tx_table * tx_tbl = nullptr) {
    scan_result sr;
    std::vector<std::string> lines;
    bool ends_nl = true, has_nul = false, exists = false;
    if (!read_raw_file_lines(path, lines, ends_nl, has_nul, exists, &sr.warn)) {
        sr.uncertain = true;
        return sr;
    }
    if (!exists) return sr;

    // On a sidecar .neg file, ANY truncated/non-terminated/corrupt line OR unexpected empty
    // zero-byte file makes the whole sidecar uncertain so a damaged/empty .neg can NEVER expose
    // a stale positive in primary (P1-05)!
    if (is_sidecar) {
        if (!lines.empty() && !ends_nl) {
            sr.uncertain = true;
            sr.warn = path + ": truncated negative calibration sidecar (missing newline); failing closed";
            return sr;
        }
        bool any_record = false;
        for (const std::string & l : lines) {
            if (!l.empty() && l[0] != '#') {
                any_record = true;
                break;
            }
        }
        if (!any_record) {
            sr.uncertain = true;
            sr.warn = path + ": unexpected empty negative calibration sidecar; failing closed";
            return sr;
        }
    }

    for (size_t idx = 0; idx < lines.size(); ++idx) {
        const std::string & l = lines[idx];
        if (l.empty() || l[0] == '#') continue;

        const bool is_partial_last = (idx + 1 == lines.size()) && !ends_nl;
        const size_t sp = l.find(' ');
        if (sp == std::string::npos) {
            if (is_sidecar || l == "drafting") {
                ++sr.damaged_count;
                sr.uncertain = true;
                sr.warn = path + ": malformed drafting calibration line; failing closed";
            }
            continue;
        }
        if (l.compare(0, sp, "drafting") != 0) {
            if (is_sidecar) {
                ++sr.damaged_count;
                sr.uncertain = true;
                sr.warn = path + ": unexpected non-drafting record in negative sidecar; failing closed";
            }
            continue;
        }

        // Check line termination BEFORE skipping unmatched records when a trailing line is partial!
        if (is_partial_last) {
            ++sr.damaged_count;
            sr.uncertain = true;
            sr.warn = path + ": truncated/partial drafting record (missing newline); failing closed";
            continue;
        }

        cal_record r;
        std::string perr;
        if (!parse_record_line(l, r, &perr)) {
            // P1-05: Unparseable primary drafting record cannot be classified safely -> fail closed!
            ++sr.damaged_count;
            sr.uncertain = true;
            sr.warn = path + ": unclassifiable drafting record (" + perr + "); failing closed";
            continue;
        }

        // P1-05: A primary drafting record missing key identity fields (model/backend/engine/host)
        // cannot be safely skipped because it might be a corrupted record for this key!
        if (!r.find("model") || !r.find("backend") || !r.find("engine") || !r.find("host")) {
            ++sr.damaged_count;
            sr.uncertain = true;
            sr.warn = path + ": unclassifiable drafting record missing required identity key field(s); failing closed";
            continue;
        }

        uint64_t g_any = 0;
        if (record_generation(r, g_any) && g_any > sr.max_file_gen) {
            sr.max_file_gen = g_any;
        }

        if (!same_drafting_key(r, model_slug, backend_slug, engine_slug, host_key)) {
            if (is_sidecar) {
                // Still verify sidecar line integrity so corruption in sidecar is never ignored.
                std::string sw;
                if (!verify_record_integrity(r, /*is_sidecar=*/true, &sw)) {
                    ++sr.damaged_count;
                    sr.uncertain = true;
                    sr.warn = path + ": " + sw;
                }
            }
            continue;
        }

        std::string iwhy;
        if (!verify_record_integrity(r, is_sidecar, &iwhy)) {
            ++sr.damaged_count;
            sr.uncertain = true;
            sr.warn = path + ": " + iwhy;
            continue;
        }

        uint64_t g = 0;
        const bool has_g = record_generation(r, g);
        const bool is_neg = is_record_negative(r);
        if (is_neg) {
            if (!sr.found_neg || !sr.has_neg_gen || (has_g && g >= sr.neg_gen)) {
                sr.neg_record  = r;
                sr.found_neg   = true;
                sr.has_neg_gen = has_g;
                sr.neg_gen     = has_g ? g : 0u;
            }
        } else {
            // P1-05: A staged positive carrying `tx=<token>` is invisible to ALL readers until
            // its matching CRC-verified commit line lands durably in `<path>.tx`!
            if (const std::string * tx_p = r.find("tx")) {
                if (tx_tbl && tx_tbl->uncertain) {
                    sr.uncertain = true;
                    sr.warn = !tx_tbl->warn.empty() ? tx_tbl->warn
                                                    : (path + ": unreadable commit log; failing closed");
                    continue;
                }
                const std::string lkey =
                    make_tx_commit_lookup_key(model_slug, backend_slug, engine_slug, host_key, has_g ? g : 0u, *tx_p);
                if (!tx_tbl || !has_g || g == 0 || tx_tbl->committed_keys.count(lkey) == 0u) {
                    continue;
                }
            }
            if (!sr.found_valid || !sr.has_best_gen || (has_g && g >= sr.best_gen)) {
                sr.best_record  = r;
                sr.found_valid  = true;
                sr.has_best_gen = has_g;
                sr.best_gen     = has_g ? g : 0u;
            }
        }
    }
    if (sr.damaged_count > 0 && sr.warn.empty()) {
        sr.warn = path + ": " + std::to_string(sr.damaged_count) + " damaged drafting record(s) left out";
    }
    return sr;
}

// P1-06: Typed generation allocation status (NEVER substring-match error text for "overflow"!).
enum class gen_alloc_status : uint8_t {
    ok = 0,
    io_error,
    generation_exhausted,
};

// P1-06: Propagate read errors AND check uint64_t exhaustion via typed enum.
gen_alloc_status next_generation_locked(const std::string & primary_path, uint64_t & out_gen, std::string * warn) {
    out_gen = 0;
    uint64_t max_gen = 0;
    auto scan_gen = [&](const std::string & p) -> bool {
        std::vector<std::string> lines;
        bool ends_nl = true, has_nul = false, exists = false;
        std::string rwarn;
        if (!read_raw_file_lines(p, lines, ends_nl, has_nul, exists, &rwarn)) {
            if (warn) *warn = "cannot scan calibration generation in " + p + ": " + rwarn;
            return false;
        }
        if (!exists) return true;
        for (size_t idx = 0; idx < lines.size(); ++idx) {
            if ((idx + 1u == lines.size()) && !ends_nl) {
                continue;  // Ignore torn trailing bytes when scanning generation watermarks.
            }
            const std::string & l = lines[idx];
            cal_record r;
            if (!l.empty() && l[0] != '#' && parse_record_line(l, r)) {
                uint64_t g = 0;
                if (record_generation(r, g) && g > max_gen) max_gen = g;
            }
        }
        return true;
    };
    if (!scan_gen(primary_path)) return gen_alloc_status::io_error;
    if (!scan_gen(neg_sidecar_path(primary_path))) return gen_alloc_status::io_error;
    if (!scan_gen(tx_commit_path(primary_path))) return gen_alloc_status::io_error;
    if (max_gen == std::numeric_limits<uint64_t>::max()) {
        if (warn) *warn = "calibration generation counter exhausted at UINT64_MAX in " + primary_path;
        return gen_alloc_status::generation_exhausted;
    }
    out_gen = max_gen + 1u;
    return gen_alloc_status::ok;
}

bool remove_matching_record_locked(const std::string & path,
                                   const std::string & model_slug,
                                   const std::string & backend_slug,
                                   const std::string & engine_slug,
                                   const std::string & host_key,
                                   std::string * warn) {
    std::error_code ec;
    const auto p = std::filesystem::u8path(path);
    const auto st = std::filesystem::symlink_status(p, ec);
    if (ec) {
        if (ec == std::errc::no_such_file_or_directory) return true;
        if (warn) *warn = "cannot stat sidecar " + path + ": " + ec.message();
        return false;
    }
    if (!std::filesystem::exists(st)) return true;

    std::vector<std::string> lines;
    bool ends_nl = true, has_nul = false, exists = false;
    if (!read_raw_file_lines(path, lines, ends_nl, has_nul, exists, warn)) {
        return false;
    }
    std::vector<std::string> keep;
    bool removed = false;
    for (const std::string & l : lines) {
        cal_record r;
        if (!l.empty() && l[0] != '#' && parse_record_line(l, r) &&
            same_drafting_key(r, model_slug, backend_slug, engine_slug, host_key)) {
            removed = true;
            continue;
        }
        keep.push_back(l);
    }
    if (!removed) return true;
    if (keep.empty()) {
        ec.clear();
        std::filesystem::remove(p, ec);
        if (ec) {
            if (warn) *warn = "failed to remove obsolete negative sidecar " + path + ": " + ec.message();
            return false;
        }
        // P1-06: Sync parent directory after removing the last-record sidecar file!
        return cal_sync_parent_dir(path, warn);
    }
    std::string text;
    for (const std::string & l : keep) {
        text += l;
        text += '\n';
    }
    return cal_atomic_write_exclusive(path, text, warn);
}

bool build_drafting_store_text_locked(const std::string & target_path,
                                      const std::string & model_key,
                                      const std::string & backend_name,
                                      const std::string & engine,
                                      const drafting_choice & c,
                                      double tok_s,
                                      double off_tok_s,
                                      bool is_negative,
                                      const std::string & reason,
                                      uint64_t generation,
                                      std::string & out_text,
                                      std::string * warn,
                                      const std::string & gpu,
                                      const std::string & driver) {
    out_text.clear();
    const std::string model_slug   = slug_field(model_key);
    const std::string backend_slug = slug_field(backend_name);
    const std::string engine_slug  = slug_field(engine);
    if (model_slug.empty() || backend_slug.empty() || engine_slug.empty()) {
        if (warn) *warn = "a drafting record needs model=, backend= and engine=";
        return false;
    }
    const std::string host = cal_host_key(gpu, driver);

    drafting_choice eff = c;
    if (is_negative) {
        eff.mtp     = false;
        eff.lookup  = false;
        eff.trained = false;
    }

    cal_record rec;
    rec.kind = "drafting";
    rec.fields.emplace_back("model", model_slug);
    rec.fields.emplace_back("backend", backend_slug);
    rec.fields.emplace_back("engine", engine_slug);
    rec.fields.emplace_back("host", host);
    rec.fields.emplace_back("schema", "v2");
    rec.fields.emplace_back("gen", std::to_string(static_cast<unsigned long long>(generation ? generation : 1u)));
    rec.fields.emplace_back("choice", eff.name());
    rec.fields.emplace_back("spec_window", std::to_string(eff.window));
    rec.fields.emplace_back("spec_min_p", fmt("%.6g", eff.min_p));
    rec.fields.emplace_back("tok_s", fmt("%.2f", std::isfinite(tok_s) && tok_s >= 0.0 ? tok_s : 0.0));
    rec.fields.emplace_back("off_tok_s", fmt("%.2f", std::isfinite(off_tok_s) && off_tok_s >= 0.0 ? off_tok_s : 0.0));
    if (is_negative) {
        rec.fields.emplace_back("negative", "1");
        if (!reason.empty()) rec.fields.emplace_back("reason", slug_field(reason));
    }
    rec.fields.emplace_back("crc", record_crc_of(rec));

    // Preserve comments and unrelated lines in exact order; ABORT and preserve old store on read error!
    std::vector<std::string> existing;
    bool ends_nl = true, has_nul = false, exists = false;
    std::string rwarn;
    if (!read_raw_file_lines(target_path, existing, ends_nl, has_nul, exists, &rwarn)) {
        if (warn) *warn = "preserving existing store on read failure: " + rwarn;
        return false;
    }
    std::vector<std::string> keep;
    keep.reserve(existing.size() + 1u);
    if (exists) {
        for (const std::string & l : existing) {
            cal_record r;
            if (!l.empty() && l[0] != '#' && parse_record_line(l, r) &&
                same_drafting_key(r, model_slug, backend_slug, engine_slug, host)) {
                continue;
            }
            keep.push_back(l);
        }
    }

    for (const std::string & l : keep) {
        out_text += l;
        out_text += '\n';
    }
    out_text += rec.line();
    out_text += '\n';
    return true;
}

bool write_drafting_record_locked(const std::string & target_path,
                                  const std::string & model_key,
                                  const std::string & backend_name,
                                  const std::string & engine,
                                  const drafting_choice & c,
                                  double tok_s,
                                  double off_tok_s,
                                  bool is_negative,
                                  const std::string & reason,
                                  uint64_t generation,
                                  std::string * warn,
                                  const std::string & gpu,
                                  const std::string & driver) {
    std::string text;
    if (!build_drafting_store_text_locked(target_path, model_key, backend_name, engine, c, tok_s, off_tok_s,
                                          is_negative, reason, generation, text, warn, gpu, driver)) {
        return false;
    }
    return cal_atomic_write_exclusive(target_path, text, warn);
}

// P1-05: ONE unified single-durable-publication-point commit protocol shared by BOTH
// `cal_write_if_not_superseded` (normal calibration) AND `cal_write` (direct write):
//   Step 0: Ensure `<path>.tx` commit log exists with a durably dir-fsynced directory entry
//           BEFORE modifying `<path>` or `<path>.neg`.
//   Step 1: Atomically write `<path>` via `cal_atomic_write_exclusive` (preserving ALL unrelated
//           keys such as K2 verbatim, preserving K1's highest prior negative or committed state,
//           and appending K1's new staged positive tagged with `tx=<token>`). Because `<token>`
//           is NOT yet in `<path>.tx`, NO fresh reader can see K1 as `verified_positive` even on
//           `post_rename_parent_fsync` failure or immediate process exit!
//   Step 2: Remove K1 from `<path>.neg` (if present; unlinking when empty or atomically rewriting
//           remaining keys like K3). Even if `post_unlink_parent_fsync`, `post_rename_parent_fsync`,
//           or process exit happens here, Step 1 ALREADY durably stored K1's prior negative in `<path>`
//           and `<token>` is STILL NOT in `<path>.tx` -> ZERO repair writes needed!
//   Step 3 (THE SINGLE DURABLE PUBLICATION POINT): Append one CRC-verified `commit` line for
//           `(K1, gen, tx)` to the already-dir-fsynced `<path>.tx` and fsync its file descriptor.
void clear_negative(const std::string & path, const std::string & model_key, const std::string & backend_name,
                    const std::string & engine, const std::string & gpu, const std::string & driver);

bool commit_positive_record_locked(const std::string & path,
                                   const std::string & model_key,
                                   const std::string & backend_name,
                                   const std::string & engine,
                                   const drafting_choice & c,
                                   double tok_s,
                                   double off_tok_s,
                                   uint64_t gen,
                                   const scan_result & prior_neg_sr,
                                   const scan_result & prior_pri_sr,
                                   const committed_tx_table & prior_tx_tbl,
                                   cal_append_outcome * outcome_out,
                                   std::string * warn,
                                   const std::string & gpu,
                                   const std::string & driver) {
    if (outcome_out) *outcome_out = cal_append_outcome::uncommitted;
    const std::string model_slug   = slug_field(model_key);
    const std::string backend_slug = slug_field(backend_name);
    const std::string engine_slug  = slug_field(engine);
    if (model_slug.empty() || backend_slug.empty() || engine_slug.empty()) {
        if (warn) *warn = "a drafting record needs model=, backend= and engine=";
        return false;
    }
    const std::string host     = cal_host_key(gpu, driver);
    const std::string neg_path = neg_sidecar_path(path);
    const std::string tx_path  = tx_commit_path(path);
    const uint64_t    eff_gen  = gen ? gen : 1u;

    // Step 0: Ensure `<path>.tx` exists and its directory entry is durably synced BEFORE touching `<path>`!
    {
        std::error_code tec;
        const auto tp = std::filesystem::u8path(tx_path);
        const auto tst = std::filesystem::symlink_status(tp, tec);
        if (tec) {
            if (tec != std::errc::no_such_file_or_directory) {
                if (warn) *warn = "cannot inspect commit log " + tx_path + ": " + tec.message();
                return false;
            }
            std::string tw;
            if (!cal_atomic_write_exclusive(tx_path, "", &tw)) {
                if (warn) *warn = "failed to initialize durable commit log " + tx_path + " (" + tw + ")";
                return false;
            }
        } else if (!std::filesystem::exists(tst)) {
            std::string tw;
            if (!cal_atomic_write_exclusive(tx_path, "", &tw)) {
                if (warn) *warn = "failed to initialize durable commit log " + tx_path + " (" + tw + ")";
                return false;
            }
        } else if (tst.type() != std::filesystem::file_type::regular) {
            if (warn) *warn = "refusing symlink or non-regular commit log: " + tx_path;
            return false;
        }
    }

    // Step 0b (R8-P1-01): Under the writer lock, truncate and sync `<path>.tx` back to the last
    // complete newline boundary (or 0 bytes for an incomplete first line) BEFORE appending so an
    // interrupted tail like `com` can never fuse with the next `commit ` line (and never add `\n`!).
    {
        std::string bwarn;
        if (!cal_truncate_to_complete_line_boundary(tx_path, &bwarn)) {
            if (warn) *warn = "failed to restore clean commit log boundary in " + tx_path + " (" + bwarn + ")";
            return false;
        }
    }

    // Build deterministic 16-hex transaction token bound to key + gen + payload.
    const std::string tx_seed =
        "tx|" + model_slug + "|" + backend_slug + "|" + engine_slug + "|" + host + "|" +
        std::to_string(static_cast<unsigned long long>(eff_gen)) + "|" + c.name() + "|" +
        std::to_string(c.window) + "|" + fmt("%.6g", c.min_p) + "|" +
        fmt("%.2f", std::isfinite(tok_s) && tok_s >= 0.0 ? tok_s : 0.0);
    const std::string tx_tok = check::sha256_hex(tx_seed.data(), tx_seed.size()).substr(0, 16);

    cal_record pos_rec;
    pos_rec.kind = "drafting";
    pos_rec.fields.emplace_back("model", model_slug);
    pos_rec.fields.emplace_back("backend", backend_slug);
    pos_rec.fields.emplace_back("engine", engine_slug);
    pos_rec.fields.emplace_back("host", host);
    pos_rec.fields.emplace_back("schema", "v2");
    pos_rec.fields.emplace_back("gen", std::to_string(static_cast<unsigned long long>(eff_gen)));
    pos_rec.fields.emplace_back("tx", tx_tok);
    pos_rec.fields.emplace_back("choice", c.name());
    pos_rec.fields.emplace_back("spec_window", std::to_string(c.window));
    pos_rec.fields.emplace_back("spec_min_p", fmt("%.6g", c.min_p));
    pos_rec.fields.emplace_back("tok_s", fmt("%.2f", std::isfinite(tok_s) && tok_s >= 0.0 ? tok_s : 0.0));
    pos_rec.fields.emplace_back("off_tok_s", fmt("%.2f", std::isfinite(off_tok_s) && off_tok_s >= 0.0 ? off_tok_s : 0.0));
    pos_rec.fields.emplace_back("crc", record_crc_of(pos_rec));

    // Step 1: Build primary store text keeping ALL unrelated lines verbatim, preserving K1's
    // blocking prior negative (or prior committed positive when no negative existed), and
    // appending K1's staged uncommitted positive (`tx=<tx_tok>`).
    std::vector<std::string> existing;
    bool ends_nl = true, has_nul = false, exists = false;
    std::string rwarn;
    if (!read_raw_file_lines(path, existing, ends_nl, has_nul, exists, &rwarn)) {
        if (warn) *warn = "preserving existing store on read failure: " + rwarn;
        return false;
    }

    const bool pri_neg_active =
        prior_pri_sr.found_neg &&
        !(prior_pri_sr.found_valid && prior_pri_sr.has_best_gen && prior_pri_sr.has_neg_gen &&
          prior_pri_sr.best_gen > prior_pri_sr.neg_gen);
    const bool has_prior_neg = prior_neg_sr.found_neg || pri_neg_active;
    cal_record preserved_prior_neg;
    if (has_prior_neg) {
        if (prior_neg_sr.found_neg &&
            (!pri_neg_active || prior_neg_sr.neg_gen >= prior_pri_sr.neg_gen)) {
            preserved_prior_neg = prior_neg_sr.neg_record;
        } else {
            preserved_prior_neg = prior_pri_sr.neg_record;
        }
    }

    std::vector<std::string> keep;
    keep.reserve(existing.size() + 2u);
    if (exists) {
        for (const std::string & l : existing) {
            cal_record r;
            if (!l.empty() && l[0] != '#' && parse_record_line(l, r) &&
                same_drafting_key(r, model_slug, backend_slug, engine_slug, host)) {
                // Drop old lines for K1 here; we re-emit K1's exact preserved baseline below.
                continue;
            }
            keep.push_back(l);
        }
    }
    const size_t unrelated_count = keep.size();
    if (has_prior_neg) {
        keep.push_back(preserved_prior_neg.line());
    } else if (prior_pri_sr.found_valid) {
        // Preserve the last committed positive for K1 until the new tx commits, so a failed
        // update never drops an already-committed record or reveals the failed replacement!
        const cal_record & prev = prior_pri_sr.best_record;
        bool prev_committed = true;
        if (const std::string * ptx = prev.find("tx")) {
            uint64_t pg = 0;
            prev_committed = record_generation(prev, pg) &&
                             prior_tx_tbl.committed_keys.count(
                                 make_tx_commit_lookup_key(model_slug, backend_slug, engine_slug, host, pg, *ptx)) > 0u;
        }
        if (prev_committed) {
            keep.push_back(prev.line());
        }
    }

    std::string primary_text;
    for (const std::string & l : keep) {
        primary_text += l;
        primary_text += '\n';
    }
    primary_text += pos_rec.line();
    primary_text += '\n';

    {
        std::string pwarn;
        if (!cal_atomic_write_exclusive(path, primary_text, &pwarn)) {
            // Safe with ZERO repair writes: `tx_tok` is NOT in `<path>.tx`, so fresh readers
            // ignore the staged positive and observe prior blocking/miss state + exact K2!
            if (warn) {
                *warn = "primary calibration stage failed (" + pwarn +
                        "); staged transaction remains uncommitted and invisible";
            }
            return false;
        }
    }

    // Step 2: Clear K1 from `<path>.neg` (if present). Safe with ZERO repair writes on ANY fault
    // because Step 1 ALREADY durably stored `preserved_prior_neg` in `<path>` and `tx_tok` is STILL
    // NOT in `<path>.tx`!
    if (prior_neg_sr.found_neg) {
        std::string sw;
        if (!remove_matching_record_locked(neg_path, model_slug, backend_slug, engine_slug, host, &sw)) {
            if (warn) {
                *warn = "failed to durably clear negative sidecar " + neg_path + " (" + sw +
                        "); staged transaction remains uncommitted and K1 remains blocked";
            }
            return false;
        }
    }

    // Step 3: THE SINGLE DURABLE PUBLICATION POINT!
    cal_record commit_rec;
    commit_rec.kind = "commit";
    commit_rec.fields.emplace_back("model", model_slug);
    commit_rec.fields.emplace_back("backend", backend_slug);
    commit_rec.fields.emplace_back("engine", engine_slug);
    commit_rec.fields.emplace_back("host", host);
    commit_rec.fields.emplace_back("schema", "v2");
    commit_rec.fields.emplace_back("gen", std::to_string(static_cast<unsigned long long>(eff_gen)));
    commit_rec.fields.emplace_back("tx", tx_tok);
    commit_rec.fields.emplace_back("crc", record_crc_of(commit_rec));

    cal_append_outcome append_res = cal_append_outcome::uncommitted;
    std::string cwarn;
    append_res = cal_append_durable_line_ex(tx_path, commit_rec.line() + "\n", &cwarn);
    if (outcome_out) *outcome_out = append_res;

    if (append_res == cal_append_outcome::uncommitted) {
        if (warn) {
            *warn = "durable commit publication did not commit in " + tx_path + " (" + cwarn +
                    "); staged transaction remains uncommitted and prior decision is retained";
        }
        return false;
    }
    if (append_res == cal_append_outcome::uncertain) {
        // P1-05: Rollback failed after bytes were written; DO NOT claim the record is invisible,
        // DO NOT compact away the prior baseline, and keep the prior decision until outcome is established!
        if (warn) {
            *warn = "uncertain commit outcome in " + tx_path + " (" + cwarn +
                    "); prior decision retained without compacting predecessor";
        }
        return false;
    }

    // Step 3b (R8-P1-01): Verify the newly appended transaction is genuinely readable through the
    // committed-record scan BEFORE compacting away K1's predecessor!
    {
        const committed_tx_table post_tx = scan_tx_commit_log_locked(tx_path);
        const scan_result post_pri = scan_drafting_file_locked(
            path, model_slug, backend_slug, engine_slug, host, /*is_sidecar=*/false, &post_tx);
        const std::string expected_lkey =
            make_tx_commit_lookup_key(model_slug, backend_slug, engine_slug, host, eff_gen, tx_tok);
        const bool verified_readable =
            !post_tx.uncertain &&
            post_tx.committed_keys.count(expected_lkey) > 0u &&
            !post_pri.uncertain &&
            post_pri.found_valid &&
            post_pri.has_best_gen &&
            post_pri.best_gen == eff_gen &&
            post_pri.best_record.str("tx") == tx_tok;
        if (!verified_readable) {
            if (outcome_out) *outcome_out = cal_append_outcome::uncertain;
            if (warn) {
                *warn = "post-append readability verification failed for commit in " + tx_path +
                        "; refusing to compact away predecessor";
            }
            return false;
        }
    }

    if (append_res == cal_append_outcome::committed_close_warning && warn) {
        *warn = "commit completed durably in " + tx_path + " with close warning: " + cwarn;
    }

    // Step 4 (best-effort post-commit compaction): Step 3 + Step 3b have ALREADY durably published
    // and verified readability of `tx_tok` in `<path>.tx`, so compacting away K1's superseded
    // baseline line keeps `<path>` at one entry per key without risking predecessor loss.
    if (keep.size() > unrelated_count) {
        std::string compact_text;
        for (size_t i = 0; i < unrelated_count; ++i) {
            compact_text += keep[i];
            compact_text += '\n';
        }
        compact_text += pos_rec.line();
        compact_text += '\n';
        (void)cal_atomic_write_exclusive(path, compact_text, nullptr);
    }

    clear_negative(path, model_key, backend_name, engine, gpu, driver);
    return true;
}

void remember_negative(const std::string & path, const std::string & model_key, const std::string & backend_name,
                       const std::string & engine, const std::string & gpu, const std::string & driver,
                       const std::string & why) {
    const std::string host = cal_host_key(gpu, driver);
    const std::string fk   = make_full_key(path, model_key, backend_name, engine, host);
    const std::string ik   = make_identity_key(model_key, backend_name, engine, host);
    auto & nc = neg_cache();
    std::lock_guard<std::mutex> lk(nc.mu);
    nc.by_full_key[fk]     = why;
    nc.by_identity_key[ik] = why;
}

void clear_negative(const std::string & path, const std::string & model_key, const std::string & backend_name,
                    const std::string & engine, const std::string & gpu, const std::string & driver) {
    const std::string host = cal_host_key(gpu, driver);
    const std::string fk   = make_full_key(path, model_key, backend_name, engine, host);
    const std::string ik   = make_identity_key(model_key, backend_name, engine, host);
    auto & nc = neg_cache();
    std::lock_guard<std::mutex> lk(nc.mu);
    nc.by_full_key.erase(fk);
    nc.by_identity_key.erase(ik);
}

bool has_negative_in_memory(const std::string & path, const std::string & model_key, const std::string & backend_name,
                            const std::string & engine, const std::string & gpu, const std::string & driver,
                            std::string * why_out) {
    const std::string host = cal_host_key(gpu, driver);
    const std::string fk   = make_full_key(path, model_key, backend_name, engine, host);
    const std::string ik   = make_identity_key(model_key, backend_name, engine, host);
    auto & nc = neg_cache();
    std::lock_guard<std::mutex> lk(nc.mu);
    if (auto it = nc.by_full_key.find(fk); it != nc.by_full_key.end()) {
        if (why_out) *why_out = it->second;
        return true;
    }
    if (auto it = nc.by_identity_key.find(ik); it != nc.by_identity_key.end()) {
        if (why_out) *why_out = it->second;
        return true;
    }
    return false;
}

bool parse_ids(const std::string & l, uint32_t n_vocab, std::vector<int32_t> & out) {
    out.clear();
    size_t p = 0;
    while (p < l.size()) {
        size_t e = l.find(',', p);
        if (e == std::string::npos) {
            e = l.size();
        }
        std::string w = l.substr(p, e - p);
        while (!w.empty() && (w.back() == ' ' || w.back() == '\r' || w.back() == '\t')) {
            w.pop_back();
        }
        while (!w.empty() && (w[0] == ' ' || w[0] == '\t')) {
            w.erase(0, 1);
        }
        if (w.empty() || w.size() > 10 || w.find_first_not_of("0123456789") != std::string::npos) {
            return false;
        }
        const long long v = std::stoll(w);
        if (v >= (long long) n_vocab) {
            return false;
        }
        out.push_back((int32_t) v);
        p = e + 1;
    }
    return !out.empty();
}

}  // namespace

std::vector<std::vector<int32_t>> read_ids_file(const std::string & path, uint32_t n_vocab, size_t * skipped,
                                                std::string * err) {
    std::vector<std::vector<int32_t>> out;
    if (skipped) {
        *skipped = 0;
    }
    std::ifstream f(std::filesystem::u8path(path), std::ios::binary);
    if (!f) {
        if (err) {
            *err = "cannot read " + path;
        }
        return out;
    }
    std::string          l;
    std::vector<int32_t> ids;
    while (std::getline(f, l)) {
        if (l.empty() || l == "\r" || l[0] == '#') {
            continue;
        }
        if (parse_ids(l, n_vocab, ids)) {
            out.push_back(ids);
        } else if (skipped) {
            ++*skipped;
        }
    }
    return out;
}

std::vector<std::vector<int32_t>> filter_eligible_draft_requests(
    const std::vector<std::vector<int32_t>> & requests,
    int64_t n_ctx,
    int64_t max_new,
    size_t * dropped_out) {
    std::vector<std::vector<int32_t>> out;
    size_t dropped = 0;
    for (const auto & r : requests) {
        if (!r.empty() && (n_ctx <= 0 || static_cast<int64_t>(r.size()) + max_new + 8 <= n_ctx)) {
            out.push_back(r);
        } else {
            ++dropped;
        }
    }
    if (dropped_out) *dropped_out = dropped;
    return out;
}

cal_lookup_status cal_read_status_and_generation(const std::string & path, const std::string & model_key,
                                                 const std::string & backend_name, const std::string & engine,
                                                 drafting_choice & out,
                                                 uint64_t & max_gen_out, bool & has_neg_out, uint64_t & neg_gen_out,
                                                 bool & gen_ok_out, std::string * warn,
                                                 const std::string & gpu, const std::string & driver) {
    max_gen_out = 0;
    has_neg_out = false;
    neg_gen_out = 0;
    gen_ok_out  = true;
    if (path.empty()) return cal_lookup_status::miss;
    if (is_uncertain_identity(model_key, gpu, driver)) {
        gen_ok_out = false;
        if (warn) *warn = "uncertain host/device calibration identity; failing closed";
        return cal_lookup_status::uncertain_corrupt;
    }

    const std::string model_slug   = slug_field(model_key);
    const std::string backend_slug = slug_field(backend_name);
    const std::string engine_slug  = slug_field(engine);
    const std::string host         = cal_host_key(gpu, driver);

    // P1-06: Read status AND starting generation atomically under ONE cal_file_lock!
    std::string lock_warn;
    cal_file_lock lk(path, /*for_write=*/false, &lock_warn);
    if (!lk.ok()) {
        gen_ok_out = false;
        if (warn) *warn = lock_warn.empty() ? ("cannot lock calibration store " + path) : lock_warn;
        return cal_lookup_status::uncertain_corrupt;
    }
    // P1-06: Definite absent snapshot on first use when parent is absent/read-only (never read later arrivals unlocked!).
    if (lk.store_definitely_absent()) {
        return cal_lookup_status::miss;
    }

    const committed_tx_table tx_tbl = scan_tx_commit_log_locked(tx_commit_path(path));
    const scan_result neg_sr = scan_drafting_file_locked(
        neg_sidecar_path(path), model_slug, backend_slug, engine_slug, host, /*is_sidecar=*/true);
    const scan_result sr = scan_drafting_file_locked(
        path, model_slug, backend_slug, engine_slug, host, /*is_sidecar=*/false, &tx_tbl);

    max_gen_out = std::max({sr.max_file_gen, neg_sr.max_file_gen, tx_tbl.max_gen});
    const bool pri_neg_active =
        sr.found_neg && !(sr.found_valid && sr.has_best_gen && sr.has_neg_gen && (sr.best_gen > sr.neg_gen));
    if (neg_sr.found_neg) {
        has_neg_out = true;
        neg_gen_out = neg_sr.neg_gen;
    }
    if (pri_neg_active && (!has_neg_out || sr.neg_gen >= neg_gen_out)) {
        has_neg_out = true;
        neg_gen_out = sr.neg_gen;
    }
    gen_ok_out = !neg_sr.uncertain && !sr.uncertain && !tx_tbl.uncertain;

    if (tx_tbl.uncertain) {
        if (warn && !tx_tbl.warn.empty()) *warn = tx_tbl.warn;
        return cal_lookup_status::uncertain_corrupt;
    }
    if (neg_sr.uncertain) {
        if (warn && !neg_sr.warn.empty()) *warn = neg_sr.warn;
        return cal_lookup_status::uncertain_corrupt;
    }
    if (warn && !sr.warn.empty()) {
        *warn = sr.warn;
    }
    if (sr.uncertain) {
        if (neg_sr.found_neg) {
            out         = drafting_choice();
            out.mtp     = false;
            out.lookup  = false;
            out.blocked = true;
            out.why     = "--drafting auto: previous greedy mismatch persisted off (" + neg_sidecar_path(path) + ")";
            return cal_lookup_status::verified_negative;
        }
        return cal_lookup_status::uncertain_corrupt;
    }

    // P1-05: Any still-present valid matching .neg sidecar record ALWAYS blocks positive primary visibility
    // until a clean positive commit removes the sidecar and fsyncs the parent directory!
    if (neg_sr.found_neg) {
        out         = drafting_choice();
        out.mtp     = false;
        out.lookup  = false;
        out.blocked = true;
        out.why     = "persisted negative mismatch record (" + neg_sidecar_path(path) + ")";
        return cal_lookup_status::verified_negative;
    }

    if (sr.found_neg) {
        const bool pos_strictly_newer = sr.found_valid && sr.has_best_gen && sr.has_neg_gen && (sr.best_gen > sr.neg_gen);
        if (!pos_strictly_newer) {
            out         = drafting_choice();
            out.mtp     = false;
            out.lookup  = false;
            out.blocked = true;
            out.why     = "persisted negative mismatch record (" + path + ")";
            return cal_lookup_status::verified_negative;
        }
    }

    if (!sr.found_valid) {
        return cal_lookup_status::miss;
    }

    const cal_record & r = sr.best_record;
    const std::string choice = r.str("choice");
    if (choice != "off" && choice != "mtp" && choice != "lookup" && choice != "mtp+lookup" &&
        choice != "dflash2" && choice != "dflash2+lookup") {
        if (warn) {
            *warn = "a drafting record of " + path + " has no usable choice (" + choice + ")";
        }
        return cal_lookup_status::uncertain_corrupt;
    }
    out         = drafting_choice();
    out.trained = (choice == "dflash2" || choice == "dflash2+lookup");
    out.mtp     = (choice == "mtp" || choice == "mtp+lookup");
    out.lookup  = (choice == "lookup" || choice == "mtp+lookup" || choice == "dflash2+lookup");
    double p = 0.0;
    if (r.number("spec_min_p", p) && p >= 0.0 && p <= 1.0) {
        out.min_p = static_cast<float>(p);
    }
    int64_t w = 0;
    if (r.integer("spec_window", w) && w >= 2 && w <= SPEC_MAX) {
        out.window = static_cast<int32_t>(w);
    }
    return cal_lookup_status::verified_positive;
}

cal_lookup_status cal_read_status(const std::string & path, const std::string & model_key,
                                  const std::string & backend_name, const std::string & engine,
                                  drafting_choice & out, std::string * warn,
                                  const std::string & gpu, const std::string & driver) {
    uint64_t max_g = 0, neg_g = 0;
    bool has_neg = false, gen_ok = false;
    return cal_read_status_and_generation(path, model_key, backend_name, engine, out,
                                          max_g, has_neg, neg_g, gen_ok, warn, gpu, driver);
}

bool cal_read(const std::string & path, const std::string & model_key, const std::string & backend_name,
              const std::string & engine, drafting_choice & out, std::string * warn, const std::string & gpu,
              const std::string & driver) {
    const cal_lookup_status st = cal_read_status(path, model_key, backend_name, engine, out, warn, gpu, driver);
    return st == cal_lookup_status::verified_positive || st == cal_lookup_status::verified_negative;
}

bool cal_read_generation(const std::string & path, const std::string & model_key, const std::string & backend_name,
                         const std::string & engine, uint64_t & max_gen_out, bool & has_neg_out,
                         uint64_t & neg_gen_out, std::string * warn,
                         const std::string & gpu, const std::string & driver) {
    max_gen_out = 0;
    has_neg_out = false;
    neg_gen_out = 0;
    if (path.empty()) return true;
    cal_file_lock lk(path, /*for_write=*/false, warn);
    if (!lk.ok()) return false;
    if (lk.store_definitely_absent()) return true;
    const std::string model_slug   = slug_field(model_key);
    const std::string backend_slug = slug_field(backend_name);
    const std::string engine_slug  = slug_field(engine);
    const std::string host         = cal_host_key(gpu, driver);
    const committed_tx_table tx_tbl = scan_tx_commit_log_locked(tx_commit_path(path));
    const scan_result neg_sr = scan_drafting_file_locked(
        neg_sidecar_path(path), model_slug, backend_slug, engine_slug, host, /*is_sidecar=*/true);
    const scan_result pri_sr = scan_drafting_file_locked(
        path, model_slug, backend_slug, engine_slug, host, /*is_sidecar=*/false, &tx_tbl);
    max_gen_out = std::max({pri_sr.max_file_gen, neg_sr.max_file_gen, tx_tbl.max_gen});
    const bool pri_neg_active =
        pri_sr.found_neg &&
        !(pri_sr.found_valid && pri_sr.has_best_gen && pri_sr.has_neg_gen && (pri_sr.best_gen > pri_sr.neg_gen));
    if (neg_sr.found_neg) {
        has_neg_out = true;
        neg_gen_out = neg_sr.neg_gen;
    }
    if (pri_neg_active && (!has_neg_out || pri_sr.neg_gen >= neg_gen_out)) {
        has_neg_out = true;
        neg_gen_out = pri_sr.neg_gen;
    }
    return !neg_sr.uncertain && !pri_sr.uncertain && !tx_tbl.uncertain;
}

bool cal_get_committed_drafting(const std::string & path, const std::string & model_key,
                                const std::string & backend_name, const std::string & engine,
                                cal_record & out, std::string * warn,
                                const std::string & gpu, const std::string & driver) {
    if (path.empty()) return false;
    if (is_uncertain_identity(model_key, gpu, driver)) return false;
    const std::string model_slug   = slug_field(model_key);
    const std::string backend_slug = slug_field(backend_name);
    const std::string engine_slug  = slug_field(engine);
    const std::string host         = cal_host_key(gpu, driver);

    cal_file_lock lk(path, /*for_write=*/false, warn);
    if (!lk.ok() || lk.store_definitely_absent()) {
        return false;
    }

    const committed_tx_table tx_tbl = scan_tx_commit_log_locked(tx_commit_path(path));
    const scan_result neg_sr = scan_drafting_file_locked(
        neg_sidecar_path(path), model_slug, backend_slug, engine_slug, host, /*is_sidecar=*/true);
    const scan_result sr = scan_drafting_file_locked(
        path, model_slug, backend_slug, engine_slug, host, /*is_sidecar=*/false, &tx_tbl);

    if (tx_tbl.uncertain) {
        if (warn && !tx_tbl.warn.empty()) *warn = tx_tbl.warn;
        return false;
    }
    if (neg_sr.uncertain) {
        if (warn && !neg_sr.warn.empty()) *warn = neg_sr.warn;
        return false;
    }
    if (warn && !sr.warn.empty()) {
        *warn = sr.warn;
    }
    if (sr.uncertain) {
        if (neg_sr.found_neg) {
            out = neg_sr.neg_record;
            return true;
        }
        return false;
    }
    if (neg_sr.found_neg) {
        out = neg_sr.neg_record;
        return true;
    }
    if (sr.found_neg) {
        const bool pos_strictly_newer = sr.found_valid && sr.has_best_gen && sr.has_neg_gen && (sr.best_gen > sr.neg_gen);
        if (!pos_strictly_newer) {
            out = sr.neg_record;
            return true;
        }
    }
    if (!sr.found_valid) {
        return false;
    }
    const std::string choice = sr.best_record.str("choice");
    if (choice != "off" && choice != "mtp" && choice != "lookup" && choice != "mtp+lookup" &&
        choice != "dflash2" && choice != "dflash2+lookup") {
        if (warn) {
            *warn = "a drafting record of " + path + " has no usable choice (" + choice + ")";
        }
        return false;
    }
    out = sr.best_record;
    return true;
}

bool cal_write_if_not_superseded_with_outcome(const std::string & path, const std::string & model_key,
                                              const std::string & backend_name, const std::string & engine,
                                              const drafting_choice & c, double tok_s, double off_tok_s,
                                              uint64_t start_max_gen, bool had_neg_at_start, uint64_t start_neg_gen,
                                              bool * stale_conflict_out, cal_append_outcome * outcome_out,
                                              std::string * warn,
                                              const std::string & gpu, const std::string & driver) {
    if (stale_conflict_out) *stale_conflict_out = false;
    if (outcome_out) *outcome_out = cal_append_outcome::uncommitted;
    if (path.empty()) {
        if (warn) *warn = "empty calibration path";
        return false;
    }
    if (is_uncertain_identity(model_key, gpu, driver)) {
        if (warn) *warn = "refusing to persist calibration under uncertain host/device identity";
        return false;
    }
    cal_file_lock lk(path, /*for_write=*/true, warn);
    if (!lk.ok()) {
        return false;
    }

    const std::string model_slug   = slug_field(model_key);
    const std::string backend_slug = slug_field(backend_name);
    const std::string engine_slug  = slug_field(engine);
    const std::string host         = cal_host_key(gpu, driver);

    // P1-06: Under cal_file_lock, check if a newer mismatch committed concurrently for this key!
    const committed_tx_table tx_tbl = scan_tx_commit_log_locked(tx_commit_path(path));
    const scan_result neg_sr = scan_drafting_file_locked(
        neg_sidecar_path(path), model_slug, backend_slug, engine_slug, host, /*is_sidecar=*/true);
    const scan_result pri_sr = scan_drafting_file_locked(
        path, model_slug, backend_slug, engine_slug, host, /*is_sidecar=*/false, &tx_tbl);
    if (tx_tbl.uncertain || neg_sr.uncertain || pri_sr.uncertain) {
        if (warn) *warn = !tx_tbl.warn.empty() ? tx_tbl.warn : (!neg_sr.warn.empty() ? neg_sr.warn : pri_sr.warn);
        return false;
    }
    const bool pri_neg_active =
        pri_sr.found_neg &&
        !(pri_sr.found_valid && pri_sr.has_best_gen && pri_sr.has_neg_gen && (pri_sr.best_gen > pri_sr.neg_gen));
    bool cur_has_neg = false;
    uint64_t cur_neg_gen = 0;
    if (neg_sr.found_neg) {
        cur_has_neg = true;
        cur_neg_gen = neg_sr.neg_gen;
    }
    if (pri_neg_active && (!cur_has_neg || pri_sr.neg_gen >= cur_neg_gen)) {
        cur_has_neg = true;
        cur_neg_gen = pri_sr.neg_gen;
    }
    const bool newer_mismatch =
        cur_has_neg &&
        ((!had_neg_at_start) || (cur_neg_gen > start_neg_gen) || (cur_neg_gen > start_max_gen));
    if (newer_mismatch) {
        if (stale_conflict_out) *stale_conflict_out = true;
        if (warn) {
            *warn = "stale positive measurement rejected under lock: a newer negative mismatch (gen=" +
                    std::to_string(static_cast<unsigned long long>(cur_neg_gen)) +
                    ") committed concurrently after start_gen=" +
                    std::to_string(static_cast<unsigned long long>(start_max_gen));
        }
        return false;
    }

    uint64_t gen = 0;
    const gen_alloc_status gstat = next_generation_locked(path, gen, warn);
    if (gstat != gen_alloc_status::ok) {
        return false;
    }
    if (gen >= std::numeric_limits<uint64_t>::max() - 1u) {
        if (warn) *warn = "calibration generation counter exhausted before guarded commit in " + path;
        return false;
    }

    // P1-05: Publish via ONE single durable publication point (`<path>.tx` commit append) shared
    // identically by normal and direct writes!
    return commit_positive_record_locked(
        path, model_key, backend_name, engine, c, tok_s, off_tok_s, gen,
        neg_sr, pri_sr, tx_tbl, outcome_out, warn, gpu, driver);
}

bool cal_write_if_not_superseded(const std::string & path, const std::string & model_key,
                                 const std::string & backend_name, const std::string & engine,
                                 const drafting_choice & c, double tok_s, double off_tok_s,
                                 uint64_t start_max_gen, bool had_neg_at_start, uint64_t start_neg_gen,
                                 bool * stale_conflict_out, std::string * warn,
                                 const std::string & gpu, const std::string & driver) {
    return cal_write_if_not_superseded_with_outcome(
        path, model_key, backend_name, engine, c, tok_s, off_tok_s,
        start_max_gen, had_neg_at_start, start_neg_gen,
        stale_conflict_out, nullptr, warn, gpu, driver);
}

bool cal_write_with_outcome(const std::string & path, const std::string & model_key, const std::string & backend_name,
                            const std::string & engine, const drafting_choice & c, double tok_s, double off_tok_s,
                            cal_append_outcome * outcome_out, std::string * warn,
                            const std::string & gpu, const std::string & driver) {
    if (outcome_out) *outcome_out = cal_append_outcome::uncommitted;
    if (path.empty()) {
        if (warn) *warn = "empty calibration path";
        return false;
    }
    if (is_uncertain_identity(model_key, gpu, driver)) {
        if (warn) *warn = "refusing to persist calibration under uncertain host/device identity";
        return false;
    }
    cal_file_lock lk(path, /*for_write=*/true, warn);
    if (!lk.ok()) {
        return false;
    }
    // P1-06: Direct positive writer MUST NOT overwrite an existing negative or corrupt state without
    // a guarded measurement snapshot (use cal_write_if_not_superseded for verified replacement!).
    const std::string model_slug   = slug_field(model_key);
    const std::string backend_slug = slug_field(backend_name);
    const std::string engine_slug  = slug_field(engine);
    const std::string host         = cal_host_key(gpu, driver);
    const committed_tx_table tx_tbl = scan_tx_commit_log_locked(tx_commit_path(path));
    const scan_result neg_sr = scan_drafting_file_locked(
        neg_sidecar_path(path), model_slug, backend_slug, engine_slug, host, /*is_sidecar=*/true);
    const scan_result pri_sr = scan_drafting_file_locked(
        path, model_slug, backend_slug, engine_slug, host, /*is_sidecar=*/false, &tx_tbl);
    if (tx_tbl.uncertain || neg_sr.uncertain || pri_sr.uncertain) {
        if (warn) *warn = !tx_tbl.warn.empty() ? tx_tbl.warn : (!neg_sr.warn.empty() ? neg_sr.warn : pri_sr.warn);
        return false;
    }
    const bool pri_neg_active =
        pri_sr.found_neg &&
        !(pri_sr.found_valid && pri_sr.has_best_gen && pri_sr.has_neg_gen && (pri_sr.best_gen > pri_sr.neg_gen));
    if (neg_sr.found_neg || pri_neg_active) {
        if (warn) {
            *warn = "refusing unguarded cal_write over existing verified negative record (measurement snapshot required)";
        }
        return false;
    }
    uint64_t gen = 0;
    if (next_generation_locked(path, gen, warn) != gen_alloc_status::ok) {
        return false;
    }
    // P1-05: Direct writes use the EXACT SAME single-durable-publication-point contract as normal writes!
    return commit_positive_record_locked(
        path, model_key, backend_name, engine, c, tok_s, off_tok_s, gen,
        neg_sr, pri_sr, tx_tbl, outcome_out, warn, gpu, driver);
}

bool cal_write(const std::string & path, const std::string & model_key, const std::string & backend_name,
               const std::string & engine, const drafting_choice & c, double tok_s, double off_tok_s,
               std::string * warn, const std::string & gpu, const std::string & driver) {
    return cal_write_with_outcome(path, model_key, backend_name, engine, c, tok_s, off_tok_s,
                                  nullptr, warn, gpu, driver);
}

namespace {
double measure_drafting_checked(backend & be, const std::vector<std::vector<int32_t>> & requests,
                                const draft_params & dp, int64_t max_new, double budget_s,
                                std::vector<std::vector<int32_t>> * tokens, draft_stats * stats,
                                const std::function<bool(size_t, const std::vector<int32_t> &)> & on_req_done,
                                bool * aborted_early, drafter * extra_trained = nullptr) {
    if (aborted_early) *aborted_early = false;
    const uint32_t       V = be.info().n_vocab;
    std::vector<uint8_t> no_end(V, 0);  // runs to max_new: every choice writes as many tokens
    sampler              smp((int32_t) V);
    sampling_params      sp;
    double               total_s = 0.0;
    int64_t              written = 0;
    if (tokens) {
        tokens->clear();
    }
    for (size_t ri = 0; ri < requests.size(); ++ri) {
        const std::vector<int32_t> & ids = requests[ri];
        if (ids.empty() || total_s >= budget_s) {
            break;
        }
        const int32_t seq = be.seq_new();
        std::vector<int32_t> out;
        try {
            // Measure end-to-end prefill + decode so drafter prefill overhead is accounted for alongside decode gain.
            const clk::time_point t0 = clk::now();
            std::vector<float> row;
            append_options     ao;
            ao.logits     = logits_mode::last;
            ao.logits_out = &row;
            seq_input in;
            in.n      = (int64_t) ids.size();
            in.tokens = ids.data();
            be.append(seq, in, ao);
            smp.reset(sp, 1);
            smp.accept(ids.data(), ids.size());
            std::vector<int32_t> live = ids;
            decode_setup         ds;
            ds.be         = &be;
            ds.seq        = seq;
            ds.live       = &live;
            ds.smp        = &smp;
            ds.end_mask   = no_end.data();
            ds.prompt     = ids.data();
            ds.n_prompt   = ids.size();
            ds.max_new    = max_new;
            ds.draft      = dp;
            if (extra_trained != nullptr) {
                ds.more.push_back(extra_trained);
            }
            ds.stat_every = 0;
            ds.emit       = [&](const std::string & s) {
                if (s.size() > 2 && s[0] == 'T' && s[1] == ' ') {
                    out.push_back((int32_t) std::atoi(s.c_str() + 2));
                }
            };
            spec_decoder          dec(ds);
            dec.begin(row.data());
            while (!dec.done()) {
                dec.round();
            }
            dec.settle();
            total_s += secs_since(t0);
            written += dec.generated();
            if (stats) {
                stats->add(dec.stats());
            }
            if (tokens) {
                tokens->push_back(out);
            }
        } catch (...) {
            be.seq_free(seq);
            throw;
        }
        be.seq_free(seq);
        // P1-05: Compare EACH completed request IMMEDIATELY before starting the next request!
        if (on_req_done && !on_req_done(ri, out)) {
            if (aborted_early) *aborted_early = true;
            break;
        }
    }
    return total_s > 0.0 ? (double) written / total_s : 0.0;
}
}  // namespace

double measure_drafting(backend & be, const std::vector<std::vector<int32_t>> & requests, const draft_params & dp,
                        int64_t max_new, double budget_s, std::vector<std::vector<int32_t>> * tokens,
                        draft_stats * stats) {
    return measure_drafting_checked(be, requests, dp, max_new, budget_s, tokens, stats, {}, nullptr);
}

bool draft_choice_meets_gain_threshold(double cand_tok_s, double off_tok_s) noexcept {
    if (!std::isfinite(cand_tok_s) || !std::isfinite(off_tok_s) || cand_tok_s <= 0.0) {
        return false;
    }
    if (off_tok_s <= 0.0) {
        return true;
    }
    return cand_tok_s >= off_tok_s * 1.05;
}

drafting_choice choose_drafting(const drafting_request & rq, const backend_factory & make, std::ostream & log) {
    drafting_choice c;
    c.min_p = rq.min_p;
    const std::string & m = rq.mode;
    if (m == "off" && !rq.negative_check_only) {
        c.trained = false;
        c.mtp     = false;
        c.lookup  = false;
        c.window  = 0;
        c.why     = "--drafting off";
        return c;
    }

    // P1-07: An unusable/unresolvable mandatory calibration store MUST fail closed rather than
    // silently masquerading as disabled persistence (empty cal_file)!
    if (rq.cal_store_unavailable) {
        c.trained = false;
        c.mtp     = false;
        c.lookup  = false;
        c.window  = 0;
        c.blocked = true;
        const std::string detail = rq.cal_store_error.empty()
                                       ? std::string("unresolvable or invalid calibration store path")
                                       : rq.cal_store_error;
        c.why = "--drafting " + m + ": blocked (fail-closed) due to unusable calibration store (" + detail + ")";
        log << "maya-core: WARNING - " << c.why << '\n';
        return c;
    }

    // P1-05 + P1-06: Check prior negative / uncertain state BEFORE allowing explicit non-off modes,
    // external-source negative checks, or auto mode to bypass a verified negative or corrupt store!
    const bool identity_uncertain = is_uncertain_identity(rq.model_key, rq.host_gpu, rq.host_driver);
    std::string mem_neg_why;
    const bool had_mem_neg = has_negative_in_memory(
        rq.cal_file, rq.model_key, rq.backend_name, rq.engine, rq.host_gpu, rq.host_driver, &mem_neg_why);

    if (rq.negative_check_only) {
        if (had_mem_neg) {
            c.trained = false;
            c.mtp     = false;
            c.lookup  = false;
            c.window  = 0;
            c.blocked = true;
            c.why     = "--drafting " + m + ": blocked by previous greedy mismatch retained in memory" +
                        (mem_neg_why.empty() ? std::string() : (" (" + mem_neg_why + ")"));
            return c;
        }
        if (!rq.cal_file.empty()) {
            if (!rq.missing_evidence_hint.empty() || identity_uncertain) {
                c.trained = false;
                c.mtp     = false;
                c.lookup  = false;
                c.window  = 0;
                c.blocked = true;
                const std::string detail = !rq.missing_evidence_hint.empty()
                                               ? rq.missing_evidence_hint
                                               : "uncertain host/device/runtime calibration identity";
                c.why = "--drafting " + m + ": blocked (fail-closed) due to " + detail;
                log << "maya-core: WARNING - " << c.why << '\n';
                return c;
            }
            std::string ewarn;
            drafting_choice ec;
            const auto est = cal_read_status(rq.cal_file, rq.model_key, rq.backend_name, rq.engine,
                                             ec, &ewarn, rq.host_gpu, rq.host_driver);
            if (!ewarn.empty()) log << "maya-core: WARNING - " << ewarn << '\n';
            if (est == cal_lookup_status::verified_negative || est == cal_lookup_status::uncertain_corrupt) {
                c.trained = false;
                c.mtp     = false;
                c.lookup  = false;
                c.window  = 0;
                c.blocked = true;
                if (est == cal_lookup_status::verified_negative) {
                    c.why = "--drafting " + m + ": blocked by " +
                            (ec.why.empty() ? ("persisted negative mismatch (" + rq.cal_file + ")") : ec.why);
                } else {
                    c.why = "--drafting " + m + ": blocked (fail-closed) due to " +
                            (!ewarn.empty() ? ewarn : "unreadable, corrupt, or uncertain calibration store");
                }
                return c;
            }
        }
        c.trained = false;
        c.mtp     = false;
        c.lookup  = false;
        c.window  = 0;
        c.why     = "plain batched decoding under --parallel > 1 (negative check passed)";
        return c;
    }

    if (m == "on" || m == "mtp" || m == "lookup" || m == "mtp+lookup") {
        if (had_mem_neg) {
            c.trained = false;
            c.mtp     = false;
            c.lookup  = false;
            c.blocked = true;
            c.why     = "--drafting " + m + ": blocked by previous greedy mismatch retained in memory" +
                        (mem_neg_why.empty() ? std::string() : (" (" + mem_neg_why + ")"));
            return c;
        }
        if (!rq.cal_file.empty()) {
            if (!rq.missing_evidence_hint.empty() || identity_uncertain) {
                c.trained = false;
                c.mtp     = false;
                c.lookup  = false;
                c.blocked = true;
                const std::string detail = !rq.missing_evidence_hint.empty()
                                               ? rq.missing_evidence_hint
                                               : "uncertain host/device/runtime calibration identity";
                c.why = "--drafting " + m + ": blocked (fail-closed) due to " + detail;
                log << "maya-core: WARNING - " << c.why << '\n';
                return c;
            }
            std::string ewarn;
            drafting_choice ec;
            const auto est = cal_read_status(rq.cal_file, rq.model_key, rq.backend_name, rq.engine,
                                             ec, &ewarn, rq.host_gpu, rq.host_driver);
            if (!ewarn.empty()) log << "maya-core: WARNING - " << ewarn << '\n';
            if (est == cal_lookup_status::verified_negative || est == cal_lookup_status::uncertain_corrupt) {
                c.trained = false;
                c.mtp     = false;
                c.lookup  = false;
                c.blocked = true;
                if (est == cal_lookup_status::verified_negative) {
                    c.why = "--drafting " + m + ": blocked by " +
                            (ec.why.empty() ? ("persisted negative mismatch (" + rq.cal_file + ")") : ec.why);
                } else {
                    const std::string detail = !rq.missing_evidence_hint.empty()
                                                   ? rq.missing_evidence_hint
                                                   : (!ewarn.empty() ? ewarn : "unreadable, corrupt, or uncertain calibration store");
                    c.why = "--drafting " + m + ": blocked (fail-closed) due to " + detail;
                }
                return c;
            }
        }
        if (rq.has_trained) {
            c.trained = true;
            c.mtp     = false;
            c.lookup  = (m == "on" || m == "lookup" || m == "mtp+lookup");
            c.window  = (rq.explicit_window >= 2 && rq.explicit_window <= SPEC_MAX) ? rq.explicit_window : 8;
            c.why     = "--drafting " + m + " (trained dflash2)";
            return c;
        }
        const bool want_mtp = m != "lookup";
        c.trained           = false;
        c.mtp               = want_mtp && rq.has_mtp;
        c.lookup            = m == "on" || m == "lookup" || m == "mtp+lookup";
        c.window            = (rq.explicit_window >= 2 && rq.explicit_window <= SPEC_MAX)
                                  ? rq.explicit_window
                                  : ((!c.mtp && c.lookup) ? 8 : 4);
        c.why               = "--drafting " + m;
        if (want_mtp && !rq.has_mtp) {
            c.why += " (the model has no usable MTP block: no MTP drafts)";
        }
        if (!c.mtp && !c.lookup) {
            c.why += "; nothing to draft with";
        }
        return c;
    }

    if (!rq.remeasure && had_mem_neg) {
        c.trained = false;
        c.mtp     = false;
        c.lookup  = false;
        c.blocked = true;
        c.why     = "--drafting auto: previous greedy mismatch retained off in memory" +
                    (mem_neg_why.empty() ? std::string() : (" (" + mem_neg_why + ")"));
        return c;
    }

    std::string warn;
    cal_lookup_status disk_status = cal_lookup_status::miss;
    drafting_choice   disk_choice;
    uint64_t          start_max_gen = 0;
    bool              had_neg_at_start = false;
    uint64_t          start_neg_gen = 0;
    bool              start_gen_ok = true;
    if (!rq.cal_file.empty()) {
        // P1-06: Read status AND starting generation atomically under ONE lock!
        disk_status = cal_read_status_and_generation(
            rq.cal_file, rq.model_key, rq.backend_name, rq.engine,
            disk_choice, start_max_gen, had_neg_at_start, start_neg_gen, start_gen_ok,
            &warn, rq.host_gpu, rq.host_driver);
        if (!warn.empty()) {
            log << "maya-core: WARNING - " << warn << '\n';
            warn.clear();
        }
        if (!rq.remeasure) {
            if (disk_status == cal_lookup_status::verified_positive) {
                if (disk_choice.mtp && !rq.has_mtp) disk_choice.mtp = false;
                if (disk_choice.trained && !rq.has_trained) disk_choice.trained = false;
                if (rq.min_p_given) disk_choice.min_p = rq.min_p;
                // R4-P1-02 / P1-05: Refuse to substitute an unmeasured explicit window or force MTP
                // onto a mismatched cached positive!
                const bool window_mismatch =
                    (rq.explicit_window >= 2 && rq.explicit_window <= SPEC_MAX) &&
                    (disk_choice.mtp || disk_choice.lookup || disk_choice.trained) &&
                    (disk_choice.window != rq.explicit_window);
                const bool mtp_mismatch = rq.require_mtp && !disk_choice.mtp;
                if (!window_mismatch && !mtp_mismatch) {
                    // P1-04: Reconcile effective execution plan on cache hits BEFORE returning cached positive!
                    if (rq.reconcile_cached_plan) {
                        std::string rwhy;
                        if (!rq.reconcile_cached_plan(disk_choice, rwhy)) {
                            c.trained = false;
                            c.mtp     = false;
                            c.lookup  = false;
                            c.blocked = true;
                            c.why     = "--drafting auto: cached plan reconciliation failed (" +
                                        (rwhy.empty() ? std::string("plan mismatch") : rwhy) + ") - staying off";
                            log << "maya-core: WARNING - " << c.why << '\n';
                            return c;
                        }
                    }
                    if (rq.reconcile_measured_backend && make &&
                        (disk_choice.mtp || disk_choice.lookup || disk_choice.trained)) {
                        try {
                            auto hit_be = make(disk_choice.mtp);
                            std::string rwhy;
                            if (!hit_be || !rq.reconcile_measured_backend(*hit_be, rwhy)) {
                                c.trained = false;
                                c.mtp     = false;
                                c.lookup  = false;
                                c.blocked = true;
                                c.why     = "--drafting auto: cached backend plan reconciliation failed (" +
                                            (rwhy.empty() ? std::string("observed backend diverged from plan") : rwhy) +
                                            ") - staying off";
                                log << "maya-core: WARNING - " << c.why << '\n';
                                return c;
                            }
                            if (disk_choice.mtp && !rq.require_mtp) {
                                const auto sguard = maya::policy::evaluate_staged_verify_window_draft_guard(
                                    rq.mode, rq.require_mtp, hit_be->info().verify_window, hit_be->info().gpus);
                                if (!sguard.allow_mtp) {
                                    disk_choice.mtp = false;
                                    if (!disk_choice.lookup && !disk_choice.trained) {
                                        disk_choice.window = 0;
                                    }
                                    disk_choice.used_cache_or_measurement = true;
                                    disk_choice.why = "--drafting auto: " + sguard.reason;
                                    return disk_choice;
                                }
                            }
                            if (rq.adopted_backend_out) {
                                *rq.adopted_backend_out = std::move(hit_be);
                            }
                        } catch (const std::exception & e) {
                            c.trained = false;
                            c.mtp     = false;
                            c.lookup  = false;
                            c.blocked = true;
                            c.why     = std::string("--drafting auto: cache-hit backend verification failed (") +
                                        e.what() + ") - staying off";
                            log << "maya-core: WARNING - " << c.why << '\n';
                            return c;
                        }
                    }
                    disk_choice.used_cache_or_measurement = true;
                    disk_choice.why = "--drafting auto: measured on this PC before (" + rq.cal_file + ")";
                    return disk_choice;
                }
            }
            if (disk_status == cal_lookup_status::verified_negative) {
                disk_choice.trained = false;
                disk_choice.mtp     = false;
                disk_choice.lookup  = false;
                disk_choice.blocked = true;
                if (disk_choice.why.empty()) {
                    disk_choice.why = "--drafting auto: previous greedy mismatch persisted off (" + rq.cal_file + ")";
                }
                return disk_choice;
            }
            if (disk_status == cal_lookup_status::uncertain_corrupt) {
                c.trained = false;
                c.mtp     = false;
                c.lookup  = false;
                c.blocked = true;
                const std::string detail = !rq.missing_evidence_hint.empty()
                                               ? rq.missing_evidence_hint
                                               : "calibration cache is unreadable, corrupt, or uncertain";
                c.why = "--drafting auto: " + detail + " - failing closed off";
                return c;
            }
        }
    }

    size_t dropped_reqs = 0;
    const std::vector<std::vector<int32_t>> reqs =
        filter_eligible_draft_requests(rq.requests, rq.n_ctx, rq.max_new, &dropped_reqs);

    const bool cal_identity_uncertain = !rq.cal_file.empty() && identity_uncertain;
    const bool prior_negative_or_uncertain =
        had_mem_neg || cal_identity_uncertain || !start_gen_ok || had_neg_at_start ||
        disk_status == cal_lookup_status::verified_negative ||
        disk_status == cal_lookup_status::uncertain_corrupt;

    // P1-05: Keep an unmeasured trained drafter (DFlash2) strictly outside eligibility for measured
    // replacement of a prior negative or forced recalibration!
    if (rq.has_trained && !rq.trained_measurable && (rq.remeasure || prior_negative_or_uncertain)) {
        c.trained = false;
        c.mtp     = false;
        c.lookup  = false;
        c.window  = 0;
        c.blocked = true;
        c.why     = "--drafting auto: trained drafter (dflash2) is not measured by this calibration path; "
                    "refusing unmeasured replacement over prior negative/recalibration - off";
        return c;
    }

    // P1-05: Never allow a shortened/filtered workload (where empty or over-context entries were dropped)
    // to replace a prior negative calibration!
    if (dropped_reqs > 0u && prior_negative_or_uncertain) {
        c.trained = false;
        c.mtp     = false;
        c.lookup  = false;
        c.blocked = true;
        c.why     = "--drafting auto: refusing to replace prior negative calibration with shortened workload (" +
                    std::to_string(dropped_reqs) + " request(s) ineligible/dropped) - off";
        return c;
    }

    const bool default_on = rq.backend_name != "cpu";
    if (reqs.empty() || !make) {
        if (rq.remeasure || prior_negative_or_uncertain) {
            c.trained = false;
            c.mtp     = false;
            c.lookup  = false;
            c.blocked = true;
            c.why     = "--drafting auto: cannot verify drafting without measurement requests/factory "
                        "(forced recalibration or prior negative/uncertain cache stays off)";
            return c;
        }
        if (rq.has_trained) {
            c.trained = default_on;
            c.mtp     = false;
            c.lookup  = false;
            if (c.trained) {
                c.window = (rq.explicit_window >= 2 && rq.explicit_window <= SPEC_MAX) ? rq.explicit_window : 8;
            }
            c.why = std::string("--drafting auto: not measured (no requests to measure with) - trained dflash2 ") +
                    (c.trained ? "default on for GPU" : "default off on CPU");
            return c;
        }
        c.trained = false;
        c.mtp     = default_on && rq.has_mtp;
        if (rq.explicit_window >= 2 && rq.explicit_window <= SPEC_MAX && c.mtp) {
            c.window = rq.explicit_window;
        }
        c.why = std::string("--drafting auto: not measured (no requests to measure with: MAYA_Q4_DRAFT_IDS / "
                            "--draft-ids) - the ") + rq.backend_name + " backend's default: " +
                (default_on ? (rq.has_mtp ? "the MTP block on"
                                          : "off, as the model has no usable MTP block")
                            : "off on the CPU reference until a measurement shows drafting pays (a round takes a "
                              "restore point, and the MTP block runs over every input)");
        return c;
    }

    if (rq.require_mtp && !rq.has_mtp) {
        c.mtp     = false;
        c.lookup  = false;
        c.blocked = true;
        c.why     = "--drafting auto: --require-mtp requested but no usable MTP source is available - off";
        return c;
    }

    struct cand {
        bool    trained = false;
        bool    mtp     = false;
        bool    lookup  = false;
        int32_t window  = 4;
        double  tok_s   = 0.0;
    };
    const bool can_measure_trained =
        rq.has_trained && rq.trained_measurable && static_cast<bool>(rq.make_trained_drafter);
    // R4-P1-02 + P1-05: Always measure plain baseline `off` first, constrain enabled candidates to
    // any explicit `--spec` window, and omit lookup-only candidates when `--require-mtp` is set!
    std::vector<cand> cs = {{false, false, false, 1}};
    if (rq.explicit_window >= 2 && rq.explicit_window <= SPEC_MAX) {
        const int32_t w = rq.explicit_window;
        if (!rq.require_mtp) {
            cs.push_back({false, false, true, w});
        }
        if (can_measure_trained && !rq.require_mtp) {
            cs.push_back({true, false, false, w});
            cs.push_back({true, false, true, w});
        }
        if (rq.has_mtp) {
            cs.push_back({false, true, false, w});
            cs.push_back({false, true, true, w});
        }
    } else {
        if (!rq.require_mtp) {
            cs.push_back({false, false, true, 8});
        }
        if (can_measure_trained && !rq.require_mtp) {
            cs.push_back({true, false, false, 8});
            cs.push_back({true, false, true, 8});
        }
        if (rq.has_mtp) {
            cs.push_back({false, true, false, 2});
            cs.push_back({false, true, false, 4});
            cs.push_back({false, true, false, 8});
            cs.push_back({false, true, true, 4});
            cs.push_back({false, true, true, 8});
        }
    }

    // Helper that latches and commits a detected greedy mismatch immediately (C1 intact).
    auto commit_mismatch = [&]() -> drafting_choice {
        log << "maya-core: WARNING - drafting changed a greedy answer in the measurement (a backend whose rows "
               "depend on the batch): drafting off\n";
        c.mtp     = false;
        c.lookup  = false;
        c.blocked = true;
        c.why     = "--drafting auto: a drafted answer differed from the plain one - off";
        remember_negative(rq.cal_file, rq.model_key, rq.backend_name, rq.engine, rq.host_gpu, rq.host_driver,
                          "greedy mismatch");
        if (!rq.cal_file.empty()) {
            // C1: empty-safe off_tps passed twice to one guarded atomic write.
            const double off_tps = cs.empty() ? 0.0 : cs[0].tok_s;
            if (!is_uncertain_identity(rq.model_key, rq.host_gpu, rq.host_driver)) {
                std::string lerr;
                cal_file_lock lk(rq.cal_file, /*for_write=*/true, &lerr);
                if (!lk.ok()) {
                    log << "maya-core: WARNING - " << lerr
                        << " (off decision retained in memory only; unwritable store cannot guarantee "
                           "cross-process persistence)\n";
                } else {
                    uint64_t gen = 0;
                    std::string gerr;
                    bool wrote_primary = false;
                    std::string werr;
                    const gen_alloc_status gstat = next_generation_locked(rq.cal_file, gen, &gerr);
                    if (gstat != gen_alloc_status::ok) {
                        werr = gerr;
                    } else {
                        wrote_primary = write_drafting_record_locked(
                            rq.cal_file, rq.model_key, rq.backend_name, rq.engine, c, off_tps, off_tps,
                            /*is_negative=*/true, "mismatch", gen, &werr, rq.host_gpu, rq.host_driver);
                    }
                    if (!wrote_primary) {
                        std::string serr;
                        uint64_t side_gen = gen;
                        const bool gen_exhausted = (gstat == gen_alloc_status::generation_exhausted);
                        if (gen_exhausted) {
                            // P1-06: Quarantine/block exhausted UINT64_MAX stores across processes via
                            // `.neg` sidecar (which strictly supersedes any valid UINT64_MAX primary
                            // positive on fresh reads and prevents reuse across restarts!).
                            const bool quarantined = write_drafting_record_locked(
                                neg_sidecar_path(rq.cal_file), rq.model_key, rq.backend_name, rq.engine, c,
                                off_tps, off_tps, /*is_negative=*/true, "generation_exhausted",
                                std::numeric_limits<uint64_t>::max(), &serr, rq.host_gpu, rq.host_driver);
                            if (quarantined) {
                                log << "maya-core: WARNING - " << werr
                                    << " (quarantined exhausted generation store via "
                                    << neg_sidecar_path(rq.cal_file) << ")\n";
                            } else {
                                log << "maya-core: WARNING - " << werr
                                    << " (failed to write exhaustion quarantine sidecar: " << serr
                                    << "; staying blocked in memory)\n";
                            }
                        } else {
                            if (side_gen == 0) {
                                uint64_t s_max = start_max_gen;
                                std::vector<std::string> slines;
                                bool sends = true, snul = false, sexists = false;
                                if (read_raw_file_lines(neg_sidecar_path(rq.cal_file), slines, sends, snul, sexists, nullptr) &&
                                    sexists) {
                                    for (const std::string & l : slines) {
                                        cal_record sr;
                                        uint64_t g = 0;
                                        if (!l.empty() && l[0] != '#' && parse_record_line(l, sr) &&
                                            record_generation(sr, g) && g > s_max) {
                                            s_max = g;
                                        }
                                    }
                                }
                                if (s_max == std::numeric_limits<uint64_t>::max()) {
                                    side_gen = std::numeric_limits<uint64_t>::max();
                                } else {
                                    side_gen = s_max + 1u;
                                }
                            }
                            const std::string sreason =
                                (side_gen == std::numeric_limits<uint64_t>::max()) ? "generation_exhausted" : "mismatch";
                            const bool wrote_sidecar = write_drafting_record_locked(
                                neg_sidecar_path(rq.cal_file), rq.model_key, rq.backend_name, rq.engine, c,
                                off_tps, off_tps, /*is_negative=*/true, sreason, side_gen, &serr,
                                rq.host_gpu, rq.host_driver);
                            if (wrote_sidecar) {
                                log << "maya-core: WARNING - " << werr << " (saved negative decision to "
                                    << neg_sidecar_path(rq.cal_file) << ")\n";
                            } else {
                                log << "maya-core: WARNING - " << werr
                                    << " (off decision retained in memory only; unwritable store cannot guarantee "
                                       "cross-process persistence)\n";
                            }
                        }
                    } else {
                        std::string sw;
                        if (!remove_matching_record_locked(
                                neg_sidecar_path(rq.cal_file), slug_field(rq.model_key),
                                slug_field(rq.backend_name), slug_field(rq.engine),
                                cal_host_key(rq.host_gpu, rq.host_driver), &sw)) {
                            log << "maya-core: WARNING - incomplete sidecar cleanup after primary negative write: "
                                << sw << '\n';
                        }
                    }
                }
            }
        }
        return c;
    };

    log << "maya-core: measuring this PC once, before the first answer: drafting (" << cs.size()
        << " choices, " << reqs.size() << " requests, " << rq.max_new << " tokens each)\n";
    log.flush();
    const clk::time_point             t0 = clk::now();
    std::vector<std::vector<int32_t>> ref_tokens;
    bool                              measured_plan_uncertain = false;
    std::string                       measured_plan_uncertain_why;
    std::string                       staged_mtp_disabled_reason;
    try {
        std::unique_ptr<backend> be;
        std::unique_ptr<drafter> tr_drafter;
        bool                     be_mtp     = false;
        bool                     be_trained = false;
        for (size_t i = 0; i < cs.size(); ++i) {
            if (!be || be_mtp != cs[i].mtp || be_trained != cs[i].trained) {
                tr_drafter.reset();
                be.reset();
                be         = (cs[i].trained && rq.make_trained_backend) ? rq.make_trained_backend() : make(cs[i].mtp);
                be_mtp     = cs[i].mtp;
                be_trained = cs[i].trained;
                if (i == 0 && be && !rq.require_mtp) {
                    const auto sguard = maya::policy::evaluate_staged_verify_window_draft_guard(
                        rq.mode, rq.require_mtp, be->info().verify_window, be->info().gpus);
                    if (!sguard.allow_mtp) {
                        staged_mtp_disabled_reason = sguard.reason;
                        cs.erase(std::remove_if(cs.begin() + 1, cs.end(),
                                                [](const cand &k) { return k.mtp; }),
                                 cs.end());
                    }
                }
                if (be && cs[i].trained && rq.make_trained_drafter) {
                    tr_drafter = rq.make_trained_drafter(*be);
                }
                if (be && rq.reconcile_measured_backend) {
                    std::string rwhy;
                    if (!rq.reconcile_measured_backend(*be, rwhy)) {
                        measured_plan_uncertain = true;
                        if (measured_plan_uncertain_why.empty()) {
                            measured_plan_uncertain_why = rwhy.empty() ? "measured backend plan diverged from calibration key" : rwhy;
                        }
                    }
                }
            }
            draft_params dp;
            dp.mtp    = cs[i].mtp;
            dp.lookup = cs[i].lookup;
            dp.min_p  = rq.min_p;
            dp.window = (cs[i].trained || cs[i].mtp || cs[i].lookup) ? cs[i].window : 1;
            std::vector<std::vector<int32_t>> toks;
            const double budget = i == 0 ? rq.budget_s / (double) cs.size() : std::numeric_limits<double>::infinity();
            if (i == 0) {
                cs[i].tok_s = measure_drafting_checked(*be, reqs, dp, rq.max_new, budget, &toks, nullptr, {}, nullptr,
                                                       nullptr);
                ref_tokens  = toks;
                // P1-05: Reject partial/budget-shortened workloads from certifying full-workload calibration!
                if (ref_tokens.size() != reqs.size()) {
                    c.trained = false;
                    c.mtp     = false;
                    c.lookup  = false;
                    c.blocked = true;
                    c.why     = "--drafting auto: baseline measurement did not complete the full workload within budget (" +
                                std::to_string(ref_tokens.size()) + " of " + std::to_string(reqs.size()) + " requests) - off";
                    return c;
                }
            } else {
                // P1-05: Compare EACH completed request IMMEDIATELY before the next request can run or throw!
                bool immediate_mismatch = false;
                auto check_each = [&](size_t req_idx, const std::vector<int32_t> & out) -> bool {
                    if (req_idx >= ref_tokens.size() || out.size() != ref_tokens[req_idx].size() ||
                        out != ref_tokens[req_idx]) {
                        immediate_mismatch = true;
                        return false;
                    }
                    return true;
                };
                bool aborted = false;
                cs[i].tok_s = measure_drafting_checked(*be, reqs, dp, rq.max_new, budget, &toks, nullptr, check_each,
                                                       &aborted, cs[i].trained ? tr_drafter.get() : nullptr);
                if (immediate_mismatch || aborted || toks.size() != ref_tokens.size()) {
                    tr_drafter.reset();
                    be.reset();
                    return commit_mismatch();
                }
            }
            const double s = secs_since(t0);
            log << "maya-core: measuring this PC: " << (i + 1) << " of " << cs.size() << " choices done in "
                << fmt("%.0f", s) << " s - about " << fmt("%.0f", s / (double) (i + 1) * (double) (cs.size() - i - 1))
                << " s more\n";
            log.flush();
        }
    } catch (const std::exception & e) {
        log << "maya-core: WARNING - the drafting measurement failed: " << e.what() << '\n';
        c.trained = false;
        c.mtp     = false;
        c.lookup  = false;
        c.blocked = true;
        c.why     = "--drafting auto: the measurement failed - off";
        return c;
    }

    if (cs.empty()) {
        c.blocked = true;
        c.why     = "--drafting auto: no candidate measurements available - off";
        return c;
    }
    size_t best = 0;
    for (size_t i = 1; i < cs.size(); ++i) {
        if (cs[i].tok_s > cs[best].tok_s) {
            best = i;
        }
    }
    if (best != 0 && !draft_choice_meets_gain_threshold(cs[best].tok_s, cs[0].tok_s)) {
        best = 0;
    }
    c.trained = cs[best].trained;
    c.mtp     = cs[best].mtp;
    c.lookup  = cs[best].lookup;
    c.used_cache_or_measurement = true;
    if (c.trained || c.mtp || c.lookup) {
        c.window = cs[best].window;
    }
    std::string all;
    for (const cand & k : cs) {
        const std::string base_name =
            k.trained ? (k.lookup ? std::string("dflash2+lookup") : std::string("dflash2"))
                      : std::string(draft_choice_name(k.mtp, k.lookup));
        const std::string tag = (k.trained || k.mtp || k.lookup)
                                    ? (base_name + "(w" + std::to_string(k.window) + ")")
                                    : base_name;
        all += std::string(all.empty() ? "" : ", ") + tag + " " + fmt("%.2f", k.tok_s) + " tok/s";
    }
    if (!staged_mtp_disabled_reason.empty()) {
        c.why = "--drafting auto: " + staged_mtp_disabled_reason + " (measured " + all + ")";
    } else {
        c.why = "--drafting auto: measured " + all;
    }
    log << "maya-core: measured this PC once in " << fmt("%.0f", secs_since(t0)) << " s: drafting - " << c.name()
        << " (" << all << ")\n";
    log.flush();

    // P1-04 + P1-05 + P1-06: Reconcile measured backend plan BEFORE publishing reusable results,
    // and require durable generation-checked persistence BEFORE clearing a prior negative or
    // returning an enabled replacement choice!
    if (measured_plan_uncertain) {
        log << "maya-core: WARNING - measured backend plan reconciliation failed ("
            << measured_plan_uncertain_why << "); refusing to enable or publish reusable calibration record\n";
        c.mtp     = false;
        c.lookup  = false;
        c.blocked = true;
        c.why     = "--drafting auto: measured backend plan uncertain (" + measured_plan_uncertain_why + ") - staying off";
    } else if (!rq.cal_file.empty()) {
        bool stale_conflict = false;
        cal_append_outcome commit_out = cal_append_outcome::uncommitted;
        warn.clear();
        const bool wrote_ok = cal_write_if_not_superseded_with_outcome(
            rq.cal_file, rq.model_key, rq.backend_name, rq.engine, c,
            cs[best].tok_s, cs[0].tok_s, start_max_gen, had_neg_at_start, start_neg_gen,
            &stale_conflict, &commit_out, &warn, rq.host_gpu, rq.host_driver);
        if (!warn.empty()) {
            log << "maya-core: WARNING - " << warn << '\n';
        }
        if (!wrote_ok) {
            if (stale_conflict || prior_negative_or_uncertain || commit_out == cal_append_outcome::uncertain) {
                c.mtp     = false;
                c.lookup  = false;
                c.blocked = true;
                c.why     = stale_conflict
                                ? "--drafting auto: stale positive measurement discarded after concurrent mismatch - off"
                                : (commit_out == cal_append_outcome::uncertain
                                       ? "--drafting auto: uncertain commit outcome; keeping prior decision off"
                                       : "--drafting auto: failed to durably persist replacement over prior negative - staying off");
            }
        }
    } else {
        clear_negative(rq.cal_file, rq.model_key, rq.backend_name, rq.engine, rq.host_gpu, rq.host_driver);
    }
    return c;
}

final_serve_drafting_plan resolve_serve_drafting_plan(const drafting_choice & dc,
                                                      bool backend_has_mtp,
                                                      bool backend_has_native_spec,
                                                      bool has_dflash2,
                                                      int32_t dflash2_max_draft_tokens,
                                                      int32_t explicit_window,
                                                      bool min_p_given,
                                                      float explicit_min_p,
                                                      int32_t gpu_count) {
    final_serve_drafting_plan out;
    out.min_p = min_p_given ? explicit_min_p : dc.min_p;
    if (dc.blocked) {
        out.mtp             = false;
        out.lookup          = false;
        out.window          = 0;
        out.attach_dflash   = false;
        out.attach_mtp_path = false;
        out.spec            = "off";
        return out;
    }
    // P1-05: Attach trained DFlash2 ONLY when the resolved drafting choice explicitly enabled `dc.trained`!
    // Never let an unmeasured DFlash2 asset ride on a clean 'off' or 'lookup'-only decision!
    if (dc.trained && has_dflash2) {
        out.mtp             = false;
        out.lookup          = dc.lookup;
        out.attach_dflash   = true;
        out.attach_mtp_path = false;
        out.window          = (dc.window >= 2 && dc.window <= SPEC_MAX)
                                  ? dc.window
                                  : (explicit_window > 0 ? explicit_window
                                                         : (dflash2_max_draft_tokens > 0 ? dflash2_max_draft_tokens : 8));
        out.min_p           = min_p_given ? explicit_min_p : (gpu_count <= 1 ? 0.70f : 0.5f);
        out.spec            = out.lookup ? "dflash2+lookup" : "dflash2";
        return out;
    }
    const bool native_spec = dc.mtp && backend_has_native_spec;
    const bool mtp_eff     = (dc.mtp && backend_has_mtp) || native_spec;
    if (mtp_eff || dc.lookup) {
        out.mtp             = mtp_eff;
        out.lookup          = dc.lookup;
        out.attach_mtp_path = dc.mtp;
        // R4-P1-02: Pass the winning measured/cached choice window WITHOUT unmeasured substitution!
        out.window          = (dc.window >= 2 && dc.window <= SPEC_MAX)
                                  ? dc.window
                                  : (native_spec ? 7 : 4);
        out.min_p           = min_p_given ? explicit_min_p : dc.min_p;
        out.spec            = native_spec ? (out.lookup ? "dspark+lookup" : "dspark")
                                          : std::string(draft_choice_name(out.mtp, out.lookup));
        return out;
    }
    out.mtp             = false;
    out.lookup          = false;
    out.window          = 0;
    out.attach_dflash   = false;
    out.attach_mtp_path = false;
    out.spec            = "off";
    return out;
}

drafting_choice resolve_non_serve_drafting_choice(const std::string & mode,
                                                  bool has_mtp_source,
                                                  bool has_ext_mtp_asset,
                                                  bool has_dflash2,
                                                  bool require_mtp,
                                                  int32_t explicit_window,
                                                  float min_p) {
    drafting_choice dc;
    dc.min_p = min_p;
    if (mode == "off") {
        dc.trained = false;
        dc.mtp     = false;
        dc.lookup  = false;
        dc.window  = 0;
        dc.why     = "--drafting off";
        return dc;
    }
    if (has_dflash2) {
        dc.trained = true;
        dc.mtp     = false;
        dc.lookup  = (mode == "lookup" || mode == "auto" || mode.empty());
        dc.window  = (explicit_window >= 2 && explicit_window <= SPEC_MAX) ? explicit_window : 8;
        dc.why     = "non-serve --draft dflash2";
        return dc;
    }
    // R7-P1-02: Resolve explicit mode FIRST before inferring default MTP from a supplied asset!
    bool want_mtp    = false;
    bool want_lookup = false;
    if (mode == "lookup") {
        want_mtp    = false;
        want_lookup = true;
    } else if (mode == "mtp") {
        want_mtp    = true;
        want_lookup = false;
    } else if (mode == "mtp+lookup" || mode == "on") {
        want_mtp    = true;
        want_lookup = true;
    } else {
        // mode == "auto" or empty: infer MTP from --require-mtp or a supplied MTP/DFly2/DSpark asset.
        want_mtp    = require_mtp || has_ext_mtp_asset;
        want_lookup = false;
    }
    dc.trained = false;
    dc.mtp     = want_mtp && has_mtp_source;
    dc.lookup  = want_lookup;
    if (explicit_window >= 2 && explicit_window <= SPEC_MAX) {
        dc.window = explicit_window;
    } else if (dc.mtp) {
        dc.window = 4;
    } else if (dc.lookup) {
        dc.window = 8;
    } else {
        dc.window = 0;
    }
    if (dc.mtp || dc.lookup) {
        dc.why = std::string("non-serve ") + dc.name() + " enabled";
    } else if (want_mtp) {
        dc.why = "no usable MTP block";
    } else {
        dc.why = "non-serve drafting off";
    }
    return dc;
}

std::string format_oneshot_draft_stats_line(bool has_trained,
                                            bool mtp_active,
                                            bool lookup_active,
                                            const std::string & draft_stats,
                                            bool native_spec_active) {
    if (draft_stats.empty()) return {};
    if (has_trained) {
        return std::string(lookup_active ? "dflash2+lookup: " : "dflash2: ") + draft_stats;
    }
    if (native_spec_active) {
        const std::string label = lookup_active ? "dspark+lookup" : "dspark";
        return "maya-core: drafting (" + label + "): " + draft_stats;
    }
    const std::string label = draft_choice_name(mtp_active, lookup_active);
    return "maya-core: drafting (" + label + "): " + draft_stats;
}

void apply_serve_drafting_plan(const final_serve_drafting_plan & plan,
                               bool draft_floor_given,
                               float draft_floor,
                               std::string & out_spec,
                               bool & out_mtp,
                               draft_params & out_draft) {
    out_spec         = plan.spec;
    out_mtp          = plan.mtp;
    out_draft.mtp    = plan.mtp;
    out_draft.lookup = plan.lookup;
    out_draft.window = plan.window;
    out_draft.min_p  = plan.min_p;
    if (draft_floor_given && (plan.mtp || plan.lookup || plan.attach_dflash)) {
        out_draft.draft_floor = draft_floor;
    }
}

}  // namespace q4
