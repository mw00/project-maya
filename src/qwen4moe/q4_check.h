// Project Maya - qwen4moe
//
// maya-qwen4moe --check-file (plan step 8.0): is a GGUF file set in the format of llama.cpp c1ba741d?
//
// The check reads only the files' headers - every split part, a separate n-gram table (engram file), the MTP file,
// the mmproj - and holds them against tools/qwen4/spec_manifest.json, which tools/qwen4/make_spec_manifest.py
// writes from the c1ba741d sources (every key the loader reads, every tensor with its shape as a function of the
// hparams, the layout rules, the allowed tensor types). The manifest and the c1ba741d chat template
// (tools/qwen4/chat_template.jinja) are built into the program.
//
// It prints one line per missing, unknown or mismatched key, tensor or rule, a few lines of facts per model (the
// chat template against Qwen4-35B-A3B.jinja, which quant it is and its tensor type mix, the VRAM and RAM its weights
// take), then one verdict line. Exit status: 0 clean; 1 something is missing, unknown or mismatched, or the file is
// refused (the dense Qwen4: maya-qwen4moe runs the MoE model only, plan decision 3); 2 a file cannot be read, or a
// bad command line.

#pragma once

#include <cstddef>
#include <cstdint>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

namespace q4 {
namespace check {

// the llama.cpp revision the manifest describes (INFO spec_ref=, the start log)
constexpr const char * k_spec_ref = "c1ba741d";

enum exit_code : int {
    k_clean      = 0,  // everything is in the c1ba741d format
    k_mismatch   = 1,  // missing, unknown or mismatched keys, tensors or rules; or a refused file
    k_unreadable = 2,  // a file cannot be read (or is no GGUF file), or a bad command line
};

struct options {
    std::vector<std::string> files;          // the files, in any mix (see usage())
    std::vector<std::string> ple;            // --ple FILE: an extra table given to every model, as llama.cpp's --ple
    bool                     headers_only = false;  // --headers-only: header stubs, no tensor data to look for
    std::string              manifest_path;  // --manifest FILE: another manifest than the built-in one
    std::string              template_path;  // --template FILE: another template than the built-in one
};

// Checks the files and writes the report to out; returns an exit_code.
int run(const options & opt, std::ostream & out);

// The command line after "maya-qwen4moe": args holds every word, "--check-file" among them.
int main_check_file(const std::vector<std::string> & args, std::ostream & out, std::ostream & err);

// The same from main()'s argc / argv (on Windows the words are taken again from the wide command line, so that
// paths keep their UTF-8 spelling whatever the console's code page).
int main_check_file(int argc, char ** argv);

const char * usage();

// --- the pieces the tests use ---------------------------------------------------------------------------------

// A JSON value: objects keep their order, integers stay exact (u64 included).
struct json {
    // user-provided: with a defaulted one, clang (icpx) with libstdc++ 13 in C++20 instantiates the vector of pairs
    // below while json is still incomplete, and fails
    json() {}

    enum kind_t { null_v, bool_v, int_v, num_v, str_v, arr_v, obj_v };
    kind_t                                    kind = null_v;
    bool                                      b    = false;
    int64_t                                   i    = 0;      // int_v (a u64 above INT64_MAX keeps its bits)
    bool                                      big  = false;  // int_v above INT64_MAX: read it with u64()
    double                                    d    = 0;      // num_v, and int_v as a double
    std::string                               s;
    std::vector<json>                         a;
    std::vector<std::pair<std::string, json>> o;

    const json * find(const std::string & key) const;  // nullptr when absent or not an object
    const json & at(const std::string & key) const;    // throws when absent
    uint64_t     u64() const { return (uint64_t) i; }
    bool         is_int() const { return kind == int_v; }
};

json        parse_json(const std::string & text);  // throws std::runtime_error with the byte offset
std::string sha256_hex(const void * data, size_t n);
uint64_t    fnv1a64(const std::string & s);

const std::string & builtin_manifest();  // tools/qwen4/spec_manifest.json as built in
const std::string & builtin_template();  // tools/qwen4/chat_template.jinja as built in

// The layout rule ids the check implements (the manifest's layout_rules must all be among them).
std::vector<std::string> implemented_layout_rules();

// Every expression of a manifest parses, every function and variable it uses exists: "" or what is wrong.
std::string validate_manifest(const std::string & manifest_text);

}  // namespace check
}  // namespace q4
