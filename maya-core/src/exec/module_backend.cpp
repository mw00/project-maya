// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
// Project Maya - Maya-Core
//
// q4::backend adapter over maya::loader::Registry + maya::e2e::{gpu_model,cpu_model}
// for all registered in-scope plug-in model modules (ik2, nemochonk, glm53, ds4, hy4).
#include "module_backend.h"
#include "src/exec/runtime_policy.h"

#include "inspect.h"
#include "include/maya/model_recipe.h"
#include "include/maya/vision_lend.h"
#include "q4_mmproj.h"
#include "q4_modes.h"
#include "q4_os.h"
#include "q4_vision.h"
#include "src/exec/cold_start_policy.h"
#include "src/exec/cpu_model.h"
#include "src/exec/ds4_exl3_fitq_latch.h"
#include "src/exec/expert_pool.h"
#include "src/exec/gpu_kv_store.h"
#include "src/exec/gpu_model.h"
#include "src/exec/multi_gpu_plan.h"
#include "src/exec/multi_gpu_tp.h"
#include "src/exec/parallel_batch.h"
#include "src/exec/state_codec.h"
#include "src/backend/client.h"
#include "src/draft/external_drafter.h"
#include "src/loader/gguf_model.h"
#include "src/loader/modules.h"

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <limits>
#include <map>
#include <sstream>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace maya::loader {
Registry builtin_registry(const Paths &);
}

namespace maya::exec {
namespace {

std::string strf(const char *f, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, f);
    std::vsnprintf(buf, sizeof buf, f, ap);
    va_end(ap);
    return buf;
}

struct view_meta_ctx {
    const q4::gguf_model_file *file = nullptr;
    mutable std::map<std::string, std::string> cache;
};

const char *view_meta_cb(const void *context, const char *key) {
    if (!context || !key) return nullptr;
    const auto &ctx = *static_cast<const view_meta_ctx *>(context);
    if (!ctx.file) return nullptr;
    auto it = ctx.cache.find(key);
    if (it != ctx.cache.end()) return it->second.c_str();
    const q4::gguf_kv *kv = ctx.file->kv(key);
    if (!kv) return nullptr;
    std::string val;
    switch (kv->type) {
    case q4::gv::str: val = kv->s; break;
    case q4::gv::u8:
    case q4::gv::u16:
    case q4::gv::u32:
    case q4::gv::u64: val = std::to_string(kv->u); break;
    case q4::gv::i8:
    case q4::gv::i16:
    case q4::gv::i32:
    case q4::gv::i64: val = std::to_string(kv->i); break;
    case q4::gv::boolean: val = kv->u ? "true" : "false"; break;
    default: return nullptr;
    }
    return ctx.cache.emplace(key, std::move(val)).first->second.c_str();
}

struct loaded_bundle {
    std::unique_ptr<maya::loader::gguf_source> source;
    std::unique_ptr<maya::loader::model_files_storage> files;
    maya::loader::Module module;
    std::shared_ptr<maya_arch> instance;
    maya::loader::geometry_values geom;
    std::unique_ptr<maya::loader::role_binder> binder;
    loaded_module_info info;
};

std::string summarize_types(const q4::gguf_model_file &f) {
    std::map<std::string, uint64_t> counts;
    for (const auto &t : f.tensors()) {
        const char *tn = q4::type_name(t.type);
        ++counts[tn ? std::string(tn) : ("TYPE_" + std::to_string(t.type))];
    }
    std::ostringstream os;
    bool first = true;
    for (const auto &kv : counts) {
        if (!first) os << ", ";
        first = false;
        os << kv.first << " x" << kv.second;
    }
    return os.str();
}

uint32_t read_opt_u32(const maya::loader::gguf_source &src, const char *suffix) {
    uint32_t v = 0;
    if (src.get_u32(src.prefix() + "." + suffix, v)) return v;
    if (src.architecture() != src.prefix() && src.get_u32(src.architecture() + "." + suffix, v)) return v;
    std::vector<uint64_t> arr;
    if (src.get_array(src.prefix() + "." + suffix, arr) && !arr.empty() && arr[0] <= UINT32_MAX) {
        return static_cast<uint32_t>(arr[0]);
    }
    return 0;
}

loaded_bundle open_and_bind(const std::string &model_path,
                            const maya::loader::Registry *registry_override = nullptr) {
    const std::string resolved = resolve_model_input_path(model_path);
    loaded_bundle out;
    try {
        out.source = maya::loader::gguf_source::open(resolved);
    } catch (const std::exception &e) {
        throw q4::error(e.what());
    }

    static const auto default_registry = maya::loader::builtin_registry({});
    const auto &registry = registry_override ? *registry_override : default_registry;
    view_meta_ctx mctx{&out.source->file(), {}};
    maya_file_view view{};
    view.struct_size = sizeof view;
    view.format = out.source->file().is_fitq() ? "fitq" : "gguf";
    view.architecture = out.source->architecture().c_str();
    view.context = &mctx;
    view.metadata = &view_meta_cb;

    try {
        out.module = registry.select(view);
    } catch (const std::exception &e) {
        throw q4::error("unsupported architecture \"" + out.source->architecture() + "\": " + e.what() +
                        " (in-scope modules: qwen4moe, ik2, nemochonk, glm53, ds4, hy4)");
    }

    const std::string mid = out.module->id ? std::string(out.module->id) : std::string();
    {
        const auto &gf_chk = out.source->file();
        const std::string &arch_chk = out.source->architecture();
        uint32_t nl_chk = 0u, ne_chk = 0u, nx_chk = 0u, lp_chk = 0u;
        const bool has_nl = gf_chk.get(arch_chk + ".block_count", nl_chk);
        const bool has_ne = gf_chk.get(arch_chk + ".embedding_length", ne_chk);
        const bool has_nx = gf_chk.get(arch_chk + ".expert_count", nx_chk);
        const bool has_lp = gf_chk.get(arch_chk + ".num_loops", lp_chk) ||
                            gf_chk.get(arch_chk + ".loop_count", lp_chk) ||
                            gf_chk.get(arch_chk + ".n_loops", lp_chk) ||
                            gf_chk.get("inkling2.num_loops", lp_chk) ||
                            gf_chk.get("inkling2.loop_count", lp_chk);
        const std::string ret_err = retired_variant_error(
            arch_chk, has_nl ? nl_chk : 0u, has_ne ? ne_chk : 0u, has_nx ? nx_chk : 0u,
            has_lp ? lp_chk : 1u, has_lp);
        if (!ret_err.empty()) {
            throw q4::error(ret_err);
        }
    }
    if (!is_in_scope_module(mid)) {
        throw q4::error("architecture \"" + out.source->architecture() + "\" (module \"" + mid +
                        "\") is out of scope for maya-core CLI execution; use v1.2.45 "
                        "(https://github.com/mw00/MayaEngine/releases/tag/v1.2.45). Your files remain intact.");
    }
    if (mid == "qwen4moe") {
        throw q4::error("qwen4moe uses the native q4 backend path, not the plug-in module adapter");
    }

    // Explicit clean FITQ refusal for non-Qwen4MoE plug-in modules (H41m2).
    enforce_fitq_policy(mid, out.source->file());

    try {
        out.files = maya::loader::make_model_files(*out.source);
        out.instance = maya::loader::create(out.module, nullptr, &out.files->files);
        out.geom = maya::loader::read_geometry(*out.source);
        out.binder = std::make_unique<maya::loader::role_binder>(*out.source, out.files->files.n_layer);
        if (out.binder->bind(out.module, out.instance.get(), out.geom) != 0) {
            throw std::runtime_error("tensor bind failed: " + out.binder->error());
        }
    } catch (const std::exception &e) {
        throw q4::error("module " + mid + ": " + e.what());
    }

    const auto &manifest = registry.manifest(mid);
    const auto &gf = out.source->file();
    out.info.module_id = mid;
    out.info.display_name = manifest.display_name;
    out.info.architecture = out.source->architecture();
    out.info.n_layer = out.files->files.n_layer;
    out.info.n_embd = static_cast<uint32_t>(out.geom.n_embd);
    out.info.n_ctx_train = read_opt_u32(*out.source, "context_length");
    out.info.n_expert = static_cast<uint32_t>(std::max<int64_t>(0, out.geom.n_expert));
    out.info.n_expert_used = read_opt_u32(*out.source, "expert_used_count");

    uint64_t nv = 0;
    if (uint32_t vs = read_opt_u32(*out.source, "vocab_size"); vs > 0) {
        nv = vs;
    } else if (gf.arr_len("tokenizer.ggml.tokens", nv) && nv > 0) {
        // use tokenizer vocab length
    } else if (const q4::gguf_tensor *emb = gf.tensor("token_embd.weight"); emb && emb->ne[1] > 0) {
        nv = static_cast<uint64_t>(emb->ne[1]);
    }
    out.info.n_vocab = static_cast<uint32_t>(nv);

    out.info.total_tensors = gf.tensors().size();
    out.info.bound_slots = out.binder->bound_slot_count();
    const auto bnames = out.binder->bound_tensor_names();
    std::unordered_set<std::string> bset(bnames.begin(), bnames.end());
    uint64_t mapped = 0;
    for (const auto &t : gf.tensors()) {
        if (bset.find(t.name) != bset.end()) ++mapped;
    }
    out.info.bound_unique_tensors = mapped;
    out.info.unmapped_tensors = out.info.total_tensors >= mapped ? (out.info.total_tensors - mapped) : 0;
    out.info.file_bytes = gf.file_bytes();
    out.info.data_bytes = gf.data_bytes();
    out.info.n_parts = gf.n_parts();
    out.info.gguf_version = gf.version();
    out.info.type_summary = summarize_types(gf);
    const bool glm_text_only = (mid == "glm53" && out.info.architecture == "glm-dsa");
    const bool hy4_multimodal = (mid == "hy4" && out.info.architecture == "hy_v4_flash");
    out.info.vision_supported =
        (mid == "ik2" || mid == "nemochonk" || (mid == "glm53" && !glm_text_only) || mid == "ds4" || hy4_multimodal);
    return out;
}

class plugin_backend final : public q4::backend {
public:
    plugin_backend(loaded_bundle &&bundle, const module_backend_options &opt)
        : bundle_(std::move(bundle)) {
        // P1-21: explicitly reject external mtp_path on NemoChonk until external NemoChonk MTP
        // weight binding is implemented in gpu_model.cpp (preventing silent target-weight reuse).
        if (bundle_.info.module_id == "nemochonk" && !opt.mtp_path.empty()) {
            throw q4::error("module nemochonk: external --mtp file is not supported yet "
                            "(use opt.mtp=true for built-in MTP weights)");
        }
        // P0-09: detect repeated-core schedule BEFORE stage/model construction and reject any
        // max_layers cap that would truncate repeated-core visits in full/fixed state codecs.
        bool ik2_has_loop                  = false;
        uint32_t ik2_num_loops             = 1u;
        uint32_t ik2_loop_start            = 0u;
        uint32_t ik2_loop_end              = 0u;
        uint32_t ik2_total_logical_visits  = bundle_.info.n_layer;
        if (bundle_.info.module_id == "ik2") {
            uint32_t nl = read_opt_u32(*bundle_.source, "num_loops");
            if (nl == 0u) nl = read_opt_u32(*bundle_.source, "loop.count");
            const uint32_t ls = read_opt_u32(*bundle_.source, "loop.core_start");
            const uint32_t le = read_opt_u32(*bundle_.source, "loop.core_end");
            if (nl > 1u && le > ls && le <= bundle_.info.n_layer) {
                ik2_has_loop  = true;
                ik2_num_loops = nl;
                ik2_loop_start = ls;
                ik2_loop_end   = le;
                const uint32_t core_span = le - ls;
                const uint64_t min_vis64 = static_cast<uint64_t>(ls) + static_cast<uint64_t>(nl) * core_span;
                const uint32_t min_vis   = (min_vis64 > UINT32_MAX) ? UINT32_MAX : static_cast<uint32_t>(min_vis64);
                ik2_total_logical_visits = std::max<uint32_t>(bundle_.info.n_layer, min_vis);
                if (opt.max_layers > 0u && opt.max_layers < ik2_total_logical_visits) {
                    throw q4::error("module ik2: max_layers=" + std::to_string(opt.max_layers) +
                                    " truncates repeated-core schedule (" +
                                    std::to_string(ik2_total_logical_visits) +
                                    " logical visits); uncapped max_layers=0 or max_layers>=" +
                                    std::to_string(ik2_total_logical_visits) + " required");
                }
            }
        }
        gguf_startup_lease_ = bundle_.source->mutable_file().acquire_mmap_lease();
        std::string nc_resolved_kv_fmt;
        if (bundle_.info.module_id == "nemochonk") {
            const auto kv_res = maya::policy::resolve_nemochonk_kv_format(
                opt.kv_type, opt.kv_k_type, opt.kv_v_type, opt.repeatable, 256ull, 256ull, 128ull, opt.n_ctx);
            if (!kv_res.ok) {
                throw q4::error(kv_res.error);
            }
            nc_resolved_kv_fmt = kv_res.format;
        }
        auto apply_expert_profile = [&](maya::e2e::gpu_model &m) {
            if (!opt.profile_path.empty()) {
                m.set_expert_profile(opt.profile_path, /*is_auto=*/false);
                return;
            }
            if (const char *env_prof = std::getenv("MAYA_Q4_EXPERT_PROFILE"); env_prof && env_prof[0] != '\0') {
                // Preserve explicit MAYA_Q4_EXPERT_PROFILE selection ahead of sidecar auto-discovery.
                return;
            }
            if (bundle_.info.module_id == "ds4") {
                const char *ds4_env = std::getenv("MAYA_DS4_EXPERT_PROFILE");
                const bool explicit_ds4_env = (ds4_env != nullptr && ds4_env[0] != '\0');
                const std::string ds4_prof =
                    maya::policy::find_ds4_expert_profile(opt.model_path, opt.profile_path);
                if (!ds4_prof.empty()) {
                    m.set_expert_profile(ds4_prof, /*is_auto=*/!explicit_ds4_env);
                }
                return;
            }
            if (bundle_.info.module_id == "nemochonk" && !opt.model_path.empty()) {
                if (const char *nc_prof = std::getenv("MAYA_NC_PROFILE"); nc_prof && nc_prof[0] != '\0') {
                    std::string nv(nc_prof);
                    for (char &ch : nv) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
                    if (nv == "0" || nv == "off" || nv == "none" || nv == "false") return;
                    m.set_expert_profile(nc_prof, /*is_auto=*/false);
                    return;
                }
                const std::string auto_prof = opt.model_path + ".nc_eprof";
                std::error_code ec;
#if defined(__cpp_char8_t)
                const std::filesystem::path ap(std::u8string(
                    reinterpret_cast<const char8_t *>(auto_prof.data()), auto_prof.size()));
#else
                const std::filesystem::path ap = std::filesystem::u8path(auto_prof);
#endif
                if (std::filesystem::is_regular_file(ap, ec) && !ec) {
                    m.set_expert_profile(auto_prof, /*is_auto=*/true);
                }
            }
        };
        const bool use_gpu = opt.backend_name != "cpu";
        if (use_gpu) {
            const q4::os::memory_info os_mi = q4::os::query_memory();
            const bool sycl_full_wsl_pin =
                (opt.backend_name == "sycl" && std::getenv("MAYA_SYCL_WSL_FULL_PIN") != nullptr);
            const uint64_t os_pin_cap = q4::os::pin_budget_for(os_mi, !sycl_full_wsl_pin).bytes;
#if defined(_WIN32)
            const bool win_hip_pageable = (opt.backend_name == "hip");
            const uint64_t shared_ram_limit = maya::policy::resolve_ram_expert_budget(
                win_hip_pageable ? q4::os::ram_tier_budget_for(os_mi, true).bytes : os_pin_cap,
                opt.has_ram_cap, opt.ram_cap_bytes, std::getenv("MAYA_Q4_RAM_PIN_CAP_MIB"), -1, UINT64_MAX);
            shared_ram_budget_ = std::make_shared<maya::exec::SharedRamBudget>(
                shared_ram_limit, win_hip_pageable ? std::max(os_pin_cap, shared_ram_limit) : os_pin_cap);
#else
            const uint64_t shared_ram_limit = maya::policy::resolve_ram_expert_budget(
                os_pin_cap, opt.has_ram_cap, opt.ram_cap_bytes, std::getenv("MAYA_Q4_RAM_PIN_CAP_MIB"),
                -1, UINT64_MAX);
            shared_ram_budget_ = std::make_shared<maya::exec::SharedRamBudget>(shared_ram_limit, os_pin_cap);
#endif
            if (!opt.gpu_ops) {
                throw q4::error("module " + bundle_.info.module_id + ": backend \"" + opt.backend_name +
                                "\" is not available");
            }
            if (!maya::e2e::gpu_backend_has_all_ext_ops(opt.gpu_ops)) {
                throw q4::error("module " + bundle_.info.module_id + " on backend \"" + opt.backend_name +
                                "\": GPU structural extension ops are not implemented for this backend yet "
                                "(use --backend cpu, cuda, or hip)");
            }
            const std::vector<int> devs =
                opt.devices.empty() ? std::vector<int>{opt.device_index} : opt.devices;
            // P0-03 / P0-06 / P0-09 / P1-08: decline multi-stage split cleanly for IK2 layouts that
            // run_ik2_stage or raw-bounds state codecs cannot execute faithfully (attention-residual
            // history / output_res_query, separate EXL3 output matrix ignored by run_ik2_stage,
            // DSpark XS2/GGUF drafter, or a looped core starting at layer 0 with no pre-core layers).
            bool ik2_has_attn_res       = false;
            bool ik2_has_exl3_output    = false;
            bool ik2_has_dspark_drafter = false;
            bool ik2_has_unsplit_loop   = false;
            if (bundle_.info.module_id == "ik2" && bundle_.binder &&
                bundle_.binder->find(0, 0x24001u /*ik2_tok_embd*/) != nullptr) {
                if (bundle_.binder->find(0, 0x24005u /*ik2_output_res_query*/) != nullptr) {
                    ik2_has_attn_res = true;
                } else {
                    for (uint32_t il = 0u; il < bundle_.info.n_layer; ++il) {
                        if (bundle_.binder->find(il, 0x24018u /*ik2_attn_res_query*/) != nullptr ||
                            bundle_.binder->find(il, 0x24019u /*ik2_ffn_res_query*/) != nullptr) {
                            ik2_has_attn_res = true;
                            break;
                        }
                    }
                }
                const auto &gf = bundle_.source->file();
                if (gf.tensor("output.trellis") != nullptr || gf.tensor("output.exl3") != nullptr) {
                    ik2_has_exl3_output = true;
                }
                if (ik2_has_loop && ik2_loop_start == 0u && opt.layer_counts.empty()) {
                    ik2_has_unsplit_loop = true;
                }
            }
            if (bundle_.info.module_id == "ik2" && devs.size() > 1u && !opt.mtp_path.empty()) {
                // P1-08: propagate probe errors cleanly (never swallow) and decline staged IK2
                // whenever a DSpark XS2/GGUF drafter is requested.
                const auto ds = maya::draft::probe_external_drafter(opt.mtp_path);
                if (ds.kind == maya::draft::ExternalDrafterKind::DSparkXs2 ||
                    ds.kind == maya::draft::ExternalDrafterKind::DSparkGguf) {
                    ik2_has_dspark_drafter = true;
                }
            }
            const bool decline_ik2_split =
                ik2_has_attn_res || ik2_has_exl3_output || ik2_has_dspark_drafter || ik2_has_unsplit_loop;
            try {
                if (devs.size() > 1u && !decline_ik2_split) {
                    q4::gpu_backend_options gopt{};
                    gopt.devices = devs;
                    gopt.repeatable = opt.repeatable;
                    shared_ops_ = q4::open_backend(opt.gpu_ops, gopt);
                    shared_ledger_ops_ = maya::e2e::make_ledger_dev_ops_proxy(*shared_ops_, 0);

                    // Measure per-device VRAM budgets BEFORE probe allocates fast scratch on GPU 0.
                    std::vector<DeviceBudget> budgets;
                    budgets.reserve(devs.size());
                    std::vector<int> local_dev_ids;
                    local_dev_ids.reserve(devs.size());
                    for (int d = 0; d < shared_ops_->n_devices(); ++d) {
                        const uint64_t res_d =
                            maya::policy::reserve_for_device(opt.vram_reserves, opt.vram_reserve, static_cast<size_t>(d));
                        const q4_dev_info di = shared_ops_->info(d);
                        const bool covers_ext = maya::policy::reserve_covers_external_for_gpu(
                            static_cast<size_t>(d), static_cast<size_t>(shared_ops_->n_devices()));
                        const uint64_t ext_used = maya::policy::compute_external_process_vram(di.mem_total, di.mem_free);
                        const uint64_t eff_res = maya::policy::effective_reserve_with_external(res_d, ext_used, covers_ext);
                        budgets.push_back(make_device_budget(di, eff_res));
                        local_dev_ids.push_back(d);
                    }

                    // Probe model layer geometry on device 0 (zero weight uploads until first step).
                    auto probe = std::make_unique<maya::e2e::gpu_model>(
                        bundle_.module, bundle_.instance.get(), *bundle_.source, *bundle_.binder,
                        bundle_.info.n_layer, bundle_.geom, *shared_ops_, 0, opt.repeatable);
                    if (!probe->supports_layer_split()) {
                        throw std::runtime_error("multi-GPU layer split is not enabled for module " +
                                                 bundle_.info.module_id + " yet (supported: ik2, nemochonk, hy4, glm53, ds4)");
                    }
                    // P0-01 / P1-06: resolve effective drafting mode BEFORE planning and pass
                    // effective_mtp to the geometry probe so head_bytes includes MTP layers and
                    // TP stays disabled whenever built-in OR external MTP will be attached.
                    const bool effective_mtp = opt.mtp || !opt.mtp_path.empty();
                    probe->set_mtp_enabled(effective_mtp);
                    bool dfly2_active       = opt.dfly2_active;
                    bool dfly2_own_lm_head  = opt.dfly2_own_lm_head;
                    bool mtp_is_dfly2       = false;
                    bool probe_attached_mtp = false;
                    if (!opt.mtp_path.empty() && bundle_.info.module_id == "hy4") {
                        try {
                            const auto ds = maya::draft::probe_external_drafter(opt.mtp_path);
                            if (ds.kind == maya::draft::ExternalDrafterKind::DFly2) {
                                dfly2_active      = true;
                                dfly2_own_lm_head = ds.has_own_lm_head;
                                mtp_is_dfly2      = true;
                            }
                        } catch (...) {
                        }
                        if (!mtp_is_dfly2) {
                            probe->attach_mtp(opt.mtp_path);
                            probe_attached_mtp = true;
                        }
                    }
                    if (dfly2_active) {
                        probe->set_dfly2_active(true, dfly2_own_lm_head);
                    }

                    LayerSplitInput split_in{};
                    split_in.n_layer = (opt.max_layers > 0 && opt.max_layers < probe->effective_n_layers())
                                           ? opt.max_layers
                                           : probe->effective_n_layers();
                    probe->layer_split_geometry(split_in.layer_bytes, split_in.embed_bytes, split_in.head_bytes,
                                                split_in.atomic_with_prev);
                    const uint64_t dflash2_extra =
                        (opt.dflash2 && bundle_.info.module_id == "glm53")
                            ? (opt.dflash2_bytes > 0ull ? opt.dflash2_bytes : (UINT64_C(768) << 20))
                            : 0ull;
                    split_in.head_bytes = (dflash2_extra > UINT64_MAX - split_in.head_bytes)
                                              ? UINT64_MAX
                                              : (split_in.head_bytes + dflash2_extra);
                    if (split_in.layer_bytes.size() > split_in.n_layer) {
                        split_in.layer_bytes.resize(split_in.n_layer);
                        split_in.atomic_with_prev.resize(split_in.n_layer);
                    }
                    // P0-09: keep any repeated IK2 loop core together with ALL trailing layers
                    // [ik2_loop_start, n_layer) on the final stage so gpu_model.cpp raw-bounds
                    // state codecs never omit second-pass visits owned by an earlier device.
                    if (ik2_has_loop && ik2_loop_end <= split_in.n_layer) {
                        if (split_in.atomic_with_prev.size() < split_in.n_layer) {
                            split_in.atomic_with_prev.resize(split_in.n_layer, 0u);
                        }
                        for (uint32_t il = ik2_loop_start + 1u; il < split_in.n_layer; ++il) {
                            split_in.atomic_with_prev[il] = 1u;
                        }
                    }
                    split_in.manual_counts        = opt.layer_counts;
                    split_in.max_layers           = opt.max_layers;
                    split_in.loop_count           = ik2_has_loop ? ik2_num_loops : 1u;
                    split_in.loop_core_start      = ik2_has_loop ? ik2_loop_start : 0u;
                    split_in.loop_core_end        = ik2_has_loop ? ik2_loop_end : 0u;
                    split_in.total_logical_visits = ik2_has_loop ? ik2_total_logical_visits : split_in.n_layer;

                    const auto tp_geom = probe->tp_geometry();
                    uint32_t eff_n_ff = read_opt_u32(*bundle_.source, "expert_feed_forward_length");
                    if (eff_n_ff == 0u) eff_n_ff = read_opt_u32(*bundle_.source, "feed_forward_length");
                    if (eff_n_ff == 0u && bundle_.geom.ff_exp > 0) {
                        eff_n_ff = static_cast<uint32_t>(bundle_.geom.ff_exp);
                    }
                    if (eff_n_ff == 0u && bundle_.geom.n_ff_shexp > 0) {
                        eff_n_ff = static_cast<uint32_t>(bundle_.geom.n_ff_shexp);
                    }
                    TopologyInput topo_in{};
                    topo_in.layer_in                = split_in;
                    topo_in.module_id               = tp_geom.module_id;
                    topo_in.architecture            = tp_geom.architecture;
                    topo_in.n_head                  = tp_geom.n_head;
                    topo_in.n_kv_head               = tp_geom.n_kv_head;
                    topo_in.n_expert                = tp_geom.n_expert;
                    topo_in.n_vocab                 = tp_geom.n_vocab;
                    topo_in.n_ff                    = eff_n_ff;
                    topo_in.expert_bytes_per_layer  = tp_geom.expert_bytes_per_layer;
                    // Add dflash2_extra consistently to BOTH split_in.head_bytes and dense_bytes_total
                    // so multi_gpu_plan.cpp computes trunk_dense = dense_bytes_total - (embed + head)
                    // == repl_b without double-charging embed + head when repl_b < dflash2_extra.
                    topo_in.dense_bytes_total       = (dflash2_extra > UINT64_MAX - tp_geom.dense_bytes_total)
                                                          ? UINT64_MAX
                                                          : (tp_geom.dense_bytes_total + dflash2_extra);
                    topo_in.has_shared_experts      = tp_geom.has_shared_experts;
                    topo_in.allow_head_tp           = opt.head_tp;
                    topo_in.dfly2_active            = dfly2_active;
                    topo_in.dfly2_own_lm_head       = dfly2_own_lm_head;
                    topo_in.preferred_mode          = opt.multi_gpu_mode;
                    topo_in.ds4_rhelper_tp_override = -1;
                    topo_in.repeatable              = opt.repeatable;
                    topo_in.active_worker_ranks     = local_dev_ids;
                    // P0-04: gate run_stage_head (lead head) and run_stage_prefill_slice (>=64 tok
                    // ping-pong) separately so IK2 / generic stages never invoke unsupported paths.
                    const bool can_stage_head =
                        probe->supports_lm_head_on_lead() && (bundle_.info.module_id != "ik2");
                    supports_stage_prefill_slice_ =
                        probe->supports_lm_head_on_lead() && (bundle_.info.module_id != "ik2");
                    topo_in.allow_lm_head_on_lead = !effective_mtp && can_stage_head;
                    topo_in.ik2_has_attn_res      = ik2_has_attn_res;
                    if (bundle_.info.module_id == "ds4" && !opt.mtp_path.empty()) {
                        const auto ds = maya::draft::probe_external_drafter(opt.mtp_path);
                        if (ds.kind == maya::draft::ExternalDrafterKind::DSparkXs2 ||
                            ds.kind == maya::draft::ExternalDrafterKind::DSparkGguf) {
                            topo_in.head_extra_bytes = ds.weight_bytes;
                        }
                    }
                    // Pre-allocation TP eligibility predicate (R1): vetoes ineligible TP degrees
                    // before any communicator or TP stage resources are allocated.
                    // P0-01: keep !effective_mtp veto for NemoChonk TP (covering both opt.mtp and
                    // external mtp_path) until rank-0 draft state matches single-device execution.
                    // P1-01/P1-02: only approve live intra-layer TP executors (do not bypass
                    // glm53_tp_can_shard geometry checks for unimplemented EP8, and report honest
                    // pipeline degree for IK2 until an intra-layer IK2 TP executor exists).
                    topo_in.tp_can_shard = [&](uint32_t w) -> bool {
                        if (w < 2u || w > 8u) return false;
                        if (bundle_.info.module_id == "hy4") return probe->hy4_tp_can_shard(w);
                        if (bundle_.info.module_id == "nemochonk") return !effective_mtp && probe->nc_tp_can_shard(w);
                        if (bundle_.info.module_id == "glm53") return probe->glm53_tp_can_shard(w);
                        if (bundle_.info.module_id == "ds4") return probe->ds4_tp_can_shard(w);
                        return false;
                    };

                    const MultiGpuPlan mg_plan = plan_multi_gpu_topology(budgets, topo_in);
                    // P1-01: fail-closed guard refusing asymmetric weighted TP on unsupported plug-in routes.
                    if (mg_plan.asymmetric_tp && !supports_weighted_asymmetric_tp(bundle_.info.module_id)) {
                        throw std::runtime_error(
                            "multi-gpu: asymmetric weighted TP is disabled for plug-in route " +
                            bundle_.info.module_id);
                    }
                    const LeadHelperPlan &lh_plan = mg_plan.lead_helper;
                    const LayerSplitPlan &plan = mg_plan.layer_plan;
                    lm_head_on_lead_ = can_stage_head && !effective_mtp &&
                                       (mg_plan.topology == MultiGpuTopology::LeadHelper) &&
                                       lh_plan.active && lh_plan.lm_head_on_lead && !mg_plan.hy4_expert_helper;

                    std::vector<int> tp_workers = mg_plan.tp_worker_ranks;
                    int tp_head_helper          = mg_plan.tp_head_helper_rank;
                    if (mg_plan.topology == MultiGpuTopology::TensorParallel && tp_workers.empty()) {
                        tp_workers     = local_dev_ids;
                        tp_head_helper = -1;
                    }
                    const std::vector<int> &hy4_tp_workers = tp_workers;
                    const int hy4_head_helper              = tp_head_helper;
                    const bool want_hy4_tp =
                        (mg_plan.topology == MultiGpuTopology::TensorParallel) &&
                        (bundle_.info.module_id == "hy4") &&
                        hy4_tp_workers.size() >= 2u &&
                        probe->hy4_tp_can_shard(static_cast<uint32_t>(hy4_tp_workers.size()));
                    // P0-01: enforce !effective_mtp veto on nc-tp cleanly.
                    const bool want_nc_tp =
                        (mg_plan.topology == MultiGpuTopology::TensorParallel) &&
                        (bundle_.info.module_id == "nemochonk") &&
                        !effective_mtp &&
                        tp_workers.size() >= 2u &&
                        probe->nc_tp_can_shard(static_cast<uint32_t>(tp_workers.size()));
                    const bool want_glm53_tp =
                        (mg_plan.topology == MultiGpuTopology::TensorParallel) &&
                        (bundle_.info.module_id == "glm53") &&
                        tp_workers.size() >= 2u &&
                        probe->glm53_tp_can_shard(static_cast<uint32_t>(tp_workers.size()));

                    uint32_t ds4_max_tp = 1u;
                    bool ds4_groups_ok  = (bundle_.info.module_id == "ds4" && !mg_plan.tp_stage_groups.empty());
                    if (ds4_groups_ok) {
                        bool any_tp = false;
                        for (const auto &g : mg_plan.tp_stage_groups) {
                            const uint32_t w = static_cast<uint32_t>(g.ranks.size());
                            if (w >= 2u) {
                                any_tp = true;
                                if (!probe->ds4_tp_can_shard(w)) {
                                    ds4_groups_ok = false;
                                    break;
                                }
                                if (w > ds4_max_tp) ds4_max_tp = w;
                            }
                        }
                        if (!any_tp) ds4_groups_ok = false;
                    }
                    const bool want_ds4_tp_groups = ds4_groups_ok;
                    // P1-03: honor planner's head_tp_enabled decision (never force head_tp on mixed/heterogeneous nc-tp).
                    const bool nc_use_head_tp =
                        want_nc_tp && !effective_mtp && opt.head_tp && mg_plan.head_tp_enabled && (tp_head_helper < 0);

                    // Wire live TpA2aCommunicator (via MultiGpuAllReduce) & TpGraphCoordinator
                    // through shared_ledger_ops_ ONLY when a live intra-layer TP execution path is active
                    // (R1: zero orphan communicators; R3: communicator VRAM tracked & retired in ledger).
                    std::string ar_transport = "none";
                    const size_t tp_ar_chunk = static_cast<size_t>(
                        std::clamp<int64_t>(opt.prefill_chunk > 0 ? opt.prefill_chunk : 512, 512, 4096));
                    if (want_hy4_tp) {
                        const TpAllReduceTransport req_tr = parse_tp_allreduce_transport(opt.tp_allreduce_mode);
                        const size_t ar_max_floats = std::max<size_t>(
                            static_cast<size_t>(std::max<uint32_t>(1u, tp_geom.n_embd)) * tp_ar_chunk, 65536u);
                        tp_comm_ = std::make_unique<MultiGpuAllReduce>(
                            *shared_ledger_ops_, hy4_tp_workers, /*root_rank=*/0, opt.repeatable, ar_max_floats, req_tr);
                        tp_graph_coord_ = std::make_unique<TpGraphCoordinator>(
                            *shared_ledger_ops_, hy4_tp_workers, tp_comm_.get(), !opt.repeatable);
                        ar_transport = tp_allreduce_transport_name(tp_comm_->effective_transport());
                    } else if (want_nc_tp) {
                        const TpAllReduceTransport req_tr = parse_tp_allreduce_transport(opt.tp_allreduce_mode);
                        const size_t ar_max_floats = std::max<size_t>(
                            static_cast<size_t>(std::max<uint32_t>(1u, tp_geom.n_embd)) * tp_ar_chunk, 65536u);
                        tp_comm_ = std::make_unique<MultiGpuAllReduce>(
                            *shared_ledger_ops_, tp_workers, /*root_rank=*/0, opt.repeatable, ar_max_floats, req_tr);
                        tp_graph_coord_ = std::make_unique<TpGraphCoordinator>(
                            *shared_ledger_ops_, tp_workers, tp_comm_.get(), !opt.repeatable);
                        ar_transport = tp_allreduce_transport_name(tp_comm_->effective_transport());
                    } else if (want_glm53_tp) {
                        const TpAllReduceTransport req_tr = parse_tp_allreduce_transport(opt.tp_allreduce_mode);
                        const size_t ar_max_floats = std::max<size_t>(
                            static_cast<size_t>(std::max<uint32_t>(1u, tp_geom.n_embd)) * 64u, 65536u);
                        tp_comm_ = std::make_unique<MultiGpuAllReduce>(
                            *shared_ledger_ops_, tp_workers, /*root_rank=*/0, opt.repeatable, ar_max_floats, req_tr);
                        tp_graph_coord_ = std::make_unique<TpGraphCoordinator>(
                            *shared_ledger_ops_, tp_workers, tp_comm_.get(), !opt.repeatable);
                        ar_transport = tp_allreduce_transport_name(tp_comm_->effective_transport());
                    } else if (want_ds4_tp_groups) {
                        const TpAllReduceTransport req_tr = parse_tp_allreduce_transport(opt.tp_allreduce_mode);
                        size_t ds4_ar_chunk = tp_ar_chunk;
                        if (probe && probe->ds4_has_exl3_experts()) {
                            uint64_t min_grp_vram = UINT64_MAX;
                            for (const auto &g : mg_plan.tp_stage_groups) {
                                for (int r_dev : g.ranks) {
                                    const q4_dev_info di = shared_ops_->info(r_dev);
                                    if (di.mem_total > 0u && di.mem_total < min_grp_vram) {
                                        min_grp_vram = di.mem_total;
                                    }
                                }
                            }
                            if (min_grp_vram != UINT64_MAX) {
                                ds4_ar_chunk = static_cast<size_t>(maya::policy::resolve_ds4_exl3_scratch_chunk(
                                    static_cast<uint32_t>(ds4_ar_chunk), min_grp_vram, ds4_max_tp,
                                    std::getenv("MAYA_DS4_EXL3_MAX_SCRATCH_CHUNK")));
                            }
                        }
                        const size_t ar_max_floats = std::max<size_t>(
                            static_cast<size_t>(std::max<uint32_t>(1u, tp_geom.n_embd)) * ds4_ar_chunk, 65536u);
                        for (const auto &g : mg_plan.tp_stage_groups) {
                            if (g.ranks.size() >= 2u) {
                                auto c = std::make_unique<MultiGpuAllReduce>(
                                    *shared_ledger_ops_, g.ranks, /*root_rank=*/0, opt.repeatable, ar_max_floats, req_tr);
                                ar_transport = tp_allreduce_transport_name(c->effective_transport());
                                ds4_tp_comms_.push_back(std::move(c));
                            }
                        }
                    }

                    const bool has_ds4_helper_tp =
                        (mg_plan.topology == MultiGpuTopology::LeadHelper &&
                         bundle_.info.module_id == "ds4" && lh_plan.ds4_rhelper_tp.tp_degree >= 2u);
                    // P1-01 / P1-03: align reported summary and telemetry strictly with actual executed
                    // stages, workers, and head owner (never claim a head helper unless one is instantiated).
                    MultiGpuPlan exec_plan = mg_plan;
                    if (!want_hy4_tp) {
                        exec_plan.tp_head_helper_rank = -1;
                        if (exec_plan.head_tp_status == "off(helper)") {
                            exec_plan.head_tp_status =
                                mg_plan.is_homogeneous ? "off(disabled)" : "off(heterogeneous)";
                        }
                    }
                    const bool live_ar =
                        want_hy4_tp || want_nc_tp || want_glm53_tp || want_ds4_tp_groups || has_ds4_helper_tp;
                    if (!live_ar) {
                        exec_plan.head_tp_enabled     = false;
                        exec_plan.use_expert_parallel = false;
                        exec_plan.ep_degree           = 0u;
                        exec_plan.asymmetric_tp       = false;
                        if (exec_plan.head_tp_status.rfind("on(", 0) == 0) {
                            exec_plan.head_tp_status = "off(pipeline)";
                        }
                        if (exec_plan.topology == MultiGpuTopology::TensorParallel) {
                            exec_plan.topology = MultiGpuTopology::Pipeline;
                            exec_plan.summary  = "pipeline(" + exec_plan.layer_plan.summary + ")";
                        } else if (exec_plan.topology == MultiGpuTopology::LeadHelper) {
                            exec_plan.summary = exec_plan.lead_helper.summary.empty()
                                                    ? ("lead-helper(" + exec_plan.layer_plan.summary + ")")
                                                    : exec_plan.lead_helper.summary;
                        }
                    } else if (want_nc_tp) {
                        exec_plan.head_tp_enabled = nc_use_head_tp;
                        if (!nc_use_head_tp && exec_plan.head_tp_status.rfind("off(", 0) != 0) {
                            exec_plan.head_tp_status = "off(disabled)";
                        }
                    } else if (want_glm53_tp || want_hy4_tp || want_ds4_tp_groups) {
                        exec_plan.head_tp_enabled = false;
                        if (exec_plan.head_tp_status.rfind("on(", 0) == 0) {
                            exec_plan.head_tp_status = "off(disabled)";
                        }
                    }
                    std::vector<int> summary_devs = devs;
                    if ((want_nc_tp || want_glm53_tp) && tp_workers.size() < devs.size()) {
                        summary_devs.clear();
                        summary_devs.reserve(tp_workers.size());
                        for (int wr : tp_workers) {
                            summary_devs.push_back(
                                (wr >= 0 && static_cast<size_t>(wr) < devs.size()) ? devs[static_cast<size_t>(wr)] : wr);
                        }
                    }
                    split_summary_                     = format_tp_split_summary(exec_plan, summary_devs, ar_transport);
                    bundle_.info.tp_degree             = (want_hy4_tp || want_nc_tp || want_glm53_tp)
                                                             ? static_cast<uint32_t>(tp_workers.size())
                                                             : (want_ds4_tp_groups
                                                                    ? ds4_max_tp
                                                                    : (has_ds4_helper_tp
                                                                           ? lh_plan.ds4_rhelper_tp.tp_degree
                                                                           : 1u));
                    bundle_.info.ep_degree             = live_ar ? mg_plan.ep_degree : 0u;
                    bundle_.info.tp_vetoed             = mg_plan.tp_vetoed;
                    bundle_.info.asymmetric_tp         = false;
                    // Truthful execution telemetry: stages_ executes pipeline layer-split unless
                    // live intra-layer TP all-reduce is active.
                    bundle_.info.tp_live_allreduce     = live_ar;
                    bundle_.info.execution_mode        = want_hy4_tp
                                                             ? (hy4_head_helper >= 0 ? "hy4-tp-head-helper" : "hy4-tp")
                                                             : (want_nc_tp
                                                                    ? "nc-tp"
                                                                    : (want_glm53_tp
                                                                           ? "glm53-tp"
                                                                           : (want_ds4_tp_groups
                                                                           ? (mg_plan.tp_stage_groups.size() > 1u
                                                                                  ? "ds4-multigroup-tp"
                                                                                  : "ds4-tp")
                                                                           : (has_ds4_helper_tp
                                                                                  ? "lead-helper-tp"
                                                                                  : (mg_plan.hy4_expert_helper
                                                                                         ? "hy4-expert-helper"
                                                                                         : (mg_plan.topology == MultiGpuTopology::LeadHelper
                                                                                                ? "lead-helper-pipeline"
                                                                                                : "pipeline-layer-split"))))));
                    bundle_.info.tp_transport          = ar_transport;
                    bundle_.info.head_tp               = want_nc_tp ? nc_use_head_tp : false;
                    bundle_.info.head_tp_dfly2_guard   = mg_plan.head_tp_guarded_by_dfly2;
                    bundle_.info.shared_experts_replicated =
                        live_ar && mg_plan.replicate_shared_experts &&
                        (mg_plan.topology == MultiGpuTopology::TensorParallel);
                    bundle_.info.split_summary         = split_summary_;
                    chunk_sync_.reset_run_bounded();

                    auto apply_common_stage_opts = [&](maya::e2e::gpu_model &st, int dev_i) {
                        if (opt.max_layers > 0) st.set_max_layers(opt.max_layers);
                        if (opt.n_ctx > 0) {
                            st.set_planned_max_context(static_cast<uint32_t>(
                                std::min<int64_t>(opt.n_ctx, static_cast<int64_t>(UINT32_MAX))));
                        }
                        if (opt.prefill_chunk > 0) {
                            st.set_planned_prefill_chunk(static_cast<uint32_t>(
                                std::min<int64_t>(opt.prefill_chunk, static_cast<int64_t>(UINT32_MAX))));
                        }
                        const uint64_t stage_res = maya::policy::reserve_for_device(
                            opt.vram_reserves, opt.vram_reserve, static_cast<size_t>(dev_i));
                        st.set_vram_reserve(stage_res);
                        if (shared_ram_budget_) st.set_shared_ram_budget(shared_ram_budget_);
                        if (opt.has_ram_cap) st.set_ram_budget_cap(opt.ram_cap_bytes);
                        const std::string &eff_kv = !nc_resolved_kv_fmt.empty() ? nc_resolved_kv_fmt : opt.kv_type;
                        if (!eff_kv.empty()) {
                            st.set_kv_format(maya::kv::GpuStore::parse_format(eff_kv, opt.repeatable),
                                             !opt.kv_is_default);
                        }
                        if (opt.kv_resident > 0u) st.set_kv_resident(opt.kv_resident);
                        if (!opt.kv_cold_dir.empty()) {
                            st.set_kv_cold_spill_dir(opt.kv_cold_dir, opt.kv_warm_cache_bytes);
                        }
                        if (opt.indexer_quant) st.set_indexer_quant(true);
                        if (opt.engram_ram) st.set_engram_ram(true);
                        if (opt.prefix_sharing) {
                            maya::kv::PrefixBlockPoolConfig pcfg{};
                            pcfg.block_tokens          = opt.prefix_block_tokens ? opt.prefix_block_tokens : 16u;
                            pcfg.warm_bytes_cap        = opt.prefix_warm_bytes;
                            pcfg.cold_spill_dir        = !opt.prefix_cold_dir.empty() ? opt.prefix_cold_dir : opt.kv_cold_dir;
                            pcfg.cold_warm_cache_bytes = opt.kv_warm_cache_bytes;
                            st.set_prefix_pool_config(pcfg);
                            st.set_prefix_sharing(true, pcfg.block_tokens);
                        }
                        apply_expert_profile(st);
                        if (opt.n_threads > 0) st.set_cpu_ram_lane(true, opt.n_threads);
                        if (!opt.dspark_vram_policy.empty()) st.set_dspark_vram_policy(opt.dspark_vram_policy);
                        if (opt.mtp_draft_vocab > 0u) st.set_mtp_draft_vocab(opt.mtp_draft_vocab);
                        st.set_mtp_enabled(opt.mtp);
                    };

                    if (want_nc_tp) {
                        nc_tp_active_ = true;
                        const size_t tp_n = tp_workers.size();
                        const uint32_t V_tot = bundle_.info.n_vocab;
                        std::vector<int> tp_phys_devs;
                        tp_phys_devs.reserve(tp_n);
                        for (int d : tp_workers) {
                            tp_phys_devs.push_back((d >= 0 && static_cast<size_t>(d) < devs.size()) ? devs[static_cast<size_t>(d)] : d);
                        }
                        stages_.reserve(tp_n);
                        stage_devs_.reserve(tp_n);
                        stage_begins_.reserve(tp_n);
                        stage_ends_.reserve(tp_n);
                        for (size_t r = 0; r < tp_n; ++r) {
                            const int dev_i = tp_workers[r];
                            std::unique_ptr<maya::e2e::gpu_model> st;
                            if (dev_i == 0 && probe) {
                                st = std::move(probe);
                            } else {
                                st = std::make_unique<maya::e2e::gpu_model>(
                                    bundle_.module, bundle_.instance.get(), *bundle_.source, *bundle_.binder,
                                    bundle_.info.n_layer, bundle_.geom, *shared_ops_, dev_i, opt.repeatable);
                            }
                            apply_common_stage_opts(*st, dev_i);
                            const bool is_head = nc_use_head_tp || (r == 0u);
                            // P0-01: never attach MTP on live nc-tp (vetoed before planning whenever effective_mtp).
                            maya::e2e::gpu_model::tp_rank_config rcfg{};
                            rcfg.tp_degree                = static_cast<uint32_t>(tp_n);
                            rcfg.tp_rank                  = static_cast<uint32_t>(r);
                            rcfg.tp_devices               = tp_phys_devs;
                            rcfg.homogeneous              = true;
                            rcfg.replicate_shared_experts = true;
                            rcfg.head_tp                  = nc_use_head_tp;
                            if (nc_use_head_tp) {
                                const uint32_t vbase = V_tot / static_cast<uint32_t>(tp_n);
                                const uint32_t vrem  = V_tot % static_cast<uint32_t>(tp_n);
                                const uint32_t vcnt  = vbase + (r < vrem ? 1u : 0u);
                                const uint32_t voff  = static_cast<uint32_t>(r) * vbase + std::min<uint32_t>(static_cast<uint32_t>(r), vrem);
                                rcfg.vocab_begin     = voff;
                                rcfg.vocab_end       = voff + vcnt;
                            } else {
                                rcfg.vocab_begin = 0u;
                                rcfg.vocab_end   = V_tot;
                            }
                            rcfg.transport                = ar_transport;
                            rcfg.split_summary            = split_summary_;
                            st->configure_tp(rcfg);
                            st->set_stage_roles(0u, bundle_.info.n_layer, /*is_first=*/true, /*is_last=*/is_head,
                                                /*holds_head=*/is_head);
                            stages_.push_back(std::move(st));
                            stage_devs_.push_back(dev_i);
                            stage_begins_.push_back(0u);
                            stage_ends_.push_back(bundle_.info.n_layer);
                        }
                    } else if (want_glm53_tp) {
                        glm53_tp_active_       = true;
                        const size_t tp_n      = tp_workers.size();
                        const uint32_t n_trunk = probe->glm53_n_trunk();
                        std::vector<int> tp_phys_devs;
                        tp_phys_devs.reserve(tp_n);
                        for (int d : tp_workers) {
                            tp_phys_devs.push_back((d >= 0 && static_cast<size_t>(d) < devs.size()) ? devs[static_cast<size_t>(d)] : d);
                        }
                        stages_.reserve(tp_n);
                        stage_devs_.reserve(tp_n);
                        stage_begins_.reserve(tp_n);
                        stage_ends_.reserve(tp_n);
                        for (size_t r = 0; r < tp_n; ++r) {
                            const int dev_i = tp_workers[r];
                            std::unique_ptr<maya::e2e::gpu_model> st;
                            if (dev_i == 0 && probe) {
                                st = std::move(probe);
                            } else {
                                st = std::make_unique<maya::e2e::gpu_model>(
                                    bundle_.module, bundle_.instance.get(), *bundle_.source, *bundle_.binder,
                                    bundle_.info.n_layer, bundle_.geom, *shared_ops_, dev_i, opt.repeatable);
                            }
                            apply_common_stage_opts(*st, dev_i);
                            const bool is_head = (r == 0u);
                            if (is_head && !opt.mtp_path.empty()) {
                                st->attach_mtp(opt.mtp_path);
                            }
                            maya::e2e::gpu_model::tp_rank_config rcfg{};
                            rcfg.tp_degree                = static_cast<uint32_t>(tp_n);
                            rcfg.tp_rank                  = static_cast<uint32_t>(r);
                            rcfg.tp_devices               = tp_phys_devs;
                            rcfg.homogeneous              = true;
                            rcfg.replicate_shared_experts = true;
                            rcfg.head_tp                  = false;
                            rcfg.dflash2_bias             = opt.dflash2;
                            rcfg.transport                = ar_transport;
                            rcfg.split_summary            = split_summary_;
                            st->configure_tp(rcfg);
                            st->set_stage_roles(0u, n_trunk, /*is_first=*/true, /*is_last=*/is_head,
                                                /*holds_head=*/is_head);
                            stages_.push_back(std::move(st));
                            stage_devs_.push_back(dev_i);
                            stage_begins_.push_back(0u);
                            stage_ends_.push_back(n_trunk);
                        }
                    } else if (want_hy4_tp) {
                        hy4_tp_active_     = true;
                        hy4_tp_count_      = hy4_tp_workers.size();
                        hy4_tp_has_helper_ = (hy4_head_helper >= 0);
                        const uint32_t n_trunk = probe->hy4_n_trunk();
                        std::vector<int> tp_phys_devs;
                        tp_phys_devs.reserve(hy4_tp_count_);
                        for (int d : hy4_tp_workers) {
                            tp_phys_devs.push_back((d >= 0 && static_cast<size_t>(d) < devs.size()) ? devs[static_cast<size_t>(d)] : d);
                        }
                        const size_t total_stages = hy4_tp_count_ + (hy4_tp_has_helper_ ? 1u : 0u);
                        stages_.reserve(total_stages);
                        stage_devs_.reserve(total_stages);
                        stage_begins_.reserve(total_stages);
                        stage_ends_.reserve(total_stages);
                        for (size_t r = 0; r < hy4_tp_count_; ++r) {
                            const int dev_i = hy4_tp_workers[r];
                            const bool reused_probe = (dev_i == 0 && probe != nullptr);
                            std::unique_ptr<maya::e2e::gpu_model> st;
                            if (reused_probe) {
                                st = std::move(probe);
                            } else {
                                st = std::make_unique<maya::e2e::gpu_model>(
                                    bundle_.module, bundle_.instance.get(), *bundle_.source, *bundle_.binder,
                                    bundle_.info.n_layer, bundle_.geom, *shared_ops_, dev_i, opt.repeatable);
                            }
                            apply_common_stage_opts(*st, dev_i);
                            const bool holds_head = (!hy4_tp_has_helper_ && r == 0u);
                            if (holds_head && !opt.mtp_path.empty()) {
                                if (mtp_is_dfly2) {
                                    st->attach_dfly2(opt.mtp_path);
                                } else if (reused_probe && probe_attached_mtp) {
                                    st->set_mtp_enabled(true);
                                } else {
                                    st->attach_mtp(opt.mtp_path);
                                }
                            }
                            if (dfly2_active) st->set_dfly2_active(true, dfly2_own_lm_head);
                            maya::e2e::gpu_model::tp_rank_config rcfg{};
                            rcfg.tp_degree                = static_cast<uint32_t>(hy4_tp_count_);
                            rcfg.tp_rank                  = static_cast<uint32_t>(r);
                            rcfg.tp_devices               = tp_phys_devs;
                            rcfg.homogeneous              = true;
                            rcfg.replicate_shared_experts = true;
                            rcfg.head_tp                  = false;
                            rcfg.head_tp_dfly2_guard      = mg_plan.head_tp_guarded_by_dfly2;
                            rcfg.transport                = ar_transport;
                            rcfg.split_summary            = split_summary_;
                            st->configure_tp(rcfg);
                            st->set_stage_roles(0u, n_trunk, /*is_first=*/true, /*is_last=*/holds_head,
                                                /*holds_head=*/holds_head);
                            stages_.push_back(std::move(st));
                            stage_devs_.push_back(dev_i);
                            stage_begins_.push_back(0u);
                            stage_ends_.push_back(n_trunk);
                        }
                        if (hy4_tp_has_helper_) {
                            const bool reused_probe = (hy4_head_helper == 0 && probe != nullptr);
                            std::unique_ptr<maya::e2e::gpu_model> hst;
                            if (reused_probe) {
                                hst = std::move(probe);
                            } else {
                                hst = std::make_unique<maya::e2e::gpu_model>(
                                    bundle_.module, bundle_.instance.get(), *bundle_.source, *bundle_.binder,
                                    bundle_.info.n_layer, bundle_.geom, *shared_ops_, hy4_head_helper, opt.repeatable);
                            }
                            apply_common_stage_opts(*hst, hy4_head_helper);
                            if (!opt.mtp_path.empty()) {
                                if (mtp_is_dfly2) {
                                    hst->attach_dfly2(opt.mtp_path);
                                } else if (reused_probe && probe_attached_mtp) {
                                    hst->set_mtp_enabled(true);
                                } else {
                                    hst->attach_mtp(opt.mtp_path);
                                }
                            }
                            if (dfly2_active) hst->set_dfly2_active(true, dfly2_own_lm_head);
                            hst->set_split_summary(split_summary_);
                            hst->set_stage_roles(n_trunk, n_trunk, /*is_first=*/false, /*is_last=*/true,
                                                 /*holds_head=*/true);
                            stages_.push_back(std::move(hst));
                            stage_devs_.push_back(hy4_head_helper);
                            stage_begins_.push_back(n_trunk);
                            stage_ends_.push_back(n_trunk);
                        }
                    } else if (want_ds4_tp_groups) {
                        ds4_tp_active_ = true;
                        ds4_tp_groups_.clear();
                        size_t comm_cursor = 0u;
                        for (size_t gi = 0; gi < mg_plan.tp_stage_groups.size(); ++gi) {
                            const auto &g = mg_plan.tp_stage_groups[gi];
                            ds4_tp_group_rec rec{};
                            rec.flat_begin  = stages_.size();
                            rec.rank_count  = g.ranks.size();
                            rec.layer_begin = g.layer_begin;
                            rec.layer_end   = g.layer_end;
                            rec.holds_head  = g.holds_head;
                            rec.comm_idx    = (g.ranks.size() >= 2u) ? static_cast<int>(comm_cursor++) : -1;

                            std::vector<int> grp_phys_devs;
                            grp_phys_devs.reserve(g.ranks.size());
                            for (int d : g.ranks) {
                                grp_phys_devs.push_back((d >= 0 && static_cast<size_t>(d) < devs.size())
                                                            ? devs[static_cast<size_t>(d)]
                                                            : d);
                            }
                            const bool is_first_grp = (gi == 0u);
                            const bool is_last_grp  = (gi + 1u == mg_plan.tp_stage_groups.size());
                            for (size_t r = 0; r < g.ranks.size(); ++r) {
                                const int dev_i = g.ranks[r];
                                std::unique_ptr<maya::e2e::gpu_model> st;
                                if (dev_i == 0 && probe) {
                                    st = std::move(probe);
                                } else {
                                    st = std::make_unique<maya::e2e::gpu_model>(
                                        bundle_.module, bundle_.instance.get(), *bundle_.source, *bundle_.binder,
                                        bundle_.info.n_layer, bundle_.geom, *shared_ops_, dev_i, opt.repeatable);
                                }
                                apply_common_stage_opts(*st, dev_i);
                                const bool holds_head = (g.holds_head && r == 0u);
                                if (holds_head) ds4_head_stage_flat_idx_ = stages_.size();
                                if (g.ranks.size() >= 2u) {
                                    maya::e2e::gpu_model::tp_rank_config rcfg{};
                                    rcfg.tp_degree                = static_cast<uint32_t>(g.ranks.size());
                                    rcfg.tp_rank                  = static_cast<uint32_t>(r);
                                    rcfg.tp_devices               = grp_phys_devs;
                                    rcfg.homogeneous              = true;
                                    rcfg.replicate_shared_experts = true;
                                    rcfg.head_tp                  = false;
                                    rcfg.transport                = ar_transport;
                                    rcfg.split_summary            = split_summary_;
                                    st->configure_tp(rcfg);
                                    st->set_ds4_tp_comm_preallocated(true);
                                } else {
                                    st->set_split_summary(split_summary_);
                                }
                                st->set_stage_roles(g.layer_begin, g.layer_end, is_first_grp, is_last_grp, holds_head);
                                if (holds_head && !opt.mtp_path.empty()) {
                                    const auto dsum = maya::draft::probe_external_drafter(opt.mtp_path);
                                    if (dsum.kind == maya::draft::ExternalDrafterKind::DSparkXs2 ||
                                        dsum.kind == maya::draft::ExternalDrafterKind::DSparkGguf) {
                                        st->set_mtp_enabled(opt.mtp);
                                        st->attach_dspark(opt.mtp_path);
                                    }
                                }
                                stages_.push_back(std::move(st));
                                stage_devs_.push_back(dev_i);
                                stage_begins_.push_back(g.layer_begin);
                                stage_ends_.push_back(g.layer_end);
                            }
                            ds4_tp_groups_.push_back(rec);
                        }
                    } else {
                    std::vector<size_t> active_shards;
                    for (size_t s = 0; s < plan.tp.shards.size(); ++s) {
                        if (plan.tp.shards[s].count() > 0) active_shards.push_back(s);
                    }
                    if (active_shards.empty()) throw std::runtime_error("multi-gpu: empty layer split");

                    // P1-14: map every active shard back to its explicit provider device ordinal via
                    // plan.stage_ranks (falling back to lh_plan.stage_order) for ALL models so
                    // worker-only splits never misplace worker stages onto an excluded helper GPU.
                    std::vector<int> active_dev_ordinals;
                    std::vector<int> active_phys_devs;
                    active_dev_ordinals.reserve(active_shards.size());
                    active_phys_devs.reserve(active_shards.size());
                    for (size_t s : active_shards) {
                        const int dev_i = (s < plan.stage_ranks.size())
                                              ? plan.stage_ranks[s]
                                              : ((s < lh_plan.stage_order.size()) ? lh_plan.stage_order[s]
                                                                                  : static_cast<int>(s));
                        active_dev_ordinals.push_back(dev_i);
                        const int pdev = (dev_i >= 0 && static_cast<size_t>(dev_i) < devs.size())
                                             ? devs[static_cast<size_t>(dev_i)]
                                             : dev_i;
                        active_phys_devs.push_back(pdev);
                    }
                    if (active_phys_devs != summary_devs) {
                        split_summary_             = format_tp_split_summary(exec_plan, active_phys_devs, ar_transport);
                        bundle_.info.split_summary = split_summary_;
                    }

                    // Single stage factory used by BOTH normal construction and veto predecessor restoration.
                    // Explicitly tracks whether the returned model reused `probe` (and thus already has MTP attached)
                    // so a freshly constructed restored head on dev 0 ALWAYS receives opt.mtp_path attachment.
                    auto make_pipeline_stage = [&](int dev_i, uint32_t layer_begin, uint32_t layer_end,
                                                   bool is_first_stage, bool is_last_stage, bool holds_head,
                                                   const std::string &stage_split_summary, bool allow_probe_reuse,
                                                   const MultiGpuPlan *tp_plan_ptr, size_t tp_shard_idx) {
                        std::unique_ptr<maya::e2e::gpu_model> st;
                        bool reused_probe = false;
                        if (allow_probe_reuse && dev_i == 0 && probe && (!probe_attached_mtp || holds_head)) {
                            st           = std::move(probe);
                            reused_probe = true;
                        } else {
                            st = std::make_unique<maya::e2e::gpu_model>(
                                bundle_.module, bundle_.instance.get(), *bundle_.source, *bundle_.binder,
                                bundle_.info.n_layer, bundle_.geom, *shared_ops_, dev_i, opt.repeatable);
                        }
                        apply_common_stage_opts(*st, dev_i);
                        if (tp_plan_ptr != nullptr && tp_plan_ptr->topology == MultiGpuTopology::TensorParallel) {
                            maya::e2e::gpu_model::tp_rank_config rcfg{};
                            rcfg.tp_degree                = static_cast<uint32_t>(devs.size());
                            rcfg.tp_rank                  = static_cast<uint32_t>(tp_shard_idx);
                            rcfg.tp_devices               = devs;
                            rcfg.homogeneous              = tp_plan_ptr->is_homogeneous;
                            rcfg.replicate_shared_experts = tp_plan_ptr->replicate_shared_experts;
                            rcfg.head_tp                  = tp_plan_ptr->head_tp_enabled;
                            rcfg.head_tp_dfly2_guard      = tp_plan_ptr->head_tp_guarded_by_dfly2;
                            if (tp_plan_ptr->head_tp_enabled && tp_shard_idx < tp_plan_ptr->vocab_head_tp.shards.size()) {
                                rcfg.vocab_begin =
                                    static_cast<uint32_t>(tp_plan_ptr->vocab_head_tp.shards[tp_shard_idx].begin);
                                rcfg.vocab_end =
                                    static_cast<uint32_t>(tp_plan_ptr->vocab_head_tp.shards[tp_shard_idx].end);
                            }
                            rcfg.transport     = ar_transport;
                            rcfg.split_summary = stage_split_summary;
                            st->configure_tp(rcfg);
                        } else {
                            st->set_split_summary(stage_split_summary);
                        }
                        st->set_stage_roles(layer_begin, layer_end, is_first_stage, is_last_stage, holds_head);
                        const bool already_has_mtp = reused_probe && probe_attached_mtp;
                        if (holds_head) {
                            if (!opt.mtp_path.empty()) {
                                if (bundle_.info.module_id == "hy4" && mtp_is_dfly2) {
                                    st->attach_dfly2(opt.mtp_path);
                                } else if (bundle_.info.module_id == "hy4" || bundle_.info.module_id == "nemochonk" ||
                                           bundle_.info.module_id == "glm53") {
                                    if (already_has_mtp) {
                                        st->set_mtp_enabled(true);
                                    } else {
                                        st->attach_mtp(opt.mtp_path);
                                    }
                                } else if (bundle_.info.module_id == "ds4") {
                                    const auto dsum = maya::draft::probe_external_drafter(opt.mtp_path);
                                    if (dsum.kind == maya::draft::ExternalDrafterKind::DSparkXs2 ||
                                        dsum.kind == maya::draft::ExternalDrafterKind::DSparkGguf) {
                                        st->set_mtp_enabled(opt.mtp);
                                        st->attach_dspark(opt.mtp_path);
                                    }
                                } else if (bundle_.info.module_id == "ik2") {
                                    throw std::runtime_error(
                                        "multi-gpu: staged IK2 does not support DSpark external drafter");
                                }
                            }
                            if (dfly2_active) {
                                st->set_dfly2_active(true, dfly2_own_lm_head);
                            }
                        } else if (reused_probe && dfly2_active) {
                            st->set_dfly2_active(false, false);
                        }
                        return st;
                    };

                    stages_.reserve(active_shards.size());
                    stage_devs_.reserve(active_shards.size());
                    stage_begins_.reserve(active_shards.size());
                    stage_ends_.reserve(active_shards.size());
                    for (size_t idx = 0; idx < active_shards.size(); ++idx) {
                        const size_t s  = active_shards[idx];
                        const auto &sh  = plan.tp.shards[s];
                        const int dev_i = active_dev_ordinals[idx];
                        const bool is_first_stage = (idx == 0u);
                        const bool is_last_stage  = (idx + 1u == active_shards.size());
                        const bool holds_head     = lm_head_on_lead_ ? is_first_stage : is_last_stage;
                        auto st = make_pipeline_stage(dev_i, static_cast<uint32_t>(sh.begin),
                                                      static_cast<uint32_t>(sh.end), is_first_stage, is_last_stage,
                                                      holds_head, split_summary_, /*allow_probe_reuse=*/true,
                                                      &exec_plan, s);
                        // P1-03: match DS4 routed helper subgroup installation against original shard
                        // identity (s == 1 and dev_i == helper_tp_ranks[0]) rather than compacted idx == 1.
                        if (mg_plan.topology == MultiGpuTopology::LeadHelper &&
                            bundle_.info.module_id == "ds4" &&
                            lh_plan.ds4_rhelper_tp.tp_degree >= 2u &&
                            !lh_plan.ds4_rhelper_tp.helper_tp_ranks.empty() &&
                            s == 1u &&
                            dev_i == lh_plan.ds4_rhelper_tp.helper_tp_ranks[0]) {
                            st->set_ds4_helper_tp_group(lh_plan.ds4_rhelper_tp.helper_tp_ranks, dev_i);
                        }
                        if (mg_plan.hy4_expert_helper && bundle_.info.module_id == "hy4" &&
                            !mg_plan.helper_ranks.empty() && idx == 0u) {
                            st->set_hy4_expert_helper_device(mg_plan.helper_ranks[0]);
                            // Pass intended prefill batch size through preload so helper fit is checked accurately.
                            const uint32_t plan_max_t =
                                (opt.n_ctx > 0) ? static_cast<uint32_t>(std::min<int64_t>(512, opt.n_ctx)) : 512u;
                            st->preload_weights(plan_max_t);
                            if (st->hy4_expert_helper_active()) {
                                hy4_expert_helper_active_ = true;
                            } else {
                                // Vetoed during preload: restore full saved predecessor multi-stage plan through
                                // the exact same stage factory so restored head stages (including pdev == 0) retain
                                // external MTP/DFly2 attachment and complete published plan metadata.
                                const auto &pred_plan = mg_plan.hy4_predecessor_layer_plan;
                                const auto &pred_lh   = mg_plan.hy4_predecessor_lead_helper;
                                std::vector<size_t> pred_shards;
                                for (size_t ps = 0; ps < pred_plan.tp.shards.size(); ++ps) {
                                    if (pred_plan.tp.shards[ps].count() > 0) pred_shards.push_back(ps);
                                }
                                if (pred_shards.size() >= 2u) {
                                    st.reset();
                                    probe.reset();
                                    hy4_expert_helper_active_ = false;
                                    lm_head_on_lead_ = pred_lh.active && pred_lh.lm_head_on_lead;
                                    bundle_.info.execution_mode =
                                        pred_lh.active ? "lead-helper-pipeline" : "pipeline-layer-split";
                                    MultiGpuPlan pred_mg = mg_plan;
                                    pred_mg.hy4_expert_helper = false;
                                    pred_mg.lead_helper       = pred_lh;
                                    pred_mg.layer_plan        = pred_plan;
                                    split_summary_ = format_tp_split_summary(pred_mg, devs, ar_transport);
                                    bundle_.info.split_summary = split_summary_;
                                    stages_.clear();
                                    stage_devs_.clear();
                                    stage_begins_.clear();
                                    stage_ends_.clear();
                                    ds4_cand_stage_ = -1;
                                    stages_.reserve(pred_shards.size());
                                    stage_devs_.reserve(pred_shards.size());
                                    stage_begins_.reserve(pred_shards.size());
                                    stage_ends_.reserve(pred_shards.size());
                                    for (size_t pidx = 0; pidx < pred_shards.size(); ++pidx) {
                                        const size_t ps = pred_shards[pidx];
                                        const auto &psh = pred_plan.tp.shards[ps];
                                        const int pdev  = (ps < pred_lh.stage_order.size())
                                                              ? pred_lh.stage_order[ps]
                                                              : static_cast<int>(ps);
                                        const bool p_first = (pidx == 0u);
                                        const bool p_last  = (pidx + 1u == pred_shards.size());
                                        const bool p_head  = lm_head_on_lead_ ? p_first : p_last;
                                        auto pst = make_pipeline_stage(pdev, static_cast<uint32_t>(psh.begin),
                                                                       static_cast<uint32_t>(psh.end), p_first, p_last,
                                                                       p_head, split_summary_,
                                                                       /*allow_probe_reuse=*/false, nullptr, ps);
                                        stages_.push_back(std::move(pst));
                                        stage_devs_.push_back(pdev);
                                        stage_begins_.push_back(static_cast<uint32_t>(psh.begin));
                                        stage_ends_.push_back(static_cast<uint32_t>(psh.end));
                                    }
                                    break;
                                } else {
                                    hy4_expert_helper_active_   = false;
                                    bundle_.info.execution_mode = "single-gpu-fallback";
                                    split_summary_              = strf("gpu%d=%uL (hy4-expert-helper fallback)", dev_i,
                                                                       bundle_.info.n_layer);
                                    bundle_.info.split_summary  = split_summary_;
                                    st->set_split_summary(split_summary_);
                                }
                            }
                        }
                        if (st->is_ds4_real()) {
                            const int32_t cl = st->ds4_cand_src_layer();
                            if (cl >= static_cast<int32_t>(sh.begin) && cl < static_cast<int32_t>(sh.end)) {
                                ds4_cand_stage_ = static_cast<int>(idx);
                            }
                        }
                        stages_.push_back(std::move(st));
                        stage_devs_.push_back(dev_i);
                        stage_begins_.push_back(static_cast<uint32_t>(sh.begin));
                        stage_ends_.push_back(static_cast<uint32_t>(sh.end));
                    }
                    // P1-03: recheck the installed DS4 routed helper subgroup before advertising
                    // capacity, degree, or lead-helper-tp execution mode.
                    if (has_ds4_helper_tp) {
                        uint32_t installed_deg = 0u;
                        for (const auto &st : stages_) {
                            installed_deg = std::max(installed_deg, st->ds4_helper_tp_degree());
                        }
                        if (installed_deg < 2u) {
                            bundle_.info.tp_degree         = 1u;
                            bundle_.info.tp_live_allreduce = false;
                            bundle_.info.execution_mode    = "lead-helper-pipeline";
                            bundle_.info.tp_transport      = "none";
                            exec_plan.lead_helper.ds4_rhelper_tp.tp_degree = 0u;
                            exec_plan.lead_helper.ds4_rhelper_tp.fallback  = true;
                            exec_plan.lead_helper.ds4_rhelper_tp.reason    = "fallback(uninstalled_helper_tp)";
                            split_summary_             = format_tp_split_summary(exec_plan, active_phys_devs, "none");
                            bundle_.info.split_summary = split_summary_;
                            for (auto &st : stages_) st->set_split_summary(split_summary_);
                        } else {
                            bundle_.info.tp_degree = installed_deg;
                        }
                    }
                    }
                    // H41j1 (#2128): attach 1-copy SharedTpHostKvSlab across all TP ranks when host KV spill
                    // (or explicit MAYA_TP_SHARED_HOST_KV=1) is enabled, avoiding (tp_degree - 1) host copies.
                    {
                        const size_t tp_n = hy4_tp_active_ ? hy4_tp_count_
                                                           : ((nc_tp_active_ || glm53_tp_active_)
                                                                  ? stages_.size()
                                                                  : 0u);
                        const char *sh_env = std::getenv("MAYA_TP_SHARED_HOST_KV");
                        const bool want_shared_tp_kv =
                            tp_n >= 2u &&
                            (opt.kv_resident > 0u || (sh_env != nullptr && std::strcmp(sh_env, "1") == 0));
                        if (want_shared_tp_kv && stages_.size() >= tp_n) {
                            const maya_kv_format kv_fmt =
                                !opt.kv_type.empty()
                                    ? maya::kv::GpuStore::parse_format(opt.kv_type, opt.repeatable)
                                    : (opt.repeatable ? MAYA_KV_F32 : MAYA_KV_F16);
                            const uint32_t row_elems = static_cast<uint32_t>(
                                std::max<int64_t>(64, bundle_.geom.kv_heads > 0 && bundle_.geom.head_dim > 0
                                                          ? bundle_.geom.kv_heads * bundle_.geom.head_dim
                                                          : bundle_.geom.n_embd));
                            const size_t row_bytes = maya::kv::GpuStore::elem_bytes_for(kv_fmt, row_elems);
                            const uint32_t cap_rows = static_cast<uint32_t>(
                                std::clamp<int64_t>(opt.n_ctx > 0 ? opt.n_ctx : 256, 64, 4096));
                            const uint32_t n_layers_tp =
                                hy4_tp_active_ ? stages_[0]->hy4_n_trunk() : bundle_.info.n_layer;
                            for (uint32_t il = 0; il < n_layers_tp; ++il) {
                                auto slab = std::make_shared<maya::kv::SharedTpHostKvSlab>(
                                    static_cast<uint32_t>(tp_n), cap_rows, row_bytes, kv_fmt);
                                for (size_t r = 0; r < tp_n; ++r) {
                                    stages_[r]->attach_shared_tp_host_kv(il, slab);
                                }
                            }
                        }
                    }
                    probe.reset();
                } else {
                    gpu_ = std::make_unique<maya::e2e::gpu_model>(
                        bundle_.module, bundle_.instance.get(), *bundle_.source, *bundle_.binder,
                        bundle_.info.n_layer, bundle_.geom, opt.gpu_ops, devs[0], opt.repeatable);
                    if (opt.max_layers > 0) gpu_->set_max_layers(opt.max_layers);
                    bundle_.info.execution_mode = "single-gpu";
                    if (devs.size() > 1u && decline_ik2_split) {
                        bundle_.info.tp_vetoed     = true;
                        bundle_.info.tp_degree     = 1u;
                        bundle_.info.tp_transport  = "none";
                        bundle_.info.split_summary = ik2_has_attn_res
                                                         ? "single-gpu(ik2-attnres-cut-declined)"
                                                         : (ik2_has_exl3_output
                                                                ? "single-gpu(ik2-exl3-output-cut-declined)"
                                                                : (ik2_has_unsplit_loop
                                                                       ? "single-gpu(ik2-loop-core-cut-declined)"
                                                                       : "single-gpu(ik2-dspark-cut-declined)"));
                    }
                    const uint64_t res0 = maya::policy::reserve_for_device(opt.vram_reserves, opt.vram_reserve, 0u);
                    if (opt.n_ctx > 0) {
                        gpu_->set_planned_max_context(static_cast<uint32_t>(
                            std::min<int64_t>(opt.n_ctx, static_cast<int64_t>(UINT32_MAX))));
                    }
                    if (opt.prefill_chunk > 0) {
                        gpu_->set_planned_prefill_chunk(static_cast<uint32_t>(
                            std::min<int64_t>(opt.prefill_chunk, static_cast<int64_t>(UINT32_MAX))));
                    }
                    gpu_->set_vram_reserve(res0);
                    if (shared_ram_budget_) gpu_->set_shared_ram_budget(shared_ram_budget_);
                    if (opt.has_ram_cap) gpu_->set_ram_budget_cap(opt.ram_cap_bytes);
                    const std::string &eff_kv = !nc_resolved_kv_fmt.empty() ? nc_resolved_kv_fmt : opt.kv_type;
                    if (!eff_kv.empty()) {
                        gpu_->set_kv_format(maya::kv::GpuStore::parse_format(eff_kv, opt.repeatable),
                                            !opt.kv_is_default);
                    }
                    if (opt.kv_resident > 0u) gpu_->set_kv_resident(opt.kv_resident);
                    if (!opt.kv_cold_dir.empty()) {
                        gpu_->set_kv_cold_spill_dir(opt.kv_cold_dir, opt.kv_warm_cache_bytes);
                    }
                    if (opt.indexer_quant) gpu_->set_indexer_quant(true);
                    if (opt.engram_ram) gpu_->set_engram_ram(true);
                    if (opt.prefix_sharing) {
                        maya::kv::PrefixBlockPoolConfig pcfg{};
                        pcfg.block_tokens          = opt.prefix_block_tokens ? opt.prefix_block_tokens : 16u;
                        pcfg.warm_bytes_cap        = opt.prefix_warm_bytes;
                        pcfg.cold_spill_dir        = !opt.prefix_cold_dir.empty() ? opt.prefix_cold_dir : opt.kv_cold_dir;
                        pcfg.cold_warm_cache_bytes = opt.kv_warm_cache_bytes;
                        gpu_->set_prefix_pool_config(pcfg);
                        gpu_->set_prefix_sharing(true, pcfg.block_tokens);
                    }
                    apply_expert_profile(*gpu_);
                    if (opt.n_threads > 0) {
                        gpu_->set_cpu_ram_lane(true, opt.n_threads);
                    }
                    if (!opt.dspark_vram_policy.empty()) {
                        gpu_->set_dspark_vram_policy(opt.dspark_vram_policy);
                    }
                    if (opt.mtp_draft_vocab > 0u) {
                        gpu_->set_mtp_draft_vocab(opt.mtp_draft_vocab);
                    }
                    gpu_->set_mtp_enabled(opt.mtp);
                    if (!opt.mtp_path.empty()) {
                        const auto dsum = maya::draft::probe_external_drafter(opt.mtp_path);
                        if (dsum.kind == maya::draft::ExternalDrafterKind::DFly2 &&
                            bundle_.info.module_id == "hy4") {
                            gpu_->attach_dfly2(opt.mtp_path);
                        } else if ((dsum.kind == maya::draft::ExternalDrafterKind::DSparkXs2 ||
                                    dsum.kind == maya::draft::ExternalDrafterKind::DSparkGguf) &&
                                   (bundle_.info.module_id == "ik2" || bundle_.info.module_id == "ds4")) {
                            gpu_->attach_dspark(opt.mtp_path);
                        } else if (bundle_.info.module_id == "hy4" || bundle_.info.module_id == "glm53") {
                            gpu_->attach_mtp(opt.mtp_path);
                        }
                    } else if (opt.head_tp) {
                        gpu_->set_head_tp(true);
                    }
                }
            } catch (const std::exception &e) {
                throw q4::error("module " + bundle_.info.module_id + " GPU init failed: " + e.what());
            }
        } else {
            try {
                cpu_ = std::make_unique<maya::e2e::cpu_model>(
                    bundle_.module, bundle_.instance.get(), *bundle_.source, *bundle_.binder,
                    bundle_.info.n_layer, bundle_.geom);
                if (opt.max_layers > 0) cpu_->set_max_layers(opt.max_layers);
                if (bundle_.info.module_id == "nemochonk" && nc_resolved_kv_fmt == "q8") {
                    cpu_->set_kv_format(MAYA_KV_Q8);
                }
                bundle_.info.execution_mode = "cpu";
                if (opt.prefix_sharing) {
                    maya::kv::PrefixBlockPoolConfig pcfg{};
                    pcfg.block_tokens          = opt.prefix_block_tokens ? opt.prefix_block_tokens : 16u;
                    pcfg.warm_bytes_cap        = opt.prefix_warm_bytes;
                    pcfg.cold_spill_dir        = !opt.prefix_cold_dir.empty() ? opt.prefix_cold_dir : opt.kv_cold_dir;
                    pcfg.cold_warm_cache_bytes = opt.kv_warm_cache_bytes;
                    cpu_->set_prefix_pool_config(pcfg);
                    cpu_->set_prefix_sharing(true, pcfg.block_tokens);
                }
                if (!opt.mtp_path.empty()) {
                    const auto dsum = maya::draft::probe_external_drafter(opt.mtp_path);
                    const auto &gf  = bundle_.source->file();
                    cpu_tok_embd_   = gf.tensor("token_embd.weight");
                    if (!cpu_tok_embd_) cpu_tok_embd_ = gf.tensor("tok_embeddings.weight");
                    cpu_lm_head_    = gf.tensor("output.weight");
                    if (!cpu_lm_head_) cpu_lm_head_ = cpu_tok_embd_;
                    if (dsum.kind == maya::draft::ExternalDrafterKind::DFly2 &&
                        bundle_.info.module_id == "hy4") {
                        cpu_dfly2_ = maya::draft::DFly2Loader::load(opt.mtp_path);
                        bundle_.info.dfly2_active = true;
                        bundle_.info.head_tp_guarded = true;
                        bundle_.info.dfly2_shares_q6k_head =
                            (cpu_lm_head_ && cpu_lm_head_->type == q4::T_Q6_K) ||
                            (cpu_tok_embd_ && cpu_tok_embd_->type == q4::T_Q6_K);
                        bundle_.info.dfly2_shared_head_bytes_saved =
                            (cpu_lm_head_ ? cpu_lm_head_->nbytes : 0ull) +
                            (cpu_tok_embd_ && cpu_tok_embd_ != cpu_lm_head_ ? cpu_tok_embd_->nbytes : 0ull);
                    } else if (dsum.kind == maya::draft::ExternalDrafterKind::DSparkXs2 &&
                               (bundle_.info.module_id == "ik2" || bundle_.info.module_id == "ds4")) {
                        const char *ov = opt.dspark_vram_policy.empty() ? nullptr : opt.dspark_vram_policy.c_str();
                        const uint64_t avail_mock = UINT64_C(16) << 30;
                        const auto vdec = maya::draft::evaluate_dspark_vram_yield(
                            dsum.weight_bytes, avail_mock, opt.vram_reserve, ov);
                        if (!vdec.allow_dspark) {
                            bundle_.info.dspark_auto_yielded = true;
                            bundle_.info.dspark_yield_reason = vdec.reason;
                        } else {
                            cpu_dspark_xs2_ = maya::draft::DSparkXs2Loader::load(opt.mtp_path);
                            bundle_.info.dspark_xs2_active = true;
                        }
                    }
                }
            } catch (const std::exception &e) {
                throw q4::error("module " + bundle_.info.module_id + " CPU init failed: " + e.what());
            }
        }

        const bool has_gpu = (gpu_ != nullptr) || !stages_.empty();
        const uint32_t nv = gpu_ ? gpu_->n_vocab() : (!stages_.empty() ? stages_.back()->n_vocab() : cpu_->n_vocab());
        bundle_.info.n_vocab = nv;

        // Vision capability & --mmproj validation + VLEND / VRECLAIM runtime wiring.
        if (!opt.mmproj_path.empty()) {
            if (!bundle_.info.vision_supported) {
                throw q4::error("module " + bundle_.info.module_id +
                                " is text-only (vision=false): --mmproj is refused");
            }
            auto ends_with_ci = [](const std::string &s, const char *suf) -> bool {
                const size_t sl = std::strlen(suf);
                if (s.size() < sl) return false;
                for (size_t i = 0; i < sl; ++i) {
                    const unsigned char a = static_cast<unsigned char>(s[s.size() - sl + i]);
                    const unsigned char b = static_cast<unsigned char>(suf[i]);
                    if (std::tolower(a) != std::tolower(b)) return false;
                }
                return true;
            };
            std::string trimmed_mm = opt.mmproj_path;
            while (trimmed_mm.size() > 1u &&
                   (trimmed_mm.back() == '/' || trimmed_mm.back() == '\\') &&
                   trimmed_mm[trimmed_mm.size() - 2u] != ':') {
                trimmed_mm.pop_back();
            }
            std::error_code mm_ec;
            const std::filesystem::path mm_fs = std::filesystem::u8path(trimmed_mm);
            const auto mm_st                  = std::filesystem::symlink_status(mm_fs, mm_ec);
            const bool mm_is_json             = ends_with_ci(trimmed_mm, ".json");
            const bool mm_is_dir              = (!mm_ec && std::filesystem::exists(mm_st) &&
                                                 std::filesystem::is_directory(mm_st) &&
                                                 !std::filesystem::is_symlink(mm_st));
            bool mm_is_bin_with_json = false;
            if (!mm_is_json && !mm_is_dir && ends_with_ci(trimmed_mm, ".bin")) {
                std::error_code jec;
                const auto jst = std::filesystem::symlink_status(mm_fs.parent_path() / "vision.json", jec);
                if (!jec && (std::filesystem::exists(jst) || std::filesystem::is_symlink(jst))) {
                    mm_is_bin_with_json = true;
                }
            }
            if (mm_is_json || mm_is_dir || mm_is_bin_with_json) {
                q4::mmproj_options mo{};
                mo.n_embd_text = bundle_.info.n_embd;
                try {
                    mmproj_ = q4::mmproj::load(opt.mmproj_path, mo);
                } catch (const std::exception &e) {
                    throw q4::error("--mmproj: cannot open " + opt.mmproj_path + ": " + e.what());
                }
                const auto &hp = mmproj_->hp();
                if (hp.n_out > 0u && bundle_.info.n_embd > 0u && hp.n_out != bundle_.info.n_embd) {
                    throw q4::error(strf("--mmproj: projection_dim %u does not match %s n_embd %u", hp.n_out,
                                         bundle_.info.module_id.c_str(), bundle_.info.n_embd));
                }
                const uint32_t patch = hp.patch_size > 0u ? hp.patch_size : 14u;
                const uint32_t merge = hp.n_merge > 0u ? hp.n_merge : 2u;
                const int32_t factor = static_cast<int32_t>(patch * merge);
                bundle_.info.mmproj_loaded     = true;
                bundle_.info.mmproj_projector  = hp.projector.empty() ? "moonvit" : hp.projector;
                bundle_.info.vision_patch      = static_cast<int32_t>(patch);
                bundle_.info.vision_merge      = static_cast<int32_t>(merge);
                bundle_.info.vision_min_pixels = hp.image_min_pixels > 0 ? hp.image_min_pixels : (8 * factor * factor);
                bundle_.info.vision_max_pixels =
                    hp.image_max_pixels > 0 ? hp.image_max_pixels : (4096 * factor * factor);
                bundle_.info.mmproj = mmproj_;
                bundle_.info.mmproj_error.clear();
            } else {
                std::unique_ptr<q4::gguf_model_file> mf;
                try {
                    mf = q4::gguf_model_file::open(opt.mmproj_path);
                } catch (const std::exception &e) {
                    throw q4::error("--mmproj: cannot open " + opt.mmproj_path + ": " + e.what());
                }
                std::string arch;
                bool has_vis = false;
                if (!mf->get("general.architecture", arch) || arch != "clip") {
                    throw q4::error("--mmproj: " + opt.mmproj_path + " is not a CLIP vision projector (arch=\"" + arch + "\")");
                }
                if (!mf->get("clip.has_vision_encoder", has_vis) || !has_vis) {
                    throw q4::error("--mmproj: " + opt.mmproj_path + " has no vision encoder");
                }
                std::string proj;
                if (!mf->get("clip.vision.projector_type", proj)) mf->get("clip.projector_type", proj);
                uint32_t proj_dim = 0, patch = 14, merge = 2, img_sz = 0;
                mf->get("clip.vision.projection_dim", proj_dim);
                mf->get("clip.vision.patch_size", patch);
                mf->get("clip.vision.spatial_merge_size", merge);
                mf->get("clip.vision.image_size", img_sz);
                if (proj_dim > 0 && bundle_.info.n_embd > 0 && proj_dim != bundle_.info.n_embd) {
                    throw q4::error(strf("--mmproj: projection_dim %u does not match %s n_embd %u", proj_dim,
                                         bundle_.info.module_id.c_str(), bundle_.info.n_embd));
                }
                if (patch == 0) patch = 14;
                if (merge == 0) merge = 2;
                const int32_t factor = static_cast<int32_t>(patch * merge);
                bundle_.info.mmproj_loaded = true;
                bundle_.info.mmproj_projector = proj.empty() ? "clip" : proj;
                bundle_.info.vision_patch = static_cast<int32_t>(patch);
                bundle_.info.vision_merge = static_cast<int32_t>(merge);
                bundle_.info.vision_min_pixels = 8 * factor * factor;
                bundle_.info.vision_max_pixels =
                    img_sz > 0 ? static_cast<int32_t>(img_sz * img_sz) : (4096 * factor * factor);
                try {
                    q4::mmproj_options mo{};
                    mo.n_embd_text = bundle_.info.n_embd;
                    mmproj_ = q4::mmproj::load(opt.mmproj_path, mo);
                    bundle_.info.mmproj = mmproj_;
                    bundle_.info.mmproj_error.clear();
                } catch (const std::exception &e) {
                    mmproj_.reset();
                    bundle_.info.mmproj.reset();
                    bundle_.info.mmproj_error = e.what();
                    // Real multi-tensor projectors must surface load failures instead of silently passing.
                    // 1-tensor header fixtures (metadata-only tests) keep mmproj_loaded=true with mmproj_error set.
                    if (mf->tensors().size() > 1u) {
                        bundle_.info.mmproj_loaded = false;
                    }
                }
            }
        }
        if (bundle_.info.vision_supported && bundle_.info.mmproj_loaded && opt.enable_vision_lend) {
            const uint32_t vp = bundle_.info.vision_patch > 0 ? static_cast<uint32_t>(bundle_.info.vision_patch) : 14u;
            const uint32_t vm = bundle_.info.vision_merge > 0 ? static_cast<uint32_t>(bundle_.info.vision_merge) : 2u;
            // Honor MAYA_VISION_GPU: "cpu"/"off"/"none"/"-1" disables GPU vision encoder;
            // non-negative integer selects the stage owning that GPU (default: stage 0).
            bool vision_gpu_enabled = true;
            int  vision_gpu_req     = -1;
            if (const char *vg = std::getenv("MAYA_VISION_GPU"); vg && vg[0] != '\0') {
                std::string vs(vg);
                for (char &ch : vs) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
                if (vs == "cpu" || vs == "off" || vs == "none" || vs == "-1") {
                    vision_gpu_enabled = false;
                } else {
                    try {
                        size_t pos = 0;
                        const int v = std::stoi(vs, &pos);
                        if (pos == vs.size() && v >= 0) vision_gpu_req = v;
                    } catch (...) {
                    }
                }
            }
            if (gpu_) {
                bundle_.info.vision_lend_cap = gpu_->init_vision_lender(0, vp, vm);
                if (mmproj_ && vision_gpu_enabled &&
                    (vision_gpu_req < 0 || vision_gpu_req == opt.device_index)) {
                    gpu_->attach_mmproj(mmproj_);
                }
            } else if (!stages_.empty()) {
                vision_stage_idx_ = 0u;
                if (vision_gpu_req >= 0) {
                    for (size_t si = 0; si < stage_devs_.size(); ++si) {
                        if (stage_devs_[si] == vision_gpu_req) {
                            vision_stage_idx_ = si;
                            break;
                        }
                    }
                }
                bundle_.info.vision_lend_cap = stages_[vision_stage_idx_]->init_vision_lender(0, vp, vm);
                if (mmproj_ && vision_gpu_enabled) {
                    stages_[vision_stage_idx_]->attach_mmproj(mmproj_);
                }
            } else if (cpu_) {
                maya::vision::model_shape ms{};
                ms.n_embd = bundle_.info.n_embd > 0 ? bundle_.info.n_embd : 64u;
                ms.patch = vp;
                ms.merge = vm;
                ms.bytes_per_row = static_cast<uint64_t>(ms.n_embd) * sizeof(float);
                maya::vision::lend_config cfg{0u, 256ull << 20, 64ull << 20, 128ull << 20};
                cpu_vision_rt_ = std::make_unique<maya::vision::VisionRuntime>(0u, ms, cfg);
                bundle_.info.vision_lend_cap =
                    cpu_vision_rt_->lender().available() + cpu_vision_rt_->lender().lent_bytes();
            }
        }

        int64_t ctx = opt.n_ctx;
        if (ctx <= 0) {
            ctx = bundle_.info.n_ctx_train > 0
                      ? std::min<int64_t>(32768, static_cast<int64_t>(bundle_.info.n_ctx_train))
                      : 32768;
            ctx = std::max<int64_t>(ctx, 16);
        }

        info_.name = use_gpu ? opt.backend_name : "cpu";
        info_.n_vocab = nv;
        info_.n_embd = bundle_.info.n_embd;
        info_.n_ctx = ctx;
        info_.n_seq_max = std::max(1, opt.n_seq_max);
        info_.n_threads = std::max(1, opt.n_threads);
        seqs_.assign(static_cast<size_t>(info_.n_seq_max), seq_slot{});
        info_.kv_type = gpu_ ? maya::kv::GpuStore::format_name(gpu_->kv_format())
                             : (!stages_.empty() ? maya::kv::GpuStore::format_name(stages_.front()->kv_format())
                                                 : (cpu_ ? maya::kv::GpuStore::format_name(cpu_->kv_format()) : "f32"));
        info_.gpus = hy4_expert_helper_active_ ? 2 : (!stages_.empty() ? static_cast<int>(stages_.size()) : (use_gpu ? 1 : 0));
        info_.experts_total =
            gpu_ ? gpu_->trunk_expert_count()
                 : (!stages_.empty() ? stages_.front()->trunk_expert_count()
                                     : (cpu_ ? cpu_->trunk_expert_count()
                                             : static_cast<uint64_t>(bundle_.info.n_expert) * bundle_.info.n_layer));
        info_.experts_vram = 0;
        info_.experts_ram = use_gpu ? 0 : info_.experts_total;
        info_.experts_disk = 0;
        info_.experts_vram_bytes = 0;
        info_.experts_ram_bytes = 0;
        info_.experts_draft_ram_bytes = 0;
        info_.experts_file_bytes = 0;
        info_.experts_tp_sharded = 0;
        info_.experts_tp_shard_bytes = 0;
        info_.experts_tp_replica_bytes = 0;
        info_.embd_input = bundle_.info.vision_supported;
        auto *h_stage = head_stage();
        info_.mtp = gpu_ ? gpu_->has_mtp()
                         : (h_stage ? h_stage->has_mtp()
                                    : (cpu_dfly2_ != nullptr || cpu_dspark_xs2_ != nullptr));
        if (opt.require_mtp && !info_.mtp) {
            throw q4::error(opt.model_path + ": --require-mtp was requested, but module " + bundle_.info.module_id +
                            " has no usable MTP block");
        }
        // P0-07 / P1-15: only advertise a verification window on staged paths that genuinely
        // record pre-step window state and replay collectively. Exclude DS4 TP (where gpu_model.cpp
        // snapshots win_pre_fixed_ after ds4_ctoks_ includes rejected tokens and replays per-rank
        // outside the group collective), staged IK2, staged DS4 pipeline, lm_head_on_lead, and
        // generic recipe stages.
        const bool staged_supports_window =
            h_stage != nullptr &&
            (nc_tp_active_ || glm53_tp_active_ || hy4_tp_active_ ||
             (!ds4_tp_active_ && !lm_head_on_lead_ && h_stage->supports_lm_head_on_lead() &&
              bundle_.info.module_id != "ik2" && bundle_.info.module_id != "ds4"));
        info_.verify_window = gpu_ ? static_cast<int32_t>(gpu_->verify_window_max())
                                   : (staged_supports_window ? static_cast<int32_t>(h_stage->verify_window_max())
                                                             : (cpu_ ? cpu_->verify_window_max() : 0));
        bundle_.info.mtp_available = info_.mtp;
        if (gpu_) {
            const auto dsnap = gpu_->dfly2_snap();
            bundle_.info.dfly2_active                  = dsnap.active;
            bundle_.info.dfly2_shares_q6k_head         = dsnap.shares_q6k_head;
            bundle_.info.dfly2_shared_head_bytes_saved = dsnap.shared_head_bytes_saved;
            bundle_.info.head_tp_guarded               = dsnap.head_tp_guarded;
            if (dsnap.active && dsnap.max_draft_tokens > 0u) {
                info_.parallel_draft_block = static_cast<int32_t>(dsnap.max_draft_tokens);
            }
            bundle_.info.dspark_xs2_active             = gpu_->has_dspark_xs2();
            bundle_.info.dspark_auto_yielded           = gpu_->dspark_auto_yielded();
            bundle_.info.dspark_yield_reason           = gpu_->dspark_yield_reason();
        } else if (h_stage) {
            const auto dsnap = h_stage->dfly2_snap();
            bundle_.info.dfly2_active                  = dsnap.active;
            bundle_.info.dfly2_shares_q6k_head         = dsnap.shares_q6k_head;
            bundle_.info.dfly2_shared_head_bytes_saved = dsnap.shared_head_bytes_saved;
            bundle_.info.head_tp_guarded               = dsnap.head_tp_guarded;
            if (dsnap.active && dsnap.max_draft_tokens > 0u) {
                info_.parallel_draft_block = static_cast<int32_t>(dsnap.max_draft_tokens);
            }
            bundle_.info.dspark_xs2_active             = h_stage->has_dspark_xs2();
            bundle_.info.dspark_auto_yielded           = h_stage->dspark_auto_yielded();
            bundle_.info.dspark_yield_reason           = h_stage->dspark_yield_reason();
        }
        info_.fast_greedy_argmax = has_gpu;

        if (!stages_.empty()) {
            info_.description = "module " + bundle_.info.module_id + " (" + bundle_.info.architecture + ", " +
                                std::to_string(bundle_.info.n_layer) + " layers) on " + std::to_string(info_.gpus) +
                                " " + opt.backend_name + " GPUs [" + split_summary_ +
                                " exec=" + bundle_.info.execution_mode + "]";
        } else if (gpu_) {
            const q4_dev_info di = gpu_->device_info();
            const std::string dev_name = !di.name.empty() ? di.name : std::string("GPU");
            info_.description = strf("module %s (%s, %u layers) on %s:%d (%s)",
                                     bundle_.info.module_id.c_str(), bundle_.info.architecture.c_str(),
                                     bundle_.info.n_layer, opt.backend_name.c_str(),
                                     opt.devices.empty() ? opt.device_index : opt.devices[0],
                                     dev_name.c_str());
        } else {
            info_.description = strf("module %s (%s, %u layers) on CPU FP32 reference",
                                     bundle_.info.module_id.c_str(), bundle_.info.architecture.c_str(),
                                     bundle_.info.n_layer);
        }

        mem_.weights = bundle_.info.data_bytes;
        if (gpu_) {
            mem_.vram_used = gpu_->stats().device_bytes_allocated;
            mem_.state_per_seq = gpu_->state_per_seq_bytes();
            mem_.kv_per_input = gpu_->kv_per_input_bytes();
        } else if (!stages_.empty()) {
            uint64_t v = 0, st_b = 0, kv_b = 0;
            for (const auto &st : stages_) {
                v += st->stats().device_bytes_allocated;
                st_b += st->state_per_seq_bytes();
                kv_b += st->kv_per_input_bytes();
            }
            mem_.vram_used = v;
            mem_.state_per_seq = st_b;
            mem_.kv_per_input = kv_b;
        } else if (cpu_) {
            mem_.state_per_seq = cpu_->state_per_seq_bytes();
            mem_.kv_per_input = cpu_->kv_per_input_bytes();
        }
    }

    ~plugin_backend() override {
#if defined(_WIN32)
        q4_dev_ops * ka_ops = shared_ops_ ? shared_ops_.get()
                                          : (gpu_ ? &gpu_->ledger_dev_ops() : nullptr);
        win_d0_ka_.release(ka_ops);
#endif
        maya::exec::retire_local_unusable_owner_token(unusable_owner_token_);
    }

#if defined(_WIN32)
    void win_idle_keepalive() override {
        q4_dev_ops * ka_ops = shared_ops_ ? shared_ops_.get()
                                          : (gpu_ ? &gpu_->ledger_dev_ops() : nullptr);
        if (ka_ops != nullptr) {
            (void) win_d0_ka_.pulse(*ka_ops);
        }
    }
#endif

    const q4::backend_info &info() const override {
        sync_hy4_helper_state();
        maybe_refresh_expert_info();
        return info_;
    }

    void preload_weights() {
        ensure_cold_uploaded_and_maybe_unmap();
        refresh_expert_info();
    }

    q4::backend_memory memory() const override {
        q4::backend_memory m = mem_;
        if (gpu_) {
            m.vram_used = gpu_->stats().device_bytes_allocated;
            m.state_per_seq = gpu_->state_per_seq_bytes();
            m.kv_per_input = gpu_->kv_per_input_bytes();
        } else if (!stages_.empty()) {
            uint64_t v = 0, st_b = 0, kv_b = 0;
            for (const auto &st : stages_) {
                v += st->stats().device_bytes_allocated;
                st_b += st->state_per_seq_bytes();
                kv_b += st->kv_per_input_bytes();
            }
            m.vram_used = v;
            m.state_per_seq = st_b;
            m.kv_per_input = kv_b;
        } else if (cpu_) {
            m.state_per_seq = cpu_->state_per_seq_bytes();
            m.kv_per_input = cpu_->kv_per_input_bytes();
        }
        uint64_t seq_b = 0;
        for (const auto &s : seqs_) {
            if (s.alive) seq_b += m.state_per_seq + static_cast<uint64_t>(s.len) * m.kv_per_input;
        }
        m.sequences = seq_b;
        uint64_t rp_b = 0;
        for (const auto &kv : rps_) rp_b += kv.second.bytes.size();
        m.restore_points = rp_b;
        return m;
    }

    q4::backend_counters counters() const override {
        q4::backend_counters c = counters_;
        auto acc = [&](const maya::e2e::gpu_model_stats &st) {
            c.expert_hits    += st.expert_vram_hits;
            c.expert_lookups += st.expert_lookups;
            c.vram_hits      += st.expert_vram_hits;
            c.vram_lookups   += st.expert_lookups;
            c.ram_fetches    += st.expert_ram_hits;
            c.promotions     += st.expert_promotions;
        };
        if (gpu_) acc(gpu_->stats());
        for (const auto &st : stages_) acc(st->stats());
        return c;
    }

    std::string capture_stat() const override {
        uint64_t caps = 0u, reps = 0u, reused = 0u;
        auto acc = [&](const maya::e2e::gpu_model_stats &st) {
            caps += st.graph_captures + st.batch_graph_captures + st.dspark_graph_captures + st.tp_graph_captures;
            reps += st.graph_replays + st.batch_graph_replays + st.dspark_graph_replays + st.tp_graph_replays;
        };
        if (gpu_) {
            const auto st = gpu_->stats();
            acc(st);
            reused = st.prefix_tokens_reused;
        }
        for (const auto &st : stages_) acc(st->stats());
        if (!stages_.empty()) reused = stages_.front()->stats().prefix_tokens_reused;
        if (cpu_) reused = cpu_->prefix_tokens_reused();
        std::string out;
        if (caps != 0u || reps != 0u) {
            out += " graphs=" + std::to_string(caps) + "/" + std::to_string(reps);
        }
        if (reused != 0u) {
            out += " prefix_reused=" + std::to_string(reused);
        }
        return out;
    }

    int32_t seq_new() override {
        require_models_usable("seq_new");
        for (size_t i = 0; i < seqs_.size(); ++i) {
            if (!seqs_[i].alive) {
                select_model_slot(static_cast<uint32_t>(i));
                reset_model();
                maya::exec::clear_local_unusable_owner_token(unusable_owner_token_, static_cast<int32_t>(i));
                seqs_[i]             = seq_slot{};
                seqs_[i].alive       = true;
                seqs_[i].lifetime_id = next_seq_lifetime_id_++;
                return static_cast<int32_t>(i);
            }
        }
        throw q4::error("module " + bundle_.info.module_id + ": all " + std::to_string(info_.n_seq_max) +
                        " sequence slots are in use");
    }

    void seq_free(int32_t seq) override {
        require_models_usable("seq_free");
        require_seq_alive(seq);
        const uint32_t s = static_cast<uint32_t>(seq);
        if (gpu_) gpu_->free_slot(s);
        for (auto &st : stages_) st->free_slot(s);
        if (cpu_) cpu_->free_slot(s);
        seqs_[s] = seq_slot{};
        maya::exec::clear_local_unusable_owner_token(unusable_owner_token_, seq);
    }

    void seq_clear(int32_t seq) override {
        require_models_usable("seq_clear");
        require_seq_alive(seq);
        const uint32_t s = static_cast<uint32_t>(seq);
        select_model_slot(s);
        reset_model();
        const uint64_t lid   = seqs_[s].lifetime_id;
        seqs_[s]             = seq_slot{};
        seqs_[s].alive       = true;
        seqs_[s].lifetime_id = lid;
        maya::exec::clear_local_unusable_owner_token(unusable_owner_token_, seq);
    }

    void seq_copy(int32_t src, int32_t dst) override {
        require_models_usable("seq_copy");
        require_seq(src);
        require_seq(dst);
        if (src == dst) return;
        const uint32_t s = static_cast<uint32_t>(src);
        const uint32_t d = static_cast<uint32_t>(dst);
        // P1-22: prepare destination descriptor copy BEFORE mutating device slots so host
        // allocation failure cannot diverge host/device state, and invalidate dst on device error.
        seq_slot dst_copy = seqs_[s];
        dst_copy.alive    = true;
        try {
            if (gpu_) gpu_->copy_slot(s, d);
            for (auto &st : stages_) st->copy_slot(s, d);
            if (cpu_) cpu_->copy_slot(s, d);
        } catch (const std::exception &e) {
            invalidate_slot_state(d);
            throw q4::error(e.what());
        } catch (...) {
            invalidate_slot_state(d);
            throw;
        }
        seqs_[d] = std::move(dst_copy);
    }

    void set_steer(const q4::steer_table &table) override {
        require_models_usable("set_steer");
        try {
            if (gpu_) gpu_->set_steer(table);
            for (auto &st : stages_) st->set_steer(table);
            if (cpu_) cpu_->set_steer(table);
        } catch (const std::exception &e) {
            throw q4::error(e.what());
        }
        has_steer_ = (table.n_embd > 0);
    }

    int64_t seq_len(int32_t seq) const override {
        require_seq(seq);
        return seqs_[static_cast<size_t>(seq)].len;
    }

    // Finding 53: Liveness-only generation token separate from ordinary-use seq_len().
    uint64_t seq_lifetime_id(int32_t seq) const noexcept override {
        if (seq < 0 || static_cast<size_t>(seq) >= seqs_.size()) return 0u;
        const auto &slot = seqs_[static_cast<size_t>(seq)];
        return slot.alive ? slot.lifetime_id : 0u;
    }

    // Finding 53: Generation-safe lifecycle release reporting explicit consumption status so a
    // marked live handle is retried once transient device errors clear, while a consumed handle
    // whose numeric ID has been reused is NEVER double-freed.
    q4::seq_release_status seq_free_checked(int32_t seq, uint64_t expected_lifetime = 0u,
                                            std::string *err_out = nullptr) noexcept override {
        if (err_out) err_out->clear();
        if (seq < 0 || static_cast<size_t>(seq) >= seqs_.size()) {
            return q4::seq_release_status::freed;
        }
        const auto &slot = seqs_[static_cast<size_t>(seq)];
        if (!slot.alive) {
            return q4::seq_release_status::freed;
        }
        if (expected_lifetime != 0u && slot.lifetime_id != expected_lifetime) {
            return q4::seq_release_status::freed;
        }
        const uint64_t pre_gen = slot.lifetime_id;
        try {
            seq_free(seq);
            return q4::seq_release_status::freed;
        } catch (const std::exception &e) {
            if (err_out) {
                try {
                    *err_out = (e.what() && *e.what()) ? std::string(e.what()) : std::string("seq_free failed");
                } catch (...) {
                }
            }
        } catch (...) {
            if (err_out) {
                try {
                    *err_out = "unknown exception during seq_free";
                } catch (...) {
                }
            }
        }
        const auto &post_slot = seqs_[static_cast<size_t>(seq)];
        if (post_slot.alive && post_slot.lifetime_id == pre_gen) {
            return q4::seq_release_status::retained_live;
        }
        return q4::seq_release_status::freed_with_error;
    }

    bool prefix_sharing_enabled() const override {
        if (gpu_) return gpu_->prefix_sharing();
        if (!stages_.empty()) return stages_.front()->prefix_sharing();
        if (cpu_) return cpu_->prefix_sharing();
        return false;
    }

    int64_t seq_attach_shared_prefix(int32_t seq, const int32_t *tokens, int64_t count,
                                     bool /*cvec*/, bool ablate) override {
        require_models_usable("seq_attach_shared_prefix");
        require_seq(seq);
        if (!prefix_sharing_enabled() || !tokens || count <= 1) return 0;
        const uint32_t slot = static_cast<uint32_t>(seq);
        if (seqs_[slot].len != 0) return 0;
        if (count > info_.n_ctx) return 0;

        std::vector<uint32_t> ubuf(static_cast<size_t>(count));
        for (int64_t i = 0; i < count; ++i) {
            if (tokens[i] < 0 || static_cast<uint32_t>(tokens[i]) >= info_.n_vocab) return 0;
            ubuf[static_cast<size_t>(i)] = static_cast<uint32_t>(tokens[i]);
        }

        select_model_slot(slot);
        const bool ab_on = ablate && has_steer_;
        if (gpu_) gpu_->set_ablate_active(ab_on);
        for (auto &st : stages_) st->set_ablate_active(ab_on);
        if (cpu_) cpu_->set_ablate_active(ab_on);

        // P1-22: reserve replay history capacity BEFORE calling attach_shared_prefix.
        seqs_[slot].committed_tokens.reserve(static_cast<size_t>(count));
        uint32_t attached = 0u;
        try {
            if (gpu_) {
                attached = gpu_->attach_shared_prefix(ubuf.data(), static_cast<uint32_t>(count));
            } else if (!stages_.empty()) {
                uint32_t first = stages_.front()->attach_shared_prefix(ubuf.data(), static_cast<uint32_t>(count));
                bool consistent = (first > 0u);
                for (size_t i = 1; i < stages_.size(); ++i) {
                    const uint32_t got = stages_[i]->attach_shared_prefix(ubuf.data(), static_cast<uint32_t>(count));
                    if (got != first) consistent = false;
                }
                if (consistent) {
                    attached = first;
                } else {
                    for (auto &st : stages_) st->reset();
                    attached = 0u;
                }
            } else if (cpu_) {
                attached = cpu_->attach_shared_prefix(ubuf.data(), static_cast<uint32_t>(count));
            }
        } catch (...) {
            try {
                reset_model();
                seqs_[slot].len = 0;
                seqs_[slot].committed_tokens.clear();
                seqs_[slot].has_embd_history = false;
                seqs_[slot].win_active       = false;
                seqs_[slot].win_start        = 0;
                seqs_[slot].win_len          = 0;
            } catch (...) {
                maya::exec::mark_local_unusable_owner_token(unusable_owner_token_, seq);
                invalidate_slot_state(slot);
            }
            return 0;
        }
        seqs_[slot].len = static_cast<int64_t>(attached);
        seqs_[slot].committed_tokens.assign(ubuf.begin(), ubuf.begin() + static_cast<ptrdiff_t>(attached));
        seqs_[slot].has_embd_history = false;
        seqs_[slot].win_active       = false;
        seqs_[slot].win_start        = 0;
        seqs_[slot].win_len          = 0;
        return static_cast<int64_t>(attached);
    }

    void require_models_usable(const char *where) const {
        if (gpu_ && gpu_->is_unusable()) {
            throw q4::error(std::string("module_backend::") + where + ": model quarantined/unusable; rebuild required");
        }
        for (const auto &st : stages_) {
            if (st && st->is_unusable()) {
                throw q4::error(std::string("module_backend::") + where +
                                ": stage model quarantined/unusable; rebuild required");
            }
        }
    }

    q4::append_result append(int32_t seq, const q4::seq_input &in, const q4::append_options &opt) override {
        require_models_usable("append");
        require_seq(seq);
        if (in.n < 0) throw q4::error("append: negative input length");
        if (in.embd != nullptr) {
            if (!bundle_.info.vision_supported) {
                throw q4::error("module " + bundle_.info.module_id +
                                ": embedding inputs (vision) are refused on text-only models");
            }
            if (opt.verify_window) {
                throw q4::error("append: verify_window is not supported with embedding inputs");
            }
            if (in.n == 0) return {};
            const uint32_t slot = static_cast<uint32_t>(seq);
            if (seqs_[slot].len + in.n > info_.n_ctx) {
                throw q4::error("append: sequence length exceeds context");
            }
            if (opt.cancel && opt.cancel->load(std::memory_order_relaxed)) {
                return {};
            }
            select_model_slot(slot);
            ensure_cold_uploaded_and_maybe_unmap();
            const bool ab_on = opt.ablate && has_steer_;
            if (gpu_) gpu_->set_ablate_active(ab_on);
            for (auto &st : stages_) st->set_ablate_active(ab_on);
            if (cpu_) cpu_->set_ablate_active(ab_on);
            if (opt.logits_out) opt.logits_out->clear();
            if (opt.argmax_out) opt.argmax_out->clear();

            struct cancel_guard {
                plugin_backend *self;
                explicit cancel_guard(plugin_backend *s, const std::atomic<bool> *c) : self(s) {
                    if (self->gpu_) self->gpu_->set_cancel_flag(c);
                    for (auto &st : self->stages_) st->set_cancel_flag(c);
                    if (self->cpu_) self->cpu_->set_cancel_flag(c);
                }
                ~cancel_guard() {
                    if (self->gpu_) self->gpu_->set_cancel_flag(nullptr);
                    for (auto &st : self->stages_) st->set_cancel_flag(nullptr);
                    if (self->cpu_) self->cpu_->set_cancel_flag(nullptr);
                }
            } cg(this, opt.cancel);

            const uint32_t pre_pos = static_cast<uint32_t>(seqs_[slot].len);
            std::vector<uint8_t> pre_state;
            if (opt.cancel != nullptr && pre_pos > 0u) {
                encode_fixed_state(pre_state);
            }
            std::vector<float> row;
            bool device_mutated = false;
            try {
                device_mutated = true;
                if (gpu_) {
                    row = gpu_->forward_embd(in.embd, static_cast<uint32_t>(in.n));
                } else if (!stages_.empty()) {
                    run_multigpu_embd_step(in.embd, static_cast<uint32_t>(in.n), &row);
                } else if (cpu_) {
                    row = cpu_->forward_embd(in.embd, static_cast<uint32_t>(in.n));
                } else {
                    device_mutated = false;
                    throw std::runtime_error("embedding input: no active executor");
                }
            } catch (const q4::request_cancelled &) {
                try {
                    rollback_cancelled_step(slot, pre_pos, pre_state);
                } catch (...) {
                }
                if (active_model_diverged_or_poisoned(slot)) {
                    maya::exec::mark_local_unusable_owner_token(unusable_owner_token_, seq);
                    invalidate_slot_state(slot);
                }
                return {};
            } catch (const std::exception &e) {
                if (device_mutated || active_model_diverged_or_poisoned(slot)) {
                    maya::exec::mark_local_unusable_owner_token(unusable_owner_token_, seq);
                    invalidate_slot_state(slot);
                }
                throw q4::error(e.what());
            } catch (...) {
                if (device_mutated) invalidate_slot_state(slot);
                throw;
            }
            seqs_[slot].len += in.n;
            seqs_[slot].has_embd_history = true;
            seqs_[slot].committed_tokens.clear();
            seqs_[slot].win_active       = false;
            seqs_[slot].win_start        = 0;
            seqs_[slot].win_len          = 0;
            counters_.inputs += static_cast<uint64_t>(in.n);
            q4::append_result res;
            res.n_done = in.n;
            if (opt.logits == q4::logits_mode::last) {
                if (opt.logits_out) {
                    *opt.logits_out = std::move(row);
                } else if (opt.argmax_out) {
                    opt.argmax_out->push_back(q4::greedy_pick(row.data(), info_.n_vocab));
                }
            }
            return res;
        }
        if (in.n == 0) return {};
        if (!in.tokens) throw q4::error("append: null token pointer");
        // P0-07 / P1-15: refuse unsupported verification-window requests (including verify_window
        // combined with last/none output mode, snap_at, lm_head_on_lead, DS4 TP, or GLM53 1-row)
        // cleanly BEFORE advancing any stage or mutating sequence state.
        validate_verify_window_request(opt, in.n);
        const uint32_t slot = static_cast<uint32_t>(seq);
        const int64_t base_len = seqs_[slot].len;
        if (base_len + in.n > info_.n_ctx) {
            throw q4::error("append: sequence length exceeds context");
        }
        for (size_t i = 0; i < opt.snap_at.size(); ++i) {
            const int64_t p = opt.snap_at[i];
            if (p <= base_len || p > base_len + in.n) {
                throw q4::error("append: snap_at position out of range");
            }
            if (i > 0 && p <= opt.snap_at[i - 1u]) {
                throw q4::error("append: snap_at positions must be strictly ascending");
            }
        }
        for (int64_t i = 0; i < in.n; ++i) {
            if (in.tokens[i] < 0 || static_cast<uint32_t>(in.tokens[i]) >= info_.n_vocab) {
                throw q4::error("append: token id out of vocabulary range");
            }
        }

        select_model_slot(slot);
        // P0-10: verify host replay history matches device position before submitting work;
        // discard stale host replay history rather than ever replaying shifted tokens.
        reconcile_replay_history_with_device(slot);
        // P1-22: reserve host replay history capacity BEFORE submitting any device work so
        // post-mutation host updates cannot fail with bad_alloc.
        if (!seqs_[slot].has_embd_history) {
            seqs_[slot].committed_tokens.reserve(seqs_[slot].committed_tokens.size() + static_cast<size_t>(in.n));
        }
        ensure_cold_uploaded_and_maybe_unmap();
        const bool ab_on = opt.ablate && has_steer_;
        if (gpu_) gpu_->set_ablate_active(ab_on);
        for (auto &st : stages_) st->set_ablate_active(ab_on);
        if (cpu_) cpu_->set_ablate_active(ab_on);

        const bool want_all = opt.logits == q4::logits_mode::all;
        const bool want_last = opt.logits == q4::logits_mode::last;
        const bool want_argmax = want_last && opt.argmax_out != nullptr && opt.logits_out == nullptr;
        const bool want_all_argmax = want_all && opt.argmax_out != nullptr && opt.logits_out == nullptr;
        const bool can_batch_all =
            want_all && opt.snap_at.empty() && info_.verify_window >= 2 &&
            (gpu_ != nullptr || (!stages_.empty() && !lm_head_on_lead_) || cpu_ != nullptr);
        const bool glm53_large_vram = (bundle_.info.module_id == "glm53") && !glm53_tp_active_ &&
                                      gpu_ != nullptr && gpu_->device_info().mem_total >= (UINT64_C(48) << 30);
        const int64_t default_cap = (bundle_.info.module_id == "glm53")
                                        ? (glm53_tp_active_ ? 64 : (glm53_large_vram ? 512 : 128))
                                        : 512;
        int64_t step_cap = opt.chunk > 0 ? std::min<int64_t>(opt.chunk, 4096) : default_cap;
        if (bundle_.info.module_id == "ds4") {
            uint32_t ds4_exl3_cap = UINT32_MAX;
            if (gpu_ && gpu_->ds4_has_exl3_experts()) {
                ds4_exl3_cap = std::min(ds4_exl3_cap, gpu_->ds4_exl3_effective_prefill_chunk());
            } else if (!stages_.empty()) {
                for (const auto &st : stages_) {
                    if (st && st->ds4_has_exl3_experts()) {
                        ds4_exl3_cap = std::min(ds4_exl3_cap, st->ds4_exl3_effective_prefill_chunk());
                    }
                }
            }
            if (ds4_exl3_cap != UINT32_MAX && ds4_exl3_cap >= 1u &&
                step_cap > static_cast<int64_t>(ds4_exl3_cap)) {
                step_cap = static_cast<int64_t>(ds4_exl3_cap);
            }
        }

        if (opt.top_out) opt.top_out->clear();
        if (opt.logits_out) opt.logits_out->clear();
        if (opt.argmax_out) opt.argmax_out->clear();

        if (want_all && opt.logits_out) {
            opt.logits_out->reserve(static_cast<size_t>(in.n) * info_.n_vocab);
        }
        if (want_all_argmax && opt.argmax_out) {
            opt.argmax_out->reserve(static_cast<size_t>(in.n));
        }

        q4::append_result res;
        std::vector<uint32_t> ubuf;
        std::vector<float> last_logits;
        int32_t last_argmax = -1;
        bool have_argmax = false;

        struct cancel_guard {
            plugin_backend *self;
            explicit cancel_guard(plugin_backend *s, const std::atomic<bool> *c) : self(s) {
                if (self->gpu_) self->gpu_->set_cancel_flag(c);
                for (auto &st : self->stages_) st->set_cancel_flag(c);
                if (self->cpu_) self->cpu_->set_cancel_flag(c);
            }
            ~cancel_guard() {
                if (self->gpu_) self->gpu_->set_cancel_flag(nullptr);
                for (auto &st : self->stages_) st->set_cancel_flag(nullptr);
                if (self->cpu_) self->cpu_->set_cancel_flag(nullptr);
            }
        } cg(this, opt.cancel);

        int64_t done = 0;
        size_t next_snap = 0;
        uint32_t cancel_pre_pos = static_cast<uint32_t>(seqs_[slot].len);
        std::vector<uint8_t> cancel_pre_state;
        int32_t cancel_pre_rp_id = -1;
        int32_t last_taken_rp_id = -1;
        uint32_t last_taken_rp_pos = 0u;
        bool device_mutated = false;
        const bool cancel_uses_replay =
            ((info_.mtp || has_native_spec() || bundle_.info.dfly2_active) || (in.n == 1 && !opt.verify_window)) &&
            !seqs_[slot].has_embd_history;
        auto arm_cancel_snapshot = [&]() {
            cancel_pre_pos   = static_cast<uint32_t>(seqs_[slot].len);
            cancel_pre_rp_id = -1;
            cancel_pre_state.clear();
            if (opt.cancel != nullptr && cancel_pre_pos > 0u) {
                if (cancel_uses_replay && seqs_[slot].committed_tokens.size() == static_cast<size_t>(cancel_pre_pos)) {
                    return;
                }
                if (last_taken_rp_id >= 0 && last_taken_rp_pos == cancel_pre_pos) {
                    cancel_pre_rp_id = last_taken_rp_id;
                    return;
                }
                encode_fixed_state(cancel_pre_state);
            }
        };
        try {
            if (opt.cancel && opt.cancel->load(std::memory_order_relaxed)) {
                return res;
            }
            if (can_batch_all && (!opt.verify_window || in.n <= info_.verify_window)) {
                arm_cancel_snapshot();
                ubuf.resize(static_cast<size_t>(in.n));
                for (int64_t i = 0; i < in.n; ++i) {
                    ubuf[static_cast<size_t>(i)] = static_cast<uint32_t>(in.tokens[i]);
                }
                device_mutated = true;
                if (!stages_.empty()) {
                    run_multigpu_step_all(ubuf.data(), static_cast<uint32_t>(in.n), opt.verify_window,
                                          opt.logits_out, opt.argmax_out);
                } else if (gpu_) {
                    gpu_->forward_all(ubuf.data(), static_cast<uint32_t>(in.n), opt.verify_window,
                                      opt.logits_out, opt.argmax_out);
                } else {
                    cpu_->forward_all(ubuf.data(), static_cast<uint32_t>(in.n), opt.verify_window,
                                      opt.logits_out, opt.argmax_out);
                }
                done = in.n;
                seqs_[slot].len += in.n;
                if (!seqs_[slot].has_embd_history) {
                    seqs_[slot].committed_tokens.insert(seqs_[slot].committed_tokens.end(), ubuf.begin(), ubuf.end());
                }
                if (opt.verify_window) {
                    seqs_[slot].win_active = true;
                    seqs_[slot].win_start  = base_len;
                    seqs_[slot].win_len    = in.n;
                } else {
                    seqs_[slot].win_active = false;
                    seqs_[slot].win_start  = 0;
                    seqs_[slot].win_len    = 0;
                }
                counters_.inputs += static_cast<uint64_t>(in.n);
                res.n_done = done;
                return res;
            }
            while (done < in.n) {
                if (opt.cancel && opt.cancel->load(std::memory_order_relaxed)) {
                    return res;
                }
                arm_cancel_snapshot();
                int64_t take = want_all ? 1 : std::min<int64_t>(step_cap, in.n - done);
                uint32_t pipe_chunk = 0u;
                if (!stages_.empty() && stages_.size() == 2u && !want_all && !opt.cancel &&
                    next_snap >= opt.snap_at.size() && !glm53_tp_active_ && !ds4_tp_active_ &&
                    !nc_tp_active_ && !hy4_tp_active_ && !lm_head_on_lead_ &&
                    stages_.front()->is_glm53_real()) {
                    int64_t eff_pc = std::min<int64_t>(step_cap, 2048);
                    if (const char *pe = std::getenv("MAYA_Q4_PIPELINE_CHUNK")) {
                        const int v = std::atoi(pe);
                        if (v >= 256 && v <= 2048) eff_pc = v;
                    }
                    if (eff_pc >= 256 && (in.n - done) > eff_pc) {
                        take       = in.n - done;
                        pipe_chunk = static_cast<uint32_t>(eff_pc);
                    }
                }
                if (next_snap < opt.snap_at.size()) {
                    const int64_t to_snap = opt.snap_at[next_snap] - (base_len + done);
                    if (to_snap > 0 && to_snap < take) take = to_snap;
                }
                const bool is_final = (done + take == in.n);
                if (!stages_.empty()) {
                    ubuf.resize(static_cast<size_t>(take));
                    for (int64_t i = 0; i < take; ++i) {
                        ubuf[static_cast<size_t>(i)] = static_cast<uint32_t>(in.tokens[done + i]);
                    }
                    device_mutated = true;
                    if ((want_argmax && is_final && take == 1) || (want_all_argmax && take == 1)) {
                        uint32_t best = 0;
                        run_multigpu_step(ubuf.data(), 1u, /*want_argmax=*/true, /*want_logits=*/false, &best, nullptr);
                        if (want_all_argmax) {
                            opt.argmax_out->push_back(static_cast<int32_t>(best));
                        } else {
                            last_argmax = static_cast<int32_t>(best);
                            have_argmax = true;
                        }
                    } else {
                        std::vector<float> row;
                        const bool need_row = (want_all && opt.logits_out != nullptr) || (want_last && is_final);
                        run_multigpu_step(ubuf.data(), static_cast<uint32_t>(take), /*want_argmax=*/false,
                                          /*want_logits=*/need_row, nullptr, need_row ? &row : nullptr, pipe_chunk);
                        if (want_all && opt.logits_out) {
                            opt.logits_out->insert(opt.logits_out->end(), row.begin(), row.end());
                            if (opt.argmax_out) {
                                opt.argmax_out->push_back(q4::greedy_pick(row.data(), info_.n_vocab));
                            }
                        } else if (want_last && is_final) {
                            last_logits = std::move(row);
                        }
                    }
                } else if (((want_argmax && is_final) || want_all_argmax) && take == 1 && gpu_) {
                    const uint32_t tok = static_cast<uint32_t>(in.tokens[done]);
                    device_mutated = true;
                    const int32_t best = static_cast<int32_t>(gpu_->forward_argmax(tok));
                    if (want_all_argmax) {
                        opt.argmax_out->push_back(best);
                    } else {
                        last_argmax = best;
                        have_argmax = true;
                    }
                } else {
                    ubuf.resize(static_cast<size_t>(take));
                    for (int64_t i = 0; i < take; ++i) {
                        ubuf[static_cast<size_t>(i)] = static_cast<uint32_t>(in.tokens[done + i]);
                    }
                    device_mutated = true;
                    std::vector<float> row =
                        gpu_ ? gpu_->forward(ubuf.data(), static_cast<uint32_t>(take), opt.allow_prefix_attach)
                             : cpu_->forward(ubuf.data(), static_cast<uint32_t>(take), opt.allow_prefix_attach);
                    if (want_all && opt.logits_out) {
                        opt.logits_out->insert(opt.logits_out->end(), row.begin(), row.end());
                        if (opt.argmax_out) {
                            opt.argmax_out->push_back(q4::greedy_pick(row.data(), info_.n_vocab));
                        }
                    } else if (want_all_argmax && opt.argmax_out) {
                        opt.argmax_out->push_back(q4::greedy_pick(row.data(), info_.n_vocab));
                    } else if (want_last && is_final) {
                        last_logits = std::move(row);
                    }
                }
                if (!seqs_[slot].has_embd_history) {
                    for (int64_t ti = 0; ti < take; ++ti) {
                        seqs_[slot].committed_tokens.push_back(static_cast<uint32_t>(in.tokens[done + ti]));
                    }
                }
                done += take;
                seqs_[slot].len += take;
                seqs_[slot].win_active = false;
                seqs_[slot].win_start  = 0;
                seqs_[slot].win_len    = 0;
                counters_.inputs += static_cast<uint64_t>(take);
                res.n_done = done;
                if (next_snap < opt.snap_at.size() && seqs_[slot].len == opt.snap_at[next_snap]) {
                    res.snaps.push_back(rp_take(seq));
                    last_taken_rp_id  = res.snaps.back().id;
                    last_taken_rp_pos = static_cast<uint32_t>(seqs_[slot].len);
                    ++next_snap;
                }
                if (opt.progress && !opt.progress(done, in.n)) {
                    return res;
                }
            }
        } catch (const q4::request_cancelled &) {
            // Finding 02(c)/F21(a)/F54: When cpu_model has already diverged (e.g. automatic prefix attach)
            // or quarantined its active slot on cancellation, preserve the quarantine & mark seq unusable
            // rather than wiping it via rollback_cancelled_step().
            if (cpu_ != nullptr && active_model_diverged_or_poisoned(slot)) {
                for (const auto &sp : res.snaps) rp_free(sp.id);
                maya::exec::mark_local_unusable_owner_token(unusable_owner_token_, seq);
                invalidate_slot_state(slot);
                return res;
            }
            try {
                if (cancel_pre_rp_id >= 0) {
                    auto rit = rps_.find(cancel_pre_rp_id);
                    if (rit != rps_.end()) {
                        rollback_cancelled_step(slot, cancel_pre_pos, rit->second.bytes);
                    } else {
                        rollback_cancelled_step(slot, cancel_pre_pos, cancel_pre_state);
                    }
                } else {
                    rollback_cancelled_step(slot, cancel_pre_pos, cancel_pre_state);
                }
            } catch (...) {
                for (const auto &sp : res.snaps) rp_free(sp.id);
                if (active_model_diverged_or_poisoned(slot)) {
                    maya::exec::mark_local_unusable_owner_token(unusable_owner_token_, seq);
                    invalidate_slot_state(slot);
                }
                throw;
            }
            // Finding 02(c): If model advanced (e.g. automatic prefix attach) or got quarantined
            // before cancellation unwound, mark seq unusable so seq_len() never disagrees with model position.
            if (active_model_diverged_or_poisoned(slot)) {
                maya::exec::mark_local_unusable_owner_token(unusable_owner_token_, seq);
                invalidate_slot_state(slot);
            }
            return res;
        } catch (const std::exception &e) {
            if (device_mutated || active_model_diverged_or_poisoned(slot)) {
                maya::exec::mark_local_unusable_owner_token(unusable_owner_token_, seq);
                invalidate_slot_state(slot);
            }
            for (const auto &sp : res.snaps) rp_free(sp.id);
            throw q4::error(e.what());
        } catch (...) {
            if (device_mutated) invalidate_slot_state(slot);
            for (const auto &sp : res.snaps) rp_free(sp.id);
            throw;
        }

        if (want_last) {
            if (opt.logits_out) {
                *opt.logits_out = std::move(last_logits);
            } else if (opt.argmax_out) {
                if (have_argmax) {
                    opt.argmax_out->push_back(last_argmax);
                } else {
                    opt.argmax_out->push_back(q4::greedy_pick(last_logits.data(), info_.n_vocab));
                }
            }
        }
        return res;
    }

    q4::restore_point rp_take(int32_t seq) override {
        require_models_usable("rp_take");
        require_seq(seq);
        const uint32_t slot = static_cast<uint32_t>(seq);
        if (seqs_[slot].len <= 0) {
            throw q4::error("rp_take: sequence is empty");
        }
        select_model_slot(slot);
        rp_entry ent;
        ent.pos = seqs_[slot].len;
        try {
            encode_fixed_state(ent.bytes);
        } catch (const std::exception &e) {
            throw q4::error(e.what());
        }
        const int32_t id = next_rp_id_++;
        q4::restore_point rp{};
        rp.id = id;
        rp.pos = ent.pos;
        rp.bytes = static_cast<uint64_t>(ent.bytes.size());
        rps_.emplace(id, std::move(ent));
        return rp;
    }

    void rp_free(int32_t rp) override {
        rps_.erase(rp);
    }

    void seq_restore(int32_t seq, int32_t rp) override {
        require_models_usable("seq_restore");
        require_seq(seq);
        auto it = rps_.find(rp);
        if (it == rps_.end()) throw q4::error("seq_restore: unknown restore point");
        const uint32_t slot = static_cast<uint32_t>(seq);
        if (it->second.pos > seqs_[slot].len) {
            throw q4::error("seq_restore: restore point is past sequence length");
        }
        select_model_slot(slot);
        try {
            decode_fixed_state(it->second.bytes.data(), it->second.bytes.size());
        } catch (const std::exception &e) {
            throw q4::error(e.what());
        }
        const int64_t prev_len = seqs_[slot].len;
        seqs_[slot].len = it->second.pos;
        if (!seqs_[slot].has_embd_history &&
            seqs_[slot].committed_tokens.size() == static_cast<size_t>(prev_len) &&
            static_cast<size_t>(it->second.pos) <= seqs_[slot].committed_tokens.size()) {
            seqs_[slot].committed_tokens.resize(static_cast<size_t>(it->second.pos));
        } else if (it->second.pos > 0) {
            // P0-10: never resize a mismatched replay vector; discard stale history instead.
            seqs_[slot].has_embd_history = true;
            seqs_[slot].committed_tokens.clear();
        } else {
            seqs_[slot].has_embd_history = false;
            seqs_[slot].committed_tokens.clear();
        }
        seqs_[slot].win_active = false;
        seqs_[slot].win_start  = 0;
        seqs_[slot].win_len    = 0;
    }

    bool state_io() const override { return true; }

    void seq_write(int32_t seq, std::vector<uint8_t> &out) const override {
        require_models_usable("seq_write");
        require_seq(seq);
        const uint32_t slot = static_cast<uint32_t>(seq);
        const_cast<plugin_backend *>(this)->select_model_slot(slot);
        try {
            encode_full_state(out);
        } catch (const std::exception &e) {
            throw q4::error(e.what());
        }
    }

    void seq_read(int32_t seq, const uint8_t *data, size_t n) override {
        require_models_usable("seq_read");
        require_seq(seq);
        if (!data || n == 0) throw q4::error("seq_read: empty buffer");
        const uint32_t slot = static_cast<uint32_t>(seq);
        uint32_t pos = 0;
        try {
            pos = maya::exec::peek_state_position(data, n, maya::exec::kMagicQ4RS);
        } catch (const std::exception &e) {
            throw q4::error(e.what());
        }
        if (static_cast<int64_t>(pos) > info_.n_ctx) {
            throw q4::error("seq_read: state length exceeds context");
        }
        select_model_slot(slot);
        try {
            decode_full_state(data, n);
        } catch (const std::exception &e) {
            throw q4::error(e.what());
        }
        seqs_[slot].len              = static_cast<int64_t>(pos);
        seqs_[slot].committed_tokens.clear();
        seqs_[slot].has_embd_history = (pos > 0u);
        seqs_[slot].win_active       = false;
        seqs_[slot].win_start        = 0;
        seqs_[slot].win_len          = 0;
    }

    void rp_write(int32_t rp, std::vector<uint8_t> &out) const override {
        auto it = rps_.find(rp);
        if (it == rps_.end()) throw q4::error("rp_write: unknown restore point");
        out.insert(out.end(), it->second.bytes.begin(), it->second.bytes.end());
    }

    q4::restore_point rp_read(const uint8_t *data, size_t n) override {
        require_models_usable("rp_read");
        if (!data || n == 0) throw q4::error("rp_read: empty buffer");
        uint32_t pos = 0;
        try {
            pos = validate_fixed_state(data, n);
        } catch (const std::exception &e) {
            throw q4::error(e.what());
        }
        if (pos == 0 || static_cast<int64_t>(pos) > info_.n_ctx) {
            throw q4::error("rp_read: invalid restore point position");
        }
        rp_entry ent;
        ent.pos = static_cast<int64_t>(pos);
        ent.bytes.assign(data, data + n);
        const int32_t id = next_rp_id_++;
        q4::restore_point rp{};
        rp.id = id;
        rp.pos = ent.pos;
        rp.bytes = static_cast<uint64_t>(ent.bytes.size());
        rps_.emplace(id, std::move(ent));
        return rp;
    }

    uint64_t vision_lend_cap() const override {
        if (!bundle_.info.vision_supported) return 0;
        if (gpu_) return gpu_->vision_lend_cap();
        if (!stages_.empty()) return stages_[vision_stage_idx_]->vision_lend_cap();
        if (cpu_vision_rt_) {
            return cpu_vision_rt_->lender().available() + cpu_vision_rt_->lender().lent_bytes();
        }
        return 0;
    }

    uint64_t vision_lend(uint64_t requested_bytes) override {
        require_models_usable("vision_lend");
        if (!bundle_.info.vision_supported) return 0;
        if (gpu_) return gpu_->vision_lend(requested_bytes);
        if (!stages_.empty()) return stages_[vision_stage_idx_]->vision_lend(requested_bytes);
        if (cpu_vision_rt_) return cpu_vision_rt_->vlend(requested_bytes);
        return 0;
    }

    uint64_t vision_reclaim(uint64_t requested_bytes) override {
        require_models_usable("vision_reclaim");
        if (!bundle_.info.vision_supported) return 0;
        if (gpu_) return gpu_->vision_reclaim(requested_bytes);
        if (!stages_.empty()) return stages_[vision_stage_idx_]->vision_reclaim(requested_bytes);
        if (cpu_vision_rt_) return cpu_vision_rt_->vreclaim(requested_bytes);
        return 0;
    }

    bool vision_encode_image(const q4::rgb_image &picture, int32_t p0, q4::vision_output &out,
                             const std::atomic<bool> *cancel = nullptr) override {
        require_models_usable("vision_encode_image");
        last_vision_encode_used_gpu_ = false;
        if (!bundle_.info.vision_supported) return false;
        if (gpu_ && gpu_->has_mmproj()) {
            out = gpu_->encode_image(picture, p0, cancel);
            last_vision_encode_used_gpu_ = gpu_->vision_last_encode_used_gpu();
            return true;
        }
        if (!stages_.empty() && stages_[vision_stage_idx_]->has_mmproj()) {
            const uint64_t gen_before = stages_[vision_stage_idx_]->expert_residency_generation();
            struct TpGenSync {
                TpGraphCoordinator                                 *coord;
                std::vector<std::unique_ptr<maya::e2e::gpu_model>> *stages;
                maya::e2e::gpu_model                               *st;
                uint64_t                                            before;
                ~TpGenSync() noexcept {
                    if (st && st->expert_residency_generation() != before) {
                        if (coord) coord->bump_generation();
                        if (stages) {
                            for (auto &s : *stages) {
                                if (s) s->invalidate_cached_graphs();
                            }
                        }
                    }
                }
            } tp_sync{tp_graph_coord_.get(), &stages_, stages_[vision_stage_idx_].get(), gen_before};
            out = stages_[vision_stage_idx_]->encode_image(picture, p0, cancel);
            last_vision_encode_used_gpu_ = stages_[vision_stage_idx_]->vision_last_encode_used_gpu();
            return true;
        }
        return false;
    }

    bool vision_last_encode_used_gpu() const override {
        return last_vision_encode_used_gpu_;
    }

    bool grouped_verify() const override {
        return info_.n_seq_max > 1 && info_.verify_window >= 2 &&
               (gpu_ != nullptr || !stages_.empty() || cpu_ != nullptr);
    }

    BatchDecodeResult multigpu_decode_batch(const std::vector<BatchDecodeItem> &items) {
        const auto val = validate_batch_decode_items(items, static_cast<uint32_t>(info_.n_vocab),
                                                     "module_backend(stages)::decode_batch");
        BatchDecodeResult out;
        out.active_mask  = val.active_mask;
        out.active_count = static_cast<uint32_t>(val.active_idx.size());
        out.logits.resize(items.size());
        out.argmax.assign(items.size(), UINT32_MAX);
        for (size_t idx : val.active_idx) {
            const auto &it = items[idx];
            select_model_slot(it.slot);
            const bool ab_on = it.ablate && has_steer_;
            for (auto &st : stages_) st->set_ablate_active(ab_on);
            if (it.want_logits) {
                run_multigpu_step(&it.token, 1u, /*want_argmax=*/false, /*want_logits=*/true, nullptr, &out.logits[idx]);
                out.argmax[idx] = greedy_argmax_row(out.logits[idx].data(), static_cast<uint32_t>(info_.n_vocab));
            } else {
                uint32_t best = 0u;
                run_multigpu_step(&it.token, 1u, /*want_argmax=*/true, /*want_logits=*/false, &best, nullptr);
                out.argmax[idx] = best;
            }
        }
        return out;
    }

    BatchMtpVerifyResult multigpu_verify_batch(const std::vector<BatchMtpVerifyItem> &items, bool auto_rewind) {
        uint32_t active_slot = 0u;
        bool active_ablate = false;
        VerifyBatchCallbacks cb{};
        cb.owner_token     = unusable_owner_token_;
        cb.get_active_slot = [&]() { return active_slot; };
        cb.get_ablate      = [&]() { return active_ablate; };
        cb.select_slot     = [&](uint32_t s) {
            active_slot = s;
            select_model_slot(s);
        };
        cb.set_ablate      = [&](bool on) {
            active_ablate = on;
            for (auto &st : stages_) st->set_ablate_active(on);
        };
        cb.get_position    = [&]() { return stages_.front()->position(); };
        cb.forward_all     = [&](const uint32_t *toks, uint32_t cnt, bool rec_win,
                                 std::vector<float> *lout, std::vector<int32_t> *aout) {
            const int64_t pre_pos = static_cast<int64_t>(stages_.front()->position());
            run_multigpu_step_all(toks, cnt, rec_win, lout, aout);
            if (active_slot < seqs_.size()) {
                if (rec_win && cnt > 0u) {
                    seqs_[active_slot].win_active = true;
                    seqs_[active_slot].win_start  = pre_pos;
                    seqs_[active_slot].win_len    = static_cast<int64_t>(cnt);
                } else {
                    seqs_[active_slot].win_active = false;
                    seqs_[active_slot].win_start  = 0;
                    seqs_[active_slot].win_len    = 0;
                }
            }
        };
        cb.window_keep     = [&](uint32_t keep_pos) {
            if (active_slot < seqs_.size()) {
                const auto &sl = seqs_[active_slot];
                if (!sl.win_active) {
                    if (keep_pos != stages_.front()->position()) {
                        throw q4::error("window_keep: no active verification window");
                    }
                } else {
                    if (static_cast<int64_t>(keep_pos) < sl.win_start ||
                        static_cast<int64_t>(keep_pos) > sl.win_start + sl.win_len) {
                        throw q4::error("window_keep: keep_len outside active verification window");
                    }
                    if (bundle_.info.module_id == "nemochonk" &&
                        static_cast<int64_t>(keep_pos) <= sl.win_start) {
                        throw q4::error("window_keep: zero-new-row keep is not supported on NemoChonk "
                                        "without pre-window recurrent/draft snapshots");
                    }
                }
            }
            run_multigpu_window_keep(keep_pos);
            if (active_slot < seqs_.size()) {
                seqs_[active_slot].win_active = false;
                seqs_[active_slot].win_start  = 0;
                seqs_[active_slot].win_len    = 0;
            }
        };
        // Finding 46/50: Multi-GPU staged verify starts from local slot/ablation guesses and
        // lacks verified stage-wide cancel/rollback/isolation bindings; decline cleanly
        // pre-mutation so append_batch falls back to serial q4::backend::append_batch.
        if (!cb.save_pre_image || !cb.restore_pre_image || !cb.set_cancel_flag ||
            !cb.invalidate_slot || !cb.quarantine_slot) {
            throw maya::exec::BatchGroupUnsupportedException(
                "module_backend(stages)::verify_batch_mtp: multi-GPU staged grouped verify requires verified stage-wide rollback and slot bindings");
        }
        return run_verify_batch_mtp(items, static_cast<uint32_t>(info_.n_vocab), auto_rewind,
                                    "module_backend(stages)::verify_batch_mtp", cb);
    }

    PluginBatchOps make_batch_ops() {
        PluginBatchOps ops{};
        ops.info        = &info_;
        ops.has_steer   = has_steer_;
        ops.owner_token = unusable_owner_token_;
        ops.require_seq = [this](int32_t s) { require_seq(s); };
        ops.get_seq_len = [this](int32_t s) { return seqs_[static_cast<size_t>(s)].len; };
        ops.add_seq_len = [this](int32_t s, int64_t d) { seqs_[static_cast<size_t>(s)].len += d; };
        ops.decode_batch = [this](const std::vector<BatchDecodeItem> &items) {
            if (!stages_.empty()) return multigpu_decode_batch(items);
            return gpu_ ? gpu_->decode_batch(items) : cpu_->decode_batch(items);
        };
        ops.verify_batch = [this](const std::vector<BatchMtpVerifyItem> &items, bool ar) {
            if (!stages_.empty()) return multigpu_verify_batch(items, ar);
            return gpu_ ? gpu_->verify_batch_mtp(items, ar) : cpu_->verify_batch_mtp(items, ar);
        };
        return ops;
    }

    void step_batch(const std::vector<q4::step_input> &in) override {
        require_models_usable("step_batch");
        if (!gpu_ && stages_.empty() && !cpu_) {
            q4::backend::step_batch(in);
            return;
        }
        // P0-08 / P0-10 / P1-22: match parallel_batch.cpp's active filter (seq >= 0 && logits_out != nullptr)
        // so skipped entries NEVER mutate host window metadata or replay history, reserve replay history
        // capacity BEFORE device dispatch, and update host state ONLY when entries actually commit.
        std::vector<const q4::step_input *> active_entries;
        active_entries.reserve(in.size());
        std::unordered_map<int32_t, size_t> slot_counts;
        std::unordered_map<int32_t, int64_t> pre_lens;
        for (const auto &it : in) {
            if (it.seq < 0 || it.logits_out == nullptr) continue;
            require_seq(it.seq);
            const size_t idx = static_cast<size_t>(it.seq);
            active_entries.push_back(&it);
            ++slot_counts[it.seq];
            if (pre_lens.find(it.seq) == pre_lens.end()) {
                pre_lens.emplace(it.seq, seqs_[idx].len);
            }
        }
        if (active_entries.empty()) return;
        for (const auto &kv : slot_counts) {
            auto &sl = seqs_[static_cast<size_t>(kv.first)];
            if (!sl.has_embd_history) {
                sl.committed_tokens.reserve(sl.committed_tokens.size() + kv.second);
            }
        }

        size_t committed_cursor = 0u;
        std::unordered_map<int32_t, int64_t> committed_counts;
        PluginBatchOps ops = make_batch_ops();
        ops.add_seq_len = [this, &active_entries, &committed_cursor, &committed_counts](int32_t s, int64_t d) {
            auto &sl = seqs_[static_cast<size_t>(s)];
            sl.len += d;
            if (d > 0 && committed_cursor < active_entries.size() && active_entries[committed_cursor]->seq == s) {
                const uint32_t tok = static_cast<uint32_t>(active_entries[committed_cursor]->token);
                if (!sl.has_embd_history) {
                    sl.committed_tokens.push_back(tok);
                }
                sl.win_active = false;
                sl.win_start  = 0;
                sl.win_len    = 0;
                committed_counts[s] += d;
                ++committed_cursor;
            }
        };
        try {
            dispatch_plugin_step_batch(in, ops, counters_.inputs);
        } catch (const maya::exec::BatchGroupUnsupportedException &) {
            // Finding 51: Guaranteed pre-mutation decline; execute serial fallback cleanly.
            q4::backend::step_batch(in);
            return;
        } catch (...) {
            for (const auto &kv : slot_counts) {
                const uint32_t slot = static_cast<uint32_t>(kv.first);
                select_model_slot(slot);
                if (!all_stages_match_position(static_cast<uint32_t>(seqs_[slot].len)) ||
                    active_model_diverged_or_poisoned(slot)) {
                    maya::exec::mark_local_unusable_owner_token(unusable_owner_token_, kv.first);
                    invalidate_slot_state(slot);
                }
            }
            throw;
        }
        // P0-10: verify post-step device position increment matches committed entries for every active seq.
        for (const auto &kv : pre_lens) {
            const uint32_t slot = static_cast<uint32_t>(kv.first);
            const int64_t expected_len = kv.second + committed_counts[kv.first];
            select_model_slot(slot);
            if (seqs_[slot].len != expected_len ||
                !all_stages_match_position(static_cast<uint32_t>(expected_len))) {
                maya::exec::mark_local_unusable_owner_token(unusable_owner_token_, kv.first);
                invalidate_slot_state(slot);
                throw q4::error("step_batch: post-step host/device sequence position mismatch");
            }
            reconcile_replay_history_with_device(slot);
        }
    }

    void append_batch(const std::vector<q4::append_entry> &entries) override {
        require_models_usable("append_batch");
        // P1-15: validate verify_window + output mode contract BEFORE dispatching any entry!
        for (const auto &e : entries) {
            if (e.opt.verify_window) {
                if (e.in.embd != nullptr) {
                    throw q4::error("append_batch: verify_window is not supported with embedding inputs");
                }
                validate_verify_window_request(e.opt, e.in.n);
            }
        }
        std::vector<int64_t> pre_lens;
        pre_lens.reserve(entries.size());
        for (const auto &e : entries) {
            if (e.seq >= 0 && static_cast<size_t>(e.seq) < seqs_.size()) {
                auto &sl = seqs_[static_cast<size_t>(e.seq)];
                pre_lens.push_back(sl.len);
                if (e.in.tokens && e.in.n > 0 && !sl.has_embd_history) {
                    // P1-22: reserve replay history capacity BEFORE submitting device work.
                    sl.committed_tokens.reserve(sl.committed_tokens.size() + static_cast<size_t>(e.in.n));
                }
            } else {
                pre_lens.push_back(0);
            }
        }
        bool dispatched = false;
        try {
            if (!gpu_ && stages_.empty() && !cpu_) {
                q4::backend::append_batch(entries);
                return;
            }
            dispatched = dispatch_plugin_append_batch(entries, make_batch_ops(), counters_.inputs);
        } catch (...) {
            for (const auto &e : entries) {
                if (e.seq >= 0 && static_cast<size_t>(e.seq) < seqs_.size()) {
                    const uint32_t slot = static_cast<uint32_t>(e.seq);
                    select_model_slot(slot);
                    if (!all_stages_match_position(static_cast<uint32_t>(seqs_[slot].len)) ||
                        active_model_diverged_or_poisoned(slot)) {
                        maya::exec::mark_local_unusable_owner_token(unusable_owner_token_, e.seq);
                        invalidate_slot_state(slot);
                    }
                }
            }
            throw;
        }
        if (!dispatched) {
            q4::backend::append_batch(entries);
            return;
        }
        for (size_t i = 0; i < entries.size(); ++i) {
            const auto &e = entries[i];
            if (e.seq < 0 || static_cast<size_t>(e.seq) >= seqs_.size()) continue;
            auto &sl = seqs_[static_cast<size_t>(e.seq)];
            if (e.in.tokens && e.in.n > 0 && !sl.has_embd_history) {
                for (int64_t k = 0; k < e.in.n; ++k) {
                    sl.committed_tokens.push_back(static_cast<uint32_t>(e.in.tokens[k]));
                }
            }
            if (e.opt.verify_window && e.in.n > 0) {
                sl.win_active = true;
                sl.win_start  = pre_lens[i];
                sl.win_len    = e.in.n;
            } else {
                sl.win_active = false;
                sl.win_start  = 0;
                sl.win_len    = 0;
            }
        }
    }

    void window_keep(int32_t seq, int64_t keep_len) override {
        require_models_usable("window_keep");
        require_seq(seq);
        if (ds4_tp_active_ || info_.verify_window <= 0) {
            throw q4::error("window_keep: verification window is not supported on this backend configuration");
        }
        const uint32_t slot = static_cast<uint32_t>(seq);
        if (keep_len < 0 || keep_len > seqs_[slot].len) {
            throw q4::error("window_keep: keep_len out of range");
        }
        // P0-08: validate active window & lower bound consistently on host metadata and every
        // owning stage/slot BEFORE mutating any stage.
        if (!seqs_[slot].win_active) {
            if (keep_len != seqs_[slot].len) {
                throw q4::error("window_keep: no active verification window");
            }
        } else {
            if (seqs_[slot].win_start < 0 || seqs_[slot].win_len <= 0 ||
                seqs_[slot].win_start + seqs_[slot].win_len != seqs_[slot].len) {
                throw q4::error("window_keep: inconsistent host verification window metadata");
            }
            if (keep_len < seqs_[slot].win_start) {
                throw q4::error("window_keep: keep_len below active verification window start");
            }
            // P0-08: gpu_model.cpp skips NemoChonk conv/GDP and MTP hidden-row restoration when
            // keep_count == 0 (keep_len <= win_start), leaving rejected recurrent/draft state in place.
            // Refuse zero-new-row keep cleanly on GPU paths without mutating sequence state;
            // cpu_model.cpp carries full pre-window recurrent snapshots (T10 B6/D4) and supports keep=0.
            if (!cpu_ && bundle_.info.module_id == "nemochonk" && keep_len <= seqs_[slot].win_start) {
                throw q4::error("window_keep: zero-new-row keep (keep_len <= win_start) is not supported "
                                "on NemoChonk without pre-window recurrent/draft snapshots");
            }
        }
        select_model_slot(slot);
        if (!all_stages_match_position(static_cast<uint32_t>(seqs_[slot].len))) {
            throw q4::error("window_keep: host/device sequence position mismatch across owning stages");
        }
        const int64_t  prev_len = seqs_[slot].len;
        const uint32_t keep_u32 = static_cast<uint32_t>(keep_len);
        try {
            if (gpu_) {
                gpu_->window_keep(keep_u32);
            } else if (!stages_.empty()) {
                run_multigpu_window_keep(keep_u32);
            }
            if (cpu_) cpu_->window_keep(keep_u32);
        } catch (const std::exception &e) {
            throw q4::error(e.what());
        }
        seqs_[slot].len        = keep_len;
        seqs_[slot].win_active = false;
        seqs_[slot].win_start  = 0;
        seqs_[slot].win_len    = 0;
        if (!seqs_[slot].has_embd_history &&
            seqs_[slot].committed_tokens.size() == static_cast<size_t>(prev_len) &&
            static_cast<size_t>(keep_len) <= seqs_[slot].committed_tokens.size()) {
            seqs_[slot].committed_tokens.resize(static_cast<size_t>(keep_len));
        } else if (keep_len > 0) {
            seqs_[slot].has_embd_history = true;
            seqs_[slot].committed_tokens.clear();
        } else {
            seqs_[slot].has_embd_history = false;
            seqs_[slot].committed_tokens.clear();
        }
    }

    bool dflash_taps() override {
        if (gpu_) return gpu_->dflash_taps_active();
        return !stages_.empty() && !dflash_target_layers_.empty();
    }

    bool dflash_read(int32_t seq, int64_t first, std::vector<float> &out) override {
        require_models_usable("dflash_read");
        require_seq(seq);
        out.clear();
        const uint32_t slot = static_cast<uint32_t>(seq);
        if (gpu_) {
            if (!gpu_->dflash_taps_active()) return false;
            return gpu_->dflash_read_taps_for_slot(slot, first, seqs_[slot].len, out);
        }
        if (stages_.empty() || dflash_target_layers_.empty()) return false;
        const int64_t end_pos = seqs_[slot].len;
        if (first < 0 || end_pos < first) return false;
        if (first == end_pos) return true;
        const size_t n_rows  = static_cast<size_t>(end_pos - first);
        const size_t k_total = dflash_target_layers_.size();
        const size_t E       = static_cast<size_t>(bundle_.info.n_embd);
        out.assign(n_rows * k_total * E, 0.0f);
        std::vector<float> st_buf;
        for (size_t si = 0; si < stages_.size() && si < dflash_stage_tap_slots_.size(); ++si) {
            const auto &slots = dflash_stage_tap_slots_[si];
            if (slots.empty()) continue;
            st_buf.clear();
            if (!stages_[si]->dflash_read_taps_for_slot(slot, first, end_pos, st_buf)) {
                out.clear();
                return false;
            }
            const size_t k_local = slots.size();
            if (st_buf.size() != n_rows * k_local * E) {
                out.clear();
                return false;
            }
            for (size_t r = 0; r < n_rows; ++r) {
                float *dst_row       = out.data() + r * k_total * E;
                const float *src_row = st_buf.data() + r * k_local * E;
                for (size_t kl = 0; kl < k_local; ++kl) {
                    const size_t gslot = slots[kl];
                    std::memcpy(dst_row + gslot * E, src_row + kl * E, E * sizeof(float));
                }
            }
        }
        return true;
    }

    bool configure_dflash_taps(const std::vector<int32_t> &target_layers) {
        require_models_usable("configure_dflash_taps");
        if (gpu_) {
            if (gpu_->configure_dflash_taps(target_layers)) {
                // Reserve headroom for external DFlash2 drafter weights + KV/scratch before preload.
                if (!gpu_->weights_preloaded()) {
                    gpu_->set_external_vram_consumers(0ull, 1024ull << 20);
                }
                return true;
            }
            return false;
        }
        if (stages_.empty() || target_layers.empty()) return false;
        dflash_target_layers_.clear();
        dflash_stage_tap_slots_.assign(stages_.size(), {});
        std::vector<std::vector<int32_t>> stage_layers(stages_.size());
        size_t assigned = 0u;
        for (size_t ti = 0; ti < target_layers.size(); ++ti) {
            const int32_t tl = target_layers[ti];
            bool placed      = false;
            for (size_t si = 0; si < stages_.size(); ++si) {
                if (si < stage_begins_.size() && si < stage_ends_.size() &&
                    tl >= static_cast<int32_t>(stage_begins_[si]) &&
                    tl < static_cast<int32_t>(stage_ends_[si])) {
                    stage_layers[si].push_back(tl);
                    dflash_stage_tap_slots_[si].push_back(ti);
                    placed = true;
                    ++assigned;
                    break;
                }
            }
            if (!placed) {
                dflash_stage_tap_slots_.clear();
                return false;
            }
        }
        if (assigned != target_layers.size()) {
            dflash_stage_tap_slots_.clear();
            return false;
        }
        for (size_t si = 0; si < stages_.size(); ++si) {
            if (!stage_layers[si].empty()) {
                if (!stages_[si]->configure_dflash_taps(stage_layers[si])) {
                    dflash_stage_tap_slots_.clear();
                    return false;
                }
            }
        }
        if (auto *hs = head_stage()) {
            // On glm53-tp, ModuleDFlash2Drafter::init_gpu() allocates weights and KV
            // directly through GPU 0's shared LedgerDevOpsProxy on the same DeviceMemoryLedger
            // (and stages_[0] has zero ExpertPool groups), so adding another 1024 MiB external
            // consumer reserve would double-charge DFlash2 on GPU 0's ledger budget.
            if (!hs->weights_preloaded() && !glm53_tp_active_) {
                hs->set_external_vram_consumers(0ull, 1024ull << 20);
            }
        }
        dflash_target_layers_ = target_layers;
        return true;
    }

    void decode_tok_embd(uint32_t token_id, float *dst) const {
        if (gpu_) {
            gpu_->decode_tok_embd_row(token_id, dst);
            return;
        }
        if (!stages_.empty()) {
            stages_.front()->decode_tok_embd_row(token_id, dst);
            return;
        }
        throw q4::error("module_decode_tok_embd: requires GPU module backend");
    }

    void project_lm_head(const float *hidden_rows, uint32_t count, float *logits_out) {
        require_models_usable("project_lm_head");
        if (gpu_) {
            gpu_->project_lm_head_rows(hidden_rows, count, logits_out);
            return;
        }
        if (auto *hs = head_stage()) {
            hs->project_lm_head_rows(hidden_rows, count, logits_out);
            return;
        }
        throw q4::error("module_project_lm_head: requires GPU module backend");
    }

    bool get_dflash_gpu_ctx(module_dflash_gpu_ctx &out) {
        if (gpu_) {
            const auto c = gpu_->get_dflash_gpu_ctx();
            if (!c.ops) return false;
            out.ops    = c.ops;
            out.dev    = c.dev;
            out.launch = c.launch;
            return true;
        }
        if (auto *hs = head_stage()) {
            const auto c = hs->get_dflash_gpu_ctx();
            if (!c.ops) return false;
            out.ops    = c.ops;
            out.dev    = c.dev;
            out.launch = c.launch;
            return true;
        }
        return false;
    }

    void project_lm_head_dev(const float *d_hidden_rows, uint32_t count, float *logits_out, int32_t *argmax_out) {
        require_models_usable("project_lm_head_dev");
        if (gpu_) {
            gpu_->project_lm_head_rows_dev(d_hidden_rows, count, logits_out, argmax_out);
            return;
        }
        if (auto *hs = head_stage()) {
            hs->project_lm_head_rows_dev(d_hidden_rows, count, logits_out, argmax_out);
            return;
        }
        throw q4::error("module_project_lm_head_dev: requires GPU module backend");
    }

    bool project_lm_head_top_dev(const float *d_hidden_rows, uint32_t count, uint32_t k,
                                 std::vector<int32_t> &ids_out, std::vector<float> &vals_out) {
        require_models_usable("project_lm_head_top_dev");
        if (gpu_) {
            return gpu_->project_lm_head_rows_top_dev(d_hidden_rows, count, k, ids_out, vals_out);
        }
        return false;
    }

    int32_t draft(int32_t seq, int32_t last_token, int32_t n_max, float p_min, std::vector<int32_t> &out) override {
        std::vector<float> p;
        return draft_p(seq, last_token, n_max, p_min, out, p);
    }

    int32_t draft_p(int32_t seq, int32_t last_token, int32_t n_max, float p_min,
                    std::vector<int32_t> &out, std::vector<float> &p_out) override {
        require_models_usable("draft_p");
        require_seq(seq);
        out.clear();
        p_out.clear();
        if (!(info_.mtp || has_native_spec()) || n_max <= 0 || last_token < 0 ||
            static_cast<uint32_t>(last_token) >= info_.n_vocab) {
            return 0;
        }
        const uint32_t slot = static_cast<uint32_t>(seq);
        if (seqs_[slot].drafter_desynced) {
            throw q4::error("draft: drafter state was invalidated by cancel rollback without token history; "
                            "call seq_clear to re-sync");
        }
        select_model_slot(slot);
        try {
            if (gpu_) {
                if (gpu_->has_mtp()) {
                    return gpu_->draft_mtp(static_cast<uint32_t>(last_token), n_max, p_min, out, p_out);
                }
                if (gpu_->has_dspark()) {
                    return gpu_->draft_dspark(static_cast<uint32_t>(last_token), n_max, out, p_out);
                }
            }
            if (auto *hs = head_stage()) {
                return hs->draft_mtp(static_cast<uint32_t>(last_token), n_max, p_min, out, p_out);
            }
            if (cpu_ && cpu_tok_embd_ && cpu_lm_head_ && bundle_.info.n_layer > 0u) {
                const std::vector<float> tap = cpu_->last_tap(bundle_.info.n_layer - 1u);
                if (tap.size() == bundle_.info.n_embd) {
                    if (cpu_dfly2_) {
                        return static_cast<int32_t>(cpu_dfly2_->propose_with_shared_head(
                            tap.data(), static_cast<uint32_t>(last_token), static_cast<uint32_t>(n_max), p_min,
                            cpu_tok_embd_, cpu_lm_head_, out, p_out));
                    }
                    if (cpu_dspark_xs2_) {
                        return static_cast<int32_t>(cpu_dspark_xs2_->propose_tokens(
                            tap.data(), bundle_.info.n_embd, static_cast<uint32_t>(last_token),
                            static_cast<uint32_t>(n_max), p_min, 0.0f, cpu_tok_embd_, cpu_lm_head_, out, p_out));
                    }
                }
            }
        } catch (const std::exception &e) {
            throw q4::error(e.what());
        }
        return 0;
    }

    bool has_native_spec() const override { return gpu_ && gpu_->has_dspark(); }

    bool run_native_spec_greedy(int32_t seq, int32_t first_tok, int64_t max_new,
                                const uint8_t *end_mask, std::vector<int32_t> &out,
                                std::string &stats_line) override {
        require_models_usable("run_native_spec_greedy");
        if (!gpu_ || !gpu_->has_dspark() || max_new <= 0) return false;
        require_seq(seq);
        const uint32_t slot = static_cast<uint32_t>(seq);
        if (seqs_[slot].drafter_desynced) {
            throw q4::error("run_native_spec_greedy: drafter state was invalidated by cancel rollback without "
                            "token history; call seq_clear to re-sync");
        }
        select_model_slot(slot);
        // P1-22: reserve replay history capacity BEFORE submitting native speculative decode work.
        if (!seqs_[slot].has_embd_history) {
            seqs_[slot].committed_tokens.reserve(seqs_[slot].committed_tokens.size() + static_cast<size_t>(max_new));
        }
        out.clear();
        int32_t cur = first_tok;
        out.push_back(cur);
        if (end_mask && cur >= 0 && static_cast<uint32_t>(cur) < info_.n_vocab && end_mask[cur]) {
            stats_line = "DP kept=0 offered=0 ds_kept=0 ds_offered=0 lk_kept=0 lk_offered=0 rounds=0";
            return true;
        }
        uint64_t kept = 0, offered = 0;
        while (static_cast<int64_t>(out.size()) < max_new) {
            const uint32_t rem = static_cast<uint32_t>(max_new - static_cast<int64_t>(out.size()));
            const uint32_t anchor = static_cast<uint32_t>(cur);
            const auto step = gpu_->forward_dspark_auto(anchor, rem);
            kept    += step.accepted;
            offered += step.proposed;
            uint32_t used = 0;
            bool stopped = false;
            for (uint32_t i = 0; i < step.emitted_count && static_cast<int64_t>(out.size()) < max_new; ++i) {
                cur = static_cast<int32_t>(step.emitted[i]);
                out.push_back(cur);
                ++used;
                if (end_mask && cur >= 0 && static_cast<uint32_t>(cur) < info_.n_vocab && end_mask[cur]) {
                    stopped = true;
                    break;
                }
            }
            // Keep final KV & shortconv state bit-exact with draft_off if EOS/max_new stops mid-block
            // via zero-copy on-device shortconv rollback (avoiding per-step D2H save_fixed_state).
            if (used < step.emitted_count) {
                gpu_->rollback_dspark_last_step(step.emitted_count, used);
                if (!seqs_[slot].has_embd_history) {
                    seqs_[slot].committed_tokens.push_back(anchor);
                    for (uint32_t i = 0; i + 1u < used; ++i) {
                        seqs_[slot].committed_tokens.push_back(static_cast<uint32_t>(step.emitted[i]));
                    }
                }
                seqs_[slot].len += static_cast<int64_t>(used);
                counters_.inputs += used;
                break;
            }
            if (!seqs_[slot].has_embd_history) {
                seqs_[slot].committed_tokens.push_back(anchor);
                for (uint32_t i = 0; i + 1u < step.emitted_count; ++i) {
                    seqs_[slot].committed_tokens.push_back(static_cast<uint32_t>(step.emitted[i]));
                }
            }
            seqs_[slot].len += step.emitted_count;
            counters_.inputs += step.emitted_count;
            if (stopped) break;
        }
        stats_line = strf("DP kept=%llu offered=%llu ds_kept=%llu ds_offered=%llu lk_kept=0 lk_offered=0 rounds=0",
                          (unsigned long long) kept, (unsigned long long) offered,
                          (unsigned long long) kept, (unsigned long long) offered);
        return true;
    }

    const loaded_module_info &module_info() const {
        sync_hy4_helper_state();
        return bundle_.info;
    }

private:
    void sync_hy4_helper_state() const {
        if (!hy4_expert_helper_active_ || stages_.empty()) return;
        if (!stages_[0]->hy4_expert_helper_active()) {
            // Deliberate single-stage fallback after a late runtime veto (a full rebuild is required
            // to restore a multi-stage split). Recompute all published plan metadata from active stages.
            hy4_expert_helper_active_   = false;
            info_.gpus                  = static_cast<int>(stages_.size());
            bundle_.info.execution_mode = "single-gpu-fallback";
            split_summary_              = strf("gpu%d=%uL (hy4-expert-helper fallback; rebuild for multi-stage)",
                                               stage_devs_.empty() ? 0 : stage_devs_[0],
                                               bundle_.info.n_layer);
            bundle_.info.split_summary  = split_summary_;
            stages_[0]->set_split_summary(split_summary_);
            if (auto *hs = const_cast<plugin_backend *>(this)->head_stage()) {
                info_.mtp                  = hs->has_mtp();
                bundle_.info.mtp_available = info_.mtp;
                info_.verify_window        = static_cast<int32_t>(hs->verify_window_max());
                const auto dsnap           = hs->dfly2_snap();
                bundle_.info.dfly2_active                  = dsnap.active;
                bundle_.info.dfly2_shares_q6k_head         = dsnap.shares_q6k_head;
                bundle_.info.dfly2_shared_head_bytes_saved = dsnap.shared_head_bytes_saved;
                bundle_.info.head_tp_guarded               = dsnap.head_tp_guarded;
            }
            info_.description           = "module " + bundle_.info.module_id + " (" + bundle_.info.architecture +
                                          ", " + std::to_string(bundle_.info.n_layer) + " layers) on " +
                                          std::to_string(info_.gpus) + " " + info_.name + " GPU [" +
                                          split_summary_ + " exec=" + bundle_.info.execution_mode + "]";
        }
    }
    struct seq_slot {
        bool                  alive            = false;
        bool                  invalidated      = false;
        bool                  drafter_desynced = false;
        bool                  has_embd_history = false;
        bool                  win_active       = false;
        int64_t               win_start        = 0;
        int64_t               win_len          = 0;
        int64_t               len              = 0;
        uint64_t              lifetime_id      = 0u;
        std::vector<uint32_t> committed_tokens;
    };
    uint64_t next_seq_lifetime_id_ = 1u;
    struct rp_entry {
        int64_t pos = 0;
        std::vector<uint8_t> bytes;
    };

    bool active_model_diverged_or_poisoned(uint32_t slot) const noexcept {
        if (slot >= seqs_.size()) return true;
        const int64_t want = seqs_[slot].len;
        try {
            if (gpu_) return gpu_->slot_poisoned() || static_cast<int64_t>(gpu_->position()) != want;
            if (!stages_.empty()) {
                for (const auto &st : stages_) {
                    if (st->slot_poisoned() || static_cast<int64_t>(st->position()) != want) return true;
                }
                return false;
            }
            if (cpu_) return cpu_->slot_poisoned() || static_cast<int64_t>(cpu_->position()) != want;
        } catch (...) {
            return true;
        }
        return false;
    }

    void require_seq_handle(int32_t seq) const {
        if (seq < 0 || static_cast<size_t>(seq) >= seqs_.size() || !seqs_[static_cast<size_t>(seq)].alive) {
            throw q4::error("unknown sequence id");
        }
    }

    void require_seq_alive(int32_t seq) const { require_seq_handle(seq); }

    void require_seq(int32_t seq) const {
        require_seq_handle(seq);
        if (maya::exec::is_local_unusable_owner_token(unusable_owner_token_, seq)) {
            throw q4::error("sequence is unusable until seq_clear or seq_free");
        }
        if (seqs_[static_cast<size_t>(seq)].invalidated) {
            throw q4::error("sequence invalidated after failed rollback recovery; call seq_clear or seq_free");
        }
    }

    void invalidate_slot_state(uint32_t slot) noexcept {
        if (slot >= seqs_.size()) return;
        seqs_[slot].invalidated      = true;
        seqs_[slot].drafter_desynced = false;
        seqs_[slot].len              = 0;
        seqs_[slot].committed_tokens.clear();
        seqs_[slot].win_active       = false;
        seqs_[slot].win_start        = 0;
        seqs_[slot].win_len          = 0;
    }

    bool all_stages_match_position(uint32_t expected_pos) const {
        if (gpu_ && gpu_->position() != expected_pos) return false;
        for (const auto &st : stages_) {
            if (st->position() != expected_pos) return false;
        }
        if (cpu_ && cpu_->position() != expected_pos) return false;
        return true;
    }

    void reconcile_replay_history_with_device(uint32_t slot) {
        if (slot >= seqs_.size()) return;
        auto &sl = seqs_[slot];
        if (!all_stages_match_position(static_cast<uint32_t>(sl.len))) {
            // Host/device sequence positions disagree: discard replay history rather than replay shifted tokens.
            sl.committed_tokens.clear();
            sl.has_embd_history = (sl.len > 0);
            return;
        }
        if (!sl.has_embd_history && sl.committed_tokens.size() != static_cast<size_t>(sl.len)) {
            sl.committed_tokens.clear();
            sl.has_embd_history = (sl.len > 0);
        }
    }

    void validate_verify_window_request(const q4::append_options &opt, int64_t n) const {
        if (!opt.verify_window) return;
        if (ds4_tp_active_) {
            throw q4::error("append: verification window is not supported on DS4 TP");
        }
        if (info_.verify_window < 2) {
            throw q4::error("append: verification window is not supported on this backend configuration");
        }
        if (opt.logits != q4::logits_mode::all) {
            throw q4::error("append: verify_window requires logits_mode::all (last/none output modes cannot record a verification window)");
        }
        if (!opt.snap_at.empty()) {
            throw q4::error("append: verify_window cannot be combined with snap_at");
        }
        if (!stages_.empty() && lm_head_on_lead_) {
            throw q4::error("append: verification window is not supported with lm_head_on_lead");
        }
        if (glm53_tp_active_ && n <= 1) {
            throw q4::error("append: 1-row verification window is not supported on GLM53 TP (requires count >= 2)");
        }
        if (n > info_.verify_window) {
            throw q4::error("append: verify_window length exceeds advertised window capacity");
        }
    }

    void select_model_slot(uint32_t slot) {
        require_models_usable("select_model_slot");
        const bool slot_changed = active_model_slot_valid_ && (active_model_slot_ != slot);
        if (slot_changed && tp_graph_coord_) tp_graph_coord_->bump_generation();
        if (gpu_) gpu_->select_slot(slot);
        for (auto &st : stages_) st->select_slot(slot);
        if (cpu_) cpu_->select_slot(slot);
        active_model_slot_       = slot;
        active_model_slot_valid_ = true;
    }

    void encode_full_state(std::vector<uint8_t> &out) const {
        if (!stages_.empty()) {
            maya::exec::StateWriter w(out);
            w.u32(maya::exec::kMagicQ4RS);
            w.u32(maya::exec::kMultiStageVer);
            w.u32(static_cast<uint32_t>(stages_.size()));
            w.u32(stages_.front()->position());
            for (const auto &st : stages_) {
                std::vector<uint8_t> sb;
                st->save_state(sb);
                w.bytes(sb.data(), sb.size());
            }
        } else if (gpu_) {
            gpu_->save_state(out);
        } else if (cpu_) {
            cpu_->save_state(out);
        }
    }

    void decode_full_state(const uint8_t *data, size_t n) {
        if (!stages_.empty()) {
            maya::exec::StateReader r(data, n);
            if (r.u32() != maya::exec::kMagicQ4RS) throw std::runtime_error("state codec: magic mismatch");
            if (r.u32() != maya::exec::kMultiStageVer) throw std::runtime_error("state codec: expected multi-stage record");
            const uint32_t ns = r.u32();
            if (ns != stages_.size()) throw std::runtime_error("state codec: stage count mismatch");
            const uint32_t pos = r.u32();
            std::vector<std::pair<const uint8_t *, size_t>> slices(ns);
            for (uint32_t i = 0; i < ns; ++i) {
                size_t len = 0;
                const uint8_t *p = r.slice(len);
                if (maya::exec::peek_state_position(p, len, maya::exec::kMagicQ4RS) != pos) {
                    throw std::runtime_error("state codec: stage position mismatch");
                }
                slices[i] = {p, len};
            }
            r.require_eof();
            for (uint32_t i = 0; i < ns; ++i) {
                stages_[i]->load_state(slices[i].first, slices[i].second);
            }
        } else if (gpu_) {
            gpu_->load_state(data, n);
        } else if (cpu_) {
            cpu_->load_state(data, n);
        }
    }

    void encode_fixed_state(std::vector<uint8_t> &out) const {
        if (!stages_.empty()) {
            const size_t ns = stages_.size();
            if (fixed_stage_scratch_.size() != ns) fixed_stage_scratch_.resize(ns);
            for (auto &sb : fixed_stage_scratch_) sb.clear();
            auto &stage_bufs = fixed_stage_scratch_;
            if (ns > 1u) {
                std::vector<std::exception_ptr> errs(ns);
                std::vector<std::thread> workers;
                workers.reserve(ns - 1u);
                for (size_t i = 1u; i < ns; ++i) {
                    workers.emplace_back([this, i, &stage_bufs, &errs]() {
                        try {
                            stages_[i]->save_fixed_state(stage_bufs[i]);
                        } catch (...) {
                            errs[i] = std::current_exception();
                        }
                    });
                }
                try {
                    stages_[0]->save_fixed_state(stage_bufs[0]);
                } catch (...) {
                    errs[0] = std::current_exception();
                }
                for (auto &t : workers) t.join();
                for (size_t i = 0u; i < ns; ++i) {
                    if (errs[i]) std::rethrow_exception(errs[i]);
                }
            } else {
                stages_[0]->save_fixed_state(stage_bufs[0]);
            }
            size_t total_bytes = 16u;
            for (const auto &sb : stage_bufs) total_bytes += 8u + sb.size();
            maya::exec::StateWriter w(out);
            w.reserve_extra(total_bytes);
            w.u32(maya::exec::kMagicQ4RF);
            w.u32(maya::exec::kMultiStageVer);
            w.u32(static_cast<uint32_t>(ns));
            w.u32(stages_.front()->position());
            for (const auto &sb : stage_bufs) {
                w.bytes(sb.data(), sb.size());
            }
        } else if (gpu_) {
            gpu_->save_fixed_state(out);
        } else if (cpu_) {
            cpu_->save_fixed_state(out);
        }
    }

    void decode_fixed_state(const uint8_t *data, size_t n) {
        if (!stages_.empty()) {
            maya::exec::StateReader r(data, n);
            if (r.u32() != maya::exec::kMagicQ4RF) throw std::runtime_error("state codec: magic mismatch");
            if (r.u32() != maya::exec::kMultiStageVer) throw std::runtime_error("state codec: expected multi-stage record");
            const uint32_t ns = r.u32();
            if (ns != stages_.size()) throw std::runtime_error("state codec: stage count mismatch");
            const uint32_t pos = r.u32();
            std::vector<std::pair<const uint8_t *, size_t>> slices(ns);
            for (uint32_t i = 0; i < ns; ++i) {
                size_t len = 0;
                const uint8_t *p = r.slice(len);
                if (maya::exec::peek_state_position(p, len, maya::exec::kMagicQ4RF) != pos) {
                    throw std::runtime_error("state codec: stage position mismatch");
                }
                slices[i] = {p, len};
            }
            r.require_eof();
            for (uint32_t i = 0; i < ns; ++i) {
                stages_[i]->restore_fixed_state(slices[i].first, slices[i].second);
            }
        } else if (gpu_) {
            gpu_->restore_fixed_state(data, n);
        } else if (cpu_) {
            cpu_->restore_fixed_state(data, n);
        }
    }

    uint32_t validate_fixed_state(const uint8_t *data, size_t n) const {
        if (!stages_.empty()) {
            maya::exec::StateReader r(data, n);
            if (r.u32() != maya::exec::kMagicQ4RF) throw std::runtime_error("state codec: magic mismatch");
            if (r.u32() != maya::exec::kMultiStageVer) throw std::runtime_error("state codec: expected multi-stage record");
            const uint32_t ns = r.u32();
            if (ns != stages_.size()) throw std::runtime_error("state codec: stage count mismatch");
            const uint32_t pos = r.u32();
            for (uint32_t i = 0; i < ns; ++i) {
                size_t len = 0;
                const uint8_t *p = r.slice(len);
                if (maya::exec::peek_state_position(p, len, maya::exec::kMagicQ4RF) != pos) {
                    throw std::runtime_error("state codec: stage position mismatch");
                }
            }
            r.require_eof();
            return pos;
        }
        return maya::exec::peek_state_position(data, n, maya::exec::kMagicQ4RF);
    }

    void reset_model() {
        if (gpu_) gpu_->reset();
        for (auto &st : stages_) st->reset();
        if (cpu_) cpu_->reset();
    }

    // P1-09 / P1-18: unconditionally restore or reset EVERY stage that may have started work on
    // cancellation (even when cancel fired mid-layer before position incremented), re-sync active
    // drafter state across the committed prefix (never silently returning zero proposals), and
    // propagate recovery errors while invalidating the sequence if post-reset reload fails.
    void rollback_cancelled_step(uint32_t slot, uint32_t pre_pos, const std::vector<uint8_t> &pre_state) {
        if (tp_graph_coord_) tp_graph_coord_->bump_generation();
        // Temporarily clear cancel flag so rollback/replay cannot be aborted by the already-set flag.
        if (gpu_) gpu_->set_cancel_flag(nullptr);
        for (auto &st : stages_) st->set_cancel_flag(nullptr);
        if (cpu_) cpu_->set_cancel_flag(nullptr);

        seqs_[slot].win_active = false;
        seqs_[slot].win_start  = 0;
        seqs_[slot].win_len    = 0;

        auto fail_invalidate = [&](const std::string &why) {
            seqs_[slot].invalidated      = true;
            seqs_[slot].drafter_desynced = false;
            seqs_[slot].len              = 0;
            seqs_[slot].committed_tokens.clear();
            seqs_[slot].win_active       = false;
            seqs_[slot].win_start        = 0;
            seqs_[slot].win_len          = 0;
            try {
                reset_model();
            } catch (...) {
            }
            throw q4::error("append: cancel rollback recovery failed (sequence invalidated): " + why);
        };

        try {
            if (pre_pos == 0u) {
                reset_model();
                seqs_[slot].drafter_desynced = false;
                return;
            }
            const bool has_drafter = info_.mtp || has_native_spec() || bundle_.info.dfly2_active;
            // P0-10: verify replay history length strictly equals pre_pos AND seqs_[slot].len;
            // if they disagree, discard stale history and reload saved state instead of replaying shifted tokens.
            if (!seqs_[slot].has_embd_history &&
                (seqs_[slot].committed_tokens.size() != static_cast<size_t>(pre_pos) ||
                 seqs_[slot].len != static_cast<int64_t>(pre_pos))) {
                seqs_[slot].committed_tokens.clear();
                seqs_[slot].has_embd_history = (pre_pos > 0u);
            }
            if ((has_drafter || pre_state.empty()) && !seqs_[slot].has_embd_history &&
                seqs_[slot].committed_tokens.size() == static_cast<size_t>(pre_pos)) {
                // P1-09: rebuild full KV + recurrent + optional drafter state across the
                // committed token prefix so post-cancel state matches a clean uncancelled run.
                reset_model();
                uint32_t replay_chunk = (bundle_.info.module_id == "glm53")
                                            ? (glm53_tp_active_ ? 64u : 128u)
                                            : 512u;
                if (gpu_ && gpu_->ds4_has_exl3_experts()) {
                    const uint32_t cap = gpu_->ds4_exl3_effective_prefill_chunk();
                    if (cap >= 1u && replay_chunk > cap) replay_chunk = cap;
                } else if (!stages_.empty()) {
                    for (const auto &st : stages_) {
                        if (st && st->ds4_has_exl3_experts()) {
                            const uint32_t cap = st->ds4_exl3_effective_prefill_chunk();
                            if (cap >= 1u && replay_chunk > cap) replay_chunk = cap;
                        }
                    }
                }
                const auto &toks = seqs_[slot].committed_tokens;
                uint32_t off = 0u;
                while (off < pre_pos) {
                    const uint32_t take = std::min<uint32_t>(replay_chunk, pre_pos - off);
                    if (!stages_.empty()) {
                        run_multigpu_step(toks.data() + off, take, /*want_argmax=*/false, /*want_logits=*/false,
                                          nullptr, nullptr);
                    } else if (gpu_) {
                        (void)gpu_->forward(toks.data() + off, take);
                    } else if (cpu_) {
                        (void)cpu_->forward(toks.data() + off, take);
                    }
                    off += take;
                }
                if (!all_stages_match_position(pre_pos)) {
                    throw std::runtime_error("cancel replay position mismatch");
                }
                seqs_[slot].drafter_desynced = false;
                return;
            }
            // Snapshot committed [0..pre_pos) KV + restored fixed state, reset every stage (clearing
            // dirty mid-layer KV rows, slot poison, and verify-window flags), then reload.
            std::vector<uint8_t> clean_full;
            if (!stages_.empty()) {
                std::vector<std::pair<const uint8_t *, size_t>> slices;
                if (!pre_state.empty()) {
                    maya::exec::StateReader r(pre_state.data(), pre_state.size());
                    if (r.u32() != maya::exec::kMagicQ4RF) throw std::runtime_error("state codec: magic mismatch");
                    if (r.u32() != maya::exec::kMultiStageVer) throw std::runtime_error("state codec: expected multi-stage record");
                    const uint32_t ns = r.u32();
                    if (ns != stages_.size()) throw std::runtime_error("state codec: stage count mismatch");
                    const uint32_t pos = r.u32();
                    slices.resize(ns);
                    for (uint32_t i = 0; i < ns; ++i) {
                        size_t len = 0;
                        const uint8_t *p = r.slice(len);
                        if (maya::exec::peek_state_position(p, len, maya::exec::kMagicQ4RF) != pos) {
                            throw std::runtime_error("state codec: stage position mismatch");
                        }
                        slices[i] = {p, len};
                    }
                    r.require_eof();
                }
                maya::exec::StateWriter w(clean_full);
                w.u32(maya::exec::kMagicQ4RS);
                w.u32(maya::exec::kMultiStageVer);
                w.u32(static_cast<uint32_t>(stages_.size()));
                w.u32(pre_pos);
                for (size_t i = 0; i < stages_.size(); ++i) {
                    std::vector<uint8_t> sb;
                    const uint8_t *fp = (!slices.empty()) ? slices[i].first : nullptr;
                    const size_t   fn = (!slices.empty()) ? slices[i].second : 0u;
                    stages_[i]->rollback_cancel_to_fixed_state(fp, fn, sb);
                    w.bytes(sb.data(), sb.size());
                }
            } else if (gpu_) {
                gpu_->rollback_cancel_to_fixed_state(
                    pre_state.empty() ? nullptr : pre_state.data(), pre_state.size(), clean_full);
            } else {
                if (!pre_state.empty()) {
                    decode_fixed_state(pre_state.data(), pre_state.size());
                }
                encode_full_state(clean_full);
            }
            reset_model();
            decode_full_state(clean_full.data(), clean_full.size());
            if (has_drafter) {
                // P1-09: save_state/load_state omit MTP/XS2/DFly2 buffers; without token history
                // to rebuild them, mark the drafter desynced rather than silently returning 0 drafts.
                seqs_[slot].drafter_desynced = true;
            }
        } catch (const std::exception &e) {
            fail_invalidate(e.what());
        } catch (...) {
            fail_invalidate("unknown recovery error");
        }
    }

    size_t head_stage_idx() const {
        if (stages_.empty()) return 0u;
        if (ds4_tp_active_ && ds4_head_stage_flat_idx_ < stages_.size()) {
            return ds4_head_stage_flat_idx_;
        }
        if (nc_tp_active_ || glm53_tp_active_) return 0u;
        if (hy4_tp_active_ && !hy4_tp_has_helper_) return 0u;
        return lm_head_on_lead_ ? 0u : (stages_.size() - 1u);
    }

    maya::e2e::gpu_model *head_stage() const {
        if (stages_.empty()) return nullptr;
        return stages_[head_stage_idx()].get();
    }

    static uint64_t resolve_gguf_unmap_threshold_bytes() noexcept {
        if (const char *env = std::getenv("MAYA_GGUF_UNMAP_THRESHOLD_BYTES"); env && *env) {
            char *end = nullptr;
            const unsigned long long v = std::strtoull(env, &end, 10);
            if (end && end != env && v > 0ull) return static_cast<uint64_t>(v);
        }
        return maya::exec::kDefaultGgufUnmapThresholdBytes;
    }

    void ensure_cold_uploaded_and_maybe_unmap() {
        if (cold_upload_done_ || cpu_ != nullptr) return;
        if (!stages_.empty()) {
            bool distinct_devs = (stages_.size() > 1u);
            for (size_t i = 0; i < stages_.size() && distinct_devs; ++i) {
                for (size_t j = i + 1u; j < stages_.size(); ++j) {
                    if (stage_devs_[i] == stage_devs_[j]) {
                        distinct_devs = false;
                        break;
                    }
                }
            }
            const char *par_env = std::getenv("MAYA_PARALLEL_GPU_UPLOAD");
            const bool par_ok   = !(par_env && std::strcmp(par_env, "0") == 0);
            const bool nc_share_host_embd =
                stages_.size() > 1u && bundle_.info.module_id == "nemochonk" &&
                (nc_tp_active_ || stages_.back()->has_mtp());
            if (nc_share_host_embd) {
                // Preload stage/rank 0 first so portable host-mapped tok_embd can be shared with
                // sibling TP ranks (or tail MTP pipeline stage) before source unmap (zero extra VRAM/RAM).
                stages_.front()->preload_weights();
                if (void *hptr = stages_.front()->mapped_tok_embd_host_ptr();
                    hptr != nullptr && stages_.front()->mapped_tok_embd_bytes() > 0u) {
                    const size_t hbytes = stages_.front()->mapped_tok_embd_bytes();
                    if (nc_tp_active_) {
                        for (size_t s = 1u; s < stages_.size(); ++s) {
                            stages_[s]->set_shared_host_tok_embd(hptr, hbytes);
                        }
                    } else {
                        stages_.back()->set_shared_host_tok_embd(hptr, hbytes);
                    }
                }
                if (distinct_devs && par_ok && stages_.size() > 2u) {
                    maya::exec::parallel_gpu_cold_upload(
                        stages_.size() - 1u, [&](size_t s) { stages_[s + 1u]->preload_weights(); });
                } else {
                    for (size_t s = 1u; s < stages_.size(); ++s) stages_[s]->preload_weights();
                }
            } else if (distinct_devs && par_ok) {
                maya::exec::parallel_gpu_cold_upload(stages_.size(),
                                                     [&](size_t s) { stages_[s]->preload_weights(); });
            } else {
                for (auto &st : stages_) st->preload_weights();
            }
            if (bundle_.info.module_id == "hy4" && !hy4_tp_active_ && !hy4_expert_helper_active_ &&
                stages_.size() >= 2u && shared_ops_) {
                const char *lend_env = std::getenv("MAYA_HY4_LEND");
                const char *lend_old = std::getenv("HY4_LEND");
                const char *eff_env  = (lend_env != nullptr) ? lend_env : lend_old;
                const bool  peer_lend_off =
                    (eff_env && (std::strcmp(eff_env, "0") == 0 || std::strcmp(eff_env, "off") == 0));
                const bool peer_lend_force =
                    (eff_env && !peer_lend_off && std::atoi(eff_env) != 0);
                if (!peer_lend_off) {
                    // Cross-card Hy4 expert VRAM lending: if a pipeline stage spills routed experts to
                    // CPU RAM while a sibling GPU has spare free VRAM, lend whole-layer cold experts to
                    // the peer GPU while preserving >= max(1 GiB, 10% total) headroom on the lender.
                    // Auto-enables when RAM overflow exceeds 20% of stage experts (or unconditionally
                    // when MAYA_HY4_LEND=1) so low-spill stages do not add unnecessary P2P hops.
                    const uint32_t lend_plan_t = 512u;
                    for (size_t s = 0; s < stages_.size(); ++s) {
                        if (!stages_[s] || !stages_[s]->hy4_has_ram_experts() ||
                            stages_[s]->hy4_expert_helper_active()) {
                            continue;
                        }
                        const uint64_t ram_e  = stages_[s]->hy4_ram_expert_count();
                        const uint64_t vram_e = stages_[s]->hy4_vram_expert_count();
                        if (!peer_lend_force && (ram_e * 4ull <= vram_e)) {
                            continue;
                        }
                        int      best_peer_dev  = -1;
                        uint64_t best_peer_free = 0ull;
                        uint64_t best_peer_tot  = 0ull;
                        for (size_t p = 0; p < stages_.size(); ++p) {
                            if (p == s || stage_devs_[p] == stage_devs_[s]) continue;
                            if (stages_[p] && stages_[p]->hy4_has_ram_experts()) continue;
                            const q4_dev_info pdi     = shared_ops_->info(stage_devs_[p]);
                            const uint64_t    reserve = std::max<uint64_t>(1024ull << 20, pdi.mem_total / 10u);
                            if (pdi.mem_free > reserve + (256ull << 20) && pdi.mem_free > best_peer_free) {
                                best_peer_dev  = stage_devs_[p];
                                best_peer_free = pdi.mem_free;
                                best_peer_tot  = pdi.mem_total;
                            }
                        }
                        if (best_peer_dev >= 0) {
                            const uint64_t reserve = std::max<uint64_t>(1024ull << 20, best_peer_tot / 10u);
                            (void) stages_[s]->hy4_lend_cold_experts_to_peer(best_peer_dev, reserve, lend_plan_t);
                        }
                    }
                }
            }
            if (ds4_tp_active_) {
                for (const auto &g : ds4_tp_groups_) {
                    if (g.rank_count >= 2u) {
                        uint32_t min_res    = UINT32_MAX;
                        uint32_t min_stream = UINT32_MAX;
                        bool any_exl3       = false;
                        for (size_t r = 0; r < g.rank_count; ++r) {
                            const auto &st = stages_[g.flat_begin + r];
                            if (st->ds4_exl3_active()) {
                                any_exl3   = true;
                                min_res    = std::min(min_res, st->ds4_exl3_active_vram_slots());
                                min_stream = std::min(min_stream, st->ds4_exl3_stream_slot_count());
                            }
                        }
                        if (any_exl3 && min_res < UINT32_MAX && min_stream < UINT32_MAX) {
                            for (size_t r = 0; r < g.rank_count; ++r) {
                                const auto &st = stages_[g.flat_begin + r];
                                if (st->ds4_exl3_active()) {
                                    st->sync_ds4_exl3_tp_group_caps(min_res, min_stream);
                                }
                            }
                        }
                    }
                }
                if (distinct_devs && par_ok) {
                    maya::exec::parallel_gpu_cold_upload(
                        stages_.size(), [&](size_t s) { stages_[s]->prepopulate_ds4_exl3_expert_cache(); });
                } else {
                    for (auto &st : stages_) st->prepopulate_ds4_exl3_expert_cache();
                }
            } else {
                bool any_stage_exl3 = false;
                for (const auto &st : stages_) {
                    if (st->ds4_exl3_active()) {
                        any_stage_exl3 = true;
                        break;
                    }
                }
                if (any_stage_exl3) {
                    if (distinct_devs && par_ok) {
                        maya::exec::parallel_gpu_cold_upload(
                            stages_.size(), [&](size_t s) { stages_[s]->prepopulate_ds4_exl3_expert_cache(); });
                    } else {
                        for (auto &st : stages_) st->prepopulate_ds4_exl3_expert_cache();
                    }
                }
            }
        } else if (gpu_) {
            gpu_->preload_weights();
            if (gpu_->ds4_exl3_active()) {
                gpu_->prepopulate_ds4_exl3_expert_cache();
            }
        }
        cold_upload_done_ = true;
        sync_hy4_helper_state();
        // Release startup upload lease and trigger lease-safe GGUF unmap when mapped bytes > threshold
        // and no active consumer (ExpertPool disk/RAM tier, EXL3, DFlash2/DFly2/DSpark) holds a lease.
        const uint64_t unmap_thresh = resolve_gguf_unmap_threshold_bytes();
        if (bundle_.source->file().total_mapped_bytes() > unmap_thresh) {
            if (!stages_.empty()) {
                for (auto &st : stages_) st->prepare_for_gguf_unmap();
            } else if (gpu_) {
                gpu_->prepare_for_gguf_unmap();
            }
        }
        gguf_startup_lease_.reset();
        (void) bundle_.source->mutable_file().try_unmap_over_threshold(
            unmap_thresh, /*defer_if_leased=*/true);
        refresh_expert_info();
    }

    uint64_t current_expert_residency_gen() const {
        if (gpu_) return gpu_->expert_residency_generation();
        if (!stages_.empty()) {
            uint64_t sum = 0u;
            for (const auto &st : stages_) sum += st->expert_residency_generation();
            return sum;
        }
        return 0u;
    }

    void refresh_expert_info() const {
        const uint64_t total_meta =
            gpu_ ? gpu_->trunk_expert_count()
                 : (!stages_.empty() ? stages_.front()->trunk_expert_count()
                                     : (cpu_ ? cpu_->trunk_expert_count() : info_.experts_total));
        info_.experts_total = total_meta;
        if (gpu_) {
            const auto est = gpu_->trunk_expert_stats();
            const uint64_t placed = est.vram_experts + est.ram_experts + est.disk_experts;
            info_.experts_tp_sharded       = 0u;
            info_.experts_tp_shard_bytes   = 0u;
            info_.experts_tp_replica_bytes = 0u;
            if (placed > 0u) {
                info_.experts_total           = est.total_experts > 0u ? est.total_experts : total_meta;
                info_.experts_vram            = est.vram_experts;
                info_.experts_ram             = est.ram_experts;
                info_.experts_disk            = est.disk_experts;
                info_.experts_vram_bytes      = est.vram_bytes;
                info_.experts_ram_bytes       = est.ram_bytes;
                info_.experts_draft_ram_bytes = est.draft_ram_bytes;
                info_.experts_file_bytes      = est.disk_bytes;
            } else {
                info_.experts_vram            = 0u;
                info_.experts_ram             = 0u;
                info_.experts_disk            = 0u;
                info_.experts_vram_bytes      = 0u;
                info_.experts_ram_bytes       = 0u;
                info_.experts_draft_ram_bytes = est.draft_ram_bytes;
                info_.experts_file_bytes      = 0u;
            }
        } else if (!stages_.empty()) {
            uint64_t v_exp = 0u, r_exp = 0u, d_exp = 0u;
            uint64_t v_b = 0u, r_b = 0u, dr_b = 0u, d_b = 0u;
            uint64_t dup_v_b = 0u;
            std::vector<maya::e2e::gpu_model::tp_expert_placement> tp_ranks;
            tp_ranks.reserve(stages_.size());
            if (ds4_tp_active_ && !ds4_tp_groups_.empty()) {
                for (const auto &g : ds4_tp_groups_) {
                    if (g.rank_count == 0u) continue;
                    const auto &r0 = stages_[g.flat_begin];
                    if (r0->ds4_exl3_active() && r0->ds4_exl3_tp_sliced()) {
                        const auto est0 = r0->trunk_expert_stats();
                        v_exp += est0.vram_experts;
                        r_exp += est0.ram_experts;
                        d_exp += est0.disk_experts;
                        r_b   += est0.ram_bytes;
                        dr_b  += est0.draft_ram_bytes;
                        d_b   += est0.disk_bytes;
                        for (size_t r = 0; r < g.rank_count; ++r) {
                            const auto &st = stages_[g.flat_begin + r];
                            const auto est = st->trunk_expert_stats();
                            v_b += est.vram_bytes;
                            tp_ranks.push_back(st->tp_expert_stats());
                        }
                    } else {
                        // DS4 GGUF TP (or non-sliced EXL3):
                        // - Whole-layer sliced GGUF TP layers report shard_ranges via tp_expert_stats().
                        // - Fallback pooled GGUF layers enforce per-rank ownership (expert_id % tp_degree == tp_rank),
                        //   so each rank's trunk_expert_stats() counts only its unique owned experts (unowned_experts > 0).
                        // - Guard against summing duplicated slots if any rank group is unpartitioned (unowned_experts == 0).
                        bool group_partitioned = (g.rank_count <= 1u);
                        std::vector<maya::exec::ExpertPoolStats> rank_ests;
                        rank_ests.reserve(g.rank_count);
                        for (size_t r = 0; r < g.rank_count; ++r) {
                            const auto &st = stages_[g.flat_begin + r];
                            const auto est = st->trunk_expert_stats();
                            if (est.unowned_experts > 0u) group_partitioned = true;
                            rank_ests.push_back(est);
                            tp_ranks.push_back(st->tp_expert_stats());
                        }
                        if (group_partitioned) {
                            for (const auto &est : rank_ests) {
                                v_exp += est.vram_experts;
                                r_exp += est.ram_experts;
                                d_exp += est.disk_experts;
                                v_b   += est.vram_bytes;
                                r_b   += est.ram_bytes;
                                dr_b  += est.draft_ram_bytes;
                                d_b   += est.disk_bytes;
                            }
                        } else if (!rank_ests.empty()) {
                            // Unpartitioned replicated pool across TP ranks: count unique logical experts once
                            // from rank 0 and track duplicated VRAM bytes in replica_bytes rather than summing slots.
                            const auto &est0 = rank_ests[0];
                            v_exp += est0.vram_experts;
                            r_exp += est0.ram_experts;
                            d_exp += est0.disk_experts;
                            v_b   += est0.vram_bytes;
                            r_b   += est0.ram_bytes;
                            dr_b  += est0.draft_ram_bytes;
                            d_b   += est0.disk_bytes;
                            for (size_t r = 1; r < rank_ests.size(); ++r) {
                                dup_v_b += rank_ests[r].vram_bytes;
                            }
                        }
                    }
                }
            } else {
                for (const auto &st : stages_) {
                    const auto est = st->trunk_expert_stats();
                    v_exp += est.vram_experts;
                    r_exp += est.ram_experts;
                    d_exp += est.disk_experts;
                    v_b   += est.vram_bytes;
                    r_b   += est.ram_bytes;
                    dr_b  += est.draft_ram_bytes;
                    d_b   += est.disk_bytes;
                    tp_ranks.push_back(st->tp_expert_stats());
                }
            }
            const tp_expert_aggregate agg = aggregate_tp_expert_placements(tp_ranks);
            info_.experts_tp_sharded       = agg.distinct_sharded_experts;
            info_.experts_tp_shard_bytes   = agg.shard_bytes;
            info_.experts_tp_replica_bytes = agg.replica_bytes + dup_v_b;
            info_.experts_vram             = v_exp + agg.distinct_sharded_experts;
            info_.experts_ram              = r_exp;
            info_.experts_disk             = d_exp;
            info_.experts_vram_bytes       = v_b + agg.shard_bytes + agg.replica_bytes + dup_v_b;
            info_.experts_ram_bytes        = r_b;
            info_.experts_draft_ram_bytes  = dr_b;
            info_.experts_file_bytes       = d_b;
        }
        last_expert_info_gen_  = current_expert_residency_gen();
        last_expert_info_cold_ = cold_upload_done_;
    }

    void maybe_refresh_expert_info() const {
        if (!gpu_ && stages_.empty()) return;
        const uint64_t gen = current_expert_residency_gen();
        if (gen != last_expert_info_gen_ || cold_upload_done_ != last_expert_info_cold_) {
            refresh_expert_info();
        }
    }

    std::vector<maya::e2e::ds4_tp_stage_exec> build_ds4_tp_exec_stages() const {
        std::vector<maya::e2e::ds4_tp_stage_exec> out;
        out.reserve(ds4_tp_groups_.size());
        for (const auto &g : ds4_tp_groups_) {
            maya::e2e::ds4_tp_stage_exec s{};
            s.layer_begin = g.layer_begin;
            s.layer_end   = g.layer_end;
            s.holds_head  = g.holds_head;
            s.comm        = (g.comm_idx >= 0 && static_cast<size_t>(g.comm_idx) < ds4_tp_comms_.size())
                                ? ds4_tp_comms_[static_cast<size_t>(g.comm_idx)].get()
                                : nullptr;
            s.ranks.reserve(g.rank_count);
            s.devs.reserve(g.rank_count);
            for (size_t r = 0; r < g.rank_count; ++r) {
                s.ranks.push_back(stages_[g.flat_begin + r].get());
                s.devs.push_back(stage_devs_[g.flat_begin + r]);
            }
            out.push_back(std::move(s));
        }
        return out;
    }

    void run_multigpu_step(const uint32_t *tokens, uint32_t count, bool want_argmax, bool want_logits,
                           uint32_t *argmax_out, std::vector<float> *logits_out, uint32_t pipeline_chunk = 0u) {
        ensure_cold_uploaded_and_maybe_unmap();
        const uint64_t tp_coord_gen = tp_graph_coord_ ? tp_graph_coord_->generation() : 0u;
        if (ds4_tp_active_) {
            const auto exec_stages = build_ds4_tp_exec_stages();
            maya::e2e::run_ds4_multigroup_tp_step(*shared_ops_, exec_stages, tokens, count,
                                                  /*all_logits=*/false, want_argmax, want_logits,
                                                  argmax_out, logits_out, nullptr, false, tp_coord_gen);
            return;
        }
        if (nc_tp_active_) {
            std::vector<maya::e2e::gpu_model *> tp_raw;
            tp_raw.reserve(stages_.size());
            for (const auto &st : stages_) tp_raw.push_back(st.get());
            maya::e2e::run_nc_tp_step(*shared_ops_, tp_raw, stage_devs_, *tp_comm_,
                                      tokens, count, /*all_logits=*/false, want_argmax, want_logits,
                                      argmax_out, logits_out, nullptr, false, tp_coord_gen);
            return;
        }
        if (glm53_tp_active_) {
            std::vector<maya::e2e::gpu_model *> tp_raw;
            tp_raw.reserve(stages_.size());
            for (const auto &st : stages_) tp_raw.push_back(st.get());
            maya::e2e::run_glm53_tp_step(*shared_ops_, tp_raw, stage_devs_, *tp_comm_,
                                         tokens, count, /*all_logits=*/false, want_argmax, want_logits,
                                         argmax_out, logits_out, nullptr, false, tp_coord_gen);
            return;
        }
        if (hy4_tp_active_) {
            std::vector<maya::e2e::gpu_model *> tp_raw;
            std::vector<int> tp_devs;
            tp_raw.reserve(hy4_tp_count_);
            tp_devs.reserve(hy4_tp_count_);
            for (size_t r = 0; r < hy4_tp_count_; ++r) {
                tp_raw.push_back(stages_[r].get());
                tp_devs.push_back(stage_devs_[r]);
            }
            maya::e2e::gpu_model *helper = hy4_tp_has_helper_ ? stages_[hy4_tp_count_].get() : nullptr;
            const int helper_dev         = hy4_tp_has_helper_ ? stage_devs_[hy4_tp_count_] : -1;
            maya::e2e::run_hy4_tp_step(*shared_ops_, tp_raw, tp_devs, *tp_comm_, helper, helper_dev,
                                       tokens, count, /*all_logits=*/false, want_argmax, want_logits,
                                       argmax_out, logits_out, nullptr, false, tp_coord_gen);
            return;
        }
        const uint32_t pos0 = stages_.front()->position();
        std::vector<maya::e2e::gpu_model *> raw_stages;
        raw_stages.reserve(stages_.size());
        for (const auto &st : stages_) raw_stages.push_back(st.get());

        maya::e2e::multi_stage_exec_options exec_opt{};
        // P0-04: disable ping-pong prefill slicing when the active module does not implement
        // run_stage_prefill_slice (e.g. IK2 / generic recipe stages).
        exec_opt.ping_pong_min_tokens = supports_stage_prefill_slice_ ? 64u : UINT32_MAX;
        exec_opt.lm_head_on_lead      = lm_head_on_lead_;
        exec_opt.ds4_cand_stage       = ds4_cand_stage_;
        exec_opt.sync_yoco_kv         = true;
        exec_opt.pipeline_chunk       = pipeline_chunk;

        maya::e2e::run_multistage_step(*shared_ops_, raw_stages, stage_devs_, tokens, count, want_argmax, want_logits,
                                       argmax_out, logits_out, exec_opt);
        sync_hy4_helper_state();
        const size_t head_idx = head_stage_idx();
        sync_hy4_helper_state();
        if (stages_[head_idx]->hy4_dfly2_active()) {
            for (size_t s = 0; s < stages_.size(); ++s) {
                if (s == head_idx) continue;
                (void)stages_[head_idx]->hy4_stream_dfly2_taps_from(*stages_[s], stage_devs_[s], pos0, count);
            }
        }
    }

    // P1.1: DS4 multi-group TP atomic pre-window restore across all ranks followed by a single
    // coordinated multi-group replay of accepted tokens with recording disabled (fails closed if
    // any rank cannot restore).
    void run_multigpu_window_keep(uint32_t keep_pos) {
        if (ds4_tp_active_) {
            for (auto &st : stages_) {
                if (!st->ds4_tp_can_restore_pre_window(keep_pos)) {
                    throw std::runtime_error("module_backend(ds4-tp): rank cannot restore pre-window state (fail closed)");
                }
            }
            std::vector<uint32_t> replay_tokens;
            for (size_t i = 0; i < stages_.size(); ++i) {
                stages_[i]->ds4_tp_restore_pre_window_only(keep_pos, (i == 0u) ? &replay_tokens : nullptr);
            }
            if (!replay_tokens.empty()) {
                const auto exec_stages = build_ds4_tp_exec_stages();
                maya::e2e::run_ds4_multigroup_tp_step(*shared_ops_, exec_stages, replay_tokens.data(),
                                                      static_cast<uint32_t>(replay_tokens.size()),
                                                      /*all_logits=*/false, /*want_argmax=*/false, /*want_logits=*/false,
                                                      nullptr, nullptr, nullptr, /*record_window=*/false);
            }
            return;
        }
        std::vector<maya::e2e::gpu_model *> raw_stages;
        raw_stages.reserve(stages_.size());
        for (auto &st : stages_) raw_stages.push_back(st.get());
        maya::e2e::coordinate_multistage_window_keep(raw_stages, keep_pos);
    }

    void run_multigpu_step_all(const uint32_t *tokens, uint32_t count, bool record_window,
                               std::vector<float> *logits_out, std::vector<int32_t> *argmax_out) {
        if (record_window) {
            if (ds4_tp_active_) {
                throw std::runtime_error("run_multigpu_step_all: verification window is not supported on DS4 TP");
            }
            if (glm53_tp_active_ && count <= 1u) {
                throw std::runtime_error("run_multigpu_step_all: 1-row verification window is not supported on GLM53 TP");
            }
        }
        ensure_cold_uploaded_and_maybe_unmap();
        const uint64_t tp_coord_gen = tp_graph_coord_ ? tp_graph_coord_->generation() : 0u;
        if (ds4_tp_active_) {
            const auto exec_stages = build_ds4_tp_exec_stages();
            const bool want_arg    = (argmax_out != nullptr && logits_out == nullptr);
            maya::e2e::run_ds4_multigroup_tp_step(*shared_ops_, exec_stages, tokens, count,
                                                  /*all_logits=*/true, want_arg, (logits_out != nullptr),
                                                  nullptr, logits_out, argmax_out, record_window, tp_coord_gen);
            return;
        }
        if (nc_tp_active_) {
            std::vector<maya::e2e::gpu_model *> tp_raw;
            tp_raw.reserve(stages_.size());
            for (const auto &st : stages_) tp_raw.push_back(st.get());
            const bool want_arg = (argmax_out != nullptr && logits_out == nullptr);
            maya::e2e::run_nc_tp_step(*shared_ops_, tp_raw, stage_devs_, *tp_comm_,
                                      tokens, count, /*all_logits=*/true, want_arg, (logits_out != nullptr),
                                      nullptr, logits_out, argmax_out, record_window, tp_coord_gen);
            return;
        }
        if (glm53_tp_active_) {
            std::vector<maya::e2e::gpu_model *> tp_raw;
            tp_raw.reserve(stages_.size());
            for (const auto &st : stages_) tp_raw.push_back(st.get());
            const bool want_arg = (argmax_out != nullptr && logits_out == nullptr);
            maya::e2e::run_glm53_tp_step(*shared_ops_, tp_raw, stage_devs_, *tp_comm_,
                                         tokens, count, /*all_logits=*/true, want_arg, (logits_out != nullptr),
                                         nullptr, logits_out, argmax_out, record_window, tp_coord_gen);
            return;
        }
        if (hy4_tp_active_) {
            std::vector<maya::e2e::gpu_model *> tp_raw;
            std::vector<int> tp_devs;
            tp_raw.reserve(hy4_tp_count_);
            tp_devs.reserve(hy4_tp_count_);
            for (size_t r = 0; r < hy4_tp_count_; ++r) {
                tp_raw.push_back(stages_[r].get());
                tp_devs.push_back(stage_devs_[r]);
            }
            maya::e2e::gpu_model *helper = hy4_tp_has_helper_ ? stages_[hy4_tp_count_].get() : nullptr;
            const int helper_dev         = hy4_tp_has_helper_ ? stage_devs_[hy4_tp_count_] : -1;
            const bool want_arg          = (argmax_out != nullptr && logits_out == nullptr);
            maya::e2e::run_hy4_tp_step(*shared_ops_, tp_raw, tp_devs, *tp_comm_, helper, helper_dev,
                                       tokens, count, /*all_logits=*/true, want_arg, (logits_out != nullptr),
                                       nullptr, logits_out, argmax_out, record_window, tp_coord_gen);
            return;
        }
        if (!record_window && count > 1u && bundle_.info.module_id == "ds4") {
            uint32_t min_eff_chunk = UINT32_MAX;
            for (const auto &st : stages_) {
                if (st && st->ds4_has_exl3_experts()) {
                    min_eff_chunk = std::min(min_eff_chunk, st->ds4_exl3_effective_prefill_chunk());
                }
            }
            if (min_eff_chunk != UINT32_MAX && min_eff_chunk >= 1u && count > min_eff_chunk) {
                std::vector<float> staged_logits;
                std::vector<int32_t> staged_argmax;
                if (logits_out) staged_logits.reserve(static_cast<size_t>(count) * info_.n_vocab);
                if (argmax_out) staged_argmax.reserve(count);
                for (uint32_t off = 0u; off < count; off += min_eff_chunk) {
                    const uint32_t take = std::min<uint32_t>(min_eff_chunk, count - off);
                    std::vector<float> sub_logits;
                    std::vector<int32_t> sub_argmax;
                    run_multigpu_step_all(tokens + off, take, /*record_window=*/false,
                                          logits_out ? &sub_logits : nullptr,
                                          argmax_out ? &sub_argmax : nullptr);
                    if (logits_out && !sub_logits.empty()) {
                        staged_logits.insert(staged_logits.end(), sub_logits.begin(), sub_logits.end());
                    }
                    if (argmax_out && !sub_argmax.empty()) {
                        staged_argmax.insert(staged_argmax.end(), sub_argmax.begin(), sub_argmax.end());
                    }
                }
                if (logits_out) *logits_out = std::move(staged_logits);
                if (argmax_out) *argmax_out = std::move(staged_argmax);
                return;
            }
        }
        const uint32_t pos0 = stages_.front()->position();
        for (auto &st : stages_) {
            st->prepare_stage_step(tokens, count);
        }
        std::vector<int> xfer_events;
        struct EventCleanup {
            q4_dev_ops *ops;
            std::vector<int> *evs;
            ~EventCleanup() {
                if (ops && evs) {
                    for (int ev : *evs) {
                        if (ev >= 0) ops->event_free(ev);
                    }
                }
            }
        } ev_cleanup{shared_ops_.get(), &xfer_events};
        for (size_t s = 0; s < stages_.size(); ++s) {
            if (s > 0u) {
                const int src_d = stage_devs_[s - 1u];
                const int dst_d = stage_devs_[s];
                const int ev    = shared_ops_->event_record(q4_launch{src_d, q4_queue_compute, {}});
                if (ev >= 0) {
                    xfer_events.push_back(ev);
                    shared_ops_->event_wait(q4_launch{dst_d, q4_queue_compute, {}}, ev);
                } else {
                    shared_ops_->sync(q4_launch{src_d, q4_queue_compute, {}});
                }
                shared_ops_->copy_peer(dst_d, stages_[s]->stage_stream_ptr(),
                                       src_d, stages_[s - 1u]->stage_stream_ptr(),
                                       static_cast<size_t>(count) * stages_[s]->stage_stream_row_bytes());
                for (size_t p = 0; p < s; ++p) {
                    stages_[s]->stage_remote_yoco_kv_from(*stages_[p], stage_devs_[p], pos0, count);
                }
            }
            const bool is_last = (s + 1u == stages_.size());
            stages_[s]->run_stage_prefill_all(tokens, count, record_window,
                                              is_last ? logits_out : nullptr,
                                              is_last ? argmax_out : nullptr);
        }
        const size_t head_idx = head_stage_idx();
        sync_hy4_helper_state();
        if (stages_[head_idx]->hy4_dfly2_active()) {
            for (size_t s = 0; s < stages_.size(); ++s) {
                if (s == head_idx) continue;
                (void)stages_[head_idx]->hy4_stream_dfly2_taps_from(*stages_[s], stage_devs_[s], pos0, count);
            }
        }
    }

    void run_multigpu_embd_step(const float *embd, uint32_t count, std::vector<float> *logits_out) {
        ensure_cold_uploaded_and_maybe_unmap();
        if (stages_.empty() || !shared_ops_) {
            throw std::runtime_error("run_multigpu_embd_step: multi-stage GPU pipeline not initialized");
        }
        const uint32_t pos0 = stages_.front()->position();
        const bool is_ds4   = (bundle_.info.module_id == "ds4");
        for (auto &st : stages_) {
            st->prepare_stage_step_embd(count);
        }
        for (size_t s = 0; s < stages_.size(); ++s) {
            if (s > 0u) {
                const int src_d = stage_devs_[s - 1u];
                const int dst_d = stage_devs_[s];
                const int ev    = shared_ops_->event_record(q4_launch{src_d, q4_queue_compute, {}});
                if (ev >= 0) {
                    shared_ops_->event_wait(q4_launch{dst_d, q4_queue_compute, {}}, ev);
                    shared_ops_->event_free(ev);
                } else {
                    shared_ops_->sync(q4_launch{src_d, q4_queue_compute, {}});
                }
                shared_ops_->copy_peer(dst_d, stages_[s]->stage_stream_ptr(),
                                       src_d, stages_[s - 1u]->stage_stream_ptr(),
                                       static_cast<size_t>(count) * stages_[s]->stage_stream_row_bytes());
                if (is_ds4) {
                    shared_ops_->copy_peer(dst_d, stages_[s]->ds4_pre_ptr(),
                                           src_d, stages_[s - 1u]->ds4_pre_ptr(),
                                           static_cast<size_t>(count) * stages_[s]->ds4_pre_row_bytes());
                    if (ds4_cand_stage_ >= 0 && static_cast<size_t>(ds4_cand_stage_) < s) {
                        shared_ops_->copy_peer(dst_d, stages_[s]->ds4_cand_ptr(),
                                               stage_devs_[static_cast<size_t>(ds4_cand_stage_)],
                                               stages_[static_cast<size_t>(ds4_cand_stage_)]->ds4_cand_ptr(),
                                               static_cast<size_t>(count) * stages_[s]->ds4_cand_row_bytes());
                    }
                    if (stages_[s]->ds4_needs_incoming_topk()) {
                        shared_ops_->copy_peer(dst_d, stages_[s]->ds4_topk_ptr(),
                                               src_d, stages_[s - 1u]->ds4_topk_ptr(),
                                               static_cast<size_t>(count) * stages_[s]->ds4_topk_row_bytes());
                    }
                }
                for (size_t p = 0; p < s; ++p) {
                    stages_[s]->stage_remote_yoco_kv_from(*stages_[p], stage_devs_[p], pos0, count);
                }
            }
            const bool is_last   = (s + 1u == stages_.size());
            const bool emit_tail = is_last && !lm_head_on_lead_;
            stages_[s]->run_stage_prefill_embd(s == 0u ? embd : nullptr, count, emit_tail ? logits_out : nullptr);
        }
        if (lm_head_on_lead_) {
            const size_t last = stages_.size() - 1u;
            shared_ops_->copy_peer(stage_devs_[0], stages_[0]->stage_stream_ptr(),
                                   stage_devs_[last], stages_[last]->stage_stream_ptr(),
                                   static_cast<size_t>(count) * stages_[0]->stage_stream_row_bytes());
            if (is_ds4) {
                shared_ops_->copy_peer(stage_devs_[0], stages_[0]->ds4_pre_ptr(),
                                       stage_devs_[last], stages_[last]->ds4_pre_ptr(),
                                       static_cast<size_t>(count) * stages_[0]->ds4_pre_row_bytes());
            }
            stages_[0]->run_stage_head(count, /*want_argmax=*/false, logits_out != nullptr, nullptr, logits_out);
        }
        const size_t head_idx = head_stage_idx();
        sync_hy4_helper_state();
        if (stages_[head_idx]->hy4_dfly2_active()) {
            for (size_t s = 0; s < stages_.size(); ++s) {
                if (s == head_idx) continue;
                (void)stages_[head_idx]->hy4_stream_dfly2_taps_from(*stages_[s], stage_devs_[s], pos0, count);
            }
        }
    }

    struct ds4_tp_group_rec {
        size_t   flat_begin  = 0;
        size_t   rank_count  = 0;
        int      comm_idx    = -1;
        uint32_t layer_begin = 0;
        uint32_t layer_end   = 0;
        bool     holds_head  = false;
    };

    bool has_steer_ = false;
    bool lm_head_on_lead_ = false;
    bool supports_stage_prefill_slice_ = false;
    bool nc_tp_active_ = false;
    bool glm53_tp_active_ = false;
    bool hy4_tp_active_ = false;
    mutable bool hy4_expert_helper_active_ = false;
    bool hy4_tp_has_helper_ = false;
    bool ds4_tp_active_ = false;
    bool cold_upload_done_ = false;
    size_t hy4_tp_count_ = 0;
    size_t ds4_head_stage_flat_idx_ = 0u;
    size_t vision_stage_idx_ = 0u;
    mutable loaded_bundle bundle_;
    q4::gguf_model_file::mmap_lease gguf_startup_lease_;
    std::shared_ptr<maya::exec::SharedRamBudget> shared_ram_budget_;
    std::unique_ptr<q4_dev_ops> shared_ops_;         // MUST outlive shared_ledger_ops_, stages_, tp_comm_, ds4_tp_comms_, tp_graph_coord_
    std::unique_ptr<q4_dev_ops> shared_ledger_ops_;  // MUST outlive tp_comm_, ds4_tp_comms_, tp_graph_coord_
    maya::multigpu::ChunkSignalSync chunk_sync_;
    std::unique_ptr<MultiGpuAllReduce> tp_comm_;
    std::vector<std::unique_ptr<MultiGpuAllReduce>> ds4_tp_comms_;
    std::vector<ds4_tp_group_rec> ds4_tp_groups_;
    std::unique_ptr<TpGraphCoordinator> tp_graph_coord_;
    std::vector<std::unique_ptr<maya::e2e::gpu_model>> stages_;
    std::vector<int> stage_devs_;
    std::vector<uint32_t> stage_begins_;
    std::vector<uint32_t> stage_ends_;
    std::vector<int32_t>  dflash_target_layers_;
    std::vector<std::vector<size_t>> dflash_stage_tap_slots_;
    int ds4_cand_stage_ = -1;
    mutable std::string split_summary_;
    std::unique_ptr<maya::e2e::gpu_model> gpu_;
    std::unique_ptr<maya::e2e::cpu_model> cpu_;
    std::unique_ptr<maya::draft::DFly2Loader> cpu_dfly2_;
    std::unique_ptr<maya::draft::DSparkXs2Loader> cpu_dspark_xs2_;
    const q4::gguf_tensor *cpu_tok_embd_ = nullptr;
    const q4::gguf_tensor *cpu_lm_head_ = nullptr;
    std::unique_ptr<maya::vision::VisionRuntime> cpu_vision_rt_;
    std::shared_ptr<const q4::mmproj> mmproj_;
    bool last_vision_encode_used_gpu_ = false;
    mutable q4::backend_info info_;
    mutable uint64_t last_expert_info_gen_ = UINT64_MAX;
    mutable bool last_expert_info_cold_ = false;
    q4::backend_memory mem_;
    q4::backend_counters counters_;
    std::vector<seq_slot> seqs_;
    std::unordered_map<int32_t, rp_entry> rps_;
    int32_t next_rp_id_ = 1;
    uint32_t active_model_slot_ = 0u;
    bool active_model_slot_valid_ = false;
    mutable std::vector<std::vector<uint8_t>> fixed_stage_scratch_;
    uint64_t unusable_owner_token_ = maya::exec::allocate_owner_lifetime_token();
#if defined(_WIN32)
    q4_win_hip_d0_keepalive win_d0_ka_;
#endif
};

}  // namespace

tp_expert_aggregate aggregate_tp_expert_placements(
    const std::vector<maya::e2e::gpu_model::tp_expert_placement> &ranks) {
    tp_expert_aggregate agg{};
    std::map<uint32_t, std::vector<std::pair<uint32_t, uint32_t>>> ranges_by_layer;
    for (const auto &tp : ranks) {
        if (!tp.active) continue;
        agg.shard_bytes   += tp.local_shard_bytes;
        agg.replica_bytes += tp.replica_bytes;
        for (const auto &rng : tp.shard_ranges) {
            if (rng.count > 0u) {
                ranges_by_layer[rng.layer_id].push_back({rng.begin, rng.begin + rng.count});
            }
        }
    }
    for (auto &kv : ranges_by_layer) {
        auto &ivs = kv.second;
        std::sort(ivs.begin(), ivs.end());
        uint32_t cur_lo = 0u, cur_hi = 0u;
        bool have = false;
        for (const auto &iv : ivs) {
            if (!have) {
                cur_lo = iv.first;
                cur_hi = iv.second;
                have   = true;
            } else if (iv.first <= cur_hi) {
                cur_hi = std::max(cur_hi, iv.second);
            } else {
                agg.distinct_sharded_experts += (cur_hi - cur_lo);
                cur_lo = iv.first;
                cur_hi = iv.second;
            }
        }
        if (have) agg.distinct_sharded_experts += (cur_hi - cur_lo);
    }
    return agg;
}

loaded_module_info probe_module_info(const std::string &model_path) {
    loaded_bundle b = open_and_bind(model_path);
    return b.info;
}

void module_preload_weights(q4::backend &be) {
    if (auto *pb = dynamic_cast<plugin_backend *>(&be)) {
        pb->preload_weights();
    }
}

std::unique_ptr<q4::backend> make_module_backend(const module_backend_options &opt,
                                                 loaded_module_info *info_out) {
    loaded_bundle b = open_and_bind(opt.model_path, opt.test_registry);
    auto be = std::make_unique<plugin_backend>(std::move(b), opt);
    if (info_out) *info_out = be->module_info();
    return be;
}

bool configure_module_dflash_taps(q4::backend &be, const std::vector<int32_t> &target_layers) {
    auto *pb = dynamic_cast<plugin_backend *>(&be);
    return pb != nullptr && pb->configure_dflash_taps(target_layers);
}

void module_decode_tok_embd(const q4::backend &be, uint32_t token_id, float *dst) {
    const auto *pb = dynamic_cast<const plugin_backend *>(&be);
    if (!pb) throw q4::error("module_decode_tok_embd: backend is not a module_backend");
    pb->decode_tok_embd(token_id, dst);
}

void module_project_lm_head(q4::backend &be, const float *hidden_rows, uint32_t count, float *logits_out) {
    auto *pb = dynamic_cast<plugin_backend *>(&be);
    if (!pb) throw q4::error("module_project_lm_head: backend is not a module_backend");
    pb->project_lm_head(hidden_rows, count, logits_out);
}

bool module_get_dflash_gpu_ctx(q4::backend &be, module_dflash_gpu_ctx &out) {
    auto *pb = dynamic_cast<plugin_backend *>(&be);
    return pb != nullptr && pb->get_dflash_gpu_ctx(out);
}

void module_project_lm_head_dev(q4::backend &be, const float *d_hidden_rows, uint32_t count, float *logits_out,
                                int32_t *argmax_out) {
    auto *pb = dynamic_cast<plugin_backend *>(&be);
    if (!pb) throw q4::error("module_project_lm_head_dev: backend is not a module_backend");
    pb->project_lm_head_dev(d_hidden_rows, count, logits_out, argmax_out);
}

bool module_project_lm_head_top_dev(q4::backend &be, const float *d_hidden_rows, uint32_t count, uint32_t k,
                                    std::vector<int32_t> &ids_out, std::vector<float> &vals_out) {
    auto *pb = dynamic_cast<plugin_backend *>(&be);
    if (!pb) return false;
    return pb->project_lm_head_top_dev(d_hidden_rows, count, k, ids_out, vals_out);
}

}  // namespace maya::exec
