// src/core/glm_prompt_cache_engine.cpp - the prompt cache's GLM glue (include/maya/core/glm_prompt_cache.hpp,
// engine_put / engine_take).  One store per loaded model, opened at its first use with the model's identity
// (Glm5Model::pcache_identity); saves go through Maya's Glm5Model::slot_save, restores through
// Glm5Model::slot_load_prefix (src/core/glm_prompt_cache_model.cu).  The store is engine-agnostic
// (maya::promptcache); this file supplies the adapter.
#include "maya/core/glm_prompt_cache.hpp"

#include "maya/core/glm_env.hpp"
#include "maya/core/glm_model.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <mutex>

namespace maya::core::glmpc {

using maya::promptcache::Store;
using maya::promptcache::config_env;
using Adapter = maya::promptcache::Store::Adapter;

namespace {

std::mutex g_mu;

// The engine side of the store: how this model's state is written, read back and where a restore may land.
Adapter adapter_of(Glm5Model& model) {
    Adapter a;
    a.save = [&model](const std::string& path, std::string& err) { return model.slot_save(path, err); };
    a.load_prefix = [&model](const std::string& path, int64_t n_file, int64_t n_use, int64_t& actual, std::string& err) {
        const bool ok = model.slot_load_prefix(path, n_file, n_use, err);
        actual = ok ? n_use : 0;   // glm-dsa: every cache is per position, so any prefix restores exactly
        return ok;
    };
    a.spacing = 0;                 // ... and every prefix restores
    return a;
}


// the model's store, opened on first use; null when the cache is off for this model.  MAYA_GLM_NO_REUSE turns it off
// as it turns off Maya's snapshot reuse and slots (slot_max 0): a cold-prefill measurement must not restore anything.
Store* store_of(Glm5Model& model) {
    static std::map<const Glm5Model*, std::unique_ptr<Store>> stores;
    const char* dir = std::getenv("MAYA_PROMPT_CACHE_DIR");
    if (dir == nullptr || dir[0] == '\0') dir = std::getenv("MAYA_GLM_PROMPT_CACHE_DIR");
    if (dir == nullptr || dir[0] == '\0' || !model.fast()) return nullptr;
    if (maya::glmenv::no_reuse_env()) {
        static bool said = false;
        if (!said) std::fprintf(stderr, "glm prompt cache: off (MAYA_GLM_NO_REUSE)\n");
        said = true;
        return nullptr;
    }
    auto it = stores.find(&model);
    if (it == stores.end()) {
        auto s = std::make_unique<Store>();
        std::string log;
        s->open(config_env(model.pcache_identity()), log);
        if (!log.empty()) std::fprintf(stderr, "glm %s\n", log.c_str());
        it = stores.emplace(&model, std::move(s)).first;
    }
    return it->second->on() ? it->second.get() : nullptr;
}

// The state an entry is written and read in: the plain model or the ablated one, and for the ablated state the
// direction itself (ablate_what()), so another direction's states are never taken for this one's.
std::string state_of(Glm5Model& model, bool ablate) {
    if (!ablate || !model.ablate_loaded()) return "ablate=0";
    return "ablate=1 " + model.ablate_what();
}

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace

bool engine_on(Glm5Model& model) {
    std::lock_guard<std::mutex> lk(g_mu);
    return store_of(model) != nullptr;
}

void engine_put(Glm5Model& model, const std::vector<int32_t>& snap_tokens, bool text_only) {
    std::lock_guard<std::mutex> lk(g_mu);
    Store* s = store_of(model);
    if (s == nullptr || !text_only || snap_tokens.empty() || model.snapshot_pos() != (int64_t) snap_tokens.size()) return;
    const auto t0 = std::chrono::steady_clock::now();
    std::string err;
    bool stored = false;
    Adapter a = adapter_of(model);
    // glm-dsa's caches are per position, so every prefix restores (spacing 0).  Flash keeps a recurrent state (the KDA
    // runs) and the indexer rings: it resumes only at the position it was saved at, which is this entry's end.
    if (model.geometry().arch != GlmArch::GlmDsa) a.spacing = (int64_t) snap_tokens.size();
    const bool ok = s->put(snap_tokens, state_of(model, model.ablating()), a, err, &stored);
    if (!ok)
        std::fprintf(stderr, "glm prompt cache: storing a %zu-token state failed (%s)\n", snap_tokens.size(), err.c_str());
    else if (stored)
        std::fprintf(stderr, "glm prompt cache: stored a %zu-token state (%.1f s); %zu entries, %.2f GB%s%s\n",
                     snap_tokens.size(), ms_since(t0) / 1000.0, s->entries().size(), (double) s->total_bytes() / 1e9,
                     s->evicted() ? " (least recently used evicted to the caps)" : "",
                     s->reclaimed_foreign() ? " (entries of another model or setting removed for room)" : "");
}

size_t engine_take(Glm5Model& model, const std::vector<int32_t>& prompt, bool text_only, bool ablate,
                   std::vector<int32_t>& snap_tokens, uint64_t& snap_img_hash, bool& snap_in_slot, uint64_t no_images) {
    std::lock_guard<std::mutex> lk(g_mu);
    Store* s = store_of(model);
    if (s == nullptr || !text_only) return 0;
    const auto t0 = std::chrono::steady_clock::now();
    std::string err;
    const size_t n = s->take(prompt, state_of(model, ablate), adapter_of(model), err);
    if (n == 0) {
        if (!err.empty()) {
            std::fprintf(stderr, "glm prompt cache: a restore failed (%s) - the entry is removed, the prompt is read\n",
                         err.c_str());
            snap_tokens.clear();   // (a partial read left the caches mixed: the caller resets on 0, as after slot_take)
        }
        return 0;
    }
    snap_tokens.assign(prompt.begin(), prompt.begin() + (long) n);
    snap_img_hash = no_images;
    snap_in_slot = false;
    std::fprintf(stderr, "glm prompt cache: restored %zu of %zu prompt tokens (%.1f s)\n", n, prompt.size(),
                 ms_since(t0) / 1000.0);
    return n;
}

}  // namespace maya::core::glmpc
