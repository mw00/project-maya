// src/core/glm_multi.cu - several conversations at once (MAYA_GLM_SEQS=<n>); see glm_model.hpp (SeqCtx).
//
// Every per-sequence thing a part keeps lives in its state arena (the residual, the KDA states and conv histories, the
// DSA latent / indexer caches) plus a handful of members (the position, the snapshot, the image rows).  A part holds n
// arenas and binds one: the token path, the prompt path, snapshots and slots all read `state_`, so they work on the
// bound sequence unchanged.  Activations and the tiers' machinery stay shared: a part runs one token at a time on its
// stream, whichever sequence it belongs to.
//
// THE PIPELINED DECODE.  multi_issue enqueues one token of one sequence through every part (each part's layers on its
// stream, the residual crossing over through that sequence's pinned hop slot, ordered by an event) and its head and
// sampler on the tail, and returns at once.  With several sequences in flight, the cards of a layer split work on
// different sequences at the same time: the first card on sequence C while the last one is on A.  The host only waits
// for the oldest sequence's token (multi_take), and issues that sequence's next one right away.
#include "glm_fast_state.hpp"
#include "glm_residual.hpp"   // glm-dsa B2.3 (W6 fix)
#include "maya/core/glm_link.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

namespace maya::core {

static bool multi_host_snap_on() {
    const char* v = getenv("MAYA_GLM_MULTI_HOST_SNAP");
    return v != nullptr && std::atoi(v) != 0;
}

void Glm5Model::seq_bind(int s) {
    ckpt_join();   // (ckpt_save_snapshot reads snap_ / snap_pool_)
    if (seq_.empty() || s == cur_seq_ || s < 0 || s >= (int) seq_.size()) return;
    SeqCtx& o = seq_[(size_t) cur_seq_];
    o.state = state_;
    o.pos = pos_;
    o.snap = snap_;
    o.snap_pool = snap_pool_;
    o.snap_host = snap_host_;
    o.snap_pos = snap_pos_;
    o.kda_bak = kda_bak_;
    o.last_tok = last_tok_;
    o.img_pos = std::move(img_pos_);
    o.img_rows = std::move(img_rows_);
    o.max_ctx = max_ctx_;
    o.bytes = state_bytes_;
    o.ik_ring = ik_ring_;
    std::swap(o.kda_S, kda_S_);
    std::swap(o.kda_conv, kda_conv_);
    std::swap(o.dsa_lat, dsa_lat_);
    std::swap(o.dsa_ik, dsa_ik_);
    std::swap(o.dsa_ig, dsa_ig_);
    std::swap(o.dsa_pool, dsa_pool_);
    o.kv = kv_;   // (KV streaming: the bound sequence's stream lives in kv_, its SeqCtx holds none)
    std::swap(o.lay, lay_);   // glm-dsa B4.1
    SeqCtx& n = seq_[(size_t) s];
    state_ = n.state;
    pos_ = n.pos;
    snap_ = n.snap;
    snap_pool_ = n.snap_pool;
    snap_host_ = n.snap_host;
    snap_pos_ = n.snap_pos;
    kda_bak_ = n.kda_bak;
    last_tok_ = n.last_tok;
    img_pos_ = std::move(n.img_pos);
    img_rows_ = std::move(n.img_rows);
    n.img_pos.clear();
    n.img_rows.clear();
    max_ctx_ = n.max_ctx;
    state_bytes_ = n.bytes;
    ik_ring_ = n.ik_ring;
    std::swap(n.kda_S, kda_S_);
    std::swap(n.kda_conv, kda_conv_);
    std::swap(n.dsa_lat, dsa_lat_);
    std::swap(n.dsa_ik, dsa_ik_);
    std::swap(n.dsa_ig, dsa_ig_);
    std::swap(n.dsa_pool, dsa_pool_);
    kv_ = n.kv;
    n.kv = nullptr;
    std::swap(n.lay, lay_);   // glm-dsa B4.1
    cur_seq_ = s;
}

void Glm5Model::seq_bind_all(int s) {
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) m->seq_bind(s);
}

// load_pack's state layout (fast path) for a context of ctx tokens: the residual pair, then the NextN block's DSA
// caches, then this part's layers - the offsets into c's vectors, the bytes returned
uint64_t Glm5Model::seq_layout(int64_t ctx, SeqCtx& c) const {
    // glm-dsa B4.1: the layout descriptor (glm_state_carve) - Flash's offsets are the ones this function computed by
    // hand in v1.1.55 (residual pair, NextN block, then the part's layers; FP16 / INT8 latents; the 8192 + 64 ring;
    // KV streaming's kv_resident_cells rows), glm-dsa's its own; the sequence keeps the layout (seq_bind swaps it)
    const Glm5Geometry& g = g_;
    const int64_t kv_cells = kv_resident_cells(g.idx_kpool, ctx);
    const int64_t lat_rows = kv_cells > 0 ? kv_cells : ctx;
    GlmStateLayout L;
    std::string err;
    if (!glm_state_carve(g, l0_, l1_, mtp_il_, ctx, lat_q8_ ? GlmStateMode::Int8 : GlmStateMode::Fp16,
                         glm_state_fast_ik_ring(ctx), L, err, lat_rows)) {
        std::fprintf(stderr, "glm multi: %s\n", err.c_str());
        c.bytes = 0;
        return 0;
    }
    c.kda_S = L.kda_S;
    c.kda_conv = L.kda_conv;
    c.dsa_lat = L.dsa_lat;
    c.dsa_ik = L.dsa_ik;
    c.dsa_ig = L.dsa_ig;
    c.dsa_pool = L.dsa_pool;
    c.ik_ring = L.ik_ring;
    c.max_ctx = ctx;
    c.bytes = L.bytes;
    c.lay = std::move(L);
    return c.bytes;
}

// MAYA_GLM_SEQS=<n> (1..8): n - 1 more state arenas on this part, zeroed - each for MAYA_GLM_SEQ_CTX tokens
// (default: the engine's context; at least 8320, at most the context).  Called by load_pack right after the first
// arena, so the expert pool is sized from what is left.
bool Glm5Model::seq_alloc_arenas(std::string& err) {
    const char* v = getenv("MAYA_GLM_SEQS");
    const int n = v ? std::max(1, std::min(8, std::atoi(v))) : 1;
    if (n <= 1) return true;
    int64_t ctx = max_ctx_;
    if (const char* c = getenv("MAYA_GLM_SEQ_CTX")) ctx = std::max<int64_t>(8320, std::min<int64_t>(max_ctx_, std::atoll(c)));
    cudaSetDevice(dev_);
    seq_.assign((size_t) n, SeqCtx{});
    // the first sequence's layout recomputed must be the one load_pack made, or the others' would be wrong
    SeqCtx check;
    if (seq_layout(max_ctx_, check) != state_bytes_ || check.dsa_pool != dsa_pool_ || check.kda_conv != kda_conv_ ||
        check.dsa_lat != dsa_lat_ || check.ik_ring != ik_ring_) {
        err = "glm multi: the state layout does not match load_pack's (this build cannot run MAYA_GLM_SEQS)";
        return false;
    }
    seq_[0].state = state_;
    uint64_t more = 0;
    for (int s = 1; s < n; ++s) {
        SeqCtx& c = seq_[(size_t) s];
        seq_layout(ctx, c);
        float* a = nullptr;
        if (cudaMalloc(&a, c.bytes) != cudaSuccess) {
            cudaGetLastError();
            err = "pack: sequence state " + std::to_string(s) + " of " + std::to_string(n) + " (" +
                  std::to_string(c.bytes >> 20) + " MB) does not fit on CUDA" + std::to_string(dev_) +
                  " - fewer MAYA_GLM_SEQS or a smaller MAYA_GLM_SEQ_CTX";
            return false;
        }
        cudaMemset(a, 0, c.bytes);
        c.state = a;
        more += c.bytes;
        // KV streaming: its own host copy and residency maps (a context of the window or less is not streamed)
        const int64_t kv_cells = kv_resident_cells(g_.idx_kpool, ctx);
        if (kv_cells > 0) {
            c.kv = kv_stream_make(kv_cells, ctx, err);
            if (c.kv == nullptr && !err.empty()) return false;
        }
    }
    // every sequence's snapshot (its recurrent states and the open key pool: the prompt cache, PAUSE) now as well:
    // made on demand, after the expert pool had taken the card, only the first found room
    const Glm5Geometry& g = g_;
    const size_t run = (size_t) g.d_inner() * g.kda_head_dim + (size_t) 3 * g.d_inner() * (g.d_conv - 1);
    int n_rec = 0;
    for (int il = l0_; il < l1_; ++il) n_rec += g.is_recr(il) ? 1 : 0;
    const size_t pool_floats = dsa_layers().size() * 2 * (size_t) ((g.idx_kpool - 1) * g.idx_key);
    const bool host_snap = multi_host_snap_on();
    for (int s = 0; s < n; ++s) {
        float*& snap = s == 0 ? snap_ : seq_[(size_t) s].snap;
        float*& snap_pool = s == 0 ? snap_pool_ : seq_[(size_t) s].snap_pool;
        bool& sh = s == 0 ? snap_host_ : seq_[(size_t) s].snap_host;
        if (snap == nullptr && snap_pool == nullptr) sh = host_snap;
        if ((snap == nullptr && n_rec > 0 && !snap_buf_alloc(&snap, (size_t) n_rec * run, sh)) ||
            (snap_pool == nullptr && pool_floats > 0 && !snap_buf_alloc(&snap_pool, pool_floats, sh))) {
            err = "pack: the snapshot of sequence " + std::to_string(s) + " of " + std::to_string(n) +
                  (sh ? " does not fit in host pinned RAM" : " does not fit on CUDA" + std::to_string(dev_)) +
                  " - fewer conversations at once (--parallel)";
            return false;
        }
        if (!sh) more += (uint64_t) ((n_rec > 0 ? (size_t) n_rec * run : 0) + pool_floats) * sizeof(float);
    }
    std::fprintf(stderr,
                 host_snap ? "glm multi: CUDA%d %d sequence states: the first for %lld tokens (%.2f GB), %d more for %lld "
                             "(%.2f GB in all; sequence snapshots in host pinned RAM)\n"
                           : "glm multi: CUDA%d %d sequence states: the first for %lld tokens (%.2f GB), %d more for %lld "
                             "(%.2f GB in all, with every sequence's snapshot)\n",
                 dev_, n, (long long) max_ctx_, (double) state_bytes_ / 1e9, n - 1, (long long) ctx,
                 (double) more / 1e9);
    // several conversations drafting at once (MAYA_GLM_MULTI_MTP): their windows' buffers, before the pool too
    if (multi_mtp_setting() > 0 && !mtpw_alloc(err)) return false;
    // one GPU decodes the sequences together; opt-in split rows need the same activations on every part, before its pool
    if ((n_parts_ == 1 || split_rows_setting() > 0) && glm_rows_ok(g_.arch)) return rows_alloc(err);   // glm-dsa takes the pipelined path
    return true;
}

bool Glm5Model::seq_pipe_ready(std::string& err) {
    const Glm5Geometry& g = g_;
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
        if (m->seq_.empty()) {
            err = "glm multi: one sequence state only (MAYA_GLM_SEQS)";
            return false;
        }
        cudaSetDevice(m->dev_);
        for (auto& c : m->seq_) {
            if (c.hop_h != nullptr) continue;
            if (cudaHostAlloc((void**) &c.hop_h, glmres::res_hop_bytes(g), cudaHostAllocPortable) !=
                    cudaSuccess ||
                cudaHostAlloc((void**) &c.emb_h, (size_t) g.n_embd * sizeof(float), cudaHostAllocPortable) !=
                    cudaSuccess ||
                cudaHostAlloc((void**) &c.tok_h, sizeof(int), cudaHostAllocPortable) != cudaSuccess ||
                cudaEventCreateWithFlags(&c.ev_hop, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&c.ev_done, cudaEventDisableTiming) != cudaSuccess) {
                cudaGetLastError();
                err = "glm multi: the pipeline buffers did not allocate";
                return false;
            }
        }
    }
    cudaSetDevice(dev_);
    return true;
}

bool Glm5Model::multi_issue(int s, int32_t token, const maya::kernels::SamplerParams& sp, std::string& err) {
    if (s < 0 || s >= seq_count() || seq_.empty()) {
        err = "glm multi: no sequence " + std::to_string(s);
        return false;
    }
    if (seq_[0].hop_h == nullptr && !seq_pipe_ready(err)) return false;
    const Glm5Geometry& g = g_;
    seq_bind_all(s);
    FastState* F = fast_;
    SeqCtx& c = seq_[(size_t) s];
    const int64_t p = pos_++;
    if (p + 1 >= max_ctx_) {
        err = "glm multi: the context is full";
        return false;
    }
    const ggml_type_traits* tt = ggml_get_type_traits((ggml_type) pack_emb_type_);
    if (tt == nullptr || tt->to_float == nullptr || pack_emb_src_ == nullptr) {
        err = "glm multi: no embedding dequantizer";
        return false;
    }
    // this sequence's own pinned row: its previous token has completed (multi_take), so no copy still reads it
    tt->to_float(pack_emb_src_ + (size_t) token * ggml_row_size((ggml_type) pack_emb_type_, g.n_embd), c.emb_h,
                 g.n_embd);
    if (const float* img = image_row(p)) std::memcpy(c.emb_h, img, (size_t) g.n_embd * sizeof(float));
    cudaSetDevice(dev_);
    cudaMemcpyAsync(F->emb, c.emb_h, (size_t) g.n_embd * sizeof(float), cudaMemcpyHostToDevice, F->cs);
    glmres::res_embed(g, F->emb, state_, F->cs);   // glm-dsa B2.3 (mHC: gf::embed_streams)
    if (!fast_layers(p, false, err)) return false;
    Glm5Model* tail = this;
    const size_t hop = glmres::res_hop_bytes(g);   // glm-dsa B2.3
    for (Glm5Model* B = split_next_.get(); B != nullptr; B = B->split_next_.get()) {
        SeqCtx& ca = tail->seq_[(size_t) s];
        cudaSetDevice(tail->dev_);
        cudaMemcpyAsync(ca.hop_h, tail->state_, hop, cudaMemcpyDeviceToHost, tail->fast_->cs);
        cudaEventRecord(ca.ev_hop, tail->fast_->cs);
        cudaSetDevice(B->dev_);
        B->pos_ = pos_;
        cudaStreamWaitEvent(B->fast_->cs, ca.ev_hop, 0);
        cudaMemcpyAsync(B->state_, ca.hop_h, hop, cudaMemcpyHostToDevice, B->fast_->cs);
        if (!B->fast_layers(p, true, err)) return false;
        tail = B;
    }
    FastState* FT = tail->fast_;
    SeqCtx& ct = tail->seq_[(size_t) s];
    cudaSetDevice(tail->dev_);
    glmres::res_head(g, tail->state_, tail->w_.at("output_norm.weight"), FT->head_x, FT->head_xq, FT->cs);   // glm-dsa B2.3
    tail->mtp_carry_note(p, FT->head_x, FT->cs);   // glm-dsa B15.3: the NextN carrier of this sequence
    const WSlot& ow = tail->ws_map_.at("output.weight");
    gf::MvJob o = {ow.q, FT->head_xq, FT->head_x, tail->sc_ + tail->sc_logits, nullptr, 1.0f, ow.type, g.n_embd,
                   g.n_vocab};
    if (ow.type == 0) o.w = ow.f32;
    if (!gf::mv(&o, 1, FT->cs)) {
        err = "glm multi: output head";
        return false;
    }
    // the logits are the tail's shared scratch: the draw goes on the same stream right behind them, before the next
    // sequence's head can write them again
    if ((sp.greedy || sp.temperature <= 0.0f) && sp.penalty_last_n <= 0)   // (penalties: the sampler's greedy pick)
        gf::argmax(tail->sc_ + tail->sc_logits, g.n_vocab, FT->tok, FT->cs);
    else
        tail->pick_tokens(tail->sc_ + tail->sc_logits, 1, sp, nullptr, 0, FT->tok, FT->cs);
    cudaMemcpyAsync(ct.tok_h, FT->tok, sizeof(int), cudaMemcpyDeviceToHost, FT->cs);
    cudaEventRecord(ct.ev_done, FT->cs);
    cudaSetDevice(dev_);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("glm multi: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool Glm5Model::link_pump(bool all, std::string& err) {
    namespace gl = maya::core::glmlink;
    if (link_out_.empty()) return true;
    Glm5Model* tail = this;
    while (tail->split_next_) tail = tail->split_next_.get();
    const size_t hop = (size_t) g_.hc * g_.n_embd * sizeof(float);
    size_t i = 0;
    bool ok = true;
    for (; ok && i < link_out_.size(); ++i) {
        const LinkOut& o = link_out_[i];
        if (o.type != gl::kHop) {
            ok = gl::send_pair((gl::Type) o.type, o.pos, o.val, o.n);
            if (!ok) err = "glm link: down";
            continue;
        }
        SeqCtx& ct = tail->seq_[(size_t) o.seq];
        cudaSetDevice(tail->dev_);
        if (!all) {   // (not done yet: it and what follows wait for the next call)
            const cudaError_t q = cudaEventQuery(ct.ev_hop);
            if (q == cudaErrorNotReady) break;
            ok = glmfast::cuda_ok(q, "glm link rows out", err);
        } else {
            ok = glmfast::wait_event(ct.ev_hop, "glm link rows out", err);
        }
        for (Glm5Model* m = this; ok && m != nullptr; m = m->split_next_.get()) ok = m->fast_->route_ok(err);
        // (what a token ends with in fast_token, before the row leaves: a failed launch or copy must not become a
        // row on the back)
        if (ok)
            if (const cudaError_t fe = cudaGetLastError(); fe != cudaSuccess) {
                err = std::string("glm multi: ") + cudaGetErrorString(fe);
                ok = false;
            }
        if (ok && gf::launch_errors() > 0) {
            err = "glm multi: " + std::to_string(gf::launch_errors()) + " kernel launch(es) failed (see stderr)";
            ok = false;
        }
        ok = ok && gl::send_hop(o.pos, 1, ct.hop_h, hop, err);
    }
    cudaSetDevice(dev_);
    // (a failure: the link is down and the requests fail - nothing queued goes later)
    if (!ok) link_out_.clear();
    else link_out_.erase(link_out_.begin(), link_out_.begin() + (long) i);
    return ok;
}

bool Glm5Model::link_send_pair(uint32_t type, int64_t pos, int32_t val, int32_t n, std::string& err) {
    link_out_.push_back({type, -1, pos, val, n});
    return link_pump(false, err);
}

bool Glm5Model::link_tok_pump(bool wait_head, std::string& err) {
    namespace gl = maya::core::glmlink;
    if (link_tok_q_.empty()) return true;
    Glm5Model* tail = this;
    while (tail->split_next_) tail = tail->split_next_.get();
    if (link_tok_.size() != seq_.size()) link_tok_.assign(seq_.size(), -1);
    size_t i = 0;
    bool ok = true;
    for (; ok && i < link_tok_q_.size(); ++i) {
        const int s = link_tok_q_[i];
        SeqCtx& ct = tail->seq_[(size_t) s];
        cudaSetDevice(tail->dev_);
        if (!wait_head || i > 0) {
            const cudaError_t q = cudaEventQuery(ct.ev_done);
            if (q == cudaErrorNotReady) break;
            ok = glmfast::cuda_ok(q, "glm multi token", err);
        } else {
            ok = glmfast::wait_event(ct.ev_done, "glm multi token", err);
        }
        for (Glm5Model* m = this; ok && m != nullptr; m = m->split_next_.get()) ok = m->fast_->route_ok(err);
        // (a failed launch or copy leaves the token of the step before in tok_h: it must not go out as this one's)
        if (ok)
            if (const cudaError_t fe = cudaGetLastError(); fe != cudaSuccess) {
                err = std::string("glm multi: ") + cudaGetErrorString(fe);
                ok = false;
            }
        if (ok && gf::launch_errors() > 0) {
            err = "glm multi: " + std::to_string(gf::launch_errors()) + " kernel launch(es) failed (see stderr)";
            ok = false;
        }
        if (ok && (ct.tok_h[0] < 0 || ct.tok_h[0] >= g_.n_vocab)) {
            err = "glm multi: the head picked " + std::to_string(ct.tok_h[0]) + ", which is no token id";
            ok = false;
        }
        if (!ok) break;
        link_tok_[(size_t) s] = ct.tok_h[0];
        if (!gl::send_tok(gl::kTok, link_pos_[(size_t) s], ct.tok_h[0])) {
            err = "glm link: down";
            ok = false;
        }
    }
    cudaSetDevice(dev_);
    if (!ok) {
        // (none of the queued tokens goes out: multi_take must not hand a sequence the token of its step before)
        for (const int s : link_tok_q_) link_tok_[(size_t) s] = -1;
        link_tok_q_.clear();
        link_tok_err_ = err;
    } else {
        link_tok_q_.erase(link_tok_q_.begin(), link_tok_q_.begin() + (long) i);
    }
    return ok;
}

int Glm5Model::multi_take(int s, std::string& err) {
    namespace gl = maya::core::glmlink;
    const gl::Role lrole = gl::role();
    if (lrole != gl::kNone && (s < 0 || (size_t) s >= link_pos_.size() || link_pos_[(size_t) s] < 0)) {
        err = "glm link: no row was issued for sequence " + std::to_string(s);
        return -1;
    }
    if (lrole == gl::kFront) {
        // the two-rig split's front: what is queued goes out as it gets ready (the back takes it in this order) while
        // this sequence's token is waited for - the back sends it as soon as it is picked.  (A row that is not ready
        // after 5 s: the rest is waited for under the engine's own watchdog - wait_event - instead of polled)
        const auto t0 = std::chrono::steady_clock::now();
        for (;;) {
            if (!link_pump(false, err)) return -1;
            if (link_out_.empty() || gl::readable()) break;
            if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(5)) {
                if (!link_pump(true, err)) return -1;
                break;
            }
            std::this_thread::yield();
        }
        int32_t tk = -1;
        if (!gl::recv_tok(gl::kTok, link_pos_[(size_t) s], tk, err)) return -1;
        if (tk < 0 || tk >= g_.n_vocab) {   // (the next token's embedding row is read by this id)
            err = "glm link: the back sent " + std::to_string(tk) + ", which is no token id";
            gl::abort_link(err);
            return -1;
        }
        for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get())
            if (!m->fast_->route_ok(err)) return -1;
        if (s == cur_seq_) last_tok_ = tk;
        else seq_[(size_t) s].last_tok = tk;
        return tk;
    }
    if (lrole == gl::kBack) {
        // the back: this sequence's token went out already (link_tok_pump), or goes now with those before it
        while (std::find(link_tok_q_.begin(), link_tok_q_.end(), s) != link_tok_q_.end())
            if (!link_tok_pump(true, err)) return -1;
        const int tok = link_tok_.size() > (size_t) s ? link_tok_[(size_t) s] : -1;
        if (tok < 0) {   // (its token failed, here or while this side waited for the front - link_tok_pump)
            err = !link_tok_err_.empty() ? link_tok_err_ : "glm link: no token for sequence " + std::to_string(s);
            return -1;
        }
        if (s == cur_seq_) last_tok_ = tok;
        else seq_[(size_t) s].last_tok = tok;
        return tok;
    }
    Glm5Model* tail = this;
    while (tail->split_next_) tail = tail->split_next_.get();
    SeqCtx& ct = tail->seq_[(size_t) s];
    cudaSetDevice(tail->dev_);
    if (!glmfast::wait_event(ct.ev_done, "glm multi token", err)) return -1;
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get())
        if (!m->fast_->route_ok(err)) return -1;
    if (gf::launch_errors() > 0) {
        err = "glm multi: " + std::to_string(gf::launch_errors()) + " kernel launch(es) failed (see stderr)";
        return -1;
    }
    cudaSetDevice(dev_);
    const int tok = ct.tok_h[0];
    if (s == cur_seq_) last_tok_ = tok;
    else seq_[(size_t) s].last_tok = tok;
    return tok;
}

bool Glm5Model::multi_boundary(std::string& err) {
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
        cudaSetDevice(m->dev_);
        if (!m->fast_boundary(err)) return false;
    }
    cudaSetDevice(dev_);
    return true;
}

}  // namespace maya::core
