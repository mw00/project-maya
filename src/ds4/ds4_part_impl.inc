// src/ds4/ds4_part_impl.inc - inside Model::Impl: the pool.  Two PCs run one model: the front (the PC the server
// talks to) runs the trunk's layers [0, K), the part server the layers [K, nl), the head, the sampling and the DSpark
// drafter.  Every window's and chunk's rows leaving layer K - 1 (the hand-off a layer split passes between GPUs: the
// streams, pre, the index picks and the candidates, F32 as computed - bit for bit what the next layer would read on
// one PC) go to the part with the new rows of the KV sources its layers read; the part sends back what the front needs
// (a sampled token, a verify's verdict and the next round's drafts).  Each side keeps its own layers' state; every
// call that changes the state (windows, runs of chunks, a verify's undo, checkpoints, restore points, reset) is made on
// both, in order, so the two halves always hold the same positions.  A link that fails or times out: the front drops
// it, reads the conversation again through all its layers (it keeps the whole model) and finishes the request alone.
//
// One conversation (--parallel 1); no pictures, no slots and no log-probabilities through the link (each falls back).

// ---- state
int part_lo = 0, part_hi = 1 << 30;   // the trunk layers this process runs now (a front with a live link: [0, K))
bool part_srv = false;                // this process is a part server
bool front_only = false;              // a front that holds only its own layers (MAYA_MIXED_FRONT): no fallback
std::unique_ptr<part::Conn> pc;       // a front's link to its part (null or closed: none)
std::string part_host, part_device;   // TCP host:port, or a USB4 /dev/tbstreamN device
int part_port = 0, part_k = 0;
bool part_failed = false;   // a front: the link failed under the last call
bool part_pending = false;  // a front: the link failed between calls - the conversation must be read again here
bool front_dead = false;    // a MAYA_MIXED_FRONT front whose link failed: it cannot go on (broken(): the engine ends)
bool part_defer = false;    // a front: forward() keeps its window's frame in part_w (verify sends it)
int part_timeout_ms = 20000;
part::Writer part_w;
double part_net_ms = 0, part_wait_ms = 0, part_local_ms = 0;   // a front: time sending; waiting for replies; own layers
double part_remote_ms = 0;   // a front: the part's own time on the calls it answered (it says so in each answer)
double part_busy_ms = 0;     // a part: its time on the calls since its last answer
double part_busy_total = 0;
int64_t part_waits = 0, part_pre_hits = 0;
int64_t part_rounds = 0, part_tx_bytes = 0;
// DS4_POOL_PROF (a part server): every step of a call waits for the GPU and adds its time to a slot; the session's end
// prints them (the waits cost a little - for measuring only)
bool pp_on = false;
double pp_t = 0, pp_ms[16] = {};
int64_t pp_n[16] = {};
int pp_redirect = -1;   // (a run of chunks: every step into its own slot)
void pp_mark(int s) {
    if (!pp_on) return;
    cudaDeviceSynchronize();
    const double t = now_ms();
    const int k = pp_redirect >= 0 ? pp_redirect : s;
    pp_ms[k] += t - pp_t;
    ++pp_n[k];
    pp_t = t;
}
struct PartSrc {
    int sidx = -1;
};
std::vector<PartSrc> part_srcs;   // the KV sources before K that layers from K on read
// a front's run of chunks: two pinned slots, a sender thread
struct PartTx {
    uint8_t* slot[2] = {nullptr, nullptr};
    size_t cap = 0;
    cudaEvent_t ev[2] = {nullptr, nullptr};
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::array<int64_t, 4>> q;   // k, slot, hdr index, raw bytes
    std::vector<std::vector<uint8_t>> hdr;  // a header a chunk
    std::atomic<int> busy[2];
    std::atomic<bool> bad{false};
    bool done = false;
    std::thread th;
    std::string err;
    int dev_id = 0;
    double send_ms = 0;
    bool shm = false;   // the slots are the shared block's (pshm): the part copies the rows out of them itself
} ptx;
// a front and its part on one PC: the block of host memory both map (the front: created and pinned; the part: opened)
part::Shm pshm;
static bool part_trace() {   // MAYA_MIXED_TRACE=1: a line a prompt run on each side (where its time went)
    static const bool on = std::getenv("MAYA_MIXED_TRACE") != nullptr && std::atoi(std::getenv("MAYA_MIXED_TRACE")) != 0;
    return on;
}
// a part server's input: the frame being read, its sources' rows and its hand-off rows
struct PartRows {
    std::vector<uint8_t> buf;
    struct S {
        int sidx;
        int64_t g_first;
        int ng;
        const uint8_t *ckv, *ik;
    };
    std::vector<S> src;
    const uint8_t* hand = nullptr;
    int T = 0, r0 = 0;   // the hand-off's rows: [r0, T) of the window / chunk
    int k = -1;
    int front_ok = 0;    // (end frame k == -1: 1 = front completed ok, 0 = front failed/stopped)
};
const PartRows* part_cur = nullptr;
// --parallel over the link: one kStepRuns frame's per-run rows (each to its own conversation's buffers) and the
// combined hand-off rows of all the step's rows (in row order, the window protocol's four blocks)
struct PartMultiRows {
    struct Run {
        int seq = 0, T = 0;
        int64_t p0 = 0;
        const PartRows* rows = nullptr;
    };
    std::vector<Run> runs;
    const uint8_t* hand = nullptr;
    int T = 0;
};
PartMultiRows* part_mr_cur = nullptr;
// --parallel over the link with MAYA_DS4_PIPE: a front's two conversation groups in flight through the part.
struct PartPipeSlot {
    bool live = false;
    int n = 0;
    std::vector<int> seqs;
    std::vector<int> lens;
    std::vector<int> toks;
};
PartPipeSlot part_pipe_slots[2];
int part_pipe_active_slot = -1;             // (a front: set by pipe_submit around step_runs)
const Model::PipeSample* part_pipe_active_samples = nullptr;
int part_pipe_spec_slot = -1;               // (a front: set by pipe_spec_submit around step_runs(spec=true))
const Model::PipeSample* part_pipe_spec_samples = nullptr;
const FeedPlan* part_plan_force = nullptr;
// a part server's chunks: frames the reader thread queued (k -1: the front's run ended; -2: the link closed)
std::mutex prx_mu;
std::condition_variable prx_cv;
std::deque<std::unique_ptr<PartRows>> prx_chunks;
std::deque<std::pair<uint32_t, std::vector<uint8_t>>> prx_ops;
std::unique_ptr<PartRows> prx_hold[2];
std::vector<std::vector<uint8_t>> prx_pool;   // frames' buffers to use again (a chunk's rows: hundreds of MB)
bool prx_run = false;                         // a run of chunks is being read (the reader holds back past two waiting)
double prx_wait_ms = 0, prx_copy_ms = 0;      // a run: waiting for the front's rows; copying them out of the block
void prx_recycle(std::unique_ptr<PartRows>& f) {   // (prx_mu held)
    if (f != nullptr && f->buf.capacity() > (1u << 20) && prx_pool.size() < 4) prx_pool.push_back(std::move(f->buf));
    f.reset();
}
// pre-drafting: the part drafts the next round right after a verify, with the last draft call's arguments
struct DraftArgs {
    bool set = false;
    float t = 0, tp = 1, mp = 0, conf_min = 0, cum_min = 0;
    int tk = 0, max_n = 0, min_n = 0;
    uint64_t seed = 0, counter = 0;
    bool same(const DraftArgs& o, bool counter_too) const {
        return set && o.set && t == o.t && tp == o.tp && mp == o.mp && conf_min == o.conf_min && cum_min == o.cum_min &&
               tk == o.tk && max_n == o.max_n && min_n == o.min_n && seed == o.seed && (!counter_too || counter == o.counter);
    }
};
DraftArgs part_dargs;   // the part: the last draft()'s; the front: the args its pre-draft was made with
struct PreDraft {
    bool have = false, q = false;
    int seq = -1;   // (--parallel: the conversation the drafts were made on)
    int y = -1;
    std::vector<int> d;
    std::vector<float> c;
} part_pre;

// ---- common
bool away(int il) const { return il < g.nl && (il < part_lo || il >= part_hi); }
// a part server leaves the front's layers' dense weights on disk (~5 GB of VRAM for experts; MAYA_POOL_SKIP_DENSE=0:
// loads them)
static bool part_skip_dense() {
    static const bool on = [] {
        const char* e = std::getenv("MAYA_POOL_SKIP_DENSE");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return on;
}
bool part_link() const { return pc != nullptr && pc->ok() && part_hi < g.nl; }
size_t part_hand_row() const { return (size_t) g.hc * g.dim * 4 + 8 * 4 + topk_stride() * 4 + cand_stride() * 4; }
int part_seq() const { return sqs.empty() ? 0 : std::clamp(sq_bound, 0, (int) sqs.size() - 1); }
bool part_bind_seq(int s, std::string& err) {   // (a part: switch the bound conversation before a single-conversation call)
    if (s < 0 || s >= seq_count()) {
        err = "pool: conversation " + std::to_string(s) + " out of range";
        return false;
    }
    if (!sqs.empty()) seq_bind(s);
    return true;
}
void part_src_list(int K) {
    part_srcs.clear();
    for (size_t s = 0; s < srcs.size(); ++s) {
        if (srcs[s].layer >= K) continue;
        bool used = false;
        for (int il = K; il < g.nl; ++il) used = used || L[(size_t) il].src == (int) s || L[(size_t) il].ik_src == (int) s;
        if (used) part_srcs.push_back({(int) s});
    }
}
// a run's / window's rows of the sources: g_first, ng of source s for positions [p0, p0 + T)
void part_src_rows(int s, int64_t p0, int T, int64_t& g_first, int& ng) const {
    const Src& sr = srcs[(size_t) s];
    g_first = p0 / sr.ratio;
    ng = (int) std::max<int64_t>(0, (p0 + T) / sr.ratio - g_first);
}
// the header of a rows block (sources, then the hand-off of T rows or none) and its raw bytes
size_t part_rows_hdr(part::Writer& w, int64_t p0, int T, bool hand, int dev, int r0 = 0) const {
    size_t raw = 0;
    w.put<uint32_t>((uint32_t) part_srcs.size());
    for (const PartSrc& ps : part_srcs) {
        const Src& sr = srcs[(size_t) ps.sidx];
        int64_t gf;
        int ng;
        part_src_rows(ps.sidx, p0, T, gf, ng);
        const bool hc = sr.ckv[(size_t) dev] != nullptr, hi = sr.ik[(size_t) dev] != nullptr;
        w.put<int32_t>(ps.sidx);
        w.put<int64_t>(gf);
        w.put<int32_t>(ng);
        w.put<uint8_t>(hc ? 1 : 0);
        w.put<uint8_t>(hi ? 1 : 0);
        raw += (size_t) ng * ((hc ? ckv_rb() : 0) + (hi ? ik_rb() : 0));
    }
    w.put<int32_t>(hand ? T : 0);
    w.put<int32_t>(hand ? r0 : 0);
    if (hand) raw += (size_t) (T - r0) * part_hand_row();
    return raw;
}
// the raw bytes after it, from device dev into dst on stream s: each source's KV rows, its index keys, then the four
// parts of the hand-off (x: the window's or the chunk's buffers)
bool part_rows_d2h(uint8_t* dst, int64_t p0, int T, const Xfer* hand, int dev, cudaStream_t s, std::string& err,
                   int r0 = 0) {
    for (const PartSrc& ps : part_srcs) {
        const Src& sr = srcs[(size_t) ps.sidx];
        int64_t gf;
        int ng;
        part_src_rows(ps.sidx, p0, T, gf, ng);
        if (ng <= 0) continue;
        if (sr.ckv[(size_t) dev] != nullptr) {
            CK(cudaMemcpyAsync(dst, sr.ckv[(size_t) dev] + (size_t) gf * ckv_rb(), (size_t) ng * ckv_rb(),
                               cudaMemcpyDeviceToHost, s));
            dst += (size_t) ng * ckv_rb();
        }
        if (sr.ik[(size_t) dev] != nullptr) {
            CK(cudaMemcpyAsync(dst, sr.ik[(size_t) dev] + (size_t) gf * ik_rb(), (size_t) ng * ik_rb(),
                               cudaMemcpyDeviceToHost, s));
            dst += (size_t) ng * ik_rb();
        }
    }
    if (hand != nullptr)
        for (int i = 0; i < hand->n; ++i) {   // (each part's rows [r0, T))
            const size_t row = hand->bytes[i] / (size_t) T, n = (size_t) (T - r0) * row;
            CK(cudaMemcpyAsync(dst, (const uint8_t*) hand->src[i] + (size_t) r0 * row, n, cudaMemcpyDeviceToHost, s));
            dst += n;
        }
    return true;
}
// a part server: a rows block read from r (pointers into its frame)
bool part_rows_parse(part::Reader& r, PartRows& pr) {
    const uint32_t ns = r.get<uint32_t>();
    struct M {
        int sidx;
        int64_t gf;
        int ng;
        bool hc, hi;
    };
    std::vector<M> ms;
    for (uint32_t i = 0; i < ns && !r.bad; ++i) {
        M m;
        m.sidx = r.get<int32_t>();
        m.gf = r.get<int64_t>();
        m.ng = r.get<int32_t>();
        m.hc = r.get<uint8_t>() != 0;
        m.hi = r.get<uint8_t>() != 0;
        ms.push_back(m);
    }
    pr.T = r.get<int32_t>();
    pr.r0 = r.get<int32_t>();
    if (r.bad || pr.r0 < 0 || (pr.T > 0 && pr.r0 >= pr.T)) return false;
    pr.src.clear();
    for (const M& m : ms) {
        if (m.sidx < 0 || m.sidx >= (int) srcs.size()) return false;
        PartRows::S s{m.sidx, m.gf, m.ng, nullptr, nullptr};
        if (m.hc) s.ckv = r.bytes((size_t) m.ng * ckv_rb());
        if (m.hi) s.ik = r.bytes((size_t) m.ng * ik_rb());
        pr.src.push_back(s);
    }
    pr.hand = pr.T > 0 ? r.bytes((size_t) (pr.T - pr.r0) * part_hand_row()) : nullptr;
    return !r.bad;
}
// a part server: the sources' rows of pr into this device's copies (before the first layer reads them)
bool part_src_h2d(const PartRows& pr, int di, cudaStream_t s, std::string& err) {
    for (const PartRows::S& x : pr.src) {
        Src& sr = srcs[(size_t) x.sidx];
        if (x.ng <= 0) continue;
        if (x.ckv != nullptr && sr.ckv[(size_t) di] != nullptr)
            CK(cudaMemcpyAsync(sr.ckv[(size_t) di] + (size_t) x.g_first * ckv_rb(), x.ckv, (size_t) x.ng * ckv_rb(),
                               cudaMemcpyHostToDevice, s));
        if (x.ik != nullptr && sr.ik[(size_t) di] != nullptr)
            CK(cudaMemcpyAsync(sr.ik[(size_t) di] + (size_t) x.g_first * ik_rb(), x.ik, (size_t) x.ng * ik_rb(),
                               cudaMemcpyHostToDevice, s));
    }
    return true;
}
bool part_hand_h2d(const PartRows& pr, const Xfer& x, int T, cudaStream_t s, std::string& err) {
    if (pr.hand == nullptr || pr.T != T) {
        err = "pool: a hand-off of " + std::to_string(pr.T) + " rows for a window of " + std::to_string(T);
        return false;
    }
    const uint8_t* q = pr.hand;
    for (int i = 0; i < x.n; ++i) {
        const size_t row = x.bytes[i] / (size_t) T, n = (size_t) (T - pr.r0) * row;
        CK(cudaMemcpyAsync((uint8_t*) x.dst[i] + (size_t) pr.r0 * row, q, n, cudaMemcpyHostToDevice, s));
        q += n;
    }
    return true;
}
// a part server: a kStepRuns step's per-run source rows and combined hand-off rows into this device's buffers (each
// run's rows into its own conversation's source caches; the hand-off rows into the window's scratch, T rows in all)
bool part_multi_input(int di, int T, cudaStream_t s, std::string& err) {
    PartMultiRows* m = part_mr_cur;
    if (m == nullptr) {
        err = "pool: a multi step without its rows";
        return false;
    }
    if (m->T != T) {
        err = "pool: a multi step's rows of another size";
        return false;
    }
    for (const PartMultiRows::Run& r : m->runs) {
        if (r.seq < 0 || r.seq >= (int) sqs.size()) {
            err = "pool: a multi step's conversation out of range";
            return false;
        }
        if (r.rows == nullptr) {
            err = "pool: a multi step's run without rows";
            return false;
        }
        SeqState& q = sqs[(size_t) r.seq];
        for (const PartRows::S& x : r.rows->src) {
            Src& sr = srcs[(size_t) x.sidx];
            if (x.ng <= 0) continue;
            if (x.ckv != nullptr && sr.ckv[(size_t) di] != nullptr) {
                uint8_t* p = q.ckv[(size_t) x.sidx][(size_t) di];
                if (p == nullptr) {
                    err = "pool: a conversation's source rows are missing";
                    return false;
                }
                CK(cudaMemcpyAsync(p + (size_t) x.g_first * ckv_rb(), x.ckv, (size_t) x.ng * ckv_rb(),
                                   cudaMemcpyHostToDevice, s));
            }
            if (x.ik != nullptr && sr.ik[(size_t) di] != nullptr) {
                uint8_t* p = q.ik[(size_t) x.sidx][(size_t) di];
                if (p == nullptr) {
                    err = "pool: a conversation's index rows are missing";
                    return false;
                }
                CK(cudaMemcpyAsync(p + (size_t) x.g_first * ik_rb(), x.ik, (size_t) x.ng * ik_rb(),
                                   cudaMemcpyHostToDevice, s));
            }
        }
    }
    if (m->hand == nullptr) {
        err = "pool: a multi step without its hand-off rows";
        return false;
    }
    PartRows h;
    h.T = T;
    h.r0 = 0;
    h.hand = m->hand;
    Dev& d = devs[(size_t) di];
    return part_hand_h2d(h, hand_xfer(nullptr, d, T, false), T, s, err);
}
// the front: one run's source rows from its conversation's copies into w (part_rows_hdr's layout, hand=false), then
// the combined hand-off rows of all the step's T rows (the window protocol's four blocks)
bool part_srcs_block_seq(part::Writer& w, int seq, int64_t p0, int T, int dev, cudaStream_t s, std::string& err) {
    if (sqs.empty() || seq < 0 || seq >= (int) sqs.size()) {
        err = "pool: a multi step's conversation out of range";
        return false;
    }
    const size_t raw = part_rows_hdr(w, p0, T, false, dev);
    const size_t at = w.b.size();
    w.b.resize(at + raw);
    if (raw == 0) return true;
    uint8_t* dst = w.b.data() + at;
    const SeqState& q = sqs[(size_t) seq];
    for (const PartSrc& ps : part_srcs) {
        const Src& sr = srcs[(size_t) ps.sidx];
        int64_t gf;
        int ng;
        part_src_rows(ps.sidx, p0, T, gf, ng);
        if (ng <= 0) continue;
        if (sr.ckv[(size_t) dev] != nullptr) {
            uint8_t* p = q.ckv[(size_t) ps.sidx][(size_t) dev];
            if (p == nullptr) {
                err = "pool: a conversation's source rows are missing";
                return false;
            }
            CK(cudaMemcpyAsync(dst, p + (size_t) gf * ckv_rb(), (size_t) ng * ckv_rb(), cudaMemcpyDeviceToHost, s));
            dst += (size_t) ng * ckv_rb();
        }
        if (sr.ik[(size_t) dev] != nullptr) {
            uint8_t* p = q.ik[(size_t) ps.sidx][(size_t) dev];
            if (p == nullptr) {
                err = "pool: a conversation's index rows are missing";
                return false;
            }
            CK(cudaMemcpyAsync(dst, p + (size_t) gf * ik_rb(), (size_t) ng * ik_rb(), cudaMemcpyDeviceToHost, s));
            dst += (size_t) ng * ik_rb();
        }
    }
    return true;
}
bool part_hand_rows_d2h(uint8_t* dst, const Xfer& x, cudaStream_t s, std::string& err) {
    for (int i = 0; i < x.n; ++i) {
        CK(cudaMemcpyAsync(dst, x.src[i], x.bytes[i], cudaMemcpyDeviceToHost, s));
        dst += x.bytes[i];
    }
    return true;
}

// ---- the front
bool part_send(uint32_t op, const part::Writer& w, const void* raw = nullptr, size_t nraw = 0) {
    if (!part_link()) return false;
    const double t0 = now_ms();
    const bool ok = pc->send_frame(op, w.b.data(), w.b.size(), raw, nraw);
    part_net_ms += now_ms() - t0;
    part_tx_bytes += (int64_t) (w.b.size() + nraw);
    if (!ok) part_lost("sending: " + pc->last_error());
    return ok;
}
// a reply: its status (0 ok, else the part's error, given in err)
bool part_reply(std::vector<uint8_t>& out, std::string& err, int timeout_ms = -1) {
    if (!part_link()) {
        err = "pool: no link";
        part_failed = true;
        return false;
    }
    const double t0 = now_ms();
    pc->set_timeout(timeout_ms > 0 ? timeout_ms : part_timeout_ms);
    uint32_t op = 0;
    const bool ok = pc->recv_frame(op, out);
    part_wait_ms += now_ms() - t0;
    if (!ok || op != part::kReply) {
        err = "pool: " + (ok ? std::string("an unexpected frame") : pc->last_error());
        part_lost(err);
        return false;
    }
    double busy_ms = 0;
    if (!part::parse_reply_envelope(out, busy_ms, err)) {
        part_lost(err);
        return false;
    }
    part_remote_ms += busy_ms;
    ++part_waits;
    return true;
}
// the link is gone: the front takes every layer back; the conversation is read again before the next call uses it
void part_lost(const std::string& why) {
    if (pc != nullptr && part_hi < g.nl)
        std::fprintf(stderr, "ds4 pool: the link to the part failed (%s) - this PC runs every layer from here\n",
                     why.c_str());
    if (pc != nullptr) pc->close();
    if (!front_only) part_hi = 1 << 30;
    if ((front_only || o.seqs > 1) && !front_dead) {
        front_dead = true;
        if (front_only)
            std::fprintf(stderr, "ds4 pool: MAYA_MIXED_FRONT: the second GPU's engine is gone (%s) - this engine holds only "
                                 "layers 0-%d, so it ends after this request\n", why.c_str(), part_k - 1);
        else
            std::fprintf(stderr, "ds4 pool: the link failed with --parallel %d (%s) - this engine ends after this request\n",
                         std::max(1, o.seqs), why.c_str());
    }
    part_failed = true;
    part_pending = true;
    part_pre.have = false;
}
bool part_connect(std::string& err) {
    pc = std::make_unique<part::Conn>();
    if (!part_device.empty()) {
        if (!pc->connect_device(part_device, err)) return false;
    } else if (!pc->connect(part_host, part_port, 5000, err)) {
        return false;
    }
    pc->set_timeout(part_timeout_ms * 6);   // (the first answer: the part may still warm up)
    part::Writer w;
    w.put<uint32_t>(4);   // (protocol 4: sequence ids, parallel multi ops, pipelined steps and speculative groups)
    w.put<int32_t>(g.nl);
    w.put<int32_t>(g.dim);
    w.put<int32_t>(g.vocab);
    w.put<int64_t>(o.max_context);
    w.put<int32_t>(chunk);
    w.put<int32_t>(g.n_mtp);
    w.put<int32_t>(std::max(1, o.seqs));
    if (!pc->send_frame(part::kHello, w.b.data(), w.b.size())) {
        err = "pool: " + pc->last_error();
        return false;
    }
    uint32_t op = 0;
    std::vector<uint8_t> out;
    if (!pc->recv_frame(op, out) || op != part::kReply) {
        err = "pool: no answer to hello (" + pc->last_error() + ")";
        pc->close();
        return false;
    }
    part::Reader r(out);
    const int32_t st = r.get<int32_t>();
    const std::string msg = r.str();
    const int32_t K = r.get<int32_t>();
    if (st != 0 || r.bad || K <= 0 || K >= g.nl) {
        err = "pool: the part refused: " + msg;
        pc->close();
        return false;
    }
    if (front_only && K != part_hi) {
        err = "the part starts at layer " + std::to_string(K) + ", this front ends at " + std::to_string(part_hi);
        pc->close();
        return false;
    }
    part_k = K;
    part_hi = K;
    part_src_list(K);
    part_pending = false;
    part_failed = false;
    std::fprintf(stderr, "ds4 pool: layers 0-%d here, %d-%d, the head, sampling and the drafter on %s (%s); %zu KV "
                 "source(s) shipped, %zu bytes a row\n",
                 K - 1, K, g.nl - 1, pc->peer().c_str(), msg.c_str(), part_srcs.size(), part_hand_row());
    return true;
}
// forward()'s end on a front: the window's frame (its tokens, the sources' new rows, the hand-off) built - sent as
// kWin, or kept for verify (part_defer)
bool part_window_out(int64_t p0, int T, const int* tk, int logits_rows, int seed_rows, std::string& err) {
    const int dl = L[(size_t) part_hi - 1].dev;
    Dev& d = devs[(size_t) dl];
    cudaSetDevice(d.id);
    part::Writer w;
    w.put<int32_t>(part_seq());
    w.put<int64_t>(p0);
    w.put<int32_t>(T);
    w.put<int32_t>(logits_rows);
    w.put<int32_t>(seed_rows);
    w.put_bytes(tk, (size_t) T * 4);
    const size_t raw = part_rows_hdr(w, p0, T, true, dl);
    const size_t at = w.b.size();
    w.b.resize(at + raw);
    const Xfer x = hand_xfer(nullptr, d, T, true);
    Xfer hx = x;   // (the device side of the hand-off: x.src)
    if (!part_rows_d2h(w.b.data() + at, p0, T, &hx, dl, d.st, err)) return false;
    CK(cudaStreamSynchronize(d.st));
    part_local_ms += 0;
    if (part_defer) {
        part_w = std::move(w);
        return true;
    }
    if (!part_send(part::kWin, w)) {
        err = "pool: the link failed";
        return false;
    }
    return true;
}
bool part_verify(int y, const std::vector<int>& drafts, float temperature, float top_p, int top_k, float min_p,
                 uint64_t seed, uint64_t counter, int& accepted, int& next, std::string& err) {
    const int n = (int) std::min<size_t>(drafts.size(), (size_t) kWin - 1);
    const int T = n + 1;
    const int sq = part_seq();
    const int64_t p0 = pos;
    int tk[kWin];
    tk[0] = y;
    for (int i = 0; i < n; ++i) tk[i + 1] = drafts[(size_t) i];
    part_defer = true;
    spec_win = true;
    const double tv = now_ms();
    const bool ok = forward(tk, T, T, err, 0);
    spec_win = false;
    part_defer = false;
    if (!ok) return false;
    part_local_ms += now_ms() - tv;
    part::Writer w;
    w.put<float>(temperature);
    w.put<float>(top_p);
    w.put<int32_t>(top_k);
    w.put<float>(min_p);
    w.put<uint64_t>(seed);
    w.put<uint64_t>(counter);
    w.put_bytes(part_w.b.data(), part_w.b.size());
    if (!part_send(part::kVerify, w)) {
        err = "pool: the link failed";
        return false;
    }
    std::vector<uint8_t> out;
    if (!part_reply(out, err)) return false;
    part::Reader r(out);
    (void) r.get<int32_t>();
    const int m = r.get<int32_t>();
    next = r.get<int32_t>();
    part_take_pre(r, next, sq);
    if (r.bad || m < 0 || m > n) {
        err = "pool: a bad verify answer";
        part_lost(err);
        return false;
    }
    st.verify_ms += now_ms() - tv;
    drafts_q = false;
    rollback(p0, T, m + 1);
    accepted = m;
    mg_round(m, n);
    ++part_rounds;
    st.drafts_offered += n;
    st.drafts_accepted += m;
    for (int i = 0; i < n && i <= m && i < 8; ++i) {
        ++st.draft_reached[i];
        if (i < m) ++st.draft_kept[i];
    }
    return true;
}
bool part_draft(int y, std::vector<int>& out, std::vector<float>& conf, std::string& err, float temperature,
                float top_p, int top_k, float min_p, uint64_t seed, uint64_t counter, int max_n, float conf_min,
                float cum_min, int min_n) {
    const int sq = part_seq();
    DraftArgs a;
    a.set = true;
    a.t = temperature;
    a.tp = top_p;
    a.tk = top_k;
    a.mp = min_p;
    a.seed = seed;
    a.counter = counter;
    a.max_n = max_n;
    a.conf_min = conf_min;
    a.cum_min = cum_min;
    a.min_n = min_n;
    const double t0 = now_ms();
    DraftArgs a_cut = a;   // (the pre-draft's: the whole block, cut here)
    a_cut.max_n = part_dargs.max_n;
    a_cut.conf_min = part_dargs.conf_min;
    a_cut.cum_min = part_dargs.cum_min;
    a_cut.min_n = part_dargs.min_n;
    bool pre_hit = false;
    if (part_pre.have && part_pre.seq == sq && part_pre.y == y && a_cut.same(part_dargs, part_pre.q)) {   // (drafted with the last answer)
        pre_hit = true;
        out.clear();
        conf.clear();
        double cum = 1.0;
        for (size_t i = 0; i < part_pre.d.size(); ++i) {   // (round()'s cut: draft_'s, on the block's rows)
            if (max_n > 0 && (int) i >= max_n) break;
            cum *= part_pre.c[i];
            if ((int) i >= min_n && (part_pre.c[i] < conf_min || cum < cum_min)) break;
            out.push_back(part_pre.d[i]);
            conf.push_back(part_pre.c[i]);
        }
        drafts_q = part_pre.q;
        part_pre.have = false;
        ++part_pre_hits;
    } else {
        part_pre.have = false;
        part::Writer w;
        w.put<int32_t>(sq);
        w.put<int32_t>(y);
        w.put<float>(a.t);
        w.put<float>(a.tp);
        w.put<int32_t>(a.tk);
        w.put<float>(a.mp);
        w.put<uint64_t>(a.seed);
        w.put<uint64_t>(a.counter);
        w.put<int32_t>(a.max_n);
        w.put<float>(a.conf_min);
        w.put<float>(a.cum_min);
        w.put<int32_t>(a.min_n);
        if (!part_send(part::kDraft, w)) {
            err = "pool: the link failed";
            return false;
        }
        std::vector<uint8_t> rep;
        if (!part_reply(rep, err)) return false;
        part::Reader r(rep);
        (void) r.get<int32_t>();
        const int nd = r.get<int32_t>();
        drafts_q = r.get<uint8_t>() != 0;
        out.assign((size_t) std::max(0, nd), 0);
        conf.assign((size_t) std::max(0, nd), 0.0f);
        for (int i = 0; i < nd; ++i) out[(size_t) i] = r.get<int32_t>();
        for (int i = 0; i < nd; ++i) conf[(size_t) i] = r.get<float>();
        if (r.bad) {
            err = "pool: a bad draft answer";
            part_lost(err);
            return false;
        }
        dq_temp = temperature;
        dq_top_p = top_p;
        dq_top_k = top_k;
        dq_min_p = min_p;
        dq_seed = seed;
        dq_counter = counter;
    }
    part_dargs = a;
    if (max_drafts > 0 && (int) out.size() > max_drafts) {
        out.resize((size_t) max_drafts);
        conf.resize((size_t) max_drafts);
    }
    if (mg.on) mg_draft(y, pre_hit ? part_pre.d : out, out);
    st.draft_ms += now_ms() - t0;
    ++st.drafts_rounds;
    return true;
}
// sample() on a front: -2 when the link failed (Model::sample reads the conversation again and samples here)
int part_sample(float temperature, float top_p, int top_k, float min_p, uint64_t seed, uint64_t counter) {
    const int sq = part_seq();
    part::Writer w;
    w.put<int32_t>(sq);
    w.put<float>(temperature);
    w.put<float>(top_p);
    w.put<int32_t>(top_k);
    w.put<float>(min_p);
    w.put<uint64_t>(seed);
    w.put<uint64_t>(counter);
    if (!part_send(part::kSample, w)) return -2;
    std::vector<uint8_t> rep;
    std::string err;
    if (!part_reply(rep, err)) return -2;
    part::Reader r(rep);
    (void) r.get<int32_t>();
    const int t = r.get<int32_t>();
    if (r.bad) return -2;
    part_take_pre(r, t, sq);
    return t;
}
// a simple call made on the part too (no answer: a failure there shows at the next answer)
void part_mirror(uint32_t op, const part::Writer& w) {
    if (part_link()) (void) part_send(op, w);
}
bool part_restore_check(int64_t limit, bool here, int64_t here_pos) {
    part::Writer w;
    w.put<int32_t>(part_seq());
    w.put<int64_t>(limit);
    if (!part_send(part::kRestore, w)) return false;
    std::vector<uint8_t> rep;
    std::string err;
    if (!part_reply(rep, err)) return false;
    part::Reader r(rep);
    (void) r.get<int32_t>();
    const bool ok = r.get<int32_t>() != 0;
    const int64_t p = r.get<int64_t>();
    if (ok != here || (ok && p != here_pos)) {
        part_lost("the part restored to " + std::to_string(ok ? p : -1) + ", this PC to " +
                  std::to_string(here ? here_pos : -1));
        return false;
    }
    return true;
}
// the conversation's first keep tokens read again through every layer here (after the link failed); logits: the last
// row's, for a sample
bool part_recover(int64_t keep, bool logits, std::string& err) {
    if (o.seqs > 1) {
        err = "the pool's link failed with --parallel " + std::to_string(o.seqs) +
              ": the front's conversations cannot be recovered - the engine ends";
        return false;
    }
    if (front_only) {
        err = "two GPUs (--mixed-gpus): the other GPU's engine is gone, so this request cannot finish - the next one "
              "runs the model on one GPU";
        return false;
    }
    std::vector<int> t(toks.begin(), toks.begin() + std::min<int64_t>(keep, (int64_t) toks.size()));
    if (pc != nullptr) pc->close();
    part_hi = 1 << 30;
    part_pending = false;
    part_failed = false;
    reset();
    if (t.empty()) return true;
    const double t0 = now_ms();
    halted = false;
    fed_n = (int) t.size();
    const int n = (int) t.size();
    bool ok;
    if (chunk > 0 && n >= chunk_min) ok = forward_chunks(t.data(), n, logits ? 1 : 0, err);
    else ok = feed_windows(t.data(), n, logits ? 1 : 0, err);
    std::fprintf(stderr, "ds4 pool: %d tokens read again here in %.0f ms (%s)\n", n, now_ms() - t0,
                 ok ? "ok" : err.c_str());
    return ok;
}
// a front whose part runs on this PC: a block both map, pinned here (the GPU writes the rows into it), opened there
bool part_shm_setup(size_t cap, std::string& why) {
    static const bool on = [] {
        const char* e = std::getenv("MAYA_MIXED_SHM");
        return e == nullptr || std::atoi(e) != 0;
    }();
    if (!on || (part_host != "127.0.0.1" && part_host != "localhost")) return false;
    if (!pshm.create(cap, why)) return false;
    if (cudaHostRegister(pshm.base(), pshm.bytes(), cudaHostRegisterPortable) != cudaSuccess) {
        cudaGetLastError();
        why = "the block could not be pinned";
        pshm.close();
        return false;
    }
    part::Writer w;
    w.put_str(pshm.name());
    w.put<uint64_t>((uint64_t) pshm.cap());
    std::vector<uint8_t> rep;
    std::string e;
    bool ok = part_send(part::kShm, w) && part_reply(rep, e);
    if (ok) {
        part::Reader r(rep);
        (void) r.get<int32_t>();
        ok = r.get<int32_t>() == 1;
        if (!ok) why = "the part could not open it";
    } else
        why = "the link failed";
    pshm.unlink();   // (both hold it, or it is not used: no name left behind)
    if (!ok) {
        cudaHostUnregister(pshm.base());
        pshm.close();
    }
    return ok;
}
// the front's run of chunks: the header (the plan, the call, the tokens) before the devices start
bool part_chunks_begin(const FeedPlan& fp, bool whole, int k0, int k1, const int* tk, int n, int logits_rows,
                       int snap_slot, int after, const std::vector<std::pair<int64_t, bool>>* inner, int per,
                       std::string& err) {
    part::Writer w;
    w.put<int32_t>(part_seq());
    w.put<uint8_t>(whole ? 1 : 0);
    w.put<int64_t>(fp.at);
    w.put<int32_t>(fp.n);
    w.put<int32_t>(fp.logits_rows);
    w.put<int32_t>(fp.slot);
    w.put<int32_t>(fp.skip);
    w.put<int32_t>(fp.cut_k);
    w.put<int32_t>(fp.cut_r);
    w.put<uint32_t>((uint32_t) fp.ends.size());
    for (int e : fp.ends) w.put<int32_t>(e);
    w.put<uint32_t>((uint32_t) fp.cone.size());   // (DS4_YOCO_CONE: each skipped layer's first row - the part's layers too)
    for (int c : fp.cone) w.put<int32_t>(c);
    w.put<int32_t>(k0);
    w.put<int32_t>(k1);
    w.put<int32_t>(n);
    w.put<int32_t>(logits_rows);
    w.put<int32_t>(snap_slot);
    w.put<int32_t>(after);
    w.put<int32_t>(inner != nullptr ? (int) inner->size() : -1);
    if (inner != nullptr)
        for (const auto& m : *inner) {
            w.put<int64_t>(m.first);
            w.put<uint8_t>(m.second ? 1 : 0);
        }
    // the slots: a chunk's rows at most (its sources' rows and its hand-off) - before the run's header: the part
    // answers the shared block's frame from its main loop
    const int rows = std::max(per, chunk);
    size_t need = (size_t) rows * part_hand_row();
    for (const PartSrc& ps : part_srcs) {
        (void) ps;
        need += (size_t) (rows + 2) * (ckv_rb() + ik_rb());
    }
    const int dl = L[(size_t) part_hi - 1].dev;
    cudaSetDevice(devs[(size_t) dl].id);
    if (ptx.cap < need) {
        if (ptx.shm) {
            cudaHostUnregister(pshm.base());
            pshm.close();
        }
        ptx.slot[0] = ptx.slot[1] = nullptr;   // (pinned slots of an earlier, smaller run: freed with the model)
        ptx.cap = 0;
        ptx.shm = false;
        std::string why;
        if (part_shm_setup(need, why)) {
            ptx.slot[0] = pshm.slot(0);
            ptx.slot[1] = pshm.slot(1);
            ptx.shm = true;
            std::fprintf(stderr, "ds4 pool: a prompt's rows go to the part through %zu MB of shared pinned memory "
                         "(MAYA_MIXED_SHM=0: through the link)\n", pshm.bytes() >> 20);
        } else {
            if (!why.empty()) std::fprintf(stderr, "ds4 pool: no shared memory with the part (%s) - rows through the link\n", why.c_str());
            if (!part_link()) {
                err = "pool: the link failed";
                return false;
            }
            if (!halloc(ptx.slot[0], need, err) || !halloc(ptx.slot[1], need, err)) return false;
        }
        ptx.cap = need;
    }
    w.put<int64_t>(pos);
    w.put_bytes(tk, (size_t) n * 4);
    if (!part_send(part::kChunks, w)) {
        err = "pool: the link failed";
        return false;
    }
    for (auto& e : ptx.ev)
        if (e == nullptr) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    ptx.busy[0].store(0);
    ptx.busy[1].store(0);
    ptx.bad.store(false);
    ptx.done = false;
    ptx.err.clear();
    ptx.q.clear();
    ptx.hdr.clear();
    ptx.hdr.reserve(fp.ends.size() + 1);
    ptx.send_ms = 0;
    ptx.dev_id = devs[(size_t) dl].id;
    ptx.th = std::thread([this] { part_tx_loop(); });
    return true;
}
void part_tx_loop() {
    cudaSetDevice(ptx.dev_id);
    for (;;) {
        std::array<int64_t, 4> j;
        {
            std::unique_lock<std::mutex> lk(ptx.mu);
            ptx.cv.wait(lk, [this] { return !ptx.q.empty() || ptx.done; });
            if (ptx.q.empty()) return;
            j = ptx.q.front();
            ptx.q.pop_front();
        }
        const int sl = (int) j[1];
        if (!ptx.bad.load()) {
            const auto ev_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(part_timeout_ms * 6);
            cudaError_t ev_err = cudaErrorNotReady;
            for (;;) {
                ev_err = cudaEventQuery(ptx.ev[sl]);
                if (ev_err != cudaErrorNotReady) break;
                if (any_run_abort_signal() || std::chrono::steady_clock::now() >= ev_deadline) break;
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
            if (ev_err != cudaSuccess) {
                if (ev_err != cudaErrorNotReady) (void) cudaGetLastError();
                ptx.err = "pool: a chunk's rows could not be read back";
                ptx.bad.store(true);
            } else {
                std::vector<uint8_t> h;
                {   // (the sender's own copy: the devices' thread adds headers meanwhile)
                    std::lock_guard<std::mutex> lk(ptx.mu);
                    h = ptx.hdr[(size_t) j[2]];
                }
                const double t0 = now_ms();
                if (ptx.shm) {   // (the rows wait in the block: the part copies them out and frees the slot)
                    pshm.set_full(sl, true);
                    part::Writer w;
                    w.put<int32_t>(sl);
                    w.put<uint64_t>((uint64_t) j[3]);
                    if (!pc->send_frame(part::kChunkShm, w.b.data(), w.b.size(), h.data(), h.size())) {
                        ptx.err = "pool: sending a chunk: " + pc->last_error();
                        ptx.bad.store(true);
                    }
                    const double t_end = t0 + (double) part_timeout_ms * 6;
                    while (!ptx.bad.load() && pshm.full(sl)) {
                        if (now_ms() > t_end || !pc->ok()) {
                            ptx.err = "pool: the part did not take a chunk's rows";
                            ptx.bad.store(true);
                        }
                        std::this_thread::sleep_for(std::chrono::microseconds(100));
                    }
                } else if (!pc->send_frame(part::kChunk, h.data(), h.size(), ptx.slot[sl], (size_t) j[3])) {
                    ptx.err = "pool: sending a chunk: " + pc->last_error();
                    ptx.bad.store(true);
                }
                ptx.send_ms += now_ms() - t0;
                part_tx_bytes += (int64_t) (h.size() + (ptx.shm ? 0 : (size_t) j[3]));
            }
        }
        ptx.busy[sl].store(0, std::memory_order_release);
    }
}
// run_dev_chunks on a front, after chunk k's layers here: its rows into slot k % 2 and on to the sender
bool part_chunk_out(Dev& d, int di, Chunk& c, const Run& run, int k, cudaStream_t s, std::string& err) {
    const int sl = k % 2;
    while (ptx.busy[sl].load(std::memory_order_acquire) != 0) {
        if (ptx.bad.load()) break;
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    if (ptx.bad.load()) {
        err = ptx.err;
        return false;
    }
    const int64_t p0 = run.p0[(size_t) k];
    const int T = run.T[(size_t) k];
    const bool hand = run.runs(k, part_hi);
    const int r0 = hand ? std::max(0, std::min(run.r0(k, part_hi), T - 1)) : 0;
    std::vector<uint8_t> h;
    size_t raw = 0;
    {
        part::Writer w;
        w.put<int32_t>(k);
        raw = part_rows_hdr(w, p0, T, hand, di, r0);
        if (raw > ptx.cap) {
            err = "pool: a chunk larger than its slot";
            return false;
        }
        h = std::move(w.b);
    }
    const Xfer x = chunk_xfer(nullptr, c, T, true);
    if (!part_rows_d2h(ptx.slot[sl], p0, T, hand ? &x : nullptr, di, s, err, r0)) return false;
    CK(cudaEventRecord(ptx.ev[sl], s));
    ptx.busy[sl].store(1, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(ptx.mu);
        ptx.hdr.push_back(std::move(h));
        ptx.q.push_back({k, sl, (int64_t) ptx.hdr.size() - 1, (int64_t) raw});
    }
    ptx.cv.notify_one();
    (void) d;
    return true;
}
// Drain the front's row-sender thread after workers complete, before local cleanup/snapshots finish.
bool part_chunks_flush(std::string& err) {
    {
        std::lock_guard<std::mutex> lk(ptx.mu);
        ptx.done = true;
    }
    ptx.cv.notify_one();
    if (ptx.th.joinable()) {
        ptx.th.join();
        part_net_ms += ptx.send_ms;
    }
    if (ptx.bad.load()) {
        err = ptx.err;
        part_lost(err);
        return false;
    }
    return true;
}
// the front's run over (any way): the sender drained, the final status sent (took: the tokens taken, or -1 on failure),
// and the part's reply verified against ok_here
bool part_chunks_end(int took, bool ok_here, std::string& err) {
    if (!part_chunks_flush(err)) return false;
    part::Writer w;
    w.put<int32_t>(-1);
    w.put<int32_t>(ok_here ? took : -1);
    w.put<int32_t>(ok_here ? 1 : 0);
    if (!part_send(part::kChunk, w)) {
        part_failed = true;
        err = "pool: the link failed";
        return false;
    }
    std::vector<uint8_t> rep;
    if (!part_reply(rep, err, part_timeout_ms * 6)) return false;
    part::Reader r(rep);
    (void) r.get<int32_t>();
    const int32_t their = r.get<int32_t>();   // 1: committed, 0: rolled back / invalidated
    if (!part::validate_pool_chunk_reply(ok_here, their, r.bad, err, r.at != r.n)) {
        part_lost(err);
        return false;
    }
    return true;
}

// --parallel over the link: a multi-conversation step's rows (all T rows' sources, per run, then the combined hand-off
// in row order) to the part and its answer (the step itself through its own layers and head)
bool part_step_runs_out(bool spec, const int* sv, const int* lens, const int64_t* p0s, int n, int T,
                        const std::vector<int>& tk, std::string& err) {
    const int dl = L[(size_t) part_hi - 1].dev;
    Dev& d = devs[(size_t) dl];
    cudaSetDevice(d.id);
    part::Writer w;
    w.put<uint8_t>(spec ? 1 : 0);
    w.put<int32_t>(n);
    w.put<int32_t>(T);
    for (int i = 0; i < n; ++i) {
        w.put<int32_t>(sv[i]);
        w.put<int32_t>(lens[i]);
        w.put<int64_t>(p0s[i]);
    }
    w.put_bytes(tk.data(), (size_t) T * 4);
    for (int i = 0; i < n; ++i)
        if (!part_srcs_block_seq(w, sv[i], p0s[i], lens[i], dl, d.st, err)) return false;
    const size_t rawh = (size_t) T * part_hand_row();
    const size_t ath = w.b.size();
    w.b.resize(ath + rawh);
    if (rawh) {
        const Xfer hx = hand_xfer(nullptr, d, T, true);
        if (!part_hand_rows_d2h(w.b.data() + ath, hx, d.st, err)) return false;
    }
    CK(cudaStreamSynchronize(d.st));
    if (!part_send(part::kStepRuns, w)) {
        err = "pool: the link failed";
        return false;
    }
    std::vector<uint8_t> rep;
    if (!part_reply(rep, err, part_timeout_ms * 6)) return false;
    return true;
}
// --parallel + MAYA_DS4_PIPE over the link: like part_step_runs_out, but one group of a slot, with each row's
// sampling settings, and the reply is not waited for here: the part computes its layers, head and sample while the
// front runs the other group's layers; pipe_complete reads the tokens.
bool part_pipe_step_out(int slot, bool spec, const int* sv, const int* lens, const int64_t* p0s, int n, int T,
                        const std::vector<int>& tk, const Model::PipeSample* sps, std::string& err) {
    if (slot < 0 || slot > 1 || n < 1 || sps == nullptr) {
        err = "pool: a bad pipelined step";
        return false;
    }
    const int dl = L[(size_t) part_hi - 1].dev;
    Dev& d = devs[(size_t) dl];
    cudaSetDevice(d.id);
    part::Writer w;
    w.put<uint8_t>(spec ? 1 : 0);
    w.put<int32_t>(slot);
    w.put<int32_t>(n);
    w.put<int32_t>(T);
    for (int i = 0; i < n; ++i) {
        w.put<int32_t>(sv[i]);
        w.put<int32_t>(lens[i]);
        w.put<int64_t>(p0s[i]);
        const Model::PipeSample& s = sps[i];
        w.put<float>(s.temperature);
        w.put<float>(s.top_p);
        w.put<int32_t>(s.top_k);
        w.put<float>(s.min_p);
        w.put<uint64_t>(s.seed);
        w.put<uint64_t>(s.counter);
        w.put<int32_t>(s.pen_n);
        w.put<float>(s.pen_repeat);
        w.put<float>(s.pen_freq);
        w.put<float>(s.pen_present);
    }
    w.put_bytes(tk.data(), (size_t) T * 4);
    for (int i = 0; i < n; ++i)
        if (!part_srcs_block_seq(w, sv[i], p0s[i], lens[i], dl, d.st, err)) return false;
    const size_t rawh = (size_t) T * part_hand_row();
    const size_t ath = w.b.size();
    w.b.resize(ath + rawh);
    if (rawh) {
        const Xfer hx = hand_xfer(nullptr, d, T, true);
        if (!part_hand_rows_d2h(w.b.data() + ath, hx, d.st, err)) return false;
    }
    CK(cudaStreamSynchronize(d.st));
    if (!part_send(part::kPipeStep, w)) {
        err = "pool: the link failed";
        return false;
    }
    return true;
}
bool part_pipe_reply(int slot, std::string& err) {
    std::vector<uint8_t> rep;
    if (!part_reply(rep, err, part_timeout_ms * 6)) {
        if (slot >= 0 && slot <= 1) part_pipe_slots[slot].live = false;
        return false;
    }
    part::Reader q(rep);
    (void) q.get<int32_t>();   // (part_reply keeps the reply's status word at the front)
    const int rs = q.get<int32_t>();
    const int n = q.get<int32_t>();
    if (q.bad || rs != slot || n < 1 || n > 8 || n != part_pipe_slots[slot].n) {
        err = "pool: a bad pipelined answer";
        part_lost(err);
        if (slot >= 0 && slot <= 1) part_pipe_slots[slot].live = false;
        return false;
    }
    std::vector<int> t((size_t) n);
    for (int i = 0; i < n; ++i) t[(size_t) i] = q.get<int32_t>();
    if (q.bad) {
        err = "pool: a bad pipelined answer";
        part_lost(err);
        part_pipe_slots[slot].live = false;
        return false;
    }
    part_pipe_slots[slot].toks = std::move(t);
    part_pipe_slots[slot].live = false;
    return true;
}
// --parallel + MAYA_DS4_PIPE_SPEC over the link: a group's verify windows (toks[i][0..lens[i])) with each window's
// sampling settings; the part runs its layers, judges each window, keeps / undoes its rows, seeds its drafter and
// drafts the next round for the group, its reply the verdicts and the raw drafts.  Sent without waiting; the front
// runs the other group's layers, and part_pipe_spec_complete takes the reply and restores the front's own state.
bool part_pipe_spec_out(int slot, const int* sv, const int* lens, const int64_t* p0s, int n, int T,
                        const std::vector<int>& tk, const Model::PipeSample* sps, std::string& err) {
    if (slot < 0 || slot > 1 || n < 1 || sps == nullptr) {
        err = "pool: a bad pipelined spec step";
        return false;
    }
    const int dl = L[(size_t) part_hi - 1].dev;
    Dev& d = devs[(size_t) dl];
    cudaSetDevice(d.id);
    part::Writer w;
    w.put<int32_t>(slot);
    w.put<int32_t>(n);
    w.put<int32_t>(T);
    for (int i = 0; i < n; ++i) {
        w.put<int32_t>(sv[i]);
        w.put<int32_t>(lens[i]);
        w.put<int64_t>(p0s[i]);
        const Model::PipeSample& s = sps[i];
        w.put<float>(s.temperature);
        w.put<float>(s.top_p);
        w.put<int32_t>(s.top_k);
        w.put<float>(s.min_p);
        w.put<uint64_t>(s.seed);
        w.put<uint64_t>(s.counter);
        w.put<int32_t>(s.pen_n);
        w.put<float>(s.pen_repeat);
        w.put<float>(s.pen_freq);
        w.put<float>(s.pen_present);
        w.put<int32_t>(s.draft_max);
        w.put<float>(s.draft_conf);
        w.put<float>(s.draft_cum);
    }
    w.put_bytes(tk.data(), (size_t) T * 4);
    for (int i = 0; i < n; ++i)
        if (!part_srcs_block_seq(w, sv[i], p0s[i], lens[i], dl, d.st, err)) return false;
    const size_t rawh = (size_t) T * part_hand_row();
    const size_t ath = w.b.size();
    w.b.resize(ath + rawh);
    if (rawh) {
        const Xfer hx = hand_xfer(nullptr, d, T, true);
        if (!part_hand_rows_d2h(w.b.data() + ath, hx, d.st, err)) return false;
    }
    CK(cudaStreamSynchronize(d.st));
    if (!part_send(part::kPipeSpec, w)) {
        err = "pool: the link failed";
        return false;
    }
    return true;
}
void part_verify_fail_batch(int cur_seq) {
    for (const MRun& r : *mr_cur) {
        SeqState& q = sqs[(size_t) r.seq];
        if (r.open || r.seq == cur_seq) {
            q.pos = r.p0;
            if ((int64_t) q.toks.size() > r.p0) q.toks.resize((size_t) r.p0);
            if ((int64_t) q.ctoks.size() > r.p0) q.ctoks.resize((size_t) r.p0);
        }
        q.slot_held = false;
        q.state_dirty = true;
    }
    mr_cur->clear();
    mrows.clear();
    n_logits = 0;
    logits_all = false;
    chunk_logits.clear();
}
bool part_pipe_spec_complete(int slot, std::vector<Model::PipeSpecResult>& res, std::string& err) {
    res.clear();
    if (slot < 0 || slot > 1) {
        err = "pool: a bad pipelined spec slot";
        return false;
    }
    if (!part_link()) {
        err = "pool: no remote part for a pipelined spec step";
        return false;
    }
    PartPipeSlot& ps = part_pipe_slots[slot];
    if (!ps.live) {
        err = "pool: no pipelined spec step in flight";
        return false;
    }
    std::vector<uint8_t> rep;
    if (!part_reply(rep, err, part_timeout_ms * 6)) {
        ps.live = false;
        return false;
    }
    part::Reader q(rep);
    (void) q.get<int32_t>();   // (part_reply keeps the reply's status word at the front)
    const int rs = q.get<int32_t>();
    const int n = q.get<int32_t>();
    if (q.bad || rs != slot || n != ps.n || n < 1 || n > 8) {
        err = "pool: a bad pipelined spec answer";
        part_lost(err);
        ps.live = false;
        return false;
    }
    res.resize((size_t) n);
    bool bad = false;
    for (int i = 0; i < n && !bad; ++i) {
        const int m = q.get<int32_t>();
        const int nx = q.get<int32_t>();
        const int nd = q.get<int32_t>();
        if (q.bad || m < 0 || m > ps.lens[(size_t) i] - 1 || nd < 0 || nd > kWin) {
            bad = true;
            break;
        }
        res[(size_t) i].accepted = m;
        res[(size_t) i].next = nx;
        res[(size_t) i].drafts.assign((size_t) nd, 0);
        res[(size_t) i].conf.assign((size_t) nd, 0.0f);
        for (int k = 0; k < nd; ++k) res[(size_t) i].drafts[(size_t) k] = q.get<int32_t>();
        for (int k = 0; k < nd; ++k) res[(size_t) i].conf[(size_t) k] = q.get<float>();
        if (q.bad) bad = true;
    }
    if (bad || (int) pipe_mruns[slot].size() < n) {
        err = "pool: a bad pipelined spec answer";
        part_lost(err);
        ps.live = false;
        return false;
    }
    seq_park();
    mr_cur = &pipe_mruns[slot];
    spec_slot_select(slot);
    bool rb_ok = true;
    for (int i = 0; i < n; ++i) {
        MRun& mr = (*mr_cur)[(size_t) i];
        mr.open = false;
        if (!rollback_run(i, res[(size_t) i].accepted + 1, err)) {
            part_verify_fail_batch(mr.seq);
            rb_ok = false;
            break;
        }
        {
            SeqState& q = sqs[(size_t) mr.seq];
            q.pos = mr.p0 + res[(size_t) i].accepted + 1;
            q.toks.resize((size_t) q.pos);
            q.ctoks.resize((size_t) q.pos);
            q.slot_held = false;
        }
        const int offered = ps.lens[(size_t) i] - 1;
        st.drafts_offered += offered;
        st.drafts_accepted += res[(size_t) i].accepted;
        for (int k = 0; k < offered && k <= res[(size_t) i].accepted && k < 8; ++k) {
            ++st.draft_reached[k];
            if (k < res[(size_t) i].accepted) ++st.draft_kept[k];
        }
    }
    spec_slot_select(0);
    mr_cur = &mruns;
    seq_unpark();
    ps.live = false;
    return rb_ok;
}
bool part_verify_multi(int i, const std::vector<int>& drafts, float temperature, float top_p, int top_k, float min_p,
                       uint64_t seed, uint64_t counter, int& accepted, int& next, std::string& err) {
    if (i < 0 || i >= (int) mr_cur->size() || !(*mr_cur)[(size_t) i].open) {
        err = "pool: a multi verdict without its verify window";
        return false;
    }
    auto& mr = (*mr_cur)[(size_t) i];
    const int n = mr.n - 1;
    if ((int) drafts.size() < n) {
        err = "pool: a multi verdict with too few drafts";
        return false;
    }
    part::Writer w;
    w.put<int32_t>(i);
    w.put<int32_t>(n);
    w.put<float>(temperature);
    w.put<float>(top_p);
    w.put<int32_t>(top_k);
    w.put<float>(min_p);
    w.put<uint64_t>(seed);
    w.put<uint64_t>(counter);
    for (int k = 0; k < n; ++k) w.put<int32_t>(drafts[(size_t) k]);
    if (!part_send(part::kVerdictMulti, w)) {
        err = "pool: the link failed";
        return false;
    }
    std::vector<uint8_t> rep;
    if (!part_reply(rep, err, part_timeout_ms * 6)) return false;
    part::Reader q(rep);
    (void) q.get<int32_t>();
    const int m = q.get<int32_t>();
    next = q.get<int32_t>();
    if (q.bad || m < 0 || m > n) {
        err = "pool: a bad multi verdict answer";
        part_lost(err);
        return false;
    }
    seq_park();
    mr.open = false;
    if (!rollback_run(i, m + 1, err)) {
        part_verify_fail_batch(mr.seq);
        seq_unpark();
        return false;
    }
    {
        SeqState& q = sqs[(size_t) mr.seq];
        q.pos = mr.p0 + m + 1;
        q.toks.resize((size_t) q.pos);
        q.ctoks.resize((size_t) q.pos);
        q.slot_held = false;
    }
    seq_unpark();
    accepted = m;
    st.drafts_offered += n;
    st.drafts_accepted += m;
    for (int k = 0; k < n && k <= m && k < 8; ++k) {
        ++st.draft_reached[k];
        if (k < m) ++st.draft_kept[k];
    }
    return true;
}
int part_sample_multi(int row, float temperature, float top_p, int top_k, float min_p, uint64_t seed, uint64_t counter) {
    part::Writer w;
    w.put<int32_t>(row);
    w.put<float>(temperature);
    w.put<float>(top_p);
    w.put<int32_t>(top_k);
    w.put<float>(min_p);
    w.put<uint64_t>(seed);
    w.put<uint64_t>(counter);
    if (!part_send(part::kSampleMulti, w)) return -1;
    std::vector<uint8_t> rep;
    std::string err;
    if (!part_reply(rep, err)) return -1;
    part::Reader q(rep);
    (void) q.get<int32_t>();
    const int t = q.get<int32_t>();
    if (q.bad) return -1;
    return t;
}
bool part_draft_multi(const int* sv, const int* ys, int n, std::vector<std::vector<int>>& out,
                      std::vector<std::vector<float>>& conf, std::string& err) {
    out.assign((size_t) std::max(0, n), {});
    conf.assign((size_t) std::max(0, n), {});
    part::Writer w;
    w.put<int32_t>(n);
    for (int c = 0; c < n; ++c) {
        w.put<int32_t>(sv[c]);
        w.put<int32_t>(ys[c]);
    }
    if (!part_send(part::kDraftMulti, w)) {
        err = "pool: the link failed";
        return false;
    }
    std::vector<uint8_t> rep;
    if (!part_reply(rep, err, part_timeout_ms * 6)) return false;
    part::Reader q(rep);
    (void) q.get<int32_t>();
    const int rn = q.get<int32_t>();
    if (q.bad || rn != n) {
        err = "pool: a bad multi draft answer";
        part_lost(err);
        return false;
    }
    for (int c = 0; c < n; ++c) {
        const int nd = q.get<int32_t>();
        if (q.bad || nd < 0 || nd > kWin) {
            err = "pool: a bad multi draft answer";
            part_lost(err);
            return false;
        }
        out[(size_t) c].assign((size_t) nd, 0);
        conf[(size_t) c].assign((size_t) nd, 0.0f);
        for (int k = 0; k < nd; ++k) out[(size_t) c][(size_t) k] = q.get<int32_t>();
        for (int k = 0; k < nd; ++k) conf[(size_t) c][(size_t) k] = q.get<float>();
        if (q.bad) {
            err = "pool: a bad multi draft answer";
            part_lost(err);
            return false;
        }
    }
    return true;
}

// ---- the part server
// run_dev_chunks on a part: chunk k's frame (false: the front's run ended before it, or the link closed)
bool part_chunk_in(int k, std::string& err) {
    std::unique_lock<std::mutex> lk(prx_mu);
    const auto t_end = std::chrono::steady_clock::now() + std::chrono::milliseconds(part_timeout_ms * 6);
    const double tw = now_ms();
    while (prx_chunks.empty()) {
        if (prx_cv.wait_until(lk, t_end) == std::cv_status::timeout) {
            err = "pool: no chunk from the front in time";
            return false;
        }
    }
    prx_wait_ms += now_ms() - tw;
    if (prx_chunks.front()->k == -1) {   // (the front's run ended: left in the queue for the main thread)
        std::fprintf(stderr, "ds4 pool: the front's run ended before its chunk %d\n", k);
        err = kHalted;
        return false;
    }
    if (prx_chunks.front()->k == -2) {   // (link closed: left in queue so session loop invalidates before exiting)
        err = "pool: the link closed";
        return false;
    }
    if (prx_chunks.front()->k == -3) {   // (malformed frame: preserved in queue as a terminal error for session loop)
        err = "pool: malformed chunk or end frame from the front";
        return false;
    }
    std::unique_ptr<PartRows> f = std::move(prx_chunks.front());
    prx_chunks.pop_front();
    if (f->k != k) {
        err = "pool: chunk " + std::to_string(f->k) + " where " + std::to_string(k) + " was due";
        return false;
    }
    prx_recycle(prx_hold[k % 2]);
    prx_hold[k % 2] = std::move(f);
    prx_cv.notify_all();   // (the reader: room for a chunk more)
    return true;
}
void part_reader_loop() {
    for (;;) {
        uint32_t op = 0;
        std::vector<uint8_t> b;
        pc->set_timeout(0);
        const bool ok = pc->recv_frame(op, b);
        if (ok && op == part::kChunkShm) {   // (a chunk's rows in the shared block: copied out, its slot freed)
            part::Reader r(b);
            const int sl = r.get<int32_t>();
            const uint64_t nraw = r.get<uint64_t>();
            auto f = std::make_unique<PartRows>();
            std::unique_lock<std::mutex> lk(prx_mu);
            // (two chunks waiting: the front's GPU holds the next in its slot until the part's layers took one)
            prx_cv.wait(lk, [this] { return prx_chunks.size() < 2 || !prx_run; });
            if (r.bad || !pshm.ok() || sl < 0 || sl > 1 || nraw > pshm.cap()) f->k = -3;
            else {
                if (!prx_pool.empty()) {
                    f->buf = std::move(prx_pool.back());
                    prx_pool.pop_back();
                }
                lk.unlock();
                const double t0 = now_ms();
                const size_t nh = b.size() - r.at;
                f->buf.resize(nh + (size_t) nraw);
                std::memcpy(f->buf.data(), b.data() + r.at, nh);
                std::memcpy(f->buf.data() + nh, pshm.slot(sl), (size_t) nraw);
                pshm.set_full(sl, false);
                prx_copy_ms += now_ms() - t0;
                part::Reader q(f->buf);
                f->k = q.get<int32_t>();
                if (f->k < 0 || !part_rows_parse(q, *f)) f->k = -3;
                lk.lock();
            }
            prx_chunks.push_back(std::move(f));
            prx_cv.notify_all();
            continue;
        }
        std::lock_guard<std::mutex> lk(prx_mu);
        if (!ok) {
            auto f = std::make_unique<PartRows>();
            f->k = -2;
            prx_chunks.push_back(std::move(f));
            prx_ops.push_back({part::kBye, {}});
            prx_run = false;
            prx_cv.notify_all();
            return;
        }
        if (op == part::kChunk) {
            auto f = std::make_unique<PartRows>();
            f->buf = std::move(b);
            part::Reader r(f->buf);
            f->k = r.get<int32_t>();
            if (r.bad) {
                f->k = -3;
            } else if (f->k >= 0) {
                if (!part_rows_parse(r, *f)) f->k = -3;
            } else if (f->k == -1) {   // (the run's end: the front's tokens taken and completion status)
                if (!part::parse_chunk_end_frame(r, f->T, f->front_ok)) f->k = -3;
            } else {
                f->k = -3;
            }
            prx_chunks.push_back(std::move(f));
        } else {
            if (op == part::kChunks) prx_run = true;
            prx_ops.push_back({op, std::move(b)});
        }
        prx_cv.notify_all();
    }
}
bool part_reply_send(int32_t st, const std::string& msg, const part::Writer* w = nullptr) {
    part::Writer h;
    h.put<int32_t>(st);
    if (st != 0) h.put_str(msg);
    else {
        h.put<double>(part_busy_ms);
        part_busy_ms = 0;
        if (w != nullptr) h.put_bytes(w->b.data(), w->b.size());   // (one send: the answer in the header's packet)
    }
    return pc->send_frame(part::kReply, h.b.data(), h.b.size());
}
void part_reset_connection() {   // (every conversation empty and the loaded model's state zeroed)
    if (sqs.empty()) reset();
    else {
        for (int s = 0; s < (int) sqs.size(); ++s) {
            seq_bind(s);
            reset();
        }
        seq_bind(0);
    }
    mruns.clear();
    pipe_mruns[0].clear();
    pipe_mruns[1].clear();
    part_pre.have = false;
}
// the part server's loop: one front at a time; each connection starts from an empty conversation
bool part_serve(int port, const std::string& device, std::string& err) {
    pc = std::make_unique<part::Conn>();
    if (!device.empty()) {
        if (!pc->connect_device(device, err)) return false;
        std::fprintf(stderr, "ds4 pool: part server on USB4 stream %s, layers %d-%d, the head%s\n", device.c_str(),
                     part_lo, g.nl - 1, g.n_mtp > 0 ? " and the drafter" : "");
    } else {
        if (!pc->listen(port, err)) return false;
        std::fprintf(stderr, "ds4 pool: part server on port %d, layers %d-%d, the head%s\n", port, part_lo, g.nl - 1,
                     g.n_mtp > 0 ? " and the drafter" : "");
    }
    std::fflush(stderr);
    bool device_open = !device.empty();
    for (;;) {
        if (device_open) {
            device_open = false;
        } else if (!device.empty()) {
            if (!pc->connect_device(device, err)) return false;
        } else if (!pc->accept(err)) {
            return false;
        }
        std::fprintf(stderr, "ds4 pool: front %s connected\n", pc->peer().c_str());
        part_reset_connection();
        part_dargs = DraftArgs();
        prx_chunks.clear();
        prx_ops.clear();
        std::thread rd([this] { part_reader_loop(); });
        const Stats s0 = st;
        const double tb0 = part_busy_total;
        pp_on = std::getenv("DS4_POOL_PROF") != nullptr;
        for (int i = 0; i < 16; ++i) pp_ms[i] = 0, pp_n[i] = 0;
        pp_t = now_ms();
        std::string why = part_session();
        if (pp_on) {
            static const char* nm[16] = {"idle", "win fwd", "verify fwd", "verify pick", "rollback", "seed",
                                         "draft blocks", "draft head", "draft picks", "reply", "sample", "draft rest",
                                         "fwd layers", "prompt runs", "", ""};
            for (int i = 0; i < 16; ++i)
                if (pp_n[i] > 0)
                    std::fprintf(stderr, "ds4 pool prof: %-12s n=%6lld %9.1f ms %7.3f ms each\n", nm[i],
                                 (long long) pp_n[i], pp_ms[i], pp_ms[i] / (double) pp_n[i]);
        }
        std::fprintf(stderr, "ds4 pool: the session: busy %.0f ms; layers %.0f ms (head wait %.0f), %lld tokens; drafting "
                     "%.0f ms in %lld drafts; verify windows %.0f ms\n", part_busy_total - tb0, st.layer_ms - s0.layer_ms,
                     st.head_ms - s0.head_ms, (long long) (st.tokens - s0.tokens), st.draft_ms - s0.draft_ms,
                     (long long) (st.drafts_rounds - s0.drafts_rounds), st.verify_ms - s0.verify_ms);
        pc->close();
        if (rd.joinable()) rd.join();
        prx_chunks.clear();
        prx_ops.clear();
        prx_hold[0].reset();
        prx_hold[1].reset();
        std::fprintf(stderr, "ds4 pool: front gone (%s)\n", why.c_str());
        std::fflush(stderr);
    }
}
std::string part_session() {
    std::string fail;   // (the first failure: every answer after it says so)
    for (;;) {
        std::pair<uint32_t, std::vector<uint8_t>> m;
        {
            std::unique_lock<std::mutex> lk(prx_mu);
            prx_cv.wait(lk, [this] { return !prx_ops.empty(); });
            m = std::move(prx_ops.front());
            prx_ops.pop_front();
        }
        const uint32_t op = m.first;
        if (op == part::kBye) return "the link closed";
        pp_mark(0);
        const double t_op = now_ms();
        part::Reader r(m.second);
        std::string err;
        part::Writer w;
        bool reply = false, ok = true;
        bool chunks_rollback_armed = false;
        int64_t chunks_pos_before = pos;
        auto invalidate_chunks_state = [&](int64_t p_before) {
            if (pos > p_before) pos = p_before;
            if (toks.size() > (size_t) p_before) toks.resize((size_t) p_before);
            if (ctoks.size() > (size_t) p_before) ctoks.resize((size_t) p_before);
            for (Check& o2 : ck)
                if (o2.pos > p_before) o2.pos = -1;
            mk.erase(std::remove_if(mk.begin(), mk.end(), [p_before](const Check& x) { return x.pos > p_before; }),
                     mk.end());
            n_logits = 0;
            logits_all = false;
            chunk_logits.clear();
            fed_n = 0;
            slot_held = false;
            state_dirty = true;
        };
        switch (op) {
        case part::kHello: {
            reply = true;
            const uint32_t ver = r.get<uint32_t>();
            const int nl = r.get<int32_t>(), dim = r.get<int32_t>(), vocab = r.get<int32_t>();
            const int64_t ctx = r.get<int64_t>();
            const int ch = r.get<int32_t>();
            (void) r.get<int32_t>();
            const int pseqs = r.get<int32_t>();
            if (ver != 4) ok = false, err = "another pool protocol version (" + std::to_string(ver) + " != 4)";
            else if (nl != g.nl || dim != g.dim || vocab != g.vocab) ok = false, err = "another model";
            else if (ctx > o.max_context) ok = false, err = "the front's context " + std::to_string(ctx) + " > " +
                                                         std::to_string(o.max_context);
            else if (ch > chunk) ok = false, err = "the front's prompt chunk " + std::to_string(ch) + " > " +
                                                      std::to_string(chunk);
            else if (pseqs != std::max(1, o.seqs))
                ok = false, err = "the front's --parallel " + std::to_string(pseqs) + " != the part's --parallel " +
                                  std::to_string(std::max(1, o.seqs));
            if (ok) {
                char b[128];
                std::snprintf(b, sizeof b, "layers %d-%d, chunk %d", part_lo, g.nl - 1, chunk);
                part::Writer h;
                h.put<int32_t>(0);
                h.put_str(b);
                h.put<int32_t>(part_lo);
                pc->send_frame(part::kReply, h.b.data(), h.b.size());
                reply = false;
            }
            break;
        }
        case part::kWin: {
            const int seq = r.get<int32_t>();
            const int64_t p0 = r.get<int64_t>();
            const int T = r.get<int32_t>(), lr = r.get<int32_t>(), sr = r.get<int32_t>();
            const uint8_t* tk = r.bytes((size_t) std::max(0, T) * 4);
            PartRows pr;
            if (r.bad || tk == nullptr || !part_rows_parse(r, pr)) ok = false, err = "a bad window";
            else if (!part_bind_seq(seq, err)) ok = false;
            else if (p0 != pos) ok = false, err = "a window at " + std::to_string(p0) + ", the part at " + std::to_string(pos);
            if (ok && fail.empty()) {
                std::vector<int> t((size_t) T);
                std::memcpy(t.data(), tk, (size_t) T * 4);
                part_cur = &pr;
                ok = forward(t.data(), T, lr, err, sr);
                part_cur = nullptr;
                pp_mark(1);
            }
            break;
        }
        case part::kVerify: {
            reply = true;
            const float t = r.get<float>(), tp = r.get<float>();
            const int tk = r.get<int32_t>();
            const float mp = r.get<float>();
            const uint64_t seed = r.get<uint64_t>(), counter = r.get<uint64_t>();
            const int seq = r.get<int32_t>();
            const int64_t p0 = r.get<int64_t>();
            const int T = r.get<int32_t>();
            (void) r.get<int32_t>();
            (void) r.get<int32_t>();
            const uint8_t* tq = r.bytes((size_t) std::max(0, T) * 4);
            PartRows pr;
            if (r.bad || tq == nullptr || T < 1 || !part_rows_parse(r, pr)) ok = false, err = "a bad verify";
            else if (!part_bind_seq(seq, err)) ok = false;
            else if (p0 != pos) ok = false, err = "a verify at " + std::to_string(p0) + ", the part at " + std::to_string(pos);
            if (ok && fail.empty()) {
                std::vector<int> ids((size_t) T);
                std::memcpy(ids.data(), tq, (size_t) T * 4);
                std::vector<int> d(ids.begin() + 1, ids.end());
                int acc = 0, next = 0;
                part_cur = &pr;
                ok = verify(ids[0], d, t, tp, tk, mp, seed, counter, acc, next, err);
                part_cur = nullptr;
                if (ok) {
                    w.put<int32_t>(acc);
                    w.put<int32_t>(next);
                    part_predraft(next, w, err);
                }
            }
            break;
        }
        case part::kSample: {
            reply = true;
            const int seq = r.get<int32_t>();
            const float t = r.get<float>(), tp = r.get<float>();
            const int tk = r.get<int32_t>();
            const float mp = r.get<float>();
            const uint64_t seed = r.get<uint64_t>(), counter = r.get<uint64_t>();
            if (r.bad) ok = false, err = "a bad sample";
            else if (!part_bind_seq(seq, err)) ok = false;
            else if (fail.empty()) {
                const int x = sample(t, tp, tk, mp, seed, counter);
                pp_mark(10);
                if (x < 0) ok = false, err = "the sample failed";
                w.put<int32_t>(x);
                part_predraft(x, w, err);
            }
            break;
        }
        case part::kDraft: {
            reply = true;
            const int seq = r.get<int32_t>();
            const int y = r.get<int32_t>();
            DraftArgs a;
            a.set = true;
            a.t = r.get<float>();
            a.tp = r.get<float>();
            a.tk = r.get<int32_t>();
            a.mp = r.get<float>();
            a.seed = r.get<uint64_t>();
            a.counter = r.get<uint64_t>();
            a.max_n = r.get<int32_t>();
            a.conf_min = r.get<float>();
            a.cum_min = r.get<float>();
            a.min_n = r.get<int32_t>();
            part_dargs = a;
            if (r.bad) ok = false, err = "a bad draft";
            else if (!part_bind_seq(seq, err)) ok = false;
            else if (fail.empty()) {
                std::vector<int> d;
                std::vector<float> c;
                ok = draft(y, d, c, err, a.t, a.tp, a.tk, a.mp, a.seed, a.counter, a.max_n, a.conf_min, a.cum_min,
                           a.min_n);
                if (ok) {
                    w.put<int32_t>((int32_t) d.size());
                    w.put<uint8_t>(drafts_q ? 1 : 0);
                    for (int x : d) w.put<int32_t>(x);
                    for (float x : c) w.put<float>(x);
                }
            }
            break;
        }
        case part::kChunks: {
            pp_redirect = 13;
            const int seq = r.get<int32_t>();
            FeedPlan fp;
            const bool whole = r.get<uint8_t>() != 0;
            fp.at = r.get<int64_t>();
            fp.n = r.get<int32_t>();
            fp.logits_rows = r.get<int32_t>();
            fp.slot = r.get<int32_t>();
            fp.skip = r.get<int32_t>();
            fp.cut_k = r.get<int32_t>();
            fp.cut_r = r.get<int32_t>();
            const uint32_t ne = r.get<uint32_t>();
            for (uint32_t i = 0; i < ne && !r.bad; ++i) fp.ends.push_back(r.get<int32_t>());
            const uint32_t nc = r.get<uint32_t>();
            for (uint32_t i = 0; i < nc && !r.bad; ++i) fp.cone.push_back(r.get<int32_t>());
            const int k0 = r.get<int32_t>(), k1 = r.get<int32_t>(), n = r.get<int32_t>(), lr = r.get<int32_t>();
            const int snap = r.get<int32_t>(), after = r.get<int32_t>(), ni = r.get<int32_t>();
            std::vector<std::pair<int64_t, bool>> inner;
            for (int i = 0; i < ni && !r.bad; ++i) {
                const int64_t a = r.get<int64_t>();
                inner.push_back({a, r.get<uint8_t>() != 0});
            }
            const int64_t p0 = r.get<int64_t>();
            const uint8_t* tq = r.bytes((size_t) std::max(0, n) * 4);
            bool run_ok = false;
            if (r.bad || tq == nullptr) ok = false, err = "a bad run of chunks";
            else if (!part_bind_seq(seq, err)) ok = false;
            const int64_t pos_before = pos;
            chunks_pos_before = pos_before;
            if (ok && p0 != pos) ok = false, err = "a run at " + std::to_string(p0) + ", the part at " + std::to_string(pos);
            if (ok && fail.empty()) {
                std::vector<int> t((size_t) n);
                std::memcpy(t.data(), tq, (size_t) n * 4);
                halted = false;
                fed_n = n;
                if (whole) run_ok = forward_chunks(t.data(), n, lr, err, snap, &fp, k0, k1, after, nullptr);
                else {
                    part_plan_force = &fp;
                    run_ok = forward_chunks(t.data(), n, lr, err, snap, nullptr, 0, 0, after, ni >= 0 ? &inner : nullptr);
                    part_plan_force = nullptr;
                }
                if (!run_ok && !halted) ok = false;
            }
            {   // (the run over here: the reader takes what the front still sends without holding it back)
                std::lock_guard<std::mutex> lk(prx_mu);
                prx_run = false;
                prx_cv.notify_all();
            }
            if (part_trace())
                std::fprintf(stderr, "ds4 pool: a run of %d tokens in %zu chunk(s): %.0f ms here, %.0f ms of it waiting for "
                             "the front's rows (%.0f ms copying them out of the shared memory)\n", n, fp.ends.size(),
                             now_ms() - t_op, prx_wait_ms, prx_copy_ms);
            prx_wait_ms = prx_copy_ms = 0;
            // the front's end of the run: wait for it (its chunks this run did not take dropped)
            int took = -1, front_ok = 0;
            part::PoolChunkEndEvent end_ev = part::PoolChunkEndEvent::kTimeout;
            for (;;) {
                std::unique_lock<std::mutex> lk(prx_mu);
                const bool got = prx_cv.wait_for(lk, std::chrono::milliseconds(part_timeout_ms * 6),
                                                 [this] { return !prx_chunks.empty(); });
                if (!got) {
                    end_ev = part::PoolChunkEndEvent::kTimeout;
                    if (ok) ok = false, err = "pool: no end of the run from the front";
                    break;
                }
                std::unique_ptr<PartRows> f = std::move(prx_chunks.front());
                prx_chunks.pop_front();
                if (f->k == -1) {
                    took = f->T;
                    front_ok = f->front_ok;
                    end_ev = part::PoolChunkEndEvent::kValidEnd;
                    break;
                }
                if (f->k == -2) {
                    end_ev = part::PoolChunkEndEvent::kDisconnect;
                    break;
                }
                if (f->k == -3) {
                    end_ev = part::PoolChunkEndEvent::kMalformed;
                    if (ok) ok = false, err = "pool: malformed chunk or end frame from the front";
                    break;
                }
            }
            if (end_ev != part::PoolChunkEndEvent::kDisconnect && !pc->ok())
                end_ev = part::PoolChunkEndEvent::kDisconnect;
            const part::PoolChunkEndDecision dec =
                part::decide_pool_chunk_end(end_ev, took, front_ok, n, run_ok, ok && fail.empty());
            if (dec.invalidate) {
                invalidate_chunks_state(pos_before);
                run_ok = false;
            } else {
                chunks_rollback_armed = true;
            }
            {
                std::lock_guard<std::mutex> lk(prx_mu);
                prx_recycle(prx_hold[0]);
                prx_recycle(prx_hold[1]);
            }
            if (dec.disconnect) return "the link closed";
            if (!dec.session_error) {
                w.put<int32_t>(dec.reply_value);
            }
            reply = true;
            break;
        }
        case part::kReset: {
            const int seq = r.get<int32_t>();
            if (!r.bad && part_bind_seq(seq, err)) {
                reset();
                fail.clear();
            } else if (!r.bad) {
                ok = false;
            }
            break;
        }
        case part::kCheckpoint: {
            const int seq = r.get<int32_t>();
            const int slot = r.get<int32_t>();
            if (!r.bad && part_bind_seq(seq, err)) checkpoint(slot);
            else if (!r.bad) ok = false;
            break;
        }
        case part::kRestore: {
            reply = true;
            const int seq = r.get<int32_t>();
            const int64_t limit = r.get<int64_t>();
            if (!r.bad && part_bind_seq(seq, err)) {
                const bool b = restore(limit);
                w.put<int32_t>(b ? 1 : 0);
                w.put<int64_t>(pos);
            } else if (!r.bad) {
                ok = false;
            }
            break;
        }
        case part::kPin: {
            const int seq = r.get<int32_t>();
            if (!r.bad && part_bind_seq(seq, err)) pin();
            else if (!r.bad) ok = false;
            break;
        }
        case part::kMark: {
            const int seq = r.get<int32_t>();
            const bool shared = r.get<uint8_t>() != 0;
            if (!r.bad && part_bind_seq(seq, err)) mark(shared);
            else if (!r.bad) ok = false;
            break;
        }
        case part::kAblate: {
            const int seq = r.get<int32_t>();
            const uint8_t on = r.get<uint8_t>();
            if (r.bad || seq < 0 || seq >= (int) abl_on.size()) ok = false, err = "a bad ablate call";
            else abl_on[(size_t) seq] = on != 0 ? 1 : 0;
            break;
        }
        case part::kStepRuns: {
            reply = true;
            const bool spec = r.get<uint8_t>() != 0;
            const int n = r.get<int32_t>(), T = r.get<int32_t>();
            std::vector<int> sv, lens;
            std::vector<int64_t> p0s;
            for (int i = 0; i < n && !r.bad; ++i) {
                sv.push_back(r.get<int32_t>());
                lens.push_back(r.get<int32_t>());
                p0s.push_back(r.get<int64_t>());
            }
            const uint8_t* tq = r.bytes((size_t) std::max(0, T) * 4);
            bool good = !r.bad && tq != nullptr && n >= 1 && n <= 8 && T >= 1 && T <= kWin;
            std::vector<std::unique_ptr<PartRows>> rows((size_t) std::max(0, n));
            if (good) {
                for (int i = 0; i < n && good; ++i) {
                    rows[(size_t) i] = std::make_unique<PartRows>();
                    if (!part_rows_parse(r, *rows[(size_t) i]) || rows[(size_t) i]->T != 0) good = false;
                }
            }
            const uint8_t* hand = good ? r.bytes((size_t) T * part_hand_row()) : nullptr;
            if (good && (hand == nullptr || r.bad)) good = false;
            if (good) {
                int sum = 0;
                for (int i = 0; i < n; ++i) {
                    if (sv[i] < 0 || sv[i] >= seq_count() || lens[i] < 1 || lens[i] > kWin ||
                        seq_pos(sv[i]) != p0s[i])
                        good = false;
                    for (int u = 0; u < i; ++u)
                        if (sv[u] == sv[i]) good = false;
                    sum += lens[i];
                }
                if (sum != T) good = false;
            }
            if (!good) ok = false, err = "a bad multi step";
            else if (fail.empty()) {
                std::vector<int> t((size_t) T);
                std::memcpy(t.data(), tq, (size_t) T * 4);
                std::vector<const int*> tp((size_t) n);
                for (int i = 0, off = 0; i < n; off += lens[i], ++i) tp[(size_t) i] = t.data() + off;
                PartMultiRows mr;
                mr.T = T;
                mr.hand = hand;
                mr.runs.reserve((size_t) n);
                for (int i = 0; i < n; ++i)
                    mr.runs.push_back({sv[i], lens[i], p0s[i], rows[(size_t) i].get()});
                part_mr_cur = &mr;
                const bool srok = step_runs(sv.data(), tp.data(), lens.data(), n, spec, err);
                part_mr_cur = nullptr;
                if (!srok) ok = false;
            }
            break;
        }
        case part::kPipeStep: {
            reply = true;
            const bool spec = r.get<uint8_t>() != 0;
            const int slot = r.get<int32_t>();
            const int n = r.get<int32_t>(), T = r.get<int32_t>();
            std::vector<int> sv, lens;
            std::vector<int64_t> p0s;
            std::vector<Model::PipeSample> sps;
            for (int i = 0; i < n && !r.bad; ++i) {
                sv.push_back(r.get<int32_t>());
                lens.push_back(r.get<int32_t>());
                p0s.push_back(r.get<int64_t>());
                Model::PipeSample s;
                s.temperature = r.get<float>();
                s.top_p = r.get<float>();
                s.top_k = r.get<int32_t>();
                s.min_p = r.get<float>();
                s.seed = r.get<uint64_t>();
                s.counter = r.get<uint64_t>();
                s.pen_n = r.get<int32_t>();
                s.pen_repeat = r.get<float>();
                s.pen_freq = r.get<float>();
                s.pen_present = r.get<float>();
                sps.push_back(s);
            }
            const uint8_t* tq = r.bytes((size_t) std::max(0, T) * 4);
            bool good = !r.bad && tq != nullptr && slot >= 0 && slot <= 1 && !spec && n >= 1 && n <= 8 && T >= 1 &&
                        T <= kWin;
            std::vector<std::unique_ptr<PartRows>> rows((size_t) std::max(0, n));
            if (good) {
                for (int i = 0; i < n && good; ++i) {
                    rows[(size_t) i] = std::make_unique<PartRows>();
                    if (!part_rows_parse(r, *rows[(size_t) i]) || rows[(size_t) i]->T != 0) good = false;
                }
            }
            const uint8_t* hand = good ? r.bytes((size_t) T * part_hand_row()) : nullptr;
            if (good && (hand == nullptr || r.bad)) good = false;
            if (good) {
                int sum = 0;
                for (int i = 0; i < n; ++i) {
                    if (sv[i] < 0 || sv[i] >= seq_count() || lens[i] != 1 || seq_pos(sv[i]) != p0s[i]) good = false;
                    for (int u = 0; u < i; ++u)
                        if (sv[u] == sv[i]) good = false;
                    sum += lens[i];
                }
                if (sum != T) good = false;
            }
            if (!good) ok = false, err = "a bad pipelined step";
            else if (fail.empty()) {
                std::vector<int> t((size_t) T);
                std::memcpy(t.data(), tq, (size_t) T * 4);
                std::vector<const int*> tp((size_t) n);
                for (int i = 0, off = 0; i < n; off += lens[i], ++i) tp[(size_t) i] = t.data() + off;
                PartMultiRows mr;
                mr.T = T;
                mr.hand = hand;
                mr.runs.reserve((size_t) n);
                for (int i = 0; i < n; ++i)
                    mr.runs.push_back({sv[i], lens[i], p0s[i], rows[(size_t) i].get()});
                part_mr_cur = &mr;
                const bool srok = step_runs(sv.data(), tp.data(), lens.data(), n, false, err);
                part_mr_cur = nullptr;
                if (!srok) ok = false;
                else {
                    set_logit_bias({});
                    std::vector<int> toks((size_t) n, -1);
                    for (int i = 0; i < n && ok; ++i) {
                        set_pen(sps[(size_t) i].pen_n, sps[(size_t) i].pen_repeat, sps[(size_t) i].pen_freq,
                                sps[(size_t) i].pen_present);
                        const int tok = sample_multi(i, sps[(size_t) i].temperature, sps[(size_t) i].top_p,
                                                     sps[(size_t) i].top_k, sps[(size_t) i].min_p,
                                                     sps[(size_t) i].seed, sps[(size_t) i].counter);
                        if (tok < 0) {
                            ok = false;
                            err = "the pipelined sample failed";
                            break;
                        }
                        toks[(size_t) i] = tok;
                    }
                    if (ok) {
                        w.put<int32_t>(slot);
                        w.put<int32_t>(n);
                        for (int tok : toks) w.put<int32_t>(tok);
                    }
                }
            }
            break;
        }
        case part::kVerdictMulti: {
            reply = true;
            const int i = r.get<int32_t>(), nd = r.get<int32_t>();
            const float t = r.get<float>(), tp = r.get<float>();
            const int tk = r.get<int32_t>();
            const float mp = r.get<float>();
            const uint64_t seed = r.get<uint64_t>(), counter = r.get<uint64_t>();
            std::vector<int> d((size_t) std::max(0, nd));
            for (int k = 0; k < nd && !r.bad; ++k) d[(size_t) k] = r.get<int32_t>();
            if (r.bad || nd < 0 || nd > kWin) ok = false, err = "a bad multi verdict";
            else if (i < 0 || i >= (int) mr_cur->size() || !(*mr_cur)[(size_t) i].open ||
                     (*mr_cur)[(size_t) i].n - 1 != nd)
                ok = false, err = "a multi verdict out of order";
            else if (fail.empty()) {
                int acc = 0, next = 0;
                if (!verify_multi(i, d, t, tp, tk, mp, seed, counter, acc, next, err)) ok = false;
                else {
                    w.put<int32_t>(acc);
                    w.put<int32_t>(next);
                }
            }
            break;
        }
        case part::kSampleMulti: {
            reply = true;
            const int row = r.get<int32_t>();
            const float t = r.get<float>(), tp = r.get<float>();
            const int tk = r.get<int32_t>();
            const float mp = r.get<float>();
            const uint64_t seed = r.get<uint64_t>(), counter = r.get<uint64_t>();
            if (r.bad) ok = false, err = "a bad multi sample";
            else if (fail.empty()) {
                const int x = sample_multi(row, t, tp, tk, mp, seed, counter);
                if (x < 0) ok = false, err = "the multi sample failed";
                else w.put<int32_t>(x);
            }
            break;
        }
        case part::kDraftMulti: {
            reply = true;
            const int n = r.get<int32_t>();
            std::vector<int> sv, ys;
            for (int c = 0; c < n && !r.bad; ++c) {
                sv.push_back(r.get<int32_t>());
                ys.push_back(r.get<int32_t>());
            }
            if (r.bad || n < 2 || n > 8) ok = false, err = "a bad multi draft call";
            else if (fail.empty()) {
                std::vector<std::vector<int>> dd;
                std::vector<std::vector<float>> cc;
                if (!draft_multi(sv.data(), ys.data(), n, dd, cc, err)) ok = false;
                else {
                    w.put<int32_t>(n);
                    for (int c = 0; c < n; ++c) {
                        w.put<int32_t>((int32_t) dd[(size_t) c].size());
                        for (int x : dd[(size_t) c]) w.put<int32_t>(x);
                        for (float x : cc[(size_t) c]) w.put<float>(x);
                    }
                }
            }
            break;
        }
        case part::kPipeSpec: {
            reply = true;
            const int slot = r.get<int32_t>();
            const int n = r.get<int32_t>(), T = r.get<int32_t>();
            std::vector<int> sv, lens;
            std::vector<int64_t> p0s;
            std::vector<Model::PipeSample> sps;
            for (int i = 0; i < n && !r.bad; ++i) {
                sv.push_back(r.get<int32_t>());
                lens.push_back(r.get<int32_t>());
                p0s.push_back(r.get<int64_t>());
                Model::PipeSample s;
                s.temperature = r.get<float>();
                s.top_p = r.get<float>();
                s.top_k = r.get<int32_t>();
                s.min_p = r.get<float>();
                s.seed = r.get<uint64_t>();
                s.counter = r.get<uint64_t>();
                s.pen_n = r.get<int32_t>();
                s.pen_repeat = r.get<float>();
                s.pen_freq = r.get<float>();
                s.pen_present = r.get<float>();
                s.draft_max = r.get<int32_t>();
                s.draft_conf = r.get<float>();
                s.draft_cum = r.get<float>();
                sps.push_back(s);
            }
            const uint8_t* tq = r.bytes((size_t) std::max(0, T) * 4);
            bool good = !r.bad && tq != nullptr && slot >= 0 && slot <= 1 && n >= 1 && n <= 8 && T >= 1 && T <= kWin;
            std::vector<std::unique_ptr<PartRows>> rows((size_t) std::max(0, n));
            if (good) {
                for (int i = 0; i < n && good; ++i) {
                    rows[(size_t) i] = std::make_unique<PartRows>();
                    if (!part_rows_parse(r, *rows[(size_t) i]) || rows[(size_t) i]->T != 0) good = false;
                }
            }
            const uint8_t* hand = good ? r.bytes((size_t) T * part_hand_row()) : nullptr;
            if (good && (hand == nullptr || r.bad)) good = false;
            if (good) {
                int sum = 0;
                for (int i = 0; i < n; ++i) {
                    if (sv[i] < 0 || sv[i] >= seq_count() || lens[i] < 1 || lens[i] > kWin || seq_pos(sv[i]) != p0s[i])
                        good = false;
                    for (int u = 0; u < i; ++u)
                        if (sv[u] == sv[i]) good = false;
                    sum += lens[i];
                }
                if (sum != T) good = false;
            }
            if (!good) ok = false, err = "a bad pipelined spec step";
            else if (fail.empty()) {
                std::vector<int> t((size_t) T);
                std::memcpy(t.data(), tq, (size_t) T * 4);
                std::vector<const int*> tp((size_t) n);
                std::vector<int> offs((size_t) n, 0);
                for (int i = 0, off = 0; i < n; off += lens[i], ++i) {
                    offs[i] = off;
                    tp[(size_t) i] = t.data() + off;
                }
                PartMultiRows mr;
                mr.T = T;
                mr.hand = hand;
                mr.runs.reserve((size_t) n);
                for (int i = 0; i < n; ++i) mr.runs.push_back({sv[i], lens[i], p0s[i], rows[(size_t) i].get()});
                part_mr_cur = &mr;
                const bool srok = step_runs(sv.data(), tp.data(), lens.data(), n, true, err);
                part_mr_cur = nullptr;
                if (!srok) ok = false;
                else {
                    set_logit_bias({});
                    struct Res {
                        int m = 0, next = -1;
                        std::vector<int> d;
                        std::vector<float> c;
                    };
                    std::vector<Res> rs((size_t) n);
                    for (int i = 0; i < n && ok; ++i) {
                        set_pen(sps[(size_t) i].pen_n, sps[(size_t) i].pen_repeat, sps[(size_t) i].pen_freq,
                                sps[(size_t) i].pen_present);
                        std::vector<int> d;
                        if (lens[i] > 1) d.assign(t.begin() + offs[i] + 1, t.begin() + offs[i] + lens[i]);
                        if (!verify_multi(i, d, sps[(size_t) i].temperature, sps[(size_t) i].top_p,
                                          sps[(size_t) i].top_k, sps[(size_t) i].min_p, sps[(size_t) i].seed,
                                          sps[(size_t) i].counter, rs[i].m, rs[i].next, err)) {
                            ok = false;
                            break;
                        }
                    }
                    static const bool draft_single = [] {
                        const char* v = std::getenv("MAYA_DS4_PIPE_DRAFT_SINGLE");
                        return v != nullptr && std::atoi(v) != 0;
                    }();
                    if (ok && n >= 2 && !draft_single && can_draft_multi(sv.data(), n)) {
                        std::vector<int> ys((size_t) n);
                        for (int i = 0; i < n; ++i) ys[i] = rs[i].next;
                        std::vector<std::vector<int>> dd;
                        std::vector<std::vector<float>> cc;
                        if (!draft_multi(sv.data(), ys.data(), n, dd, cc, err)) ok = false;
                        else
                            for (int i = 0; i < n; ++i) {
                                rs[i].d = std::move(dd[(size_t) i]);
                                rs[i].c = std::move(cc[(size_t) i]);
                            }
                    } else if (ok) {
                        // (one draft at a time: the single drafter's lazy cut stops the head, markov and confidence
                        //  at this conversation's floor; the front still applies its exact room cut to the reply)
                        for (int i = 0; i < n && ok; ++i) {
                            if (sps[(size_t) i].draft_max == 0 || rs[i].next < 0) continue;
                            if (!part_bind_seq(sv[i], err)) {
                                ok = false;
                                break;
                            }
                            const Model::PipeSample& sm = sps[(size_t) i];
                            std::vector<int> d;
                            std::vector<float> c;
                            const uint64_t next_counter = sm.counter + (uint64_t) rs[i].m + 1;
                            if (!draft(rs[i].next, d, c, err, sm.temperature, sm.top_p, sm.top_k, sm.min_p, sm.seed,
                                       next_counter, std::max(0, sm.draft_max), sm.draft_conf, sm.draft_cum, 0)) {
                                ok = false;
                                break;
                            }
                            rs[i].d = std::move(d);
                            rs[i].c = std::move(c);
                        }
                    }
                    if (ok) {
                        w.put<int32_t>(slot);
                        w.put<int32_t>(n);
                        for (int i = 0; i < n; ++i) {
                            w.put<int32_t>(rs[i].m);
                            w.put<int32_t>(rs[i].next);
                            w.put<int32_t>((int32_t) rs[i].d.size());
                            for (int x : rs[i].d) w.put<int32_t>(x);
                            for (float x : rs[i].c) w.put<float>(x);
                        }
                    }
                }
            }
            break;
        }
        case part::kBegin:
            begin_request();
            part_dargs = DraftArgs();   // (a request's first draft call says whether it drafts)
            break;
        case part::kPenalties: {
            const int n = r.get<int32_t>();
            const float a = r.get<float>(), b = r.get<float>(), c = r.get<float>();
            set_pen(n, a, b, c);
            break;
        }
        case part::kBias: {
            const uint32_t n = r.get<uint32_t>();
            std::vector<std::pair<int, float>> e;
            for (uint32_t i = 0; i < n && !r.bad; ++i) {
                const int id = r.get<int32_t>();
                e.push_back({id, r.get<float>()});
            }
            set_logit_bias(e);
            break;
        }
        case part::kLogprobs:
            break;   // (the front keeps none through the link)
        case part::kSync:
            reply = true;
            break;
        case part::kShm: {   // (a front on this PC: the block its chunks' rows come through)
            reply = true;
            const std::string name = r.str();
            const uint64_t cap = r.get<uint64_t>();
            std::string e;
            const bool got = !r.bad && pshm.open(name, (size_t) cap, e);
            if (!got) std::fprintf(stderr, "ds4 pool: the front's shared memory: %s\n", e.empty() ? "a bad frame" : e.c_str());
            w.put<int32_t>(got ? 1 : 0);
            break;
        }
        default:
            ok = false;
            err = "an unknown frame " + std::to_string(op);
            reply = true;
        }
        part_busy_ms += now_ms() - t_op;
        part_busy_total += now_ms() - t_op;
        if (!ok && fail.empty()) {
            fail = err.empty() ? "a call failed" : err;
            std::fprintf(stderr, "ds4 pool: %s\n", fail.c_str());
            std::fflush(stderr);
        }
        if (reply && !pc->ok()) {
            if (chunks_rollback_armed) invalidate_chunks_state(chunks_pos_before);
            return "the link closed";
        }
        if (reply && !part_reply_send(fail.empty() ? 0 : 1, fail, fail.empty() ? &w : nullptr)) {
            if (chunks_rollback_armed) invalidate_chunks_state(chunks_pos_before);
            return "the link closed while answering";
        }
        if (reply) pp_mark(9);
        pp_redirect = -1;
    }
}
// the part: the next round's drafts after token y, with the last draft call's arguments, into an answer (n -1: none) -
// the front takes them when its draft() asks the same, a round trip fewer a round
void part_predraft(int y, part::Writer& w, std::string& err) {
    std::vector<int> nd;
    std::vector<float> nc;
    const DraftArgs& a = part_dargs;
    // (with the last call's cut: the lazy head makes only the rows that cut can keep - none at a cut first draft, the
    //  head's 5 rows a third of a round; MAYA_POOL_FULL_DRAFT=1: the whole block, cut by the front alone)
    static const bool full = std::getenv("MAYA_POOL_FULL_DRAFT") != nullptr;
    if (a.set && g.n_mtp > 0 && y >= 0 &&
        (full ? draft(y, nd, nc, err, a.t, a.tp, a.tk, a.mp, a.seed, a.counter, 0, 0.0f, 0.0f, 0)
              : draft(y, nd, nc, err, a.t, a.tp, a.tk, a.mp, a.seed, a.counter, a.max_n, a.conf_min, a.cum_min,
                      a.min_n))) {
        w.put<int32_t>((int32_t) nd.size());
        w.put<uint8_t>(drafts_q ? 1 : 0);
        for (int x : nd) w.put<int32_t>(x);
        for (float x : nc) w.put<float>(x);
    } else {
        err.clear();
        w.put<int32_t>(-1);
        w.put<uint8_t>(0);
    }
}
// the front: an answer's drafts for the round after token y
void part_take_pre(part::Reader& r, int y, int seq) {
    const int nd = r.get<int32_t>();
    part_pre.have = nd >= 0;
    part_pre.seq = seq;
    part_pre.y = y;
    part_pre.q = r.get<uint8_t>() != 0;
    part_pre.d.assign((size_t) std::max(0, nd), 0);
    part_pre.c.assign((size_t) std::max(0, nd), 0.0f);
    for (int i = 0; i < nd; ++i) part_pre.d[(size_t) i] = r.get<int32_t>();
    for (int i = 0; i < nd; ++i) part_pre.c[(size_t) i] = r.get<float>();
    if (r.bad) part_pre.have = false;
}
void set_pen(int last_n, float repeat, float freq, float present) {
    const bool on = last_n > 0 && (repeat != 1.0f || freq != 0.0f || present != 0.0f);
    pen_n = on ? last_n : 0;
    pen_repeat = repeat;
    pen_freq = freq;
    pen_present = present;
}
// MAYA_MIXED_GUESS_STATS=1 (a front, measuring only): how often the next round's window could have been guessed
// before the part's verify ended - every draft kept, `next` the round's block's first token past its cut, the next
// round's drafts the block's tokens after it (MAYA_POOL_FULL_DRAFT=1 on the part: the whole block comes back)
struct GuessStats {
    bool on = std::getenv("MAYA_MIXED_GUESS_STATS") != nullptr;
    bool pending = false, all = false;
    std::vector<int> block;   // the last round's drafts as they came, before the cut
    int n = 0;                // ... of them the round offered
    int64_t rounds = 0, all_kept = 0, next_hit = 0, win_hit = 0;
} mg;
void mg_round(int m, int n) {   // (part_verify: the verdict)
    if (!mg.on) return;
    ++mg.rounds;
    mg.pending = true;
    mg.all = m == n;
}
void mg_draft(int y, const std::vector<int>& whole, const std::vector<int>& out) {   // (part_draft: the next drafts)
    if (!mg.on) return;
    if (mg.pending && mg.all) {
        ++mg.all_kept;
        const size_t c = (size_t) mg.n;
        if (mg.block.size() > c && mg.block[c] == y) {
            ++mg.next_hit;
            bool w = mg.block.size() >= c + 1 + out.size();
            for (size_t i = 0; w && i < out.size(); ++i) w = mg.block[c + 1 + i] == out[i];
            if (w) ++mg.win_hit;
        }
    }
    mg.pending = false;
    mg.block = whole;
    mg.n = (int) out.size();
}
std::string part_stats() const {
    char b[480];
    int k = std::snprintf(b, sizeof b, "pool: %lld verify rounds, %lld answers, %lld drafts from answers; own layers (verify) %.0f ms, sending %.0f ms, "
                  "waiting for answers %.0f ms (the part busy %.0f ms of it, the link the rest), %.1f MB sent",
                  (long long) part_rounds, (long long) part_waits, (long long) part_pre_hits, part_local_ms, part_net_ms, part_wait_ms,
                  part_remote_ms, part_tx_bytes / 1e6);
    if (mg.on && k > 0 && k < (int) sizeof b)
        std::snprintf(b + k, sizeof b - (size_t) k, "; guess: %lld rounds, %lld all kept, %lld next = the block's, %lld "
                      "whole window guessed", (long long) mg.rounds, (long long) mg.all_kept, (long long) mg.next_hit,
                      (long long) mg.win_hit);
    return b;
}
