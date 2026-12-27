    // ---- MAYA_MIXED_HELPER: a helper in another engine (two GPUs of two vendors on one PC, Linux) ----
    // The lead (DS4_RHELPER=<name>: a CUDA engine holding every layer, its VRAM the most-routed experts) hands each
    // decode window's picks of the experts its VRAM leaves over to a second engine (DS4_RHELPER_SERVE=<name>: a HIP
    // engine holding every expert), as DS4_HELPER's helper GPU takes them in one engine: the same requests (reqs), the
    // same take / sum kernels on the helper's side, the same flags and sums (helper_flags, helper_res) - all in one
    // shared memory block both engines map, and the window's jobs (layer, seq, T) through a ring in it in place of hq.
    // The lead's service thread waits for the helper's flag and adds its sums (helper_answer); no answer in
    // kHelperWaitMs: its CPU lane takes the picks from then on (helper_dead), as with DS4_HELPER.
    struct RhHdr {
        unsigned magic, nl, n_exp, dim;
        volatile unsigned lead_ready, helper_ready, quit, dead, bits_ready, pdone;   // (pdone: a prompt job's seq)
        volatile unsigned prows[2];               // (a cold lead's prompt job: its seq, once member m's rows are in the block)
        volatile unsigned long long head, tail;   // jobs written by the lead / taken by the helper
        volatile unsigned pfail;                  // (the prompt job the helper gave up on)
    };
    struct RhJob {
        int il, T;
        unsigned seq, pad;
    };
    static constexpr unsigned kRhMagic = 0x4d524831u;   // "MRH1"
    static constexpr size_t kRhJobs = 4096;
    bool rh_lead = false, rh_serve = false;
    // DS4_RHELPER_COLD=1 (the lead, with a helper that lists its VRAM experts - DS4_RHELPER_HOT=1 there): a lead whose
    // VRAM does not hold every expert leaves the helper the experts of the helper's VRAM that are NOT in its own - picks
    // its CPU lane would compute.  The lead runs as alone (its requests in the block, its GPU waits for the service
    // thread's answer), the service thread sends the helper's picks out and adds its sums to the CPU lane's part.
    bool rh_cold = std::getenv("DS4_RHELPER_COLD") != nullptr && std::atoi(std::getenv("DS4_RHELPER_COLD")) != 0;
    bool rh_mir() const { return rh_lead && !rh_cold; }   // (the request's mirror and the answers by DMA: not a cold lead's)
    // DS4_RHELPER_TP=1 (MAYA_DS4_RHELPER_TP; a cold lead only): the helper also takes the experts of tensor-parallel
    // layers that the group's VRAM leaves over.  A cold lead's helper picks go through the service thread into the CPU
    // lane's answer (helper_answer), which a group already adds once, as for any CPU-lane pick - nothing on the GPUs
    // waits on the block, so a lead of several GPUs only needs the requests' block mapped on each of them (portable)
    bool rh_tp() const {
        static const bool on = [] {
            const char* v = std::getenv("MAYA_DS4_RHELPER_TP");
            if (v == nullptr) v = std::getenv("DS4_RHELPER_TP");
            return v != nullptr && std::atoi(v) != 0;
        }();
        return on && rh_lead && rh_cold;
    }
    // (DS4_RHELPER_SKIP_FILE, the helper engine: "layer count" lines, written by the lead of the same start -
    //  DS4_RHELPER_SKIP_OUT - and closed by its "-1 0" line; the helper waits for that line, the lead writes it before
    //  it waits for the helper's list)
    int rh_skip(int il) const {
        static const std::vector<int> sk = [] {
            std::vector<int> v;
            const char* f = std::getenv("DS4_RHELPER_SKIP_FILE");
            if (f == nullptr || !*f || std::getenv("DS4_RHELPER_SERVE") == nullptr) return v;
            const auto t0 = std::chrono::steady_clock::now();
            for (bool end = false; !end;) {
                v.clear();
                if (std::FILE* in = std::fopen(f, "r")) {
                    int a = 0, b = 0;
                    while (std::fscanf(in, "%d %d", &a, &b) == 2) {
                        if (a < 0) { end = true; break; }
                        if (a < 4096) {
                            if ((int) v.size() <= a) v.resize((size_t) a + 1, 0);
                            v[(size_t) a] = b;
                        }
                    }
                    std::fclose(in);
                }
                if (end) break;
                if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(600)) {
                    std::fprintf(stderr, "ds4: helper engine: %s has no end line after 600 s - the lead's first experts are "
                                         "not skipped\n", f);
                    v.clear();
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
            return v;
        }();
        return il >= 0 && il < (int) sk.size() ? sk[(size_t) il] : 0;
    }
    // DS4_RHELPER_HOT=1 (both engines): the helper's own VRAM experts are its share (the lead keeps every expert and
    // leaves those to it in decode) - a lead that holds the whole model, a helper with the fastest memory
    bool rh_hot = std::getenv("DS4_RHELPER_HOT") != nullptr && std::atoi(std::getenv("DS4_RHELPER_HOT")) != 0;
    // DS4_RHELPER_ONLY=1 (the hot helper): its GPU holds experts only - no layer's dense weights, no head - so its
    // VRAM takes about twice the hottest experts (it never runs a layer itself)
    bool rh_only() const {
        static const bool on = std::getenv("DS4_RHELPER_ONLY") != nullptr && std::atoi(std::getenv("DS4_RHELPER_ONLY")) != 0;
        return on && rh_serve && rh_hot;
    }
    float* rh_dout = nullptr;   // (the hot helper: its sums on its GPU, copied out by DMA to rh_hres)
    float* rh_hres = nullptr;
    uint8_t* rh_base = nullptr;
    size_t rh_bytes = 0;
    RhHdr* rh_hdr = nullptr;
    RhJob* rh_jobs = nullptr;
    uint8_t* rh_bits = nullptr;   // [nl][n_exp]: 1 the helper's
    size_t rh_off_flags = 0, rh_off_res = 0, rh_off_reqs = 0, rh_off_ps = 0, rh_off_pstake = 0;
    std::string rh_name;

    // DS4_RHELPER_PROMPT=1 (the hot helper, both engines): a prompt chunk's experts of the helper's VRAM go to it too -
    // the chunk's rows and picks out, its sums of the experts the lead leaves to it back, added before the layer's end
    static constexpr int kRhPRows = 4096;   // (a chunk of more rows: the lead alone)
    // MAYA_DS4_RHELPER_TP_PROMPT=1 (both engines read it: the block's size): a cold lead's tensor-parallel group leaves its
    // prompt chunks' helper experts to the helper too, chunks up to kRhPRowsTp rows
    static constexpr int kRhPRowsTp = 8192;
    static bool rh_tpp_env() {
        static const bool on = [] {
            const char* v = std::getenv("MAYA_DS4_RHELPER_TP_PROMPT");
            if (v == nullptr) v = std::getenv("DS4_RHELPER_TP_PROMPT");
            return v != nullptr && std::atoi(v) != 0;
        }();
        return on;
    }
    static int rh_prow_cap() { return rh_tpp_env() ? kRhPRowsTp : kRhPRows; }
    size_t rh_off_px = 0, rh_off_pidx = 0, rh_off_pw = 0, rh_off_ptake = 0, rh_off_pout = 0, rh_off_end = 0;
    size_t rh_size() const {
        rh_layout();
        return rh_off_end;
    }
    void rh_layout() const {
        auto* self = const_cast<Impl*>(this);
        auto al = [](size_t b) { return (b + 4095) & ~(size_t) 4095; };
        size_t off = 4096 + al(sizeof(RhJob) * kRhJobs);
        off += al((size_t) g.nl * (size_t) g.n_exp);
        self->rh_off_flags = off;
        off += 4096;
        self->rh_off_res = off;
        off += al((size_t) kRing * kWin * (size_t) g.dim * 4);
        self->rh_off_reqs = off;
        off += al(sizeof(Req) * kRing);
        const size_t R = (size_t) rh_prow_cap();
        self->rh_off_px = off;
        off += al(R * (size_t) g.dim * 4);
        self->rh_off_pidx = off;
        off += al(R * kPicks * 4);
        self->rh_off_pw = off;
        off += al(R * kPicks * 4);
        self->rh_off_ptake = off;
        off += al((size_t) g.n_exp);
        self->rh_off_pout = off;
        off += al(R * (size_t) g.dim * 4);
        self->rh_off_ps = off;       // ([nl][n_exp], MAYA_DS4_RHELPER_PS: the experts the helper streams)
        off += al((size_t) g.nl * (size_t) g.n_exp);
        self->rh_off_pstake = off;   // ([nl][n_exp]: those of them a layer's job takes)
        off += al((size_t) g.nl * (size_t) g.n_exp);
        self->rh_off_end = off;
    }
    bool rh_map(bool make, std::string& err) {
#ifdef _WIN32
        (void) make;
        err = "a helper in another engine: Linux only";
        return false;
#else
        rh_bytes = rh_size();
        if (make) ::shm_unlink(rh_name.c_str());   // (a stale block of an engine that ended)
        int fd = -1;
        const double t0 = now_ms();
        while ((fd = ::shm_open(rh_name.c_str(), make ? O_CREAT | O_EXCL | O_RDWR : O_RDWR, 0600)) < 0) {
            if (make || now_ms() - t0 > 900000.0) {
                err = "a helper in another engine: shm_open " + rh_name + ": errno " + std::to_string(errno);
                return false;
            }
            ::usleep(200000);   // (the lead waits for the helper engine, which makes the block once it is loaded)
        }
        if (make && ::ftruncate(fd, (off_t) rh_bytes) != 0) {
            ::close(fd);
            err = "a helper in another engine: shared memory of " + std::to_string(rh_bytes >> 20) + " MiB";
            return false;
        }
        struct stat sb{};
        if (!make) {   // (the helper sizes it before its magic: wait for both)
            for (;;) {
                if (::fstat(fd, &sb) == 0 && (size_t) sb.st_size >= rh_bytes) break;
                if (now_ms() - t0 > 900000.0) {
                    ::close(fd);
                    err = "a helper in another engine: its block is smaller than this model's";
                    return false;
                }
                ::usleep(100000);
            }
        }
        void* v = ::mmap(nullptr, rh_bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, 0);
        ::close(fd);
        if (v == MAP_FAILED) {
            err = "a helper in another engine: mmap errno " + std::to_string(errno);
            return false;
        }
        rh_base = (uint8_t*) v;
        rh_hdr = (RhHdr*) rh_base;
        rh_jobs = (RhJob*) (rh_base + 4096);
        rh_bits = rh_base + 4096 + ((sizeof(RhJob) * kRhJobs + 4095) & ~(size_t) 4095);
        if (cudaHostRegister(rh_base, rh_bytes, cudaHostRegisterMapped | cudaHostRegisterPortable) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "a helper in another engine: registering its shared memory with the GPU";
            return false;
        }
        if (make) {
            std::memset(rh_base, 0, rh_off_reqs);
            rh_hdr->nl = (unsigned) g.nl;
            rh_hdr->n_exp = (unsigned) g.n_exp;
            rh_hdr->dim = (unsigned) g.dim;
            std::atomic_thread_fence(std::memory_order_release);
            rh_hdr->magic = kRhMagic;
        } else {
            while (*(volatile unsigned*) &rh_hdr->magic != kRhMagic) {
                if (now_ms() - t0 > 900000.0) {
                    err = "a helper in another engine: no helper";
                    return false;
                }
                ::usleep(100000);
            }
            if (rh_hdr->nl != (unsigned) g.nl || rh_hdr->n_exp != (unsigned) g.n_exp || rh_hdr->dim != (unsigned) g.dim) {
                err = "a helper in another engine: it loaded another model";
                return false;
            }
        }
        return true;
#endif
    }
    template <class P>
    P* rh_dev(size_t off) {   // (the block's device address of offset off, on the current GPU)
        void* d = nullptr;
        if (cudaHostGetDevicePointer(&d, rh_base + off, 0) != cudaSuccess) return nullptr;
        return (P*) d;
    }

    // (the lead, in place of helper_select) the helper takes every expert of a trunk layer this GPU's VRAM leaves over
    bool rh_lead_select(std::string& err) {
        // (a cold lead: this GPU's experts are placed, so the list of its first ones is whole - its end line, which
        //  the helper waits for before it places its own and makes the block this engine maps next)
        if (rh_cold)
            if (const char* f = std::getenv("DS4_RHELPER_SKIP_OUT"); f != nullptr && *f)
                if (std::FILE* out = std::fopen(f, "a")) std::fprintf(out, "-1 0\n"), std::fclose(out);
        if (!rh_map(false, err)) return false;
        helper_flags = (unsigned*) (rh_base + rh_off_flags);
        helper_res = (float*) (rh_base + rh_off_res);
        unsigned long long left = 0;
        if (rh_hot) return rh_lead_hot(err);
        if (rh_cold) {
            const double t0 = now_ms();
            while (rh_hdr->bits_ready == 0) {
                if (rh_hdr->dead != 0 || now_ms() - t0 > 600000.0) {
                    err = "a helper in another engine: no list of its experts";
                    return false;
                }
                std::this_thread::sleep_for(std::chrono::microseconds(20000));
            }
            std::atomic_thread_fence(std::memory_order_acquire);
            unsigned long long both = 0;
            for (Layer& l : L) {
                uint8_t* bits = rh_bits + (size_t) l.il * (size_t) g.n_exp;
                for (int e = 0; e < l.n_exp; ++e) {
                    if (!bits[e]) continue;
                    if (l.mtp || (l.nm != 1 && !rh_tp()) || l.slot[(size_t) e] >= 0) {   // (this GPU's own - its group's with DS4_RHELPER_TP: struck from the helper's list)
                        bits[e] = 0;
                        ++both;
                        continue;
                    }
                    if (l.helper.empty()) l.helper.assign((size_t) l.n_exp, nullptr);
                    l.helper[(size_t) e] = (uint8_t*) rh_base;
                    ++helper_n;
                    ++left;
                }
                if (!l.helper.empty()) l.helper_tab = (unsigned long long*) rh_base;
            }
            st.helper_held = helper_n;
            rh_ps_propose();
            std::atomic_thread_fence(std::memory_order_release);
            rh_hdr->lead_ready = 1;
            while (rh_hdr->helper_ready == 0) {
                if (rh_hdr->dead != 0 || now_ms() - t0 > 600000.0) {
                    err = "a helper in another engine: it did not get ready";
                    return false;
                }
                std::this_thread::sleep_for(std::chrono::microseconds(20000));
            }
            rh_ps_read();
            std::fprintf(stderr, "ds4: helper engine %s: it computes %llu experts this GPU's VRAM leaves over (its own "
                                 "VRAM's; %llu more of its are this GPU's too, kept here; DS4_RHELPER_COLD)\n",
                         rh_name.c_str(), left, both);
            return true;
        }
        for (Layer& l : L) {
            if (l.mtp || l.nm != 1) continue;
            uint8_t* bits = rh_bits + (size_t) l.il * (size_t) g.n_exp;
            for (int e = 0; e < l.n_exp; ++e) {
                if (l.slot[(size_t) e] >= 0) continue;
                if (l.helper.empty()) l.helper.assign((size_t) l.n_exp, nullptr);
                l.helper[(size_t) e] = (uint8_t*) rh_base;   // (a marker: the helper's, its blob in the other engine)
                bits[e] = 1;
                ++helper_n;
                ++left;
            }
            if (!l.helper.empty()) l.helper_tab = (unsigned long long*) rh_base;   // (a marker: the layer has its jobs)
        }
        st.helper_held = helper_n;
        std::atomic_thread_fence(std::memory_order_release);
        rh_hdr->lead_ready = 1;
        const double t0 = now_ms();
        while (rh_hdr->helper_ready == 0) {
            if (rh_hdr->dead != 0 || now_ms() - t0 > 600000.0) {
                err = "a helper in another engine: it did not get ready";
                return false;
            }
            std::this_thread::sleep_for(std::chrono::microseconds(20000));
        }
        std::fprintf(stderr, "ds4: helper engine %s: it computes %llu experts this GPU's VRAM leaves over (every "
                             "trunk layer's), in %.0f ms ready\n", rh_name.c_str(), left, now_ms() - t0);
        return true;
    }
    Req* rh_dreq = nullptr;     // (the lead: this GPU's mirror of the request a layer publishes, copied out by DMA)
    Resp* rh_dresp = nullptr;   // (... and of its answer, copied in by DMA)
    bool rh_req_out(int slot, int T, cudaStream_t s, std::string& err) {   // the body, then the rows, then seq: seq lands last
        Req* h = reqs + slot;
        const size_t x0 = offsetof(Req, x);
        CK(cudaMemcpyAsync((uint8_t*) h + 4, (const uint8_t*) rh_dreq + 4, x0 - 4, cudaMemcpyDeviceToHost, s));
        CK(cudaMemcpy2DAsync(&h->x[0][0], kMaxDim * 4, &rh_dreq->x[0][0], kMaxDim * 4, (size_t) g.dim * 4, (size_t) T,
                             cudaMemcpyDeviceToHost, s));
        CK(cudaMemcpyAsync(&h->seq, &rh_dreq->seq, 4, cudaMemcpyDeviceToHost, s));
        return true;
    }
    bool rh_resp_in(int slot, int T, cudaStream_t s, std::string& err) {   // (after the wait for its seq) the flags, the rows
        const Resp* h = resps + slot;
        CK(cudaMemcpyAsync(rh_dresp->cpu, h->cpu, sizeof(h->cpu) + sizeof(h->pmask), cudaMemcpyHostToDevice, s));
        CK(cudaMemcpy2DAsync(&rh_dresp->part[0][0], kMaxDim * 4, &h->part[0][0], kMaxDim * 4, (size_t) g.dim * 4,
                             (size_t) T, cudaMemcpyHostToDevice, s));
        return true;
    }
    // DS4_RHELPER_DIRECT (default on; 0 off): on a layer the helper takes every non-VRAM expert of, the lead's GPU
    // waits on the helper's own answered flag and copies its sums in, without the service thread's hop
    bool rh_direct = true;
    int* rh_ones = nullptr;   // (device: kWin ones - every token's part counted; a token with no helper pick has 0s)
    bool rh_direct_on(const Layer& l) const {
        // A hot helper only takes experts already resident on the lead. If the lead
        // spills other experts to RAM/SSD, its CPU/streaming lane's sums must also
        // be read from the combined service-thread response.
        return rh_direct && l.helper_tab != nullptr && (!rh_hot || l.n_vram >= l.n_exp) &&
               !helper_dead.load(std::memory_order_relaxed);
    }
    // DS4_RHELPER_LATE=1 (a hot helper's lead, verify windows): the helper's sums read in place by the experts' combine,
    // which waits for its flag on this GPU after this GPU's own experts (not before them) - the same sums, in the
    // same order; the lead's memory must reach the block at full speed (an integrated GPU's host memory)
    // (decode's routing) the helper's experts left out of this GPU's table while it answers; gone: the whole table again
    // rh_tab is this GPU's VRAM table as it was at the start with the helper's experts struck out; this GPU's experts
    // move afterwards (swaps, landings in recent slots, a prompt's borrowed room given back), so every change of
    // vram_tab[e] is made in rh_tab[e] too - but for an expert the helper computes, which stays 0 there.  (Left as the
    // start's copy, decode routed to slots that held other experts by then, or to freed memory.)
    bool rh_follows(const Layer& x, int e) const {
        return x.rh_tab != nullptr && !(e < (int) x.helper.size() && x.helper[(size_t) e] != nullptr);
    }
    unsigned long long* rh_vtab(const Layer& l) const {
        return l.rh_tab != nullptr && !helper_dead.load(std::memory_order_relaxed) ? l.rh_tab : l.vram_tab;
    }
    bool rh_late_on() const {
        static const bool on = std::getenv("DS4_RHELPER_LATE") != nullptr && std::atoi(std::getenv("DS4_RHELPER_LATE")) != 0;
        return on && rh_hot;
    }
    bool rh_help_in(int slot, unsigned sq, int T, cudaStream_t s, std::string& err) {
        wait_seq(helper_flags + kRing + slot, sq, s);
        const float* y = helper_res + (size_t) slot * kWin * (size_t) g.dim;
        CK(cudaMemcpy2DAsync(&rh_dresp->part[0][0], kMaxDim * 4, y, (size_t) g.dim * 4, (size_t) g.dim * 4, (size_t) T,
                             cudaMemcpyHostToDevice, s));
        return true;
    }
    // (the service thread: the helper gave no answer, the CPU lane computed its picks into rp) - its sums where the
    // helper's go, then its flag, so a GPU that waits on that flag goes on
    void rh_fallback_flag(const Resp& rp, int slot, unsigned seq, int T) {
        const size_t D = (size_t) g.dim;
        for (int t = 0; t < T; ++t) {
            float* y = helper_res + ((size_t) slot * kWin + (size_t) t) * D;
            if (rp.cpu[t]) std::memcpy(y, rp.part[t], D * 4);
            else std::memset(y, 0, D * 4);
        }
        std::atomic_thread_fence(std::memory_order_release);
        *(volatile unsigned*) (helper_flags + kRing + slot) = seq;
    }
    bool rh_lead_hot(std::string& err) {   // (DS4_RHELPER_HOT) the helper's VRAM experts, left to it in decode
        const double t0 = now_ms();
        while (rh_hdr->bits_ready == 0) {
            if (rh_hdr->dead != 0 || now_ms() - t0 > 600000.0) {
                err = "a helper in another engine: no list of its experts";
                return false;
            }
            std::this_thread::sleep_for(std::chrono::microseconds(20000));
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        long long took = 0;
        long long left = 0;
        for (Layer& l : L) {
            // (an expert of the helper's this GPU does not take from it - not in this GPU's VRAM, so its own lane computes
            //  it, or a layer it leaves alone - is struck from the list the helper reads back after lead_ready: left on
            //  it, both engines computed that pick and its output was added twice)
            uint8_t* const wbits = rh_bits + (size_t) l.il * (size_t) g.n_exp;
            if (l.mtp || l.nm != 1 || l.vram_tab == nullptr) {
                for (int e = 0; e < l.n_exp; ++e) left += wbits[e] != 0, wbits[e] = 0;
                continue;
            }
            for (int e = 0; e < l.n_exp; ++e)
                if (wbits[e] && l.slot[(size_t) e] < 0) wbits[e] = 0, ++left;
            const uint8_t* bits = wbits;
            std::vector<unsigned long long> tb((size_t) l.n_exp, 0ull);
            if (cudaMemcpy(tb.data(), l.vram_tab, tb.size() * 8, cudaMemcpyDeviceToHost) != cudaSuccess) {
                err = "a helper in another engine: layer " + std::to_string(l.il) + "'s VRAM table";
                return false;
            }
            int n = 0;
            for (int e = 0; e < l.n_exp; ++e) {
                if (!bits[e] || l.slot[(size_t) e] < 0) continue;
                if (l.helper.empty()) l.helper.assign((size_t) l.n_exp, nullptr);
                l.helper[(size_t) e] = (uint8_t*) rh_base;
                tb[(size_t) e] = 0ull;
                ++n;
            }
            if (n == 0) continue;
            void* p = nullptr;
            if (cudaMalloc(&p, tb.size() * 8) != cudaSuccess ||
                cudaMemcpy(p, tb.data(), tb.size() * 8, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "a helper in another engine: a decode table";
                return false;
            }
            devs[(size_t) l.dev].allocs.push_back(p);
            l.rh_tab = (unsigned long long*) p;
            l.helper_tab = (unsigned long long*) rh_base;
            helper_n += n;
            took += n;
        }
        st.helper_held = helper_n;
        if (left > 0)
            std::fprintf(stderr, "ds4: helper engine: %lld of its experts are not in this GPU's VRAM - left to this GPU's own "
                                 "lane, not to the helper\n", left);
        std::atomic_thread_fence(std::memory_order_release);
        rh_hdr->lead_ready = 1;
        while (rh_hdr->helper_ready == 0) {
            if (rh_hdr->dead != 0 || now_ms() - t0 > 600000.0) {
                err = "a helper in another engine: it did not get ready";
                return false;
            }
            std::this_thread::sleep_for(std::chrono::microseconds(20000));
        }
        std::fprintf(stderr, "ds4: helper engine %s: it computes %lld of this GPU's experts in decode (its own VRAM's; "
                             "DS4_RHELPER_HOT)\n", rh_name.c_str(), took);
        return true;
    }
    bool rh_reqs(std::string& err) {   // (the lead: the requests in the block, where the helper's takes read them)
        if ((devs.size() != 1 && !rh_tp()) || lane_par) {
            err = "a helper in another engine: a lead of one GPU (and no MAYA_DS4_LANE_PARITY; a cold lead of several "
                  "GPUs with MAYA_DS4_RHELPER_TP=1)";
            return false;
        }
        cudaSetDevice(devs[0].id);
        if (cudaMalloc((void**) &rh_dreq, sizeof(Req)) != cudaSuccess ||
            cudaMalloc((void**) &rh_dresp, sizeof(Resp)) != cudaSuccess ||
            cudaMemset(rh_dreq, 0, sizeof(Req)) != cudaSuccess || cudaMemset(rh_dresp, 0, sizeof(Resp)) != cudaSuccess) {
            err = "a helper in another engine: its request mirrors";
            return false;
        }
        {
            const int ones[kWin] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
            if (cudaMalloc((void**) &rh_ones, sizeof ones) != cudaSuccess ||
                cudaMemcpy(rh_ones, ones, sizeof ones, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "a helper in another engine: its flags";
                return false;
            }
            devs[0].allocs.push_back(rh_ones);
        }
        if (const char* v = std::getenv("DS4_RHELPER_DIRECT")) rh_direct = std::atoi(v) != 0;
        if (rh_cmp != 0) rh_direct = false;   // (DS4_RHELPER_CMP: the service thread reads every answer)
        if (rh_cold) rh_direct = false;       // (a cold lead's GPU waits for the service thread, as alone)
        if ((rh_hot && !rh_p_alloc(err)) || (rh_tpp() && !rh_tpp_alloc(err))) return false;
        devs[0].allocs.push_back(rh_dreq);
        devs[0].allocs.push_back(rh_dresp);
        reqs = (Req*) (rh_base + rh_off_reqs);
        for (size_t di = 0; di < (rh_tp() ? devs.size() : (size_t) 1); ++di) {   // (DS4_RHELPER_TP: every GPU of the lead)
            cudaSetDevice(devs[di].id);
            void* d = nullptr;
            if (cudaHostGetDevicePointer(&d, reqs, 0) != cudaSuccess || d != (void*) reqs) {
                err = "a helper in another engine: the requests' device address is not the host's on CUDA" +
                      std::to_string(devs[di].id);
                return false;
            }
        }
        cudaSetDevice(devs[0].id);
        if (rh_tp())
            std::fprintf(stderr, "ds4: helper engine: a cold lead of %zu GPUs (DS4_RHELPER_TP) - the helper's picks of "
                                 "tensor-parallel layers through the service thread, as the CPU lane's\n", devs.size());
        return true;
    }
    void rh_push(int T, const WinPlan& wp) {
        unsigned long long h = rh_hdr->head;
        for (int il = 0; il < g.nl; ++il) {
            if (L[(size_t) il].helper_tab == nullptr) continue;
            while (h - rh_hdr->tail >= kRhJobs) cpu_relax();
            RhJob& j = rh_jobs[h % kRhJobs];
            j.il = il;
            j.T = T;
            j.seq = wp.seq[il];
            j.pad = 0;   // (a decode job)
            ++h;
        }
        std::atomic_thread_fence(std::memory_order_release);
        rh_hdr->head = h;
    }
    // ---- DS4_RHELPER_PROMPT: a prompt chunk's helper experts (the lead's side) ----
    bool rh_pon = std::getenv("DS4_RHELPER_PROMPT") != nullptr && std::atoi(std::getenv("DS4_RHELPER_PROMPT")) != 0;
    std::atomic<bool> rh_pdead{false};   // (a group's members read it, each on its own thread)
    unsigned rh_pseq = 0;
    int* rh_ppos = nullptr;     // (device: row t's one "pick" is row t - pout added to acc through moe_combine)
    float* rh_pone = nullptr;   // (device: weight 1)
    double rh_pwait_ms = 0, rh_phelp_ms = 0;
    long long rh_pjobs = 0, rh_prows = 0, rh_pall = 0, rh_plate = 0;
    // DS4_RHELPER_PSHARE (0.45): the share of a chunk's routed rows the helper takes at most (its experts, busiest
    // first); DS4_RHELPER_PMIN (512): fewer rows a chunk - the lead alone
    double rh_pshare = std::getenv("DS4_RHELPER_PSHARE") ? std::atof(std::getenv("DS4_RHELPER_PSHARE")) : 0.45;
    int rh_pmin = std::getenv("DS4_RHELPER_PMIN") ? std::atoi(std::getenv("DS4_RHELPER_PMIN")) : 512;
    // ---- MAYA_DS4_RHELPER_TP_PROMPT: a cold lead's group (two GPUs), a prompt chunk's experts of the helper ----
    // They come last in the run's host_list (rh_plan) and the group's batches stop before them (rh_planned): neither GPU
    // reads one.  Each member writes its half of the chunk's rows into the block and a flag after them, member 0 pushes the
    // job, the helper computes its experts over all the rows, and each member adds its half of the sums into its own acc
    // before the group's all-reduce.  Its GPU waits for them, never the host
    std::vector<std::vector<uint8_t>> rh_ps;   // ([il][e], MAYA_DS4_RHELPER_PS: the ones the helper streams)
    std::vector<int> rh_plan_n;                // ([il]: how many of host_list's last are the helper's, this run)
    std::vector<int*> rh_tp_pos;               // (per GPU: rh_ppos and rh_pone of rh_prow_cap() rows)
    std::vector<float*> rh_tp_one;
    cudaEvent_t rh_tp_out[2] = {};             // (member m's rows written)
    std::atomic<unsigned> rh_tp_seq[2] = {};   // (each member counts the jobs: the same seq for the same layer)
    std::thread rh_tp_watch;
    std::atomic<bool> rh_tp_stop{false};
    bool rh_tpp() const { return rh_tpp_env() && rh_tp(); }
    bool rh_pmine(const Layer& l, int e) const {
        return helper_owned(l, e) || ((size_t) l.il < rh_ps.size() && rh_ps[(size_t) l.il][(size_t) e] != 0);
    }
    void rh_plan(Layer& l) {   // (plan_streams, before the run's virtual slots)
        static const bool slab = [] {   // (DS4_MOE_SLAB_AR sends the batches' sums ahead: not with the helper's to come)
            const char* v = std::getenv("DS4_MOE_SLAB_AR");
            return v != nullptr && std::atoi(v) > 0;
        }();
        if (rh_tp_pos.empty()) return;
        rh_plan_n.resize(L.size(), 0);
        int& n = rh_plan_n[(size_t) l.il];
        n = 0;
        if (slab || l.nm != 2 || l.yc_n > 0 || l.helper.empty() || l.helper_tab == nullptr || chunk_par() || chunk > kRhPRowsTp ||
            chunks[(size_t) l.dev] == nullptr || chunks[(size_t) l.dev]->flow || rh_pdead || rh_hdr->dead != 0 ||
            helper_dead.load(std::memory_order_relaxed))
            return;
        const auto it = std::stable_partition(l.host_list.begin(), l.host_list.end(), [&](int e) { return !rh_pmine(l, e); });
        n = (int) (l.host_list.end() - it);
    }
    int rh_planned(const Layer& l) const { return (size_t) l.il < rh_plan_n.size() ? rh_plan_n[(size_t) l.il] : 0; }
    bool rh_tpp_alloc(std::string& err) {   // (the lead, rh_reqs)
        const int R = rh_prow_cap();
        if (chunk > R)
            std::fprintf(stderr, "ds4: helper engine: prompt chunks of %d rows: read without it (MAYA_DS4_RHELPER_TP_PROMPT takes "
                                 "--prefill-chunk up to %d)\n", chunk, R);
        std::vector<int> p((size_t) R * kPicks, -1);
        std::vector<float> w((size_t) R * kPicks, 0.0f);
        for (int t = 0; t < R; ++t) p[(size_t) t * kPicks] = t, w[(size_t) t * kPicks] = 1.0f;
        rh_tp_pos.assign(devs.size(), nullptr);
        rh_tp_one.assign(devs.size(), nullptr);
        for (size_t di = 0; di < devs.size(); ++di) {
            cudaSetDevice(devs[di].id);
            if (cudaMalloc((void**) &rh_tp_pos[di], p.size() * 4) != cudaSuccess ||
                cudaMalloc((void**) &rh_tp_one[di], w.size() * 4) != cudaSuccess ||
                cudaMemcpy(rh_tp_pos[di], p.data(), p.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(rh_tp_one[di], w.data(), w.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "a helper in another engine: its prompt rows on CUDA" + std::to_string(devs[di].id);
                return false;
            }
            devs[di].allocs.push_back(rh_tp_pos[di]);
            devs[di].allocs.push_back(rh_tp_one[di]);
        }
        cudaSetDevice(devs[0].id);
        // (the GPUs wait for pdone with no clock of their own: a helper that stopped answering lets them go here)
        rh_tp_watch = std::thread([this] {
            unsigned at = 0;
            for (double t0 = now_ms(); !rh_tp_stop; std::this_thread::sleep_for(std::chrono::milliseconds(100))) {
                const unsigned done = rh_hdr->pdone;
                if (done != at || (int) (rh_tp_seq[0] - done) <= 0) at = done, t0 = now_ms();
                else if (now_ms() - t0 > 6.0 * kHelperWaitMs) return (void) (rh_hdr->dead = 1);
            }
        });
        return true;
    }
    // (a job of a run planned with the helper, and it ended or gave up: nobody has its experts' sums)
    bool rh_tp_lost(std::string& err) {
        if (rh_hdr->pfail == 0 && rh_hdr->dead == 0 && !rh_pdead && !helper_dead.load(std::memory_order_relaxed)) return false;
        if (!rh_pdead.exchange(true))
            std::fprintf(stderr, "ds4: helper engine: no answer to a prompt chunk - prompts on this engine's GPUs alone from now on\n");
        err = "a helper in another engine ended during a prompt - this request fails, the next ones are read without it";
        return true;
    }
    bool rh_p_early_cold(const Chunk& c, const Layer& L0, int T, int n_vs, cudaStream_t s, std::vector<char>& vt, unsigned& sq,
                         std::string& err, int mi) {
        if (rh_tp_lost(err)) return false;
        uint8_t* bd = rh_dev<uint8_t>(0);
        if (bd == nullptr) {
            err = "a helper in another engine: the block's device address for the prompt rows";
            return false;
        }
        if (rh_tp_out[mi] == nullptr) CK(cudaEventCreateWithFlags(&rh_tp_out[mi], cudaEventDisableTiming));
        const size_t D = (size_t) g.dim, r0 = (size_t) (T * mi / 2), n = (size_t) (T * (mi + 1) / 2) - r0, pk4 = (size_t) kPicks * 4;
        if (n > 0) {   // (written by kernels: a copy waits behind the batches' copies on this link)
            gather_cols((const uint8_t*) (c.x + r0 * D), D * 4, 0, D * 4, (int) n, bd + rh_off_px + r0 * D * 4, s);
            gather_cols((const uint8_t*) (c.ridx + r0 * kPicks), pk4, 0, pk4, (int) n, bd + rh_off_pidx + r0 * pk4, s);
            gather_cols((const uint8_t*) (c.rw + r0 * kPicks), pk4, 0, pk4, (int) n, bd + rh_off_pw + r0 * pk4, s);
            CK(cudaGetLastError());
        }
        sq = ++rh_tp_seq[mi];
#if defined(MAYA_USE_HIP)
        CK(hipStreamWriteValue32(s, (void*) &rh_hdr->prows[mi], sq, 0));   // (after the rows' writes)
#else
        BcPack64 bp{};
        bp.v[0] = (int) sq;
        write_bc64_kernel<<<1, 64, 0, s>>>((int*) &((RhHdr*) bd)->prows[mi], bp, 1);
        CK(cudaGetLastError());
#endif
        CK(cudaEventRecord(rh_tp_out[mi], s));
        vt.assign((size_t) n_vs + 1, 0);
        if (mi != 0) return true;
        if ((size_t) L0.il < rh_ps.size()) {   // (the streamed ones the group's VRAM has not taken since)
            uint8_t* tk = rh_base + rh_off_pstake + (size_t) L0.il * (size_t) g.n_exp;
            for (int e = 0; e < L0.n_exp; ++e) tk[e] = rh_ps[(size_t) L0.il][(size_t) e] && L0.vs_pin[e] >= L0.pv_n;
        }
        // (the block holds one job's rows: the next layer's go out only after this layer's GPUs waited for pdone)
        const unsigned long long h = rh_hdr->head;
        while (h - rh_hdr->tail >= kRhJobs) cpu_relax();
        rh_jobs[h % kRhJobs] = RhJob{L0.il, T, sq, 2};   // (2: a cold lead's prompt job)
        std::atomic_thread_fence(std::memory_order_release);
        rh_hdr->head = h + 1;
        ++rh_pjobs;
        return true;
    }
    bool rh_p_join_cold(Dev& d, Chunk& c, const Layer& L0, unsigned sq, int T, std::string& err, int mi) {
        if (rh_tp_lost(err)) return false;
        uint8_t* bd = rh_dev<uint8_t>(0);
        if (bd == nullptr) {
            err = "a helper in another engine: its prompt sums' device address";
            return false;
        }
        const size_t di = (size_t) member(L0, mi).dev;
        const int r0 = T * mi / 2, r1 = T * (mi + 1) / 2;
        CK(cudaStreamWaitEvent(d.st, rh_tp_out[mi], 0));   // (its rows out before c.x changes)
        const RhHdr* hd = (const RhHdr*) bd;
        rh_wait_kernel<<<1, 32, 0, d.st>>>(&hd->pdone, sq, &hd->dead);
        CK(cudaGetLastError());
        moe_combine(c.acc, (float*) (bd + rh_off_pout) + (size_t) r0 * g.dim, rh_tp_pos[di], rh_tp_one[di], T, 1, r0, r1, g.dim, d.st);
        return true;
    }
    // MAYA_DS4_RHELPER_PS=N (with MAYA_DS4_RHELPER_TP_PROMPT): the N most-routed experts a layer of those the group would
    // stream are the helper's in prompt chunks too - it copies them into pinned RAM once and streams them over its own link
    void rh_ps_propose() {   // (the lead, before lead_ready)
        const char* v = std::getenv("MAYA_DS4_RHELPER_PS");
        const int N = v != nullptr ? std::max(0, std::atoi(v)) : 0;
        if (N == 0 || !rh_tpp()) return;
        for (const Layer& l : L) {
            if (l.mtp || l.nm != 2 || l.helper.empty() || (size_t) (l.il + 1) * (size_t) g.n_exp > prof.size()) continue;
            const uint32_t* pr = prof.data() + (size_t) l.il * (size_t) g.n_exp;
            std::vector<int> c;
            for (int e = 0; e < l.n_exp; ++e)
                if (l.slot[(size_t) e] < 0 && !helper_owned(l, e) && l.n_cls <= 1 && (l.esplit.empty() || !l.esplit[(size_t) e]))
                    c.push_back(e);
            std::stable_sort(c.begin(), c.end(), [&](int a, int b) { return pr[a] > pr[b]; });
            for (int i = 0; i < N && i < (int) c.size(); ++i)
                rh_base[rh_off_ps + (size_t) l.il * (size_t) g.n_exp + (size_t) c[(size_t) i]] = 1;
        }
    }
    void rh_ps_read() {   // (the lead, after helper_ready) the ones it kept
        const uint8_t* sb = rh_base + rh_off_ps;
        if (!rh_tpp() || std::find(sb, sb + (size_t) g.nl * (size_t) g.n_exp, 1) == sb + (size_t) g.nl * (size_t) g.n_exp) return;
        rh_ps.assign(L.size(), std::vector<uint8_t>((size_t) g.n_exp, 0));
        for (const Layer& l : L)
            if (!l.mtp && l.il >= 0 && l.il < g.nl)
                std::copy_n(sb + (size_t) l.il * (size_t) g.n_exp, (size_t) l.n_exp, rh_ps[(size_t) l.il].begin());
    }
    bool rh_p_ok(const Layer& L0, const Chunk& c, int T) const {
        if (rh_cold) return rh_planned(L0) > 0;   // (this run's batches left them out)
        static std::atomic<bool> said{false};
        if (rh_pon && L0.il == 10 && T >= 512 && !said.exchange(true))
            std::fprintf(stderr, "ds4: helper engine: a prompt chunk (layer %d, %d rows): lead %d hot %d dead %d rows %d "
                                 "tab %d own %zu members %d acc64 %d host %zu helper_dead %d\n", L0.il, T, (int) rh_lead,
                         (int) rh_hot, (int) rh_pdead, (int) (rh_ppos != nullptr), (int) (L0.helper_tab != nullptr),
                         L0.helper.size(), L0.nm, (int) (c.acc64 != nullptr), L0.host_list.size(),
                         (int) helper_dead.load());
        return rh_lead && rh_hot && rh_pon && !rh_pdead && rh_ppos != nullptr && L0.helper_tab != nullptr &&
               !L0.helper.empty() && L0.nm == 1 && !(c.acc64 != nullptr && chunk_par()) && (c.flow || L0.host_list.empty()) &&
               T >= rh_pmin && T <= kRhPRows && !helper_dead.load(std::memory_order_relaxed);
    }
    bool rh_p_alloc(std::string& err) {   // (the lead, rh_reqs: its add's rows and weights)
        if (!rh_pon) return true;
        std::vector<int> p((size_t) kRhPRows * kPicks, -1);
        std::vector<float> w((size_t) kRhPRows * kPicks, 0.0f);
        for (int t = 0; t < kRhPRows; ++t) p[(size_t) t * kPicks] = t, w[(size_t) t * kPicks] = 1.0f;
        if (cudaMalloc((void**) &rh_ppos, p.size() * 4) != cudaSuccess ||
            cudaMalloc((void**) &rh_pone, w.size() * 4) != cudaSuccess ||
            cudaMemcpy(rh_ppos, p.data(), p.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(rh_pone, w.data(), w.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "a helper in another engine: its prompt rows";
            return false;
        }
        devs[0].allocs.push_back(rh_ppos);
        devs[0].allocs.push_back(rh_pone);
        std::fprintf(stderr, "ds4: helper engine: prompt chunks of %d-%d rows give it its experts (at most %.0f %% of "
                             "the rows; DS4_RHELPER_PROMPT)\n", rh_pmin, kRhPRows, rh_pshare * 100.0);
        return true;
    }
    // (before the routing's sync) the chunk's rows and picks into the block
    bool rh_p_out(const Chunk& c, int T, cudaStream_t s, std::string& err) {
        CK(cudaMemcpyAsync(rh_base + rh_off_px, c.x, (size_t) T * g.dim * 4, cudaMemcpyDeviceToHost, s));
        CK(cudaMemcpyAsync(rh_base + rh_off_pidx, c.ridx, (size_t) T * kPicks * 4, cudaMemcpyDeviceToHost, s));
        CK(cudaMemcpyAsync(rh_base + rh_off_pw, c.rw, (size_t) T * kPicks * 4, cudaMemcpyDeviceToHost, s));
        return true;
    }
    // (after it, the bounds b known) the helper's experts, busiest first, up to its share; vt[v] = 1: its slot v
    unsigned rh_p_push(const Layer& L0, int T, const std::vector<int>& b, std::vector<char>& vt) {
        const int ne = L0.n_exp;
        vt.assign(b.size(), 0);
        std::vector<std::pair<int, int>> own;   // (rows, expert)
        for (int e = 0; e < ne; ++e)
            if (L0.helper[(size_t) e] != nullptr && L0.vs_pin[e] < L0.pv_n) {   // (a streamed one: the lead's flow)
                const int v = L0.vs_pin[e];
                own.push_back({b[(size_t) v + 1] - b[(size_t) v], e});
            }
        std::sort(own.begin(), own.end(), [](const std::pair<int, int>& a, const std::pair<int, int>& c) {
            return a.first != c.first ? a.first > c.first : a.second < c.second;
        });
        uint8_t* take = rh_base + rh_off_ptake;
        std::memset(take, 0, (size_t) ne);
        const long long cap = (long long) (rh_pshare * (double) T * (double) L0.k_exp);
        long long rows = 0;
        for (const auto& o : own) {
            if (o.first == 0 || rows + o.first > cap) continue;
            rows += o.first;
            take[o.second] = 1;
            vt[(size_t) L0.vs_pin[o.second]] = 1;
        }
        rh_prows += rows;
        rh_pall += (long long) T * L0.k_exp;
        const unsigned sq = ++rh_pseq;
        unsigned long long h = rh_hdr->head;
        while (h - rh_hdr->tail >= kRhJobs) cpu_relax();
        RhJob& j = rh_jobs[h % kRhJobs];
        j.il = L0.il;
        j.T = T;
        j.seq = sq;
        j.pad = 1;   // (a prompt job)
        std::atomic_thread_fence(std::memory_order_release);
        rh_hdr->head = h + 1;
        ++rh_pjobs;
        return sq;
    }
    // (the lead, right after the routing's sort) the rows, picks and bounds out; the job pushed once they landed - the
    // shared expert still running here
    cudaEvent_t rh_pev = nullptr;
    bool rh_p_early(const Chunk& c, const Layer& L0, int T, int n_vs, cudaStream_t s, std::vector<char>& vt,
                    unsigned& sq, std::string& err, int mi = 0) {
        if (rh_cold) return rh_p_early_cold(c, L0, T, n_vs, s, vt, sq, err, mi);
        if (!rh_p_out(c, T, s, err)) return false;
        if (rh_pev == nullptr) CK(cudaEventCreateWithFlags(&rh_pev, cudaEventDisableTiming));
        CK(cudaEventRecord(rh_pev, s));
        CK(cudaEventSynchronize(rh_pev));
        const std::vector<int> b(c.bounds_pin, c.bounds_pin + n_vs + 1);
        sq = rh_p_push(L0, T, b, vt);
        return true;
    }
    // the lead's own experts of the chunk: the runs of slots the helper does not take
    bool rh_p_lead(Dev& d, Chunk& c, const Layer& L0, const Layer& l, const std::vector<int>& b,
                   const std::vector<char>& vt, int v0, int n, int T, std::string& err) {
        int v = v0;
        while (v < n) {
            while (v < n && vt[(size_t) v]) ++v;
            int w = v;
            while (w < n && !vt[(size_t) w]) ++w;
            if (w > v && !run_vram(d, c, L0, l, l, b.data(), v, w, T, err)) return false;
            v = w;
        }
        return true;
    }
    // its sums waited for (the host: no answer in kHelperWaitMs - the lead computes those experts itself from then on)
    bool rh_p_join(Dev& d, Chunk& c, const Layer& L0, const Layer& l, const std::vector<int>& b,
                   const std::vector<char>& vt, unsigned sq, int T, std::string& err) {
        const double t0 = now_ms();
        bool late = false;
        while ((int) (*(volatile unsigned*) &rh_hdr->pdone - sq) < 0) {
            if (!late && cudaStreamQuery(d.st) == cudaSuccess) late = true;   // (this GPU done first: the helper late)
            if (rh_hdr->dead != 0 || now_ms() - t0 > (double) kHelperWaitMs) {
                std::fprintf(stderr, "ds4: helper engine: no answer to a prompt chunk in %.0f ms - prompts on this GPU "
                                     "alone from now on\n", now_ms() - t0);
                rh_pdead = true;
                std::vector<char> rest(vt.size(), 0);
                for (size_t i = 0; i < vt.size(); ++i) rest[i] = !vt[i];
                return rh_p_lead(d, c, L0, l, b, rest, 0, L0.pv_n, T, err);
            }
            cpu_relax();
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        rh_pwait_ms += now_ms() - t0;
        rh_plate += late;
        float* y = rh_dev<float>(rh_off_pout);
        if (y == nullptr) {
            err = "a helper in another engine: its prompt sums' device address";
            return false;
        }
        moe_combine(c.acc, y, rh_ppos, rh_pone, T, 1, 0, T, g.dim, d.st);
        return true;
    }
    // ---- (the helper's side) a prompt job: its experts the lead left to it, over the chunk's rows ----
    std::vector<int> rh_pvs_h;
    int* rh_pvs = nullptr;
    bool rh_p_serve(const RhJob& j, std::string& err) {
        const int C = chunks.empty() || chunks[0] == nullptr ? 0 : chunks[0]->C;
        if (j.pad == 2) {   // (a cold lead's: its streamed experts on their way while the rows come)
            if (!rh_ps_load(j.il, err)) return false;
            const double t0 = now_ms();
            while ((int) (rh_hdr->prows[0] - j.seq) < 0 || (int) (rh_hdr->prows[1] - j.seq) < 0) {
                if (rh_hdr->quit) return true;
                if (now_ms() - t0 > 3.0 * kHelperWaitMs) {   // (the lead fails that request and reads its prompts without this GPU)
                    std::fprintf(stderr, "ds4: helper engine: a prompt job's rows never came (layer %d, %d rows, job %u, the "
                                         "members' at %u and %u) - given up\n", j.il, j.T, j.seq, rh_hdr->prows[0], rh_hdr->prows[1]);
                    rh_hdr->pfail = j.seq;
                    std::atomic_thread_fence(std::memory_order_release);
                    rh_hdr->pdone = j.seq;
                    return true;
                }
                cpu_relax();
            }
            std::atomic_thread_fence(std::memory_order_acquire);
            rh_prows_ms += now_ms() - t0;
        }
        const int step = j.pad == 2 && C > 0 ? C : j.T;   // (a cold lead's chunk may be longer than its own: in pieces)
        for (int rb = 0; rb < j.T; rb += step)
            if (!rh_p_serve_rows(j, rb, std::min(step, j.T - rb), err)) return false;
        std::atomic_thread_fence(std::memory_order_release);
        rh_hdr->pdone = j.seq;
        return true;
    }
    bool rh_p_serve_rows(const RhJob& j, int rb, int T, std::string& err) {   // (the job's rows [rb, rb + T))
        Layer& l = L[(size_t) j.il];
        Dev& d = devs[0];
        if (chunks.empty() || chunks[0] == nullptr || T > chunks[0]->C) {
            err = "DS4_RHELPER_SERVE: a prompt job of " + std::to_string(j.T) + " rows (its chunks: --prefill-chunk " +
                  std::to_string(chunks.empty() || chunks[0] == nullptr ? 0 : chunks[0]->C) + ")";
            return false;
        }
        Chunk& c = *chunks[0];
        cudaStream_t s = d.st;
        const int D = g.dim, ne = l.n_exp;
        int nv = l.pv_n + 1;
        if (rh_pvs == nullptr && cudaMalloc((void**) &rh_pvs, (size_t) ne * 4) != cudaSuccess) {
            err = "DS4_RHELPER_SERVE: its prompt slots";
            return false;
        }
        const uint8_t* take = j.pad == 2 ? rh_bits + (size_t) l.il * (size_t) g.n_exp : rh_base + rh_off_ptake;   // (2: all its own)
        rh_pvs_h.assign((size_t) ne, l.pv_n);   // (not its: the last slot, never run)
        for (int e = 0; e < ne; ++e)
            if (take[e] && l.slot[(size_t) e] >= 0 && l.slot[(size_t) e] < l.pv_n) rh_pvs_h[(size_t) e] = l.slot[(size_t) e];
        for (size_t k = 0; j.pad == 2 && k < rh_ps_job.size(); ++k) rh_pvs_h[(size_t) rh_ps_job[k]] = nv++;   // (its streamed ones after)
        const double t0 = now_ms();
        CK(cudaMemcpyAsync(rh_pvs, rh_pvs_h.data(), (size_t) ne * 4, cudaMemcpyHostToDevice, s));
        // DS4_RHELPER_PPIECE=N: the rows in pieces of N, each piece's copy in (stream ci) and its sums out (co) beside
        // the compute of the others (the same sums: a row's experts are summed in one piece in slot order)
        static const int piece = std::getenv("DS4_RHELPER_PPIECE") ? std::max(0, std::atoi(std::getenv("DS4_RHELPER_PPIECE"))) : 0;
        const int P = piece > 0 ? piece : T;
        if (rh_pci == nullptr) {
            CK(cudaStreamCreateWithFlags(&rh_pci, cudaStreamNonBlocking));
            CK(cudaStreamCreateWithFlags(&rh_pco, cudaStreamNonBlocking));
            for (auto& e : rh_pev_in) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
            for (auto& e : rh_pev_done) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        }
        const int np = (T + P - 1) / P;
        if (np > (int) rh_pev_in.size()) {
            err = "DS4_RHELPER_PPIECE: more than " + std::to_string(rh_pev_in.size()) + " pieces a chunk";
            return false;
        }
        for (int p = 0; p < np; ++p) {   // (every piece's rows in at once, in order: the link streams them)
            const size_t r0 = (size_t) p * P, n = (size_t) std::min(P, T - (int) r0);
            CK(cudaMemcpyAsync(c.x + r0 * D, rh_base + rh_off_px + (rb + r0) * D * 4, n * D * 4, cudaMemcpyHostToDevice, rh_pci));
            CK(cudaMemcpyAsync(c.ridx + r0 * kPicks, rh_base + rh_off_pidx + (rb + r0) * kPicks * 4, n * kPicks * 4,
                               cudaMemcpyHostToDevice, rh_pci));
            CK(cudaMemcpyAsync(c.rw + r0 * kPicks, rh_base + rh_off_pw + (rb + r0) * kPicks * 4, n * kPicks * 4,
                               cudaMemcpyHostToDevice, rh_pci));
            CK(cudaEventRecord(rh_pev_in[(size_t) p], rh_pci));
        }
        CK(cudaMemsetAsync(c.acc, 0, (size_t) T * D * 4, s));
        float *x0 = c.x, *a0 = c.acc, *w0 = c.rw;
        int* i0 = c.ridx;
        bool ok = true;
        for (int p = 0; p < np && ok; ++p) {
            const size_t r0 = (size_t) p * P;
            const int n = std::min(P, T - (int) r0);
            CK(cudaStreamWaitEvent(s, rh_pev_in[(size_t) p], 0));
            c.x = x0 + r0 * D, c.acc = a0 + r0 * D, c.rw = w0 + r0 * kPicks, c.ridx = i0 + r0 * kPicks;
            x3::rows_f16(c.x, D, nullptr, n, D, c.x16, s);
            moe_sort(c.ridx, n, l.k_exp, rh_pvs, nv, c.bounds, c.row_tok, c.pos, s);
            ok = cudaMemcpyAsync(c.bounds_pin, c.bounds, (size_t) (nv + 1) * 4, cudaMemcpyDeviceToHost, s) == cudaSuccess &&
                 cudaStreamSynchronize(s) == cudaSuccess;
            std::vector<int> b(c.bounds_pin, c.bounds_pin + nv + 1);
            ok = ok && run_vram(d, c, l, l, l, b.data(), 0, l.pv_n, n, err) && (j.pad != 2 || rh_ps_run(d, c, l, b, n, err)) &&
                 cudaEventRecord(rh_pev_done[(size_t) p], s) == cudaSuccess &&
                 cudaStreamWaitEvent(rh_pco, rh_pev_done[(size_t) p], 0) == cudaSuccess &&
                 cudaMemcpyAsync(rh_base + rh_off_pout + (rb + r0) * D * 4, c.acc, (size_t) n * D * 4, cudaMemcpyDeviceToHost,
                                 rh_pco) == cudaSuccess;
            c.x = x0, c.acc = a0, c.rw = w0, c.ridx = i0;
        }
        if (!ok || cudaStreamSynchronize(rh_pco) != cudaSuccess) {
            if (err.empty()) err = "DS4_RHELPER_SERVE: a prompt job's copies or kernels";
            return false;
        }
        CK(cudaStreamSynchronize(s));   // (the next rows land where these were)
        rh_pserve_ms += now_ms() - t0;
        return true;
    }
    // ---- (the helper) MAYA_DS4_RHELPER_PS: its streamed experts, from a pinned copy through VRAM slots ----
    struct RhPsSlot {
        uint8_t* dev = nullptr;
        cudaEvent_t in = nullptr, used = nullptr;   // (its expert's copy done; the kernels that read it done)
    };
    std::vector<RhPsSlot> rh_ps_slot;
    std::vector<std::vector<uint8_t*>> rh_ps_ram;   // ([il][e]: its pinned copy)
    std::vector<int> rh_ps_job;                     // (the job's: the k-th in slot k)
    cudaStream_t rh_ps_st = nullptr;
    double rh_prows_ms = 0;
    long long rh_ps_runs = 0;
    // pinned memory spread over the NUMA nodes this process may use: cudaHostAlloc takes it on the calling thread's node,
    // and tens of GB beside the lead's copies fill that one, which then swaps with RAM free on the other.  nullptr: a
    // single node, or not allowed here (cudaHostAlloc then)
    static uint8_t* rh_ps_pinned(size_t bytes) {
#if defined(__linux__)
        unsigned long mask[16] = {};
        if (syscall(SYS_get_mempolicy, nullptr, mask, 1024, 0, 4 /* MPOL_F_MEMS_ALLOWED */) != 0) return nullptr;
        int nodes = 0;
        for (unsigned long w : mask) nodes += __builtin_popcountl(w);
        if (nodes < 2) return nullptr;
        void* m = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (m == MAP_FAILED) return nullptr;
        if (syscall(SYS_mbind, m, bytes, 3 /* MPOL_INTERLEAVE */, mask, 1024, 0) == 0 &&
            cudaHostRegister(m, bytes, cudaHostRegisterPortable) == cudaSuccess)
            return (uint8_t*) m;
        (void) cudaGetLastError();
        ::munmap(m, bytes);
#else
        (void) bytes;
#endif
        return nullptr;
    }
    // (after lead_ready: the lead's RAM copies are made) the experts the lead asked for, copied once; the ones it cannot
    // stream unmarked, and all of them with too little VRAM or RAM - the lead streams them as before
    bool rh_ps_take(std::string& err) {
        uint8_t* sb = rh_base + rh_off_ps;
        const double t0 = now_ms();
        std::vector<std::pair<int, int>> todo;   // (layer, expert)
        size_t bmax = 0, most = 0, bytes = 0;
        for (const Layer& l : L) {
            if (l.mtp || l.il < 0 || l.il >= g.nl) continue;
            uint8_t* m = sb + (size_t) l.il * (size_t) g.n_exp;
            size_t c = 0;
            for (int e = 0; e < l.n_exp; ++e) {
                if (!m[e]) continue;
                m[e] = rh_hot && file_experts && l.nm == 1 && l.n_cls <= 1 && l.slot[(size_t) e] < 0 &&
                       (l.esplit.empty() || !l.esplit[(size_t) e]) && (size_t) e < l.region_file.size() &&
                       pk.maps[(size_t) l.region_file[(size_t) e]].first != nullptr;
                if (!m[e]) continue;
                todo.push_back({l.il, e});
                ++c;
            }
            most = std::max(most, c);
            bytes += c * l.blob;
            if (c > 0) bmax = std::max(bmax, l.blob);
        }
        if (todo.empty()) return true;
        const auto without = [&](const std::string& why) {
            std::fprintf(stderr, "ds4: helper engine: no streamed experts - %s (MAYA_DS4_RHELPER_PS)\n", why.c_str());
            std::memset(sb, 0, (size_t) g.nl * (size_t) g.n_exp);
            return true;
        };
        if (ram_avail() < bytes + ram_margin())
            return without("their copy takes " + std::to_string(bytes >> 20) + " MiB of RAM, " + std::to_string(ram_avail() >> 20) +
                           " MiB available with " + std::to_string(ram_margin() >> 20) + " MiB kept free");
        CK(cudaStreamCreateWithFlags(&rh_ps_st, cudaStreamNonBlocking));
        for (size_t i = 0; i < most; ++i) {
            RhPsSlot x;
            if (cudaMalloc((void**) &x.dev, bmax) != cudaSuccess) {
                (void) cudaGetLastError();
                for (RhPsSlot& y : rh_ps_slot) cudaFree(y.dev);
                rh_ps_slot.clear();
                return without(std::to_string(most * bmax >> 20) + " MiB of VRAM for their slots (its --reserve-mib)");
            }
            CK(cudaEventCreateWithFlags(&x.in, cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&x.used, cudaEventDisableTiming));
            rh_ps_slot.push_back(x);
        }
        rh_ps_ram.assign(L.size(), {});
        int spread = 0, whole = 0;   // (blocks over the nodes, blocks where the driver put them)
        for (const Layer& l : L) {   // (one block a layer)
            size_t c = 0;
            for (const auto& t : todo) c += t.first == l.il && !l.mtp;
            if (c == 0) continue;
            uint8_t* b = rh_ps_pinned(c * l.blob);
            ++(b != nullptr ? spread : whole);
            if (b == nullptr && cudaHostAlloc((void**) &b, c * l.blob, cudaHostAllocPortable) != cudaSuccess) {
                err = "DS4_RHELPER_SERVE: " + std::to_string(c * l.blob >> 20) + " MiB of pinned RAM for layer " +
                      std::to_string(l.il) + "'s streamed experts (MAYA_DS4_RHELPER_PS)";
                return false;
            }
            auto& r = rh_ps_ram[(size_t) l.il];
            r.assign((size_t) l.n_exp, nullptr);
            for (const auto& t : todo)
                if (t.first == l.il) r[(size_t) t.second] = b, b += l.blob;
        }
        // (an expert at a time, its file pages given back at once: the whole set would sit in RAM twice)
        std::atomic<size_t> nx{0};
        std::vector<std::thread> th;
        for (int k = std::max(4, (int) std::thread::hardware_concurrency() / 4); k > 0; --k)
            th.emplace_back([&] {
                for (size_t i; (i = nx.fetch_add(1)) < todo.size();) {
                    const Layer& l = L[(size_t) todo[i].first];
                    const size_t e = (size_t) todo[i].second, nb = l.region_bytes[e];
                    const os::fd_t fd = pk.fds[(size_t) l.region_file[e]];
                    uint8_t* src = file_part(l, (int) e);
                    os::advise(fd, l.region_off[e], nb, true);
                    repack(l, (int) e, src, rh_ps_ram[(size_t) l.il][e]);
#if !defined(_WIN32)
                    const uintptr_t a = ((uintptr_t) src + 4095) & ~(uintptr_t) 4095, z = ((uintptr_t) src + nb) & ~(uintptr_t) 4095;
                    if (z > a) ::madvise((void*) a, z - a, MADV_DONTNEED);   // (a mapped page stays in the cache)
#endif
                    os::advise(fd, l.region_off[e], nb, false);
                }
            });
        for (auto& x : th) x.join();
        std::fprintf(stderr, "ds4: helper engine: in prompt chunks it also streams %zu experts of the lead's, copied into %.1f GB "
                             "of pinned RAM in %.1f s (%d blocks over the NUMA nodes, %d not), through %zu VRAM slots of %.1f MB "
                             "(MAYA_DS4_RHELPER_PS)\n", todo.size(), bytes / 1e9, (now_ms() - t0) / 1000.0, spread, whole, most, bmax / 1e6);
        return true;
    }
    bool rh_ps_load(int il, std::string& err) {   // (a job taken: each of its streamed experts into a slot)
        rh_ps_job.clear();
        if (rh_ps_slot.empty() || rh_ps_ram[(size_t) il].empty()) return true;
        const uint8_t* tk = rh_base + rh_off_pstake + (size_t) il * (size_t) g.n_exp;
        const Layer& l = L[(size_t) il];
        for (int e = 0; e < l.n_exp; ++e) {
            const uint8_t* src = rh_ps_ram[(size_t) il][(size_t) e];
            if (src == nullptr || !tk[e]) continue;
            RhPsSlot& x = rh_ps_slot[rh_ps_job.size()];
            CK(cudaStreamWaitEvent(rh_ps_st, x.used, 0));
            CK(cudaMemcpyAsync(x.dev, src, l.blob, cudaMemcpyHostToDevice, rh_ps_st));
            CK(cudaEventRecord(x.in, rh_ps_st));
            rh_ps_job.push_back(e);
        }
        return true;
    }
    bool rh_ps_run(Dev& d, Chunk& c, const Layer& l, const std::vector<int>& b, int T, std::string& err) {
        for (size_t k = 0; k < rh_ps_job.size(); ++k) {
            const int v = l.pv_n + 1 + (int) k;
            if (b[(size_t) v + 1] <= b[(size_t) v]) continue;
            CK(cudaStreamWaitEvent(d.st, rh_ps_slot[k].in, 0));
            if (!run_set(d, c, l, rh_ps_slot[k].dev, v, unit(l), c.bounds, b.data(), v, v + 1, T, err)) return false;
            CK(cudaEventRecord(rh_ps_slot[k].used, d.st));
            ++rh_ps_runs;
        }
        return true;
    }
    cudaStream_t rh_pci = nullptr, rh_pco = nullptr;
    std::array<cudaEvent_t, 16> rh_pev_in{}, rh_pev_done{};
    double rh_pserve_ms = 0;
    void rh_lead_end() {
        rh_tp_stop = true;
        if (rh_tp_watch.joinable()) rh_tp_watch.join();
        if (rh_hdr == nullptr) return;
        helper_cmp_end();
        std::fprintf(stderr, "ds4: helper engine: the service thread waited %.1f ms for its answers, %lld experts "
                             "theirs, %lld of its own (CPU lane)\n", st.helper_ms, (long long) st.helper_experts,
                     (long long) st.cpu_experts);
        if (rh_pjobs > 0 && rh_cold)
            std::fprintf(stderr, "ds4: helper engine: %lld prompt jobs (MAYA_DS4_RHELPER_TP_PROMPT)\n", rh_pjobs);
        else if (rh_pjobs > 0)
            std::fprintf(stderr, "ds4: helper engine: %lld prompt jobs, it took %.1f %% of their routed rows, the lead "
                                 "waited %.1f ms for it (%lld chunks its sums came after this GPU's own)\n", rh_pjobs,
                         rh_pall > 0 ? 100.0 * (double) rh_prows / (double) rh_pall : 0.0, rh_pwait_ms, rh_plate);
        rh_hdr->quit = 1;
        if (helper_flags != nullptr) *(volatile unsigned*) (helper_flags + 2 * kRing) = 1u;
    }

    // (the helper engine, DS4_RHELPER_TIME) its GPU's time a job: after the take (the request in), after the sums
    std::vector<cudaEvent_t> rh_ev;
    size_t rh_evn = 0;
    double rh_comp_ms = 0, rh_gap_ms = 0;
    long long rh_timed = 0;
    void rh_mark(int) {
        if (rh_ev.empty() || rh_evn + 1 >= rh_ev.size()) return;   // (full: the rest of this window untimed)
        cudaEventRecord(rh_ev[rh_evn++], helper_st);
    }
    void rh_ev_sum() {   // (idle: the window's events read)
        if (rh_evn >= 2) {
            cudaStreamSynchronize(helper_st);
            for (size_t i = 0; i + 1 < rh_evn; i += 2) {
                float ms = 0;
                if (cudaEventElapsedTime(&ms, rh_ev[i], rh_ev[i + 1]) == cudaSuccess) rh_comp_ms += ms, ++rh_timed;
                if (i >= 2 && cudaEventElapsedTime(&ms, rh_ev[i - 1], rh_ev[i]) == cudaSuccess) rh_gap_ms += ms;
            }
        }
        rh_evn = 0;
    }
    // (the helper engine, after its load: every expert in its VRAM) answers one lead until it ends
    bool rhelper_serve(std::string& err) {
        if (devs.size() != 1) {
            err = "DS4_RHELPER_SERVE: one GPU";
            return false;
        }
        cudaSetDevice(devs[0].id);
        if (!rh_map(true, err)) return false;
        helper_id = devs[0].id;
        bool ok = cudaStreamCreateWithFlags(&helper_st, cudaStreamNonBlocking) == cudaSuccess &&
                  (pk.gguf ? gg::prepare(helper_st) : x3::prepare(helper_st));
        auto dev = [&](size_t b) -> void* {
            void* p = nullptr;
            if (!ok || cudaMalloc(&p, align256(b)) != cudaSuccess) {
                ok = false;
                return nullptr;
            }
            helper_allocs.push_back(p);
            return p;
        };
        const size_t D = (size_t) g.dim, FF = (size_t) g.ff, WE = (size_t) kWin * kPicks;
        helper_plan = (unsigned long long*) dev(WE * 8);
        helper_w = (float*) dev(WE * 4);
        helper_x = (float*) dev((size_t) kWin * D * 4);
        helper_h = (float*) dev((size_t) kPicks * FF * 4);
        ok = ok && cudaMemset(helper_h, 0, (size_t) kPicks * FF * 4) == cudaSuccess;
        helper_hw = (float*) dev(WE * FF * 4);
        helper_part = (float*) dev(WE * D * 4);
        helper_grp_ptr = (unsigned long long*) dev(WE * 8);
        helper_grp_start = (int*) dev((WE + 1) * 4);
        helper_grp_ent = (int*) dev(WE * 4);
        helper_n_groups = (int*) dev(4);
        // (its kernels go by the block's device addresses)
        reqs = rh_dev<Req>(rh_off_reqs);
        helper_flags = rh_dev<unsigned>(rh_off_flags);
        helper_res = rh_dev<float>(rh_off_res);
        if (!ok || reqs == nullptr || helper_flags == nullptr || helper_res == nullptr) {
            err = "DS4_RHELPER_SERVE: its scratch or the block's device addresses";
            rh_hdr->dead = 1;
            return false;
        }
        if (rh_hot) {   // (its own VRAM experts are its share: listed for the lead)
            rh_hres = (float*) (rh_base + rh_off_res);
            rh_dout = (float*) dev((size_t) kWin * D * 4);
            for (Layer& l : L) {
                if (l.mtp || l.nm != 1 || l.vram_tab == nullptr) {
                    if (l.n_vram > 0)
                        std::fprintf(stderr, "ds4: helper engine: layer %d's %d VRAM experts not the lead's (drafter %d, "
                                             "members %d)\n", l.il, l.n_vram, (int) l.mtp, l.nm);
                    continue;
                }
                std::vector<unsigned long long> tb((size_t) l.n_exp, 0ull);
                if (cudaMemcpy(tb.data(), l.vram_tab, tb.size() * 8, cudaMemcpyDeviceToHost) != cudaSuccess) ok = false;
                uint8_t* bits = rh_bits + (size_t) l.il * (size_t) g.n_exp;
                for (int e = 0; e < l.n_exp; ++e) bits[e] = tb[(size_t) e] != 0ull;
            }
            if (!ok) {
                err = "DS4_RHELPER_SERVE: its VRAM tables";
                rh_hdr->dead = 1;
                return false;
            }
            std::atomic_thread_fence(std::memory_order_release);
            rh_hdr->bits_ready = 1;
        }
        std::fprintf(stderr, "ds4: helper engine %s: %.1f MiB block, waiting for a lead\n", rh_name.c_str(),
                     rh_bytes / 1048576.0);
        while (rh_hdr->lead_ready == 0) {
            if (rh_hdr->quit) return true;
            std::this_thread::sleep_for(std::chrono::microseconds(20000));
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        long long took = 0;
        for (Layer& l : L) {   // each layer's table: its own VRAM experts the lead left to it, 0 the rest
            const uint8_t* bits = rh_bits + (size_t) l.il * (size_t) g.n_exp;
            bool any = false;
            for (int e = 0; e < l.n_exp && !any; ++e) any = bits[e] != 0;
            if (!any || l.mtp) continue;
            std::vector<unsigned long long> t((size_t) l.n_exp, 0ull);
            if (l.vram_tab == nullptr ||
                cudaMemcpy(t.data(), l.vram_tab, t.size() * 8, cudaMemcpyDeviceToHost) != cudaSuccess) {
                err = "DS4_RHELPER_SERVE: layer " + std::to_string(l.il) + "'s VRAM table";
                rh_hdr->dead = 1;
                return false;
            }
            for (int e = 0; e < l.n_exp; ++e) {
                if (!bits[e]) t[(size_t) e] = 0ull;
                else if (t[(size_t) e] == 0ull) {
                    err = "DS4_RHELPER_SERVE: layer " + std::to_string(l.il) + " expert " + std::to_string(e) +
                          " is not in this GPU's VRAM";
                    rh_hdr->dead = 1;
                    return false;
                }
                took += bits[e] != 0;
            }
            void* p = dev(t.size() * 8);
            if (!ok || cudaMemcpy(p, t.data(), t.size() * 8, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "DS4_RHELPER_SERVE: a layer's table";
                rh_hdr->dead = 1;
                return false;
            }
            l.helper_tab = (unsigned long long*) p;
        }
        if (!rh_ps_take(err)) {
            rh_hdr->dead = 1;
            return false;
        }
        // The remote engine doesn't enter the normal serve loop. Publish its expert pool before the lead
        // can announce READY, so the Monitor has the allocation in bytes, separate from the CUDA context.
        char pci[32] = {};
        size_t fr = 0, tot = 0;
        if (cudaDeviceGetPCIBusId(pci, sizeof pci, helper_id) == cudaSuccess && mem_info(&fr, &tot) == cudaSuccess) {
            std::printf("VRAM dev=%d pci=%s total=%zu free=%zu helper=%zu\n", helper_id, pci, tot, fr, devs[0].experts);
            std::fflush(stdout);
        } else {
            (void) cudaGetLastError();
        }
        std::atomic_thread_fence(std::memory_order_release);
        rh_hdr->helper_ready = 1;
        std::fprintf(stderr, "ds4: helper engine: %lld experts for the lead\n", took);
        if (std::getenv("DS4_RHELPER_TIME") != nullptr) {
            rh_ev.resize(1024);
            for (auto& e : rh_ev) cudaEventCreate(&e);
        }
        unsigned long long t = rh_hdr->tail;
        double idle0 = now_ms();
        long long jobs = 0, pjobs = 0;
        while (!rh_hdr->quit) {
            const unsigned long long h = rh_hdr->head;
            if (t == h) {
                if (now_ms() - idle0 > 2.0) {
                    if (rh_evn > 0) rh_ev_sum();
                    std::this_thread::sleep_for(std::chrono::microseconds(20));
                } else cpu_relax();
                continue;
            }
            std::atomic_thread_fence(std::memory_order_acquire);
            for (; t < h; ++t) {
                const RhJob j = rh_jobs[t % kRhJobs];
                if (j.il < 0 || j.il >= g.nl || L[(size_t) j.il].helper_tab == nullptr) continue;
                if (j.pad == 1 || j.pad == 2) {   // (a prompt chunk's experts: answered before the next job)
                    if (!rh_p_serve(j, err)) {
                        rh_hdr->dead = 1;
                        return false;
                    }
                    ++pjobs;
                    continue;
                }
                helper_enqueue(L[(size_t) j.il], (int) (j.seq % kRing), j.seq, j.T);
                ++jobs;
            }
            rh_hdr->tail = t;
            idle0 = now_ms();
            if (helper_dead.load()) {
                rh_hdr->dead = 1;
                err = "DS4_RHELPER_SERVE: a launch failed";
                return false;
            }
        }
        std::fprintf(stderr, "ds4: helper engine: the lead ended after %lld jobs (%lld prompt chunks', %.1f ms a chunk)\n", jobs, pjobs,
                     pjobs > 0 ? rh_pserve_ms / (double) pjobs : 0.0);
        if (rh_prows_ms > 0)
            std::fprintf(stderr, "ds4: helper engine: %.1f ms a chunk waiting for its rows; %lld streamed experts computed\n",
                         rh_prows_ms / (double) std::max(1ll, pjobs), rh_ps_runs);
        if (rh_timed > 0)
            std::fprintf(stderr, "ds4: helper engine: a job %.3f ms on its GPU (the sums), %.3f ms between jobs (the next "
                                 "request's wait and take), %lld timed\n", rh_comp_ms / rh_timed, rh_gap_ms / rh_timed,
                         rh_timed);
        cudaStreamSynchronize(helper_st);
#ifndef _WIN32
        ::shm_unlink(rh_name.c_str());
#endif
        return true;
    }
