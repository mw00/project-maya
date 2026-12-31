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
        volatile unsigned lead_ready, helper_ready, quit, dead, bits_ready, pdone, pad_[2];   // (pdone: a prompt job's seq)
        volatile unsigned long long head, tail;   // jobs written by the lead / taken by the helper
    };
    struct RhJob {
        int il, T;
        unsigned seq, pad;
    };
    static constexpr unsigned kRhMagic = 0x4d524831u;   // "MRH1"
    static constexpr size_t kRhJobs = 4096;
    bool rh_lead = false, rh_serve = false;
#if defined(MAYA_USE_SYCL)
    // (the Intel build: the compatibility layer cannot register the block for the device, and no kernel of a lead reads
    //  it - the request and its answer always take the mirrors, a cold lead's too, each card of a layer split its own;
    //  a prompt chunk's sums come in by a copy, as maya's hot helper's do)
    static constexpr bool rh_staged = true;
#else
    static constexpr bool rh_staged = false;
#endif
    // DS4_RHELPER_COLD=1 (the lead, with a helper that lists its VRAM experts - DS4_RHELPER_HOT=1 there): a lead whose
    // VRAM does not hold every expert leaves the helper the experts of the helper's VRAM that are NOT in its own - picks
    // its CPU lane would compute.  The lead runs as alone (its requests in the block, its GPU waits for the service
    // thread's answer), the service thread sends the helper's picks out and adds its sums to the CPU lane's part.
    bool rh_cold = std::getenv("DS4_RHELPER_COLD") != nullptr && std::atoi(std::getenv("DS4_RHELPER_COLD")) != 0;
    bool rh_mir() const { return rh_lead && (!rh_cold || rh_staged); }   // (the request's mirror and the answers by DMA: not a cold lead's, where the link is not staged)
    // DS4_RHELPER_TP=1 (MAYA_DS4_RHELPER_TP; a cold lead only): the helper also takes the experts of tensor-parallel
    // layers that the group's VRAM leaves over.  A cold lead's helper picks go through the service thread into the CPU
    // lane's answer (helper_answer), which a group already adds once, as for any CPU-lane pick - nothing on the GPUs
    // waits on the block, so a lead of several GPUs only needs the requests' block mapped on each of them (portable;
    //  where the link is staged it needs no mapping: no kernel of a lead reads the block there, as rh_staged's note says)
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
    bool rh_registered = false;
    bool rh_shm_created = false;
    RhHdr* rh_hdr = nullptr;
    RhJob* rh_jobs = nullptr;
    uint8_t* rh_bits = nullptr;   // [nl][n_exp]: 1 the helper's
    size_t rh_off_flags = 0, rh_off_res = 0, rh_off_reqs = 0;
    std::string rh_name;

    // DS4_RHELPER_PROMPT=1 (the hot helper, both engines): a prompt chunk's experts of the helper's VRAM go to it too -
    // the chunk's rows and picks out, its sums of the experts the lead leaves to it back, added before the layer's end
    static constexpr int kRhPRows = 4096;   // (a chunk of more rows: the lead alone)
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
        const size_t R = (size_t) kRhPRows;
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
        self->rh_off_end = off;
    }
    void rh_unmap(bool unlink_shm) {
        const bool do_unlink = unlink_shm && rh_shm_created;
        rh_unmap_shm(rh_base, rh_bytes, rh_registered, rh_name, do_unlink,
                     [](void* ptr) { (void) cudaHostUnregister(ptr); (void) cudaGetLastError(); });
        rh_hdr = nullptr;
        rh_jobs = nullptr;
        rh_bits = nullptr;
        if (do_unlink) rh_shm_created = false;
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
        if (make) rh_shm_created = true;
        if (make && ::ftruncate(fd, (off_t) rh_bytes) != 0) {
            ::close(fd);
            err = "a helper in another engine: shared memory of " + std::to_string(rh_bytes >> 20) + " MiB";
            rh_unmap(make);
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
            rh_unmap(make);
            return false;
        }
        rh_base = (uint8_t*) v;
        rh_hdr = (RhHdr*) rh_base;
        rh_jobs = (RhJob*) (rh_base + 4096);
        rh_bits = rh_base + 4096 + ((sizeof(RhJob) * kRhJobs + 4095) & ~(size_t) 4095);
        const cudaError_t ce = cudaHostRegister(rh_base, rh_bytes, cudaHostRegisterMapped | cudaHostRegisterPortable);
        if (ce != cudaSuccess) {
            (void) cudaGetLastError();
            if (make || !rh_staged) {   // (the helper's kernels read the block through this mapping; a staged lead's never do)
                err = rh_register_error_msg(cudaGetErrorString(ce));
                rh_unmap(make);
                return false;
            }
        }
        rh_registered = true;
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
                    rh_unmap(false);
                    return false;
                }
                ::usleep(100000);
            }
            if (rh_hdr->nl != (unsigned) g.nl || rh_hdr->n_exp != (unsigned) g.n_exp || rh_hdr->dim != (unsigned) g.dim) {
                err = "a helper in another engine: it loaded another model";
                rh_unmap(false);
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
            std::atomic_thread_fence(std::memory_order_release);
            rh_hdr->lead_ready = 1;
            while (rh_hdr->helper_ready == 0) {
                if (rh_hdr->dead != 0 || now_ms() - t0 > 600000.0) {
                    err = "a helper in another engine: it did not get ready";
                    return false;
                }
                std::this_thread::sleep_for(std::chrono::microseconds(20000));
            }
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
    // (the lead: a card's mirror of the request a layer publishes, copied out by DMA - and of its answer, copied in;
    //  the cards of a layer split have one each, the one whose stream the layer runs on)
    std::vector<Req*> rh_dreq;
    std::vector<Resp*> rh_dresp;
    size_t rh_di(cudaStream_t s) const {
        for (size_t di = 0; di < devs.size(); ++di)
            if (devs[di].st == s) return di;
        return 0;
    }
    bool rh_req_out(int slot, int T, cudaStream_t s, std::string& err) {   // the body, then the rows, then seq: seq lands last
        Req* h = reqs + slot;
        Req* rq = rh_dreq[rh_di(s)];
        const size_t x0 = offsetof(Req, x);
        CK(cudaMemcpyAsync((uint8_t*) h + 4, (const uint8_t*) rq + 4, x0 - 4, cudaMemcpyDeviceToHost, s));
        if constexpr (rh_staged) {   // (row by row: the Intel build's copies, a card's stream each)
            for (int t = 0; t < T; ++t)
                CK(cudaMemcpyAsync(&h->x[t][0], &rq->x[t][0], (size_t) g.dim * 4, cudaMemcpyDeviceToHost, s));
        } else {
            CK(cudaMemcpy2DAsync(&h->x[0][0], kMaxDim * 4, &rq->x[0][0], kMaxDim * 4, (size_t) g.dim * 4, (size_t) T,
                                 cudaMemcpyDeviceToHost, s));
        }
        CK(cudaMemcpyAsync(&h->seq, &rq->seq, 4, cudaMemcpyDeviceToHost, s));
        return true;
    }
    bool rh_resp_in(int slot, int T, cudaStream_t s, std::string& err) {   // (after the wait for its seq) the flags, the rows
        const Resp* h = resps + slot;
        Resp* rp = rh_dresp[rh_di(s)];
        CK(cudaMemcpyAsync(rp->cpu, h->cpu, sizeof(h->cpu) + sizeof(h->pmask), cudaMemcpyHostToDevice, s));
        if constexpr (rh_staged) {
            for (int t = 0; t < T; ++t)
                CK(cudaMemcpyAsync(&rp->part[t][0], &h->part[t][0], (size_t) g.dim * 4, cudaMemcpyHostToDevice, s));
        } else {
            CK(cudaMemcpy2DAsync(&rp->part[0][0], kMaxDim * 4, &h->part[0][0], kMaxDim * 4, (size_t) g.dim * 4,
                                 (size_t) T, cudaMemcpyHostToDevice, s));
        }
        return true;
    }
    // DS4_RHELPER_DIRECT (default on; 0 off): on a layer the helper takes every non-VRAM expert of, the lead's GPU
    // waits on the helper's own answered flag and copies its sums in, without the service thread's hop (never where
    // the link is staged: that flag is the block's, which no kernel of a staged lead reads)
    bool rh_direct = !rh_staged;
    std::vector<int*> rh_ones;   // (device: kWin ones - every token's part counted; a token with no helper pick has 0s)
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
        float* py = &rh_dresp[rh_di(s)]->part[0][0];
        if constexpr (rh_staged) {
            for (int t = 0; t < T; ++t)
                CK(cudaMemcpyAsync(py + (size_t) t * kMaxDim, y + (size_t) t * g.dim, (size_t) g.dim * 4,
                                   cudaMemcpyHostToDevice, s));
        } else {
            CK(cudaMemcpy2DAsync(py, kMaxDim * 4, y, (size_t) g.dim * 4, (size_t) g.dim * 4, (size_t) T,
                                 cudaMemcpyHostToDevice, s));
        }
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
        if (lane_par || (devs.size() != 1 && !rh_tp() && !(rh_staged && rh_cold))) {
            err = "a helper in another engine: a lead of one GPU (and no MAYA_DS4_LANE_PARITY) - of more only a cold lead "
                  "(DS4_RHELPER_COLD=1): with MAYA_DS4_RHELPER_TP=1, or where the link is staged (the Intel build)";
            return false;
        }
        rh_dreq.resize(devs.size(), nullptr);
        rh_dresp.resize(devs.size(), nullptr);
        rh_ones.resize(devs.size(), nullptr);
        const int ones[kWin] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
        for (size_t di = 0; di < devs.size(); ++di) {   // (each card its mirrors, on that card)
            cudaSetDevice(devs[di].id);
            if (cudaMalloc((void**) &rh_dreq[di], sizeof(Req)) != cudaSuccess ||
                cudaMalloc((void**) &rh_dresp[di], sizeof(Resp)) != cudaSuccess ||
                cudaMemset(rh_dreq[di], 0, sizeof(Req)) != cudaSuccess ||
                cudaMemset(rh_dresp[di], 0, sizeof(Resp)) != cudaSuccess) {
                err = "a helper in another engine: its request mirrors";
                return false;
            }
            devs[di].allocs.push_back(rh_dreq[di]);
            devs[di].allocs.push_back(rh_dresp[di]);
            if (cudaMalloc((void**) &rh_ones[di], sizeof ones) != cudaSuccess ||
                cudaMemcpy(rh_ones[di], ones, sizeof ones, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "a helper in another engine: its flags";
                return false;
            }
            devs[di].allocs.push_back(rh_ones[di]);
        }
        if (const char* v = std::getenv("DS4_RHELPER_DIRECT")) rh_direct = !rh_staged && std::atoi(v) != 0;
        if (rh_cmp != 0) rh_direct = false;   // (DS4_RHELPER_CMP: the service thread reads every answer)
        if (rh_cold) rh_direct = false;       // (a cold lead's GPU waits for the service thread, as alone)
        if ((rh_hot || rh_staged) && !rh_p_alloc(err)) return false;
        reqs = (Req*) (rh_base + rh_off_reqs);
        for (size_t di = 0; !rh_staged && di < (rh_tp() ? devs.size() : (size_t) 1); ++di) {   // (DS4_RHELPER_TP: every GPU of the lead; none where the link is staged: the block is mapped on no GPU)
            cudaSetDevice(devs[di].id);
            void* d = nullptr;
            if (cudaHostGetDevicePointer(&d, reqs, 0) != cudaSuccess || d != (void*) reqs) {
                err = "a helper in another engine: the requests' device address is not the host's on CUDA" +
                      std::to_string(devs[di].id);
                return false;
            }
        }
        if (!rh_staged) cudaSetDevice(devs[0].id);   // (back to the first GPU after the check on every one; where the link is staged none ran, and the device stays as the mirrors' loop left it)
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
    bool rh_pdead = false;
    unsigned rh_pseq = 0;
    std::vector<int*> rh_ppos;     // (device, a card each: row t's one "pick" is row t - pout added to acc through moe_combine)
    std::vector<float*> rh_pone;   // (device, a card each: weight 1)
    std::vector<float*> rh_dpin;   // (device, a card each: the helper's sums of a prompt chunk, copied in by DMA)
    double rh_pwait_ms = 0, rh_phelp_ms = 0;
    long long rh_pjobs = 0, rh_prows = 0, rh_pall = 0, rh_plate = 0;
    // DS4_RHELPER_PSHARE (0.45): the share of a chunk's routed rows the helper takes at most (its experts, busiest
    // first; where the link is staged and the lead is cold: all of them, 1.0); DS4_RHELPER_PMIN (512): fewer rows a
    // chunk - the lead alone (a cold lead holds none of the helper's experts: there every chunk is the helper's)
    double rh_pshare = std::getenv("DS4_RHELPER_PSHARE")
                           ? std::atof(std::getenv("DS4_RHELPER_PSHARE"))
                           : (rh_staged && rh_cold ? 1.0 : 0.45);
    int rh_pmin = std::getenv("DS4_RHELPER_PMIN") ? std::atoi(std::getenv("DS4_RHELPER_PMIN")) : 512;
    bool rh_p_ok(const Layer& L0, const Chunk& c, int T) const {
        static std::atomic<bool> said{false};
        if (rh_pon && L0.il == 10 && T >= 512 && !said.exchange(true))
            std::fprintf(stderr, "ds4: helper engine: a prompt chunk (layer %d, %d rows): lead %d hot %d dead %d rows %d "
                                 "tab %d own %zu members %d acc64 %d host %zu helper_dead %d\n", L0.il, T, (int) rh_lead,
                         (int) rh_hot, (int) rh_pdead, (int) !rh_ppos.empty(), (int) (L0.helper_tab != nullptr),
                         L0.helper.size(), L0.nm, (int) (c.acc64 != nullptr), L0.host_list.size(),
                         (int) helper_dead.load());
        return rh_lead && (rh_hot || rh_staged) && rh_pon && !rh_pdead && rh_ppos.size() == devs.size() &&
               L0.helper_tab != nullptr &&
               !L0.helper.empty() && L0.nm == 1 && !(c.acc64 != nullptr && chunk_par()) && (c.flow || L0.host_list.empty()) &&
               T >= (rh_cold ? 1 : rh_pmin) && T <= kRhPRows && !helper_dead.load(std::memory_order_relaxed);
    }
    bool rh_p_alloc(std::string& err) {   // (the lead, rh_reqs: its add's rows and weights)
        if (!rh_pon) return true;
        std::vector<int> p((size_t) kRhPRows * kPicks, -1);
        std::vector<float> w((size_t) kRhPRows * kPicks, 0.0f);
        for (int t = 0; t < kRhPRows; ++t) p[(size_t) t * kPicks] = t, w[(size_t) t * kPicks] = 1.0f;
        rh_ppos.resize(devs.size(), nullptr);
        rh_pone.resize(devs.size(), nullptr);
        rh_dpin.resize(devs.size(), nullptr);
        for (size_t di = 0; di < devs.size(); ++di) {   // (each card its rows and weights; a staged link's card its sums)
            cudaSetDevice(devs[di].id);
            if (cudaMalloc((void**) &rh_ppos[di], p.size() * 4) != cudaSuccess ||
                cudaMalloc((void**) &rh_pone[di], w.size() * 4) != cudaSuccess ||
                cudaMemcpy(rh_ppos[di], p.data(), p.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(rh_pone[di], w.data(), w.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
                (rh_staged &&
                 cudaMalloc((void**) &rh_dpin[di], (size_t) kRhPRows * (size_t) g.dim * 4) != cudaSuccess)) {
                err = "a helper in another engine: its prompt rows";
                return false;
            }
            devs[di].allocs.push_back(rh_ppos[di]);
            devs[di].allocs.push_back(rh_pone[di]);
            if (rh_staged) devs[di].allocs.push_back(rh_dpin[di]);
        }
        std::fprintf(stderr, "ds4: helper engine: prompt chunks of %d-%d rows give it its experts (at most %.0f %% of "
                             "the rows; DS4_RHELPER_PROMPT)\n", rh_cold ? 1 : rh_pmin, kRhPRows, rh_pshare * 100.0);
        return true;
    }
    // (before the routing's sync) the chunk's rows and picks into the block
    bool rh_p_out(const Chunk& c, int T, cudaStream_t s, std::string& err) {
        CK(cudaMemcpyAsync(rh_base + rh_off_px, c.x, (size_t) T * g.dim * 4, cudaMemcpyDeviceToHost, s));
        CK(cudaMemcpyAsync(rh_base + rh_off_pidx, c.ridx, (size_t) T * kPicks * 4, cudaMemcpyDeviceToHost, s));
        CK(cudaMemcpyAsync(rh_base + rh_off_pw, c.rw, (size_t) T * kPicks * 4, cudaMemcpyDeviceToHost, s));
        return true;
    }
    // (a cold lead whose link is staged: its chunk gives the helper its experts as a hot lead's chunk does - the chunk's
    //  bounds hold no streamed expert's slot, so each of the helper's experts takes all of its own rows)
    bool rh_p_chunk(const Layer& L0, const Chunk& c, int T) const {
        return rh_staged && rh_lead && rh_cold && rh_pon && rh_ppos.size() == devs.size() &&
               L0.helper_tab != nullptr && !L0.helper.empty() && L0.nm == 1 && !(c.acc64 != nullptr && chunk_par()) &&
               T >= (rh_cold ? 1 : rh_pmin) && T <= kRhPRows && !helper_dead.load(std::memory_order_relaxed);
    }
    // (the chunk's rows of expert e are the helper's: the lead leaves that expert out)
    bool rh_p_hold(const Layer& L0, const Chunk& c, int e) const {
        return c.rh_hold && L0.helper[(size_t) e] != nullptr;
    }
    // (after it, the bounds b known) the helper's experts, busiest first, up to its share; vt[v] = 1: its slot v
    unsigned rh_p_push(const Layer& L0, int T, const std::vector<int>& b, std::vector<char>& vt, bool post = true) {
        const int ne = L0.n_exp;
        vt.assign(b.size(), 0);
        std::vector<std::pair<int, int>> own;   // (rows, expert)
        for (int e = 0; e < ne; ++e) {
            if (L0.helper[(size_t) e] == nullptr) continue;
            const int v = L0.vs_pin[e];
            // (a hot lead's helper takes a streamed one: the lead's flow; a cold lead's chunk holds no streamed slot -
            //  each of the helper's experts a slot of its own, numbered past the layer's)
            if (rh_cold ? v >= L0.pv_n && v + 2 <= (int) b.size() : v < L0.pv_n)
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
        if (post) rh_hdr->head = h + 1;
        else rh_phead = h, rh_punpost = true;   // (rh_p_post: once the rows have landed)
        ++rh_pjobs;
        return sq;
    }
    // (the lead, right after the routing's sort) the rows, picks and bounds out; the job pushed once they landed - the
    // shared expert still running here
    // (a layer split: the cards' device threads hand their chunks to the one block - one thread at a time holds it,
    //  from its rows out to its sums in)
    static std::mutex& rh_pmu() {
        static std::mutex m;
        return m;
    }
    inline static thread_local bool rh_pheld = false;   // (this thread's prompt job holds the block)
    struct RhPRelease {   // (the block let go: by rh_p_join once the sums are in, by a thread that stops in between)
        bool held;
        ~RhPRelease() {
            if (held) rh_pmu().unlock();
        }
    };
    // (a layer that stops between rh_p_early and rh_p_join lets the block go: ds4_model.cu's layer_chunk)
    static void rh_p_unhold() {
        if (rh_pheld) {
            rh_pheld = false;
            rh_pmu().unlock();
        }
    }
    // (ds4_model.cu's layer_chunk: a layer that ends between rh_p_early and rh_p_join by any way out lets the block go)
    struct RhPHeld {
        ~RhPHeld() { rh_p_unhold(); }
    };
    inline static thread_local cudaEvent_t rh_pev = nullptr;   // (a layer split: each device thread's)
    bool rh_p_early(const Chunk& c, const Layer& L0, int T, int n_vs, cudaStream_t s, std::vector<char>& vt,
                    unsigned& sq, std::string& err) {
        RhPRelease rel{true};
        rh_pmu().lock();
        if (!rh_p_out(c, T, s, err)) return false;
        if (rh_pev == nullptr) CK(cudaEventCreateWithFlags(&rh_pev, cudaEventDisableTiming));
        CK(cudaEventRecord(rh_pev, s));
        CK(cudaEventSynchronize(rh_pev));
        const std::vector<int> b(c.bounds_pin, c.bounds_pin + n_vs + 1);
        sq = rh_p_push(L0, T, b, vt);
        rel.held = false;
        rh_pheld = true;
        return true;
    }
    // (DS4_RHELPER_OVERLAP: on unless 0.  rh_p_early puts a chunk's rows, picks and weights on the lead's own stream
    // and the host waits for them before the shared expert is queued, so the card stood idle while they crossed - on
    // the card the display is drawn on (a 2.4 GB/s link) most of a second an 8K prompt.  Now they leave
    // on the rows' stream as soon as the routing wrote them, the shared expert and the lead's own experts are queued
    // meanwhile, and the job is posted the moment they have landed - asked wherever the host pumps the experts
    // (rh_p_poll), waited for where the sums are joined (rh_p_post))
    inline static thread_local cudaEvent_t rh_pev_go = nullptr;   // (the routing's point on the lead's stream)
    inline static thread_local unsigned long long rh_phead = 0;   // (the job written for the helper engine, not posted)
    inline static thread_local bool rh_punpost = false;
    bool rh_p_overlap() {
        static const bool on = tri_of(ds4_env("DS4_RHELPER_OVERLAP")) != 0;
        return on;
    }
    // the rows, picks and weights out on the rows' stream without a wait
    bool rh_p_out_early(const Chunk& c, int T, cudaStream_t s, cudaStream_t s2, std::string& err) {
        if (rh_pev == nullptr) CK(cudaEventCreateWithFlags(&rh_pev, cudaEventDisableTiming));
        if (rh_pev_go == nullptr) CK(cudaEventCreateWithFlags(&rh_pev_go, cudaEventDisableTiming));
        CK(cudaEventRecord(rh_pev_go, s));
        if (s2 != s) CK(cudaStreamWaitEvent(s2, rh_pev_go, 0));
        CK(cudaMemcpyAsync(rh_base + rh_off_px, c.x, (size_t) T * g.dim * 4, cudaMemcpyDeviceToHost, s2));
        CK(cudaMemcpyAsync(rh_base + rh_off_pidx, c.ridx, (size_t) T * kPicks * 4, cudaMemcpyDeviceToHost, s2));
        CK(cudaMemcpyAsync(rh_base + rh_off_pw, c.rw, (size_t) T * kPicks * 4, cudaMemcpyDeviceToHost, s2));
        CK(cudaEventRecord(rh_pev, s2));
        return true;
    }
    // rh_p_early's hold on the block, from the rows out to the sums in
    bool rh_p_hold_early(const Chunk& c, int T, cudaStream_t s, cudaStream_t s2, std::string& err) {
        RhPRelease rel{true};
        rh_pmu().lock();
        if (!rh_p_out_early(c, T, s, s2, err)) return false;
        rel.held = false;
        rh_pheld = true;
        return true;
    }
    // (the job posted once the rows have landed: asked - an error is rh_p_post's to say - or waited for)
    void rh_p_poll() {
        if (rh_punpost && cudaEventQuery(rh_pev) == cudaSuccess) {
            std::atomic_thread_fence(std::memory_order_release);
            rh_hdr->head = rh_phead + 1;
            rh_punpost = false;
        }
    }
    bool rh_p_post(std::string& err) {
        if (!rh_punpost) return true;
        CK(cudaEventSynchronize(rh_pev));
        std::atomic_thread_fence(std::memory_order_release);
        rh_hdr->head = rh_phead + 1;
        rh_punpost = false;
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
        if (!rh_p_post(err)) return false;   // (the overlap form: the job is the helper's before its answer is waited for)
        const double t0 = now_ms();
        bool late = false;
        while ((int) (*(volatile unsigned*) &rh_hdr->pdone - sq) < 0) {
            if (!late && cudaStreamQuery(d.st) == cudaSuccess) late = true;   // (this GPU done first: the helper late)
            if (rh_hdr->dead != 0 || now_ms() - t0 > (double) kHelperWaitMs) {
                std::fprintf(stderr, "ds4: helper engine: no answer to a prompt chunk in %.0f ms - prompts on this GPU "
                                     "alone from now on\n", now_ms() - t0);
                if (rh_cold) {   // (its experts were left out of the stream: the lead cannot stand in)
                    err = "a helper in another engine: it stopped answering during a prompt chunk";
                    return false;
                }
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
        RhPRelease rel{rh_pheld};
        rh_pheld = false;
        const size_t pdi = rh_di(d.st);
        float* y = nullptr;
        if constexpr (rh_staged) {   // (the block's sums in to this card's mirror by DMA; the block free once they are)
            y = rh_dpin[pdi];
            CK(cudaMemcpyAsync(y, rh_base + rh_off_pout, (size_t) T * g.dim * 4, cudaMemcpyHostToDevice, d.st));
            if (rh_pev == nullptr) CK(cudaEventCreateWithFlags(&rh_pev, cudaEventDisableTiming));
            CK(cudaEventRecord(rh_pev, d.st));
            CK(cudaEventSynchronize(rh_pev));
        } else {
            y = rh_dev<float>(rh_off_pout);
            if (y == nullptr) {
                err = "a helper in another engine: its prompt sums' device address";
                return false;
            }
        }
        moe_combine(c.acc, y, rh_ppos[pdi], rh_pone[pdi], T, 1, 0, T, g.dim, d.st);
        return true;
    }
    // ---- (the helper's side) a prompt job: its experts the lead left to it, over the chunk's rows ----
    std::vector<int> rh_pvs_h;
    int* rh_pvs = nullptr;
    bool rh_p_serve(const RhJob& j, std::string& err) {
        Layer& l = L[(size_t) j.il];
        const size_t ld = (size_t) l.dev;   // (a layer split: its layer's GPU and that GPU's chunk)
        if (ld >= devs.size() || ld >= chunks.size() || chunks[ld] == nullptr || j.T > chunks[ld]->C) {
            err = "DS4_RHELPER_SERVE: a prompt job of " + std::to_string(j.T) + " rows (its chunks: --prefill-chunk " +
                  std::to_string(ld >= chunks.size() || chunks[ld] == nullptr ? 0 : chunks[ld]->C) + ")";
            return false;
        }
        Dev& d = devs[ld];
        Chunk& c = *chunks[ld];
        cudaStream_t s = d.st;
        const int T = j.T, D = g.dim, ne = l.n_exp, nv = l.pv_n + 1;
        if (rh_pvs == nullptr && cudaMalloc((void**) &rh_pvs, (size_t) ne * 4) != cudaSuccess) {
            err = "DS4_RHELPER_SERVE: its prompt slots";
            return false;
        }
        const uint8_t* take = rh_base + rh_off_ptake;
        rh_pvs_h.assign((size_t) ne, l.pv_n);   // (not its: the last slot, never run)
        for (int e = 0; e < ne; ++e)
            if (take[e] && l.slot[(size_t) e] >= 0 && l.slot[(size_t) e] < l.pv_n) rh_pvs_h[(size_t) e] = l.slot[(size_t) e];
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
            CK(cudaMemcpyAsync(c.x + r0 * D, rh_base + rh_off_px + r0 * D * 4, n * D * 4, cudaMemcpyHostToDevice, rh_pci));
            CK(cudaMemcpyAsync(c.ridx + r0 * kPicks, rh_base + rh_off_pidx + r0 * kPicks * 4, n * kPicks * 4,
                               cudaMemcpyHostToDevice, rh_pci));
            CK(cudaMemcpyAsync(c.rw + r0 * kPicks, rh_base + rh_off_pw + r0 * kPicks * 4, n * kPicks * 4,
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
            ok = ok && run_vram(d, c, l, l, l, b.data(), 0, l.pv_n, n, err) &&
                 cudaEventRecord(rh_pev_done[(size_t) p], s) == cudaSuccess &&
                 cudaStreamWaitEvent(rh_pco, rh_pev_done[(size_t) p], 0) == cudaSuccess &&
                 cudaMemcpyAsync(rh_base + rh_off_pout + r0 * D * 4, c.acc, (size_t) n * D * 4, cudaMemcpyDeviceToHost,
                                 rh_pco) == cudaSuccess;
            c.x = x0, c.acc = a0, c.rw = w0, c.ridx = i0;
        }
        if (!ok || cudaStreamSynchronize(rh_pco) != cudaSuccess) {
            if (err.empty()) err = "DS4_RHELPER_SERVE: a prompt job's copies or kernels";
            return false;
        }
        rh_pserve_ms += now_ms() - t0;
        std::atomic_thread_fence(std::memory_order_release);
        rh_hdr->pdone = j.seq;
        return true;
    }
    cudaStream_t rh_pci = nullptr, rh_pco = nullptr;
    std::array<cudaEvent_t, 16> rh_pev_in{}, rh_pev_done{};
    double rh_pserve_ms = 0;
    void rh_lead_end() {
        if (rh_hdr == nullptr) return;
        helper_cmp_end();
        std::fprintf(stderr, "ds4: helper engine: the service thread waited %.1f ms for its answers, %lld experts "
                             "theirs, %lld of its own (CPU lane)\n", st.helper_ms, (long long) st.helper_experts,
                     (long long) st.cpu_experts);
        if (rh_pjobs > 0)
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
    // (the helper engine, after its load: every expert in its VRAM) answers one lead until it ends.  One GPU, or
    // several by a layer split (DS4_RHELPER_SERVE with --gpus 0,1): each layer's job on its layer's GPU, with its own
    // stream, scratch and table there - the block's device addresses are each GPU's (rh_dev), the registration portable
    struct RhScratch {
        cudaStream_t st = nullptr;
        unsigned long long *plan = nullptr, *grp_ptr = nullptr;
        int *grp_start = nullptr, *grp_ent = nullptr, *n_groups = nullptr;
        float *w = nullptr, *x = nullptr, *h = nullptr, *hw = nullptr, *part = nullptr, *dout = nullptr;
        Req* reqs = nullptr;
        unsigned* flags = nullptr;
        float *res = nullptr, *hres = nullptr;
        int* pvs = nullptr;
        cudaStream_t pci = nullptr, pco = nullptr;
        std::array<cudaEvent_t, 16> ev_in{}, ev_done{};
    };
    // (the helper engine, after its load: every expert in its VRAM) answers one lead until it ends
    bool rhelper_serve(std::string& err) {
        const bool many = devs.size() > 1;   // (a layer split: each layer's job on its layer's GPU)
        if (devs.empty()) {
            err = "DS4_RHELPER_SERVE: no GPU";
            return false;
        }
        cudaSetDevice(devs[0].id);
        if (!rh_map(true, err)) return false;
        bool ok = true;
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
        std::vector<RhScratch> sc(devs.size());
        for (size_t di = 0; di < devs.size(); ++di) {
            RhScratch& s = sc[di];
            cudaSetDevice(devs[di].id);
            ok = cudaStreamCreateWithFlags(&s.st, cudaStreamNonBlocking) == cudaSuccess &&
                 (pk.gguf ? gg::prepare(s.st) : x3::prepare(s.st));
            s.plan = (unsigned long long*) dev(WE * 8);
            s.w = (float*) dev(WE * 4);
            s.x = (float*) dev((size_t) kWin * D * 4);
            s.h = (float*) dev((size_t) kPicks * FF * 4);
            ok = ok && cudaMemset(s.h, 0, (size_t) kPicks * FF * 4) == cudaSuccess;
            s.hw = (float*) dev(WE * FF * 4);
            s.part = (float*) dev(WE * D * 4);
            s.grp_ptr = (unsigned long long*) dev(WE * 8);
            s.grp_start = (int*) dev((WE + 1) * 4);
            s.grp_ent = (int*) dev(WE * 4);
            s.n_groups = (int*) dev(4);
            if (rh_hot) {   // (its own VRAM experts are its share: listed for the lead)
                s.hres = (float*) (rh_base + rh_off_res);
                s.dout = (float*) dev((size_t) kWin * D * 4);
            }
            if (many && rh_pon) {   // (a prompt job's slots, its two streams and its events: made here, a GPU's each)
                s.pvs = (int*) dev((size_t) g.n_exp * 4);
                for (auto& e : s.ev_in) ok = ok && cudaEventCreateWithFlags(&e, cudaEventDisableTiming) == cudaSuccess;
                for (auto& e : s.ev_done) ok = ok && cudaEventCreateWithFlags(&e, cudaEventDisableTiming) == cudaSuccess;
                ok = ok && cudaStreamCreateWithFlags(&s.pci, cudaStreamNonBlocking) == cudaSuccess &&
                     cudaStreamCreateWithFlags(&s.pco, cudaStreamNonBlocking) == cudaSuccess;
            }
            // (its kernels go by the block's device addresses)
            s.reqs = rh_dev<Req>(rh_off_reqs);
            s.flags = rh_dev<unsigned>(rh_off_flags);
            s.res = rh_dev<float>(rh_off_res);
        }
        // (the members a job reads are the GPU's that runs it)
        auto use = [&](size_t di) {
            RhScratch& s = sc[di];
            cudaSetDevice(devs[di].id);
            helper_id = devs[di].id;
            helper_st = s.st;
            helper_plan = s.plan;
            helper_w = s.w;
            helper_x = s.x;
            helper_h = s.h;
            helper_hw = s.hw;
            helper_part = s.part;
            helper_grp_ptr = s.grp_ptr;
            helper_grp_start = s.grp_start;
            helper_grp_ent = s.grp_ent;
            helper_n_groups = s.n_groups;
            reqs = s.reqs;
            helper_flags = s.flags;
            helper_res = s.res;
            rh_hres = s.hres;
            rh_dout = s.dout;
            rh_pvs = s.pvs;
            rh_pci = s.pci;
            rh_pco = s.pco;
            rh_pev_in = s.ev_in;
            rh_pev_done = s.ev_done;
        };
        use(0);
        if (!ok || reqs == nullptr || helper_flags == nullptr || helper_res == nullptr) {
            err = "DS4_RHELPER_SERVE: its scratch or the block's device addresses";
            rh_hdr->dead = 1;
            return false;
        }
        if (rh_hot) {
            for (Layer& l : L) {
                if (l.mtp || l.nm != 1 || l.vram_tab == nullptr) {
                    if (l.n_vram > 0)
                        std::fprintf(stderr, "ds4: helper engine: layer %d's %d VRAM experts not the lead's (drafter %d, "
                                             "members %d)\n", l.il, l.n_vram, (int) l.mtp, l.nm);
                    continue;
                }
                cudaSetDevice(devs[(size_t) l.dev].id);   // (the table is its layer's GPU's)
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
        std::fprintf(stderr, "ds4: helper engine %s: %.1f MiB block, waiting for a lead%s\n", rh_name.c_str(),
                     rh_bytes / 1048576.0, many ? " (a layer split: each layer's job on its layer's GPU)" : "");
        while (rh_hdr->lead_ready == 0) {
            if (rh_hdr->quit) {
                rh_unmap(true);
                return true;
            }
            std::this_thread::sleep_for(std::chrono::microseconds(20000));
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        long long took = 0;
        for (Layer& l : L) {   // each layer's table: its own VRAM experts the lead left to it, 0 the rest
            cudaSetDevice(devs[(size_t) l.dev].id);   // (the table goes to its layer's GPU)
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
        if (!many && std::getenv("DS4_RHELPER_TIME") != nullptr) {   // (the events are the first GPU's)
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
                if (many) use((size_t) L[(size_t) j.il].dev);
                if (j.pad == 1) {   // (a prompt chunk's experts: answered before the next job)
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
                rh_unmap(true);
                return false;
            }
        }
        std::fprintf(stderr, "ds4: helper engine: the lead ended after %lld jobs (%lld prompt chunks', %.1f ms a chunk)\n", jobs, pjobs,
                     pjobs > 0 ? rh_pserve_ms / (double) pjobs : 0.0);
        if (rh_timed > 0)
            std::fprintf(stderr, "ds4: helper engine: a job %.3f ms on its GPU (the sums), %.3f ms between jobs (the next "
                                 "request's wait and take), %lld timed\n", rh_comp_ms / rh_timed, rh_gap_ms / rh_timed,
                         rh_timed);
        for (const RhScratch& s : sc) cudaStreamSynchronize(s.st);
        rh_unmap(true);
        return true;
    }
