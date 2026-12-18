// src/hy4/hy4_snap_copy.inc - inside struct Model::Impl: a restore point's rows (hy4_snap.hpp) out of the rings and back.
// The ring a copy goes by is always the one its rows lie in: a layer's own (Layer::ring) and the states' (hring_n), each
// exchanged together with its pointer by chat_bind.  Not the sequence's `ring`: stage 0's thread exchanges that one, and
// with --parallel N it can be another conversation's, of another length, while stage 1's thread takes a point here.
// tests/hy4_snap_copy_test.cpp runs this file as it is (no GPU)

    // (tests: kFaultSnap puts the sequence's ring back for the points taken.  snap_other counts the copies out that met
    //  another length there, so that a check can show it was in the situation it is about)
    std::atomic<long long> snap_other{0};
    int snap_ring(int own) {
        if (chat_hash && ring != own) ++snap_other;
        return chat_break == kFaultSnap ? ring : own;
    }
    // rows [a, a + n) of a ring of `rows` rows of rb bytes to (out) or from the host (n <= rows: two runs at most)
    bool snap_copy(uint8_t* dev, int rows, size_t rb, int64_t a, int n, uint8_t* host, cudaStream_t s, bool out,
                   std::string& err) {
        for (int d = 0; d < n;) {
            const int64_t r0 = (a + d) % rows;
            const int run = (int) std::min<int64_t>(n - d, rows - r0);
            if (out)
                CK(cudaMemcpyAsync(host + (size_t) d * rb, dev + (size_t) r0 * rb, (size_t) run * rb,
                                   cudaMemcpyDeviceToHost, s));
            else
                CK(cudaMemcpyAsync(dev + (size_t) r0 * rb, host + (size_t) d * rb, (size_t) run * rb,
                                   cudaMemcpyHostToDevice, s));
            d += run;
        }
        return true;
    }
    // point s's rows of the sliding-window layers among [a, b) to host, each copy queued on its layer's stream.  Those below
    // a are the other stage's, whose thread may exchange their rings now: they are known by l.swa, set once at the load
    bool snap_layers(int64_t s, uint8_t* host, size_t a, size_t b, std::string& err) {
        const int n = g.n_swa;
        size_t off = 0;
        for (size_t i = 0; i < b; ++i) {
            Layer& l = L[i];
            if (!l.swa) continue;
            if (i >= a) {
                Gpu& gp = G[(size_t) l.gpu];
                CK(cudaSetDevice(gp.dev));
                if (!snap_copy((uint8_t*) l.kv, snap_ring(l.ring), kv_rb(), s - n, n, host + off, gp.s, true, err))
                    return false;
            }
            off += (size_t) n * kv_rb();
        }
        return true;
    }
    // ... and the trunk's state at s - 1, after them, on the head's stream
    bool snap_state(int64_t s, uint8_t* host, std::string& err) {
        const size_t rb = sizeof(float) * (size_t) g.n_embd;
        Gpu& hg = G[(size_t) head_gpu];
        CK(cudaSetDevice(hg.dev));
        return snap_copy((uint8_t*) hring, snap_ring(hring_n), rb, s - 1, 1, host + (snap_bytes - rb), hg.s, true, err);
    }
    // ... all of it back in the rings (both stages bound to the sequence's conversation, every stream idle before)
    bool snap_back(int64_t s, uint8_t* host, std::string& err) {
        const int n = g.n_swa;
        size_t off = 0;
        for (Layer& l : L) {
            if (l.ring <= 0) continue;
            Gpu& gp = G[(size_t) l.gpu];
            CK(cudaSetDevice(gp.dev));
            if (!snap_copy((uint8_t*) l.kv, l.ring, kv_rb(), s - n, n, host + off, gp.s, false, err)) return false;
            off += (size_t) n * kv_rb();
        }
        Gpu& hg = G[(size_t) head_gpu];
        CK(cudaSetDevice(hg.dev));
        return snap_copy((uint8_t*) hring, hring_n, sizeof(float) * (size_t) g.n_embd, s - 1, 1, host + off, hg.s, false,
                         err);
    }
    // (tests, HY4_CHATS_HASH with --chats-fault, HY4_PP's layout: the points a read took, each as three hashes - the first
    //  GPU's layers, the second's, the state - so a read between answers can be held against the same read alone)
    bool snap_say(const std::vector<int64_t>& at, const char* how, std::string& err) {
        if (!chat_hash || at.empty()) return true;
        int dev0 = 0;
        CK(cudaGetDevice(&dev0));
        for (Gpu& gp : G) {   // (the copies are queued: here they are in)
            CK(cudaSetDevice(gp.dev));
            CK(cudaStreamSynchronize(gp.s));
        }
        CK(cudaSetDevice(dev0));
        size_t mid = 0;
        for (size_t i = 0; i < pp.split; ++i)
            if (L[i].ring > 0) mid += (size_t) g.n_swa * kv_rb();
        const size_t st = snap_bytes - sizeof(float) * (size_t) g.n_embd;
        auto h = [](const uint8_t* p, size_t n) {
            return (unsigned long long) snap_hash((const int*) p, (int64_t) (n / sizeof(int)));
        };
        for (const int64_t s : at) {
            const uint8_t* p = snap_host[(size_t) (s / o.snap_every - 1)];
            std::fprintf(stderr, "maya-hy4: restore point %lld (%s): %016llx %016llx %016llx\n", (long long) s, how, h(p, mid),
                         h(p + mid, st - mid), h(p + st, snap_bytes - st));
        }
        std::fprintf(stderr, "maya-hy4: restore points (%s): %lld copies while the first GPU had a conversation of another ring\n",
                     how, snap_other.exchange(0));
        return true;
    }
