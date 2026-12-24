    // src/ds4/ds4_elastic.inc - Model::Impl's part of the live VRAM resize (ds4_elastic.hpp; included inside the struct).
    //
    // MAYA_DS4_VRAM_ELASTIC=1 (CUDA, opt-in): the trunk layers' expert arenas are mapped in pieces, and between requests
    // the serve loop's `VRAM <MiB free>` gives slots back to the driver, or takes them again.  A shrinking layer's coldest
    // experts move to the CPU lane - each gets a pinned copy in RAM like the ones the load made, read back from its
    // slot - and the ones that stay move below the new end; a growing one's hottest come back.  Nothing else moves: the
    // dense weights, the KV, the prompt buffers, the drafter's blocks and the conversations stay as they are.
    // A GGUF's experts with copies in RAM (--mmap-experts off, or auto where it copies them all) for now.
    static bool elastic_env() {
        const char* v = ds4_env("DS4_VRAM_ELASTIC");
        return v != nullptr && std::atoi(v) != 0;
    }
    static size_t elastic_piece() {
        const char* v = ds4_env("DS4_VRAM_PIECE_MIB");
        return (size_t) std::max(2, v != nullptr ? std::atoi(v) : 8) << 20;
    }
    struct ElChunk {
        int first = 0, n = 0;       // its slots in ram_part
        uint8_t* p = nullptr;       // null: the load's own
    };
    bool elastic_ok = false;
    std::string elastic_why = "MAYA_DS4_VRAM_ELASTIC=1 was not set when the engine started";
    bool elastic_small = false;                       // some layer holds fewer slots than the load gave it
    std::vector<int64_t> elastic_free0;               // [device] free before the first slot was given back
    std::vector<std::vector<ElChunk>> elastic_ram;    // [layer] where its copies in RAM lie

    // (place_experts) member x of layer l takes its arena in pieces; false: the plain allocation as before
    bool elastic_layer(const Layer& l) const {
        if (!elastic_env() || !pk.gguf || l.mtp || l.n_cls != 1 || l.lay.fmt != gg::kFmtMXFP4 || l.spare_vram < 0 ||
            l.n_main != l.n_slots || helper_id >= 0 || rh_lead || rh_serve)
            return false;
        for (int m = 0; m < l.nm; ++m)
            if (devs[(size_t) member(l, m).dev].integrated) return false;
        return true;
    }
    bool elastic_open(Layer& x, Dev& d, size_t bytes) {
        std::string why;
        if (elastic::open(x.el, d.id, bytes, elastic_piece(), why)) return true;
        static bool said = false;
        if (!said) std::fprintf(stderr, "ds4: MAYA_DS4_VRAM_ELASTIC: %s on CUDA%d - plain allocations\n", why.c_str(), d.id);
        said = true;
        elastic_why = why;
        return false;
    }
    // (the load's end) what can be resized, and what keeps it from being
    void elastic_init() {
        if (!elastic_env()) return;
        int n = 0;
        elastic_ram.assign(L.size(), {});
        std::string why;
#if defined(MAYA_USE_HIP)
        why = "CUDA builds only";
#endif
        if (!why.empty()) {
        } else if (!pk.gguf) why = "a GGUF's experts only so far";
        else if (!copy_mode || ram_tier || store) why = "the CPU lane's experts are not copied into RAM (--mmap-experts off)";
        else if (NH != 1) why = "the copies in RAM lie in NUMA parts (DS4_COPY_NUMA=1: one)";
        else if (copy_swap) why = "MAYA_DS4_COPY_SWAP";
        else if (!o.expert_cache) why = "--no-expert-cache";
        else if (helper_id >= 0 || rh_lead || rh_serve) why = "a helper GPU";
        for (Layer& l : L) {
            l.el_full = 0;
            if (!why.empty() || l.ram.empty()) continue;
            bool ok = true;
            for (int m = 0; m < l.nm; ++m) ok = ok && member(l, m).el.ok();
            if (!ok) continue;
            int lo = copy_spare[(size_t) l.il], hi = lo, used = lo >= 0 ? 1 : 0;
            for (int s : l.ram)
                if (s >= 0) lo = lo < 0 ? s : std::min(lo, s), hi = std::max(hi, s), ++used;
            if (used == 0 || hi - lo + 1 != used) continue;   // (the load lays a layer's copies out in one run)
            elastic_ram[(size_t) l.il].push_back({lo, used, nullptr});
            l.el_full = l.n_slots;
            ++n;
        }
        if (why.empty() && n == 0) why = elastic_why.empty() ? "no layer has its experts in pieces" : elastic_why;
        elastic_ok = why.empty();
        elastic_why = why;
        if (elastic_ok)
            std::fprintf(stderr, "ds4: MAYA_DS4_VRAM_ELASTIC=1: %d layers' experts in %zu MiB pieces - VRAM <MiB free> between "
                                 "requests gives them back and takes them again\n", n, elastic_piece() >> 20);
        else
            std::fprintf(stderr, "ds4: MAYA_DS4_VRAM_ELASTIC=1: off - %s\n", why.c_str());
    }
    void elastic_close() {
        for (Layer& l : L)
            for (int m = 0; m < l.nm; ++m) {
                Layer& x = member(l, m);
                if (!x.el.ok()) continue;
                (void) cudaSetDevice(devs[(size_t) x.dev].id);
                elastic::close(x.el);
            }
    }
    static bool elastic_static(const Layer& l, int e) {   // a VRAM expert of its own slot, not a recent slot's copy
        const int s = l.slot[(size_t) e];
        return s >= 0 && !(l.rc_n > 0 && s >= l.rc_base && s < l.rc_base + l.rc_n);
    }

    struct ElMove {
        Layer* l = nullptr;
        int to = 0;                   // the slots it is to have
        std::vector<int> out, in;     // the experts leaving VRAM, and coming back
        std::vector<int> out_ram;     // [out] the RAM slot each takes
        std::vector<size_t> drop;     // (growing) its RAM chunks that come free: indices into elastic_ram
        int bad = 0;                  // experts whose copy failed: read from the model's file
    };

    // expert e's blob (its members' parts put together) from VRAM slot s; false: the driver refused
    bool elastic_read(const Layer& l, int s, uint8_t* blob, uint8_t* part) {
        for (int m = 0; m < l.nm; ++m) {
            const Layer& x = member(l, m);
            if (cudaSetDevice(devs[(size_t) x.dev].id) != cudaSuccess ||
                cudaMemcpy(l.nm > 1 ? part : blob, sat(l, x, s, unit(x)), unit(x), cudaMemcpyDeviceToHost) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            if (l.nm > 1) half_to_blob(l, part, m, blob);
        }
        return true;
    }
    bool elastic_write(const Layer& l, int s, const uint8_t* blob, uint8_t* part) {
        for (int m = 0; m < l.nm; ++m) {
            const Layer& x = member(l, m);
            if (l.nm > 1) blob_to_half(l, blob, m, part);
            if (cudaSetDevice(devs[(size_t) x.dev].id) != cudaSuccess ||
                cudaMemcpy(sat(l, x, s, unit(x)), l.nm > 1 ? part : blob, unit(x), cudaMemcpyHostToDevice) != cudaSuccess)
                return false;
        }
        return true;
    }

    // one layer's experts moved (its arena already grown; not yet shrunk): out -> RAM, the ones that stay below the new
    // statics' end, in -> the slots free there; then the layer's own records.  The tables on the GPUs: the caller
    void elastic_move(ElMove& v, uint8_t* blob, uint8_t* part) {
        Layer& l = *v.l;
        const int statics = v.to - 1 - l.rc_n;
        l.n_main = std::max(l.n_main, v.to);   // (sat: a slot past the old end is in the arena too, mapped before)
        for (int i = 0; i < l.rc_n; ++i) {   // the recent slots: copies of RAM's, empty from here on
            const int e = l.rc_exp[(size_t) i];
            if (e >= 0 && l.slot[(size_t) e] == l.rc_base + i) l.slot[(size_t) e] = -1;
            l.rc_exp[(size_t) i] = l.rc_fill[(size_t) i] = l.rc_land[(size_t) i] = -1;
            l.rc_stamp[(size_t) i] = 0u;
        }
        for (size_t k = 0; k < v.out.size(); ++k) {
            const int e = v.out[k], rs = v.out_ram[k];
            if (elastic_read(l, l.slot[(size_t) e], blob, part) || read_mx_file(l, e, blob)) {
                blob_to_ram(l, blob, rs);
                l.ram[(size_t) e] = rs;
            } else
                ++v.bad;   // (neither: it stays in the model's file, the CPU lane reads it there)
            l.slot[(size_t) e] = -1;
        }
        std::vector<char> taken((size_t) statics, 0);
        for (int e = 0; e < l.n_exp; ++e)
            if (l.slot[(size_t) e] >= 0 && l.slot[(size_t) e] < statics) taken[(size_t) l.slot[(size_t) e]] = 1;
        int next = 0;
        const auto free_slot = [&] {
            while (next < statics && taken[(size_t) next]) ++next;
            return next < statics ? next++ : -1;
        };
        const auto fatal = [&](int e) {
            std::fprintf(stderr, "ds4: VRAM: layer %d expert %d could not be moved in VRAM nor loaded again (%s) - its slot's "
                                 "bytes are unknown\n", l.il, e, cudaGetErrorString(cudaPeekAtLastError()));
            std::abort();
        };
        for (int e = 0; e < l.n_exp; ++e) {
            const int s = l.slot[(size_t) e];
            if (s < statics) continue;   // (-1 too)
            const int t = free_slot();
            if (t < 0) fatal(e);
            bool ok = true;
            for (int m = 0; m < l.nm && ok; ++m) {
                const Layer& x = member(l, m);
                ok = cudaSetDevice(devs[(size_t) x.dev].id) == cudaSuccess &&
                     cudaMemcpy(sat(l, x, t, unit(x)), sat(l, x, s, unit(x)), unit(x), cudaMemcpyDeviceToDevice) == cudaSuccess;
            }
            if (!ok) {
                (void) cudaGetLastError();
                if (!read_mx_file(l, e, blob) || !elastic_write(l, t, blob, part)) fatal(e);
            }
            l.slot[(size_t) e] = t;
        }
        for (int e : v.in) {
            const int t = free_slot();
            if (t < 0) break;
            if (!read_mx(l, e, blob) || !elastic_write(l, t, blob, part)) fatal(e);
            l.slot[(size_t) e] = t;
            l.ram[(size_t) e] = -1;
        }
        // the RAM chunks a resize added, emptied where the layer's other chunks have the room (the newest first)
        std::vector<ElChunk>& C = elastic_ram[(size_t) l.il];
        int& spare = copy_spare[(size_t) l.il];
        for (size_t c = C.size(); c-- > 1 && !v.in.empty();) {
            std::vector<char> used;
            std::vector<int> room;
            for (size_t b = 0; b < c; ++b) {
                used.assign((size_t) C[b].n, 0);
                const auto mark = [&](int s) {
                    if (s >= C[b].first && s < C[b].first + C[b].n) used[(size_t) (s - C[b].first)] = 1;
                };
                for (int s : l.ram) mark(s);
                mark(spare);
                for (int i = 0; i < C[b].n; ++i)
                    if (!used[(size_t) i]) room.push_back(C[b].first + i);
            }
            const auto here = [&](int s) { return s >= C[c].first && s < C[c].first + C[c].n; };
            size_t need = here(spare) ? 1 : 0;
            for (int s : l.ram) need += here(s) ? 1 : 0;
            if (need > room.size()) break;
            size_t r = 0;
            for (int& s : l.ram)
                if (here(s)) {
                    std::memcpy(ram_part[(size_t) room[r]][0], ram_part[(size_t) s][0], cp_lay[(size_t) l.il][3]);
                    s = room[r++];
                }
            if (here(spare)) spare = room[r++];
            v.drop.push_back(c);
        }
        l.n_slots = l.n_main = l.pv_n = v.to;
        l.n_vram = statics;
        l.rc_base = statics;
        l.spare_vram = v.to - 1;
        for (int i = 0; i < l.rc_n; ++i)
            for (int m = 0; m < l.nm; ++m) {
                const Layer& x = member(l, m);
                l.rc_pin[(size_t) i * l.nm + m] = (unsigned long long) sat(l, x, l.rc_base + i, unit(x));
            }
        l.cpu_hits.clear();
        for (int e = 0; e < l.n_exp; ++e) {
            const int s = l.slot[(size_t) e];
            l.host[(size_t) e] = s < 0 ? (uint8_t*) mx_mat(l, e, 0) : nullptr;
            if (s >= 0 && l.nm == 1) set_vm(l, e, s);
        }
        if (check_swaps) {   // DS4_CHECK_SWAPS: every expert of the layer against the model file, byte for byte
            std::vector<uint8_t> want(l.blob);
            int n_bad = 0;
            for (int e = 0; e < l.n_exp; ++e) {
                bool ok = read_mx_file(l, e, want.data());
                if (l.slot[(size_t) e] >= 0) ok = elastic_read(l, l.slot[(size_t) e], blob, part) && ok;
                else ok = read_mx(l, e, blob) && ok;
                for (int r = 0; r < 3 && ok; ++r)
                    ok = std::memcmp(blob + l.lay.trellis[r], want.data() + l.lay.trellis[r], mx_part_bytes(l, r)) == 0;
                n_bad += ok ? 0 : 1;
            }
            std::fprintf(stderr, "ds4 VRAM: layer %d, %d slots: %s\n", l.il, v.to,
                         n_bad == 0 ? "every expert matches the model file" : "MISMATCH");
        }
    }

    // the load pinned every one of its copies: the ones a resize makes are pinned too
    bool elastic_pin() const {
        return !zc_chunk.empty() && std::find(zc_chunk.begin(), zc_chunk.end(), 0) == zc_chunk.end();
    }
    // a chunk of n RAM slots more for layer l, pinned as the load pinned its copies; false: no RAM, or no pin
    bool elastic_ram_alloc(const Layer& l, int n, uint8_t*& p) {
        const size_t bytes = (size_t) n * cp_lay[(size_t) l.il][3];
        p = (uint8_t*) node_map(bytes, 0, 1, tri_of(ds4_env("DS4_ARENA_THP")) == 1);
        if (p == nullptr) return false;
        os::populate_fresh(p, bytes);   // (its pages now, a few chunks at a time: the pin faulting them in took far longer)
        if (elastic_pin() && cudaHostRegister(p, bytes, copy_pin_flags(cudaHostRegisterPortable | cudaHostRegisterMapped)) != cudaSuccess) {
            (void) cudaGetLastError();
            os::anon_free(p, bytes);
            p = nullptr;
            return false;
        }
        return true;
    }

    // between requests, nothing running: want_mib of VRAM free on every GPU the experts are on (whatever holds the rest), or
    // (< 0) the slots the load gave, as far as there is room.  `line`: what is held now; false (`err`): nothing changed
    bool vram_reserve(int64_t want_mib, std::string& line, std::string& err) {
        int out = 0, in = 0;
        const double t0 = now_ms();
        if (!elastic_pass(want_mib, out, in, line, err)) return false;
        // (a pinned copy in RAM takes some VRAM itself, ~2 MiB a GB: the plan did not see what the new ones took, or the
        //  ones that went gave back - once or twice more for what is still missing, or still free)
        for (int k = 0, last = out + in; k < 2 && last > 0; ++k) {
            const int was = out + in;
            std::string l2, e2;
            if (!elastic_pass(want_mib, out, in, l2, e2)) break;
            line = l2;
            last = out + in - was;
        }
        char b[96];
        std::snprintf(b, sizeof b, " moved_out=%d moved_in=%d ms=%.0f", out, in, now_ms() - t0);
        line += b;
        return true;
    }
    bool elastic_pass(int64_t want_mib, int& moved_out, int& moved_in, std::string& line, std::string& err) {
        if (!elastic_ok) {
            err = "VRAM: " + elastic_why;
            return false;
        }
        const double t0 = now_ms();
        blas_wait();
        if ((lend_held.load(std::memory_order_relaxed) || lent) && !borrow_end()) {
            err = "VRAM: a prompt's room is still lent";
            return false;
        }
        {   // the swaps and the fills under way done, and switched in
            struct Unflush {
                std::atomic<bool>& f;
                ~Unflush() { f.store(false, std::memory_order_release); }
            } unflush_{copy_flush};
            copy_flush.store(true, std::memory_order_release);
            cache_drain();
            rc_drain(true);
        }
        int cur = 0;
        (void) cudaGetDevice(&cur);
        const auto sync = [&]() -> bool {
            for (const Dev& d : devs)
                if (cudaSetDevice(d.id) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
                    err = std::string("VRAM: ") + cudaGetErrorString(cudaGetLastError());
                    cudaSetDevice(cur);
                    return false;
                }
            return true;
        };
        const auto free_now = [&](std::vector<int64_t>& v) {
            v.assign(devs.size(), 0);
            for (size_t di = 0; di < devs.size(); ++di) {
                size_t fr = 0, tot = 0;
                if (cudaSetDevice(devs[di].id) == cudaSuccess && mem_info(&fr, &tot) == cudaSuccess) v[di] = (int64_t) fr;
                else (void) cudaGetLastError();
            }
        };
        if (!sync()) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));   // (the service thread's notes on its last answer)
        std::vector<int64_t> fr;
        free_now(fr);
        if (!elastic_small) elastic_free0 = fr;

        // the plan
        std::vector<char> on(devs.size(), 0);
        for (const Layer& l : L)
            for (int m = 0; m < l.nm && l.el_full > 0; ++m) on[(size_t) member(l, m).dev] = 1;
        std::vector<int64_t> delta(devs.size(), 0);
        const int64_t start = std::max<int64_t>(0, o.reserve_mib) << 20;
        bool shrink = false;
        for (size_t di = 0; di < devs.size(); ++di) {
            if (!on[di]) continue;
            delta[di] = want_mib >= 0 ? fr[di] - (want_mib << 20)
                                      : std::max<int64_t>(0, fr[di] - std::min(start, elastic_free0[di]));
            shrink = shrink || delta[di] < 0;
        }
        std::vector<elastic::PlanLayer> P;
        std::vector<ElMove> mv;
        std::vector<std::vector<int>> outs, ins;
        std::vector<Layer*> pl;
        for (Layer& l : L) {
            if (l.el_full <= 0) continue;
            elastic::PlanLayer p;
            p.slots = l.n_slots;
            p.full = l.el_full;
            p.floor = std::min(l.n_slots, l.rc_n + 2);
            for (int m = 0; m < l.nm; ++m) {
                const Layer& x = member(l, m);
                p.dev.push_back(x.dev);
                p.unit.push_back(unit(x));
                p.piece.push_back(x.el.piece);
                p.va.push_back(x.el.va);
            }
            std::vector<int> a, b;
            for (int e = 0; e < l.n_exp; ++e) {
                if (elastic_static(l, e)) a.push_back(e);
                else if (l.ram[(size_t) e] >= 0) b.push_back(e);
            }
            std::stable_sort(a.begin(), a.end(), [&](int x, int y) { return l.heat[(size_t) x] < l.heat[(size_t) y]; });
            std::stable_sort(b.begin(), b.end(), [&](int x, int y) { return l.heat[(size_t) x] > l.heat[(size_t) y]; });
            for (int e : a) p.out.push_back(l.heat[(size_t) e]);
            for (int e : b) p.in.push_back(l.heat[(size_t) e]);
            P.push_back(std::move(p));
            outs.push_back(std::move(a));
            ins.push_back(std::move(b));
            pl.push_back(&l);
        }
        const std::vector<int> to = elastic::plan(P, delta);
        for (size_t i = 0; i < pl.size(); ++i) {
            const int d = to[i] - pl[i]->n_slots;
            if (d == 0) continue;
            ElMove v;
            v.l = pl[i];
            v.to = to[i];
            if (d < 0) v.out.assign(outs[i].begin(), outs[i].begin() + (-d));
            else v.in.assign(ins[i].begin(), ins[i].begin() + d);
            mv.push_back(std::move(v));
        }

        // (shrinking) the RAM the experts that leave need, all of it before anything moves
        struct Room {
            size_t v = 0;
            int n = 0;
            uint8_t* p = nullptr;
            bool ok = false;
        };
        std::vector<Room> room;
        double ram_gb = 0;
        if (shrink && !mv.empty()) {
            uint64_t need = 0;
            for (size_t i = 0; i < mv.size(); ++i) {
                Layer& l = *mv[i].l;
                std::vector<char> used(ram_part.size(), 0);
                for (int s : l.ram)
                    if (s >= 0) used[(size_t) s] = 1;
                if (copy_spare[(size_t) l.il] >= 0) used[(size_t) copy_spare[(size_t) l.il]] = 1;
                for (const ElChunk& c : elastic_ram[(size_t) l.il])
                    for (int s = c.first; s < c.first + c.n && mv[i].out_ram.size() < mv[i].out.size(); ++s)
                        if (!used[(size_t) s]) mv[i].out_ram.push_back(s);
                const int n = (int) (mv[i].out.size() - mv[i].out_ram.size());
                if (n == 0) continue;
                Room r;
                r.v = i;
                r.n = n;
                room.push_back(r);
                need += (uint64_t) n * cp_lay[(size_t) l.il][3];
            }
            const uint64_t avail = ram_room();
            if (avail != ~uint64_t{0} && need + ram_margin() > avail) {
                char b[240];
                std::snprintf(b, sizeof b, "VRAM: the experts leaving VRAM need %.1f GB of RAM, %.1f GB can be had beside %.1f GB "
                                           "for the rest - ask for less", need / 1e9, avail / 1e9, ram_margin() / 1e9);
                err = b;
                cudaSetDevice(cur);
                return false;
            }
            std::atomic<size_t> next{0};
            std::vector<std::thread> th;
            for (int t = 0; t < 8; ++t)
                th.emplace_back([&] {
                    for (size_t i; (i = next.fetch_add(1)) < room.size();)
                        room[i].ok = elastic_ram_alloc(*mv[room[i].v].l, room[i].n, room[i].p);
                });
            for (auto& t : th) t.join();
            bool all = true;
            for (const Room& r : room) all = all && r.ok;
            if (!all) {
                for (const Room& r : room)
                    if (r.ok) elastic_ram_free(r.p, (size_t) r.n * cp_lay[(size_t) mv[r.v].l->il][3], false);
                err = "VRAM: no pinned RAM for the experts leaving VRAM (" + std::to_string(need >> 30) + " GiB)";
                cudaSetDevice(cur);
                return false;
            }
            const bool pinned = elastic_pin();
            for (const Room& r : room) {
                Layer& l = *mv[r.v].l;
                const size_t part = cp_lay[(size_t) l.il][3];
                ElChunk c{(int) ram_part.size(), r.n, r.p};
                void* dp = r.p;
                if (pinned && !zc_host_ptr() && (cudaHostGetDevicePointer(&dp, r.p, 0) != cudaSuccess || dp == nullptr)) {
                    (void) cudaGetLastError();
                    dp = nullptr;
                }
                for (int i = 0; i < r.n; ++i) {
                    std::array<uint8_t*, kMaxNH> s{};
                    s[0] = r.p + (size_t) i * part;
                    mv[r.v].out_ram.push_back((int) ram_part.size());
                    ram_part.push_back(s);
                    if (!zc_slot.empty()) zc_slot.push_back(pinned && dp != nullptr ? 1 : 0);
                    if (!zc_delta.empty()) zc_delta.push_back(dp != nullptr ? (uint8_t*) dp - r.p : 0);
                }
                elastic_ram[(size_t) l.il].push_back(c);
                ram_chunks.push_back(r.p);
                ram_chunk_bytes.push_back((size_t) r.n * part);
                if (!zc_chunk.empty()) zc_chunk.push_back(pinned ? 1 : 0);
                ram_gb += (double) ((size_t) r.n * part) / 1e9;
            }
        }
        // (growing) the slots mapped first: a layer the driver has no memory for keeps what it has
        if (!shrink) {
            std::string why;
            for (ElMove& v : mv) {
                Layer& l = *v.l;
                bool ok = true;
                for (int m = 0; m < l.nm && ok; ++m) {
                    Layer& x = member(l, m);
                    ok = cudaSetDevice(devs[(size_t) x.dev].id) == cudaSuccess &&
                         elastic::resize(x.el, (size_t) v.to * unit(x), why);
                }
                if (ok) continue;
                for (int m = 0; m < l.nm; ++m) {
                    Layer& x = member(l, m);
                    std::string w;
                    (void) cudaSetDevice(devs[(size_t) x.dev].id);
                    (void) elastic::resize(x.el, (size_t) l.n_slots * unit(x), w);
                }
                v.l = nullptr;
            }
            if (!why.empty())
                std::fprintf(stderr, "ds4: VRAM: %s - the layers it was for keep the slots they have\n", why.c_str());
            mv.erase(std::remove_if(mv.begin(), mv.end(), [](const ElMove& v) { return v.l == nullptr; }), mv.end());
        }
        const double t1 = now_ms();

        // the moves, a layer a thread
        size_t maxb = 0;
        for (const ElMove& v : mv) maxb = std::max(maxb, v.l->blob);
        std::vector<int> was(mv.size());
        for (size_t i = 0; i < mv.size(); ++i) was[i] = mv[i].l->n_slots;
        {
            std::atomic<size_t> next{0};
            std::vector<std::thread> th;
            for (int t = 0; t < (int) std::min<size_t>(12, mv.size()); ++t)
                th.emplace_back([&] {
                    uint8_t *a = nullptr, *b = nullptr;
                    std::vector<uint8_t> pa, pb;   // (no pinned staging: pageable copies, slower)
                    if (cudaHostAlloc((void**) &a, maxb, cudaHostAllocPortable) != cudaSuccess) a = nullptr;
                    if (cudaHostAlloc((void**) &b, maxb, cudaHostAllocPortable) != cudaSuccess) b = nullptr;
                    if (a == nullptr || b == nullptr) (void) cudaGetLastError();
                    if (a == nullptr) pa.resize(maxb);
                    if (b == nullptr) pb.resize(maxb);
                    for (size_t i; (i = next.fetch_add(1)) < mv.size();)
                        elastic_move(mv[i], a != nullptr ? a : pa.data(), b != nullptr ? b : pb.data());
                    if (a != nullptr) cudaFreeHost(a);
                    if (b != nullptr) cudaFreeHost(b);
                });
            for (auto& t : th) t.join();
        }
        int n_out = 0, n_in = 0, n_bad = 0;
        for (size_t i = 0; i < mv.size(); ++i) {
            const ElMove& v = mv[i];
            const Layer& l = *v.l;
            for (int m = 0; m < l.nm; ++m) {
                const Layer& x = member(l, m);
                std::vector<unsigned long long> tab((size_t) l.n_exp, 0ull);
                for (int e = 0; e < l.n_exp; ++e)
                    if (l.slot[(size_t) e] >= 0) tab[(size_t) e] = (unsigned long long) sat(l, x, l.slot[(size_t) e], unit(x));
                Dev& d = devs[(size_t) x.dev];
                if (cudaSetDevice(d.id) != cudaSuccess ||
                    cudaMemcpy(x.vram_tab, tab.data(), tab.size() * 8, cudaMemcpyHostToDevice) != cudaSuccess) {
                    std::fprintf(stderr, "ds4: VRAM: layer %d's table: %s - the expert tables are unknown\n", l.il,
                                 cudaGetErrorString(cudaGetLastError()));
                    std::abort();
                }
                d.experts += (size_t) v.to * unit(x);
                d.experts -= (size_t) was[i] * unit(x);
            }
            n_out += (int) v.out.size();
            n_in += (int) v.in.size();
            n_bad += v.bad;
        }
        ram_held += n_out - n_in - n_bad;
        // the memory given back: the arenas' ends (nothing points there any more), the RAM chunks come free
        for (Dev& d : devs) {
            (void) cudaSetDevice(d.id);
            (void) cudaDeviceSynchronize();
        }
        if (shrink) {
            std::string why;
            for (const ElMove& v : mv)
                for (int m = 0; m < v.l->nm; ++m) {
                    Layer& x = member(*v.l, m);
                    (void) cudaSetDevice(devs[(size_t) x.dev].id);
                    (void) elastic::resize(x.el, (size_t) v.to * unit(x), why);
                }
            if (!why.empty()) std::fprintf(stderr, "ds4: VRAM: %s: some memory was not given back\n", why.c_str());
        }
        for (const ElMove& v : mv)
            for (size_t c : v.drop) {   // (descending: each index still names its chunk)
                std::vector<ElChunk>& C = elastic_ram[(size_t) v.l->il];
                const size_t bytes = (size_t) C[c].n * cp_lay[(size_t) v.l->il][3];
                ram_gb -= (double) bytes / 1e9;
                elastic_ram_free(C[c].p, bytes, true);
                for (int s = C[c].first; s < C[c].first + C[c].n; ++s) ram_part[(size_t) s] = {};
                C.erase(C.begin() + (std::ptrdiff_t) c);
            }
        while (!ram_part.empty() && ram_part.back()[0] == nullptr) {
            ram_part.pop_back();
            if (zc_slot.size() > ram_part.size()) zc_slot.pop_back();
            if (zc_delta.size() > ram_part.size()) zc_delta.pop_back();
        }
        elastic_small = false;
        int slots = 0, full = 0;
        std::vector<size_t> held(devs.size(), 0), held_full(devs.size(), 0);
        for (const Layer& l : L) {
            if (l.el_full <= 0) continue;
            slots += l.n_slots;
            full += l.el_full;
            elastic_small = elastic_small || l.n_slots < l.el_full;
            for (int m = 0; m < l.nm; ++m) {
                held[(size_t) member(l, m).dev] += member(l, m).el.held();
                held_full[(size_t) member(l, m).dev] += member(l, m).el.va;
            }
        }
        free_now(fr);
        cudaSetDevice(cur);
        const auto list = [&](const auto& v) {
            std::string s;
            for (size_t di = 0; di < devs.size(); ++di) s += (di ? "," : "") + std::to_string((long long) (v[di] >> 20));
            return s;
        };
        char b[200];
        std::snprintf(b, sizeof b, "VRAMSET reserve_mib=%lld expert_slots=%d expert_slots_full=%d ",
                      (long long) (want_mib >= 0 ? want_mib : o.reserve_mib), slots, full);
        line = b;
        std::string ids;
        for (size_t di = 0; di < devs.size(); ++di) ids += (di ? "," : "") + std::to_string(devs[di].id);
        line += "gpus=" + ids + " free_mib=" + list(fr) + " experts_mib=" + list(held) + " experts_full_mib=" + list(held_full);
        const bool quiet = moved_out + moved_in > 0 && n_out + n_in == 0;   // (a pass more that found nothing to do)
        moved_out += n_out;
        moved_in += n_in;
        if (quiet) return true;
        std::fprintf(stderr, "ds4: VRAM: %lld MiB free asked%s: %d experts out, %d in (%d of %d slots), free now %s MiB, %+.1f GB of "
                             "pinned RAM, %.0f ms (%.0f before the moves)%s\n",
                     (long long) (want_mib >= 0 ? want_mib : o.reserve_mib), want_mib < 0 ? " (the start's reserve)" : "", n_out,
                     n_in, slots, full, list(fr).c_str(), ram_gb, now_ms() - t0, t1 - t0,
                     n_bad > 0 ? " - some experts could not be copied and are read from the model's file" : "");
        return true;
    }
    void elastic_ram_free(uint8_t* p, size_t bytes, bool listed) {
        bool pinned = !listed && elastic_pin();
        if (listed)
            for (size_t c = 0; c < ram_chunks.size(); ++c)
                if (ram_chunks[c] == p) {
                    if (c < zc_chunk.size()) {
                        pinned = zc_chunk[c] != 0;
                        zc_chunk.erase(zc_chunk.begin() + (std::ptrdiff_t) c);
                    }
                    ram_chunks.erase(ram_chunks.begin() + (std::ptrdiff_t) c);
                    ram_chunk_bytes.erase(ram_chunk_bytes.begin() + (std::ptrdiff_t) c);
                    break;
                }
        if (pinned && cudaHostUnregister(p) != cudaSuccess) (void) cudaGetLastError();
        os::anon_free(p, bytes);
    }
