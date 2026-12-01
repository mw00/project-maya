    // Pool lead: use the ordinary host expert lane, with an independent single-GPU
    // worker channel per card. The lead never maps these buffers into HIP.
    struct RhPoolPeer {
        std::string name;
        uint8_t* base = nullptr;
        RhHdr* hdr = nullptr;
        bool healthy = true;
        bool pinned_out = false;
        int* prompt_pos = nullptr;
        uint64_t jobs = 0, picks = 0, prompt_jobs = 0, prompt_picks = 0, prompt_swaps = 0;
    };
    std::vector<RhPoolPeer> rh_peers;
    std::vector<int> rh_owners;
    int rh_pool_shard = 0, rh_pool_shards = 0, rh_pool_skip = 0;
    int rh_pool_swap = 0;
    uint64_t rh_pack_id = 0;
    std::vector<uint8_t> rh_pool_lead_resident;
    std::string rh_pool_residency;
    using RhPicks = std::vector<std::pair<int, int>>;
    struct RhPoolJob {
        size_t peer;
        RhPicks picks;
        double deadline;
    };
    struct RhPoolPromptJob {
        size_t peer;
        unsigned seq;
        int rows;
        uint64_t picks, swaps;
        double deadline;
        std::vector<int> slots, positions;
    };
    bool rh_pool_prefill = std::getenv("DS4_RHELPER_POOL_PREFILL") &&
                           std::atoi(std::getenv("DS4_RHELPER_POOL_PREFILL")) != 0;
    bool rh_pool_prefill_f16 = std::getenv("DS4_RHELPER_POOL_F16") &&
                               std::atoi(std::getenv("DS4_RHELPER_POOL_F16")) != 0;
    int rh_pool_prompt_cap = 0;
    unsigned rh_pool_prompt_seq = 0;
    float *rh_pool_x = nullptr, *rh_pool_w = nullptr, *rh_pool_y = nullptr, *rh_pool_ones = nullptr;
    uint16_t *rh_pool_xh = nullptr, *rh_pool_yh = nullptr;
    int *rh_pool_ids = nullptr, *rh_pool_pos = nullptr;
    double rh_pool_prompt_send_ms = 0, rh_pool_prompt_stage_ms = 0, rh_pool_prompt_local_ms = 0, rh_pool_prompt_wait_ms = 0,
           rh_pool_prompt_merge_ms = 0;
    bool rh_pool_pin_outputs = std::getenv("DS4_RHELPER_POOL_PIN_OUT") &&
                               std::atoi(std::getenv("DS4_RHELPER_POOL_PIN_OUT")) != 0;
    cudaStream_t rh_pool_copy = nullptr;
    cudaEvent_t rh_pool_route = nullptr;
    std::unique_ptr<Pool> rh_pool_packers;
    uint64_t rh_pool_prompt_rows = 0, rh_pool_prompt_picks = 0, rh_pool_prompt_layers = 0;

    bool rh_pool_read_residency(std::string& err) {
        if (!rh_pool_shards || rh_pool_residency.empty()) return true;
        const double deadline = now_ms() + 180000;
        for (;;) {
            std::ifstream in(rh_pool_residency, std::ios::binary);
            if (in) {
                rh_pool_lead_resident.resize((size_t) g.nl * g.n_exp);
                if (in.read((char*) rh_pool_lead_resident.data(), (std::streamsize) rh_pool_lead_resident.size()) &&
                    in.peek() == std::char_traits<char>::eof())
                    return true;
                break;
            }
            if (now_ms() >= deadline) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        err = "expert pool: missing or invalid lead residency map";
        return false;
    }

    bool rh_pool_write_residency(std::string& err) {
        if (rh_peers.empty() || rh_pool_residency.empty()) return true;
        std::vector<uint8_t> placement((size_t) g.nl * g.n_exp);
        for (const Layer& l : L)
            if (!l.mtp)
                for (int e = 0; e < l.n_exp; ++e)
                    placement[(size_t) l.il * g.n_exp + e] = l.slot[(size_t) e] >= 0;
        const std::string tmp = rh_pool_residency + ".tmp";
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        out.write((const char*) placement.data(), (std::streamsize) placement.size());
        out.close();
        if (out && std::rename(tmp.c_str(), rh_pool_residency.c_str()) == 0) return true;
        err = "expert pool: cannot publish lead residency";
        return false;
    }

    bool rh_pool_prompt_alloc(std::string& err) {
        if (rh_peers.empty() || !rh_pool_prefill || chunk <= 0) return true;
        Dev& d = devs[0];
        rh_pool_prompt_cap = std::min(chunk, kRhPRows);
        const size_t rows = rh_pool_prompt_cap;
        CK(cudaStreamCreateWithFlags(&rh_pool_copy, cudaStreamNonBlocking));
        CK(cudaEventCreateWithFlags(&rh_pool_route, cudaEventDisableTiming));
        if (rh_peers.size() > 1) rh_pool_packers = std::make_unique<Pool>((int) rh_peers.size() - 1);
        if (!halloc(rh_pool_ids, rows * kPicks, err) || !halloc(rh_pool_w, rows * kPicks, err) ||
            !dalloc(d, rh_pool_pos, rows * kPicks, err))
            return false;
        if (rh_pool_prefill_f16)
            return halloc(rh_pool_xh, rows * g.dim, err) && dalloc(d, rh_pool_yh, rows * g.dim, err);
        if (!halloc(rh_pool_x, rows * g.dim, err) || !dalloc(d, rh_pool_y, rows * g.dim, err) ||
            !dalloc(d, rh_pool_ones, rows * kPicks, err)) return false;
        const std::vector<float> ones(rows * kPicks, 1.0f);
        CK(cudaMemcpy(rh_pool_ones, ones.data(), ones.size() * sizeof(float), cudaMemcpyHostToDevice));
        return true;
    }

    int rh_pool_prompt_owner(const Chunk& c, const Layer& l, int e, int T) const {
        if (!c.flow || chunk_par() || rh_owners.empty() || T < 64 || T > rh_pool_prompt_cap ||
            l.mtp || l.nm != 1)
            return -1;
        const int i = rh_owners[(size_t) l.il * g.n_exp + e];
        return i >= 0 && rh_peers[(size_t) i].healthy && !rh_peers[(size_t) i].hdr->dead ? i : -1;
    }

    bool rh_pool_prompt_stage(const Chunk& c, const Layer& l, int T, cudaStream_t s,
                              bool& staged, std::string& err) {
        staged = false;
        if (rh_owners.empty() || !c.flow || chunk_par() || l.mtp || l.nm != 1 ||
            T < 64 || T > rh_pool_prompt_cap) return true;
        const size_t stride = (size_t) g.dim * (rh_pool_prefill_f16 ? sizeof(uint16_t) : sizeof(float));
        const size_t width = (size_t) T * kPicks;
        void* wire = rh_pool_prefill_f16 ? (void*) rh_pool_xh : (void*) rh_pool_x;
        const void* input = rh_pool_prefill_f16 ? (const void*) c.x16 : (const void*) c.x;
        CK(cudaEventRecord(rh_pool_route, s));
        CK(cudaStreamWaitEvent(rh_pool_copy, rh_pool_route, 0));
        CK(cudaMemcpyAsync(wire, input, (size_t) T * stride, cudaMemcpyDeviceToHost, rh_pool_copy));
        CK(cudaMemcpyAsync(rh_pool_ids, c.ridx, width * sizeof(int), cudaMemcpyDeviceToHost, rh_pool_copy));
        CK(cudaMemcpyAsync(rh_pool_w, c.rw, width * sizeof(float), cudaMemcpyDeviceToHost, rh_pool_copy));
        staged = true;
        return true;
    }

    bool rh_pool_prompt_start(const Chunk& c, const Layer& l, int T, std::vector<RhPoolPromptJob>& jobs, std::string& err) {
        const double start = now_ms();
        CK(cudaStreamSynchronize(rh_pool_copy));
        const double staged = now_ms();
        std::vector<int> owner((size_t) l.n_exp, -1);
        bool any = false;
        for (int e : l.host_list) {
            if (l.vs_pin[e] < l.pv_n + c.n_spec) continue;   // already queued on the lead
            owner[(size_t) e] = rh_pool_prompt_owner(c, l, e, T);
            any = any || owner[(size_t) e] >= 0;
        }
        const bool swapping = rh_pool_swap > 0;
        if (swapping)
            any = any || std::any_of(rh_peers.begin(), rh_peers.end(), [](const RhPoolPeer& p) {
                return p.healthy && !p.hdr->dead && p.hdr->prompt_swap_slots;
            });
        if (!any) return true;
        const size_t width = (size_t) T * kPicks;
        const size_t stride = (size_t) g.dim * (rh_pool_prefill_f16 ? sizeof(uint16_t) : sizeof(float));
        const auto* wire = (const uint8_t*) (rh_pool_prefill_f16 ? (const void*) rh_pool_xh : (const void*) rh_pool_x);
        // Count directly from the staged routes so packing needn't wait for the
        // lead's independent GPU sort and shared-expert work.
        std::vector<int> counts((size_t) l.n_exp, 0);
        for (int t = 0; t < T; ++t)
            for (int j = 0; j < l.k_exp; ++j) {
                const int e = rh_pool_ids[(size_t) t * kPicks + j];
                if (e >= 0 && e < l.n_exp) ++counts[(size_t) e];
            }
        std::vector<std::vector<int>> by_peer(rh_peers.size());
        std::vector<std::vector<std::pair<int, int>>> cold(rh_peers.size());
        for (int e : l.host_list) {
            const int i = owner[(size_t) e], v = l.vs_pin[e], nr = counts[(size_t) e];
            if (nr == 0 || v < l.pv_n + c.n_spec) continue;
            if (i >= 0) by_peer[(size_t) i].push_back(e);
            else if (swapping && rh_owners[(size_t) l.il * g.n_exp + e] < 0) {
                const size_t peer = (size_t) (e + l.il) % rh_peers.size();
                const RhPoolPeer& p = rh_peers[peer];
                if (p.healthy && !p.hdr->dead && p.hdr->prompt_swap_slots)
                    cold[peer].push_back({nr, e});
            }
        }
        const double deadline = now_ms() + kHelperWaitMs;
        const unsigned seq = ++rh_pool_prompt_seq;
        std::vector<RhPoolPromptJob> packed(rh_peers.size());
        const auto pack = [&](int index) {
            const size_t i = (size_t) index;
            if (by_peer[i].empty() && cold[i].empty()) return;
            RhPoolPeer& p = rh_peers[i];
            const auto head = p.hdr->head;
            if (head - p.hdr->tail >= kRhJobs) return;
            auto* take = p.base + rh_off_ptake;
            std::memset(take, 0, (size_t) l.n_exp);
            RhPoolPromptJob job{i, 0, 0, 0, 0, deadline, {}, std::vector<int>(width, -1)};
            const auto add = [&](int e, uint8_t kind) {
                take[e] = kind;
                const int v = l.vs_pin[e];
                job.slots.push_back(v);
                job.picks += (uint64_t) counts[(size_t) e];
            };
            for (int e : by_peer[i]) add(e, 1);
            auto& candidates = cold[i];
            std::sort(candidates.begin(), candidates.end(), std::greater<std::pair<int, int>>());
            const size_t swap_count = std::min({candidates.size(), (size_t) rh_pool_swap,
                                                (size_t) p.hdr->prompt_swap_slots});
            for (size_t j = 0; j < swap_count; ++j) add(candidates[j].second, 2);
            job.swaps = swap_count;
            auto* x = p.base + rh_off_px;
            auto* ids = (int*) (p.base + rh_off_pidx);
            auto* w = (float*) (p.base + rh_off_pw);
            for (int t = 0; t < T; ++t) {
                const size_t from = (size_t) t * kPicks;
                bool has = false;
                for (int j = 0; j < l.k_exp; ++j) {
                    const int e = rh_pool_ids[from + j];
                    has = has || (e >= 0 && e < l.n_exp && take[e]);
                }
                if (!has) continue;
                const size_t to = (size_t) job.rows * kPicks;
                std::memcpy(x + (size_t) job.rows * stride, wire + (size_t) t * stride, stride);
                std::memcpy(ids + to, rh_pool_ids + from, (size_t) l.k_exp * sizeof(int));
                std::memcpy(w + to, rh_pool_w + from, (size_t) l.k_exp * sizeof(float));
                job.positions[from] = job.rows++;
            }
            if (job.rows == 0) return;
            job.seq = seq;
            auto* queue = (RhJob*) (p.base + 4096);
            queue[head % kRhJobs] = {l.il, job.rows, job.seq, rh_pool_prefill_f16 ? 2u : 1u};
            std::atomic_thread_fence(std::memory_order_release);
            p.hdr->head = head + 1;
            packed[i] = std::move(job);
        };
        if (rh_pool_packers) rh_pool_packers->run((int) rh_peers.size(), pack);
        else pack(0);
        for (auto& job : packed)
            if (job.rows > 0) jobs.push_back(std::move(job));
        rh_pool_prompt_stage_ms += staged - start;
        rh_pool_prompt_send_ms += now_ms() - staged;
        rh_pool_prompt_layers += !jobs.empty();
        return true;
    }

    bool rh_pool_prompt_join(Dev& d, Chunk& c, const Layer& l, int T, const std::vector<int>& bounds,
                             const std::vector<RhPoolPromptJob>& jobs, std::vector<char>& done, std::string& err) {
        if (jobs.empty()) return true;
        done.assign(bounds.size(), 0);
        const size_t D = g.dim;
        double merge_begin = 0;
        for (const auto& job : jobs) {
            RhPoolPeer& p = rh_peers[job.peer];
            const double wait = now_ms();
            while (p.hdr->pdone != job.seq && !p.hdr->dead && now_ms() < job.deadline)
                std::this_thread::sleep_for(std::chrono::microseconds(20));
            rh_pool_prompt_wait_ms += now_ms() - wait;
            if (p.hdr->pdone != job.seq) {
                p.healthy = false;
                std::fprintf(stderr, "ds4: expert pool: %s missed a prompt job; lead streams its experts\n", p.name.c_str());
                continue;
            }
            std::atomic_thread_fence(std::memory_order_acquire);
            if (merge_begin == 0) merge_begin = now_ms();
            std::memcpy(p.prompt_pos, job.positions.data(), job.positions.size() * sizeof(int));
            CK(cudaMemcpyAsync(rh_pool_pos, p.prompt_pos, job.positions.size() * sizeof(int),
                               cudaMemcpyHostToDevice, d.st));
            if (rh_pool_prefill_f16) {
                CK(cudaMemcpyAsync(rh_pool_yh, p.base + rh_off_pout, (size_t) job.rows * D * sizeof(uint16_t),
                                   cudaMemcpyHostToDevice, d.st));
                helper_add_rows(c.acc, rh_pool_yh, rh_pool_pos, T, g.dim, d.st);
            } else {
                CK(cudaMemcpyAsync(rh_pool_y, p.base + rh_off_pout, (size_t) job.rows * D * sizeof(float),
                                   cudaMemcpyHostToDevice, d.st));
                moe_combine(c.acc, rh_pool_y, rh_pool_pos, rh_pool_ones, T, 1, 0, job.rows, g.dim, d.st);
            }
            for (int slot : job.slots) done[(size_t) slot] = 1;
            if (p.prompt_jobs == 0)
                std::fprintf(stderr, "ds4: expert pool: %s completed its first prompt job (layer %d, %d of %d rows, %llu picks)\n",
                             p.name.c_str(), l.il, job.rows, T, (unsigned long long) job.picks);
            if (job.swaps && !p.prompt_swaps)
                std::fprintf(stderr, "ds4: expert pool: %s completed its first swap job (%llu experts)\n",
                             p.name.c_str(), (unsigned long long) job.swaps);
            p.prompt_swaps += job.swaps;
            ++p.prompt_jobs;
            p.prompt_picks += job.picks;
            rh_pool_prompt_rows += (uint64_t) job.rows;
            rh_pool_prompt_picks += job.picks;
        }
        // The next dispatch synchronizes this same stream before reusing any
        // peer's pinned scatter map or publishing another job to its mailbox.
        if (merge_begin != 0) rh_pool_prompt_merge_ms += now_ms() - merge_begin;
        return true;
    }

    void rh_pool_prompt_report() {
        if (!rh_pool_prompt_layers) return;
        std::fprintf(stderr, "ds4: expert pool prefill: %llu layer chunks; %llu helper rows, %llu picks; "
                             "lead sync/D2H %.0f ms, host dispatch %.0f ms, lead submit %.0f ms, "
                             "waiting for helpers %.0f ms, join/upload %.0f ms\n",
                     (unsigned long long) rh_pool_prompt_layers, (unsigned long long) rh_pool_prompt_rows,
                     (unsigned long long) rh_pool_prompt_picks, rh_pool_prompt_stage_ms, rh_pool_prompt_send_ms, rh_pool_prompt_local_ms,
                     rh_pool_prompt_wait_ms, rh_pool_prompt_merge_ms);
        rh_pool_prompt_layers = rh_pool_prompt_rows = rh_pool_prompt_picks = 0;
        rh_pool_prompt_stage_ms = rh_pool_prompt_send_ms = rh_pool_prompt_local_ms = rh_pool_prompt_wait_ms =
            rh_pool_prompt_merge_ms = 0;
    }

    bool rh_pool_config(size_t devices, std::string& err) {
        const char* pool = std::getenv("DS4_RHELPER_POOL");
        const char* shard = std::getenv("DS4_RHELPER_SHARD");
        if (pool == nullptr && shard == nullptr) return true;
        if (const char* swap = std::getenv("DS4_RHELPER_POOL_SWAP"))
            rh_pool_swap = std::clamp(std::atoi(swap), 0, 64);
        if (const char* path = std::getenv("DS4_RHELPER_RESIDENCY")) rh_pool_residency = path;
#ifdef _WIN32
        (void) devices;
        err = "DS4_RHELPER_POOL is Linux only";
        return false;
#else
        if (devices != 1 || !pk.gguf || o.tp != 1 || o.seqs != 1 || helper_id >= 0 ||
            gg::lane_parity() || !o.remote_part.empty() || part_srv || o.expert_cache) {
            err = "expert pool needs single-device, single-conversation GGUF, no layer split, local helper, "
                  "lane parity or expert cache";
            return false;
        }
        // This is an identity check for compatible workers, not authentication:
        // the launcher passes the same read-only pack to every process.
        rh_pack_id = 14695981039346656037ull;
        for (const char* name : {"ds4.txt", "tensors.txt"}) {
            std::ifstream in(o.pack + "/" + name, std::ios::binary);
            if (!in) {
                err = "expert pool: cannot read pack manifest";
                return false;
            }
            for (char c; in.get(c);)
                rh_pack_id = (rh_pack_id ^ (unsigned char) c) * 1099511628211ull;
        }
        if (shard != nullptr) {
            char extra;
            if (pool != nullptr || !rh_only() || std::sscanf(shard, "%d/%d/%d%c", &rh_pool_shard, &rh_pool_shards,
                                                            &rh_pool_skip, &extra) != 3 ||
                rh_pool_shards < 1 || rh_pool_shards > 16 || rh_pool_shard < 0 ||
                rh_pool_shard >= rh_pool_shards || rh_pool_skip < 0 || rh_pool_skip >= g.n_exp) {
                err = "DS4_RHELPER_SHARD requires an experts-only worker and INDEX/COUNT/SKIP";
                return false;
            }
            return true;
        }
        if (rh_lead || rh_serve) {
            err = "DS4_RHELPER_POOL replaces the single helper setting";
            return false;
        }
        std::istringstream names(pool);
        std::string name;
        while (std::getline(names, name, ',')) {
            if (name.size() < 2 || name[0] != '/' || name.find('/', 1) != std::string::npos ||
                rh_peers.size() == 16 ||
                std::any_of(rh_peers.begin(), rh_peers.end(), [&](const RhPoolPeer& p) { return p.name == name; })) {
                err = "invalid or duplicate DS4_RHELPER_POOL shared memory name";
                return false;
            }
            rh_peers.push_back({name});
        }
        if (!rh_peers.empty()) return true;
        err = "empty DS4_RHELPER_POOL";
        return false;
#endif
    }

    bool rh_pool_connect(std::string& err) {
#ifndef _WIN32
        if (rh_peers.empty()) return true;
        rh_bytes = rh_size();
        const double deadline = now_ms() + 180000;
        rh_owners.assign((size_t) g.nl * g.n_exp, -1);
        for (size_t i = 0; i < rh_peers.size(); ++i) {
            RhPoolPeer& p = rh_peers[i];
            while (now_ms() < deadline && p.base == nullptr) {
                const int fd = ::shm_open(p.name.c_str(), O_RDWR, 0600);
                if (fd >= 0) {
                    struct stat sb{};
                    if (::fstat(fd, &sb) == 0 && sb.st_size == (off_t) rh_bytes) {
                        void* v = ::mmap(nullptr, rh_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
                        if (v != MAP_FAILED) p.base = (uint8_t*) v;
                    }
                    ::close(fd);
                }
                if (p.base == nullptr) std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
            if (p.base == nullptr) {
                err = "expert pool: cannot open " + p.name;
                return false;
            }
            p.hdr = (RhHdr*) p.base;
            while (p.hdr->bits_ready == 0 && p.hdr->dead == 0 && now_ms() < deadline)
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            std::atomic_thread_fence(std::memory_order_acquire);
            if (p.hdr->bits_ready == 0 || p.hdr->dead || p.hdr->magic != kRhPoolMagic ||
                p.hdr->nl != (unsigned) g.nl || p.hdr->n_exp != (unsigned) g.n_exp || p.hdr->dim != (unsigned) g.dim ||
                p.hdr->pad_[0] != (unsigned) rh_pack_id || p.hdr->pad_[1] != (unsigned) (rh_pack_id >> 32)) {
                err = "expert pool: incompatible or failed worker " + p.name;
                return false;
            }
            if (rh_pool_prompt_cap > 0 && !halloc(p.prompt_pos, (size_t) rh_pool_prompt_cap * kPicks, err))
                return false;
            if (rh_pool_pin_outputs && rh_pool_prompt_cap > 0) {
                const size_t bytes = (size_t) rh_pool_prompt_cap * g.dim * (rh_pool_prefill_f16 ? 2 : 4);
                if (cudaHostRegister(p.base + rh_off_pout, bytes, cudaHostRegisterPortable) == cudaSuccess) {
                    p.pinned_out = true;
                } else {
                    (void) cudaGetLastError();
                }
                std::fprintf(stderr, "ds4: expert pool: %s prompt output %s\n", p.name.c_str(),
                             p.pinned_out ? "pinned on lead" : "could not pin; using pageable copy");
            }
            auto* bits = p.base + 4096 + ((sizeof(RhJob) * kRhJobs + 4095) & ~(size_t) 4095);
            size_t n = 0;
            for (const Layer& l : L) {
                if (l.mtp) continue;
                for (int e = 0; e < l.n_exp; ++e) {
                    const size_t ix = (size_t) l.il * g.n_exp + e;
                    if (bits[ix] && l.slot[(size_t) e] < 0 && rh_owners[ix] < 0) {
                        rh_owners[ix] = (int) i;
                        ++n;
                    } else bits[ix] = 0;
                }
            }
            std::atomic_thread_fence(std::memory_order_release);
            p.hdr->lead_ready = 1;
            std::fprintf(stderr, "ds4: expert pool: %s assigned %zu nonresident experts\n", p.name.c_str(), n);
        }
        for (const RhPoolPeer& p : rh_peers) {
            while (p.hdr->helper_ready == 0 && p.hdr->dead == 0 && now_ms() < deadline)
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            if (p.hdr->helper_ready == 0 || p.hdr->dead) {
                err = "expert pool: failed handshake with " + p.name;
                return false;
            }
        }
#else
        (void) err;
#endif
        return true;
    }

    std::vector<RhPoolJob> rh_pool_dispatch(int il, const Req& r, unsigned seq, int T, RhPicks& picks) {
        if (rh_peers.empty() || il >= g.nl || picks.empty()) return {};
        std::vector<RhPicks> by_peer(rh_peers.size());
        picks.erase(std::remove_if(picks.begin(), picks.end(), [&](const auto& pick) {
            const int i = rh_owners[(size_t) il * g.n_exp + pick.first];
            if (i < 0 || !rh_peers[(size_t) i].healthy || rh_peers[(size_t) i].hdr->dead) return false;
            by_peer[(size_t) i].push_back(pick);
            return true;
        }), picks.end());
        std::vector<RhPoolJob> jobs;
        const double deadline = now_ms() + 500;
        for (size_t i = 0; i < by_peer.size(); ++i) {
            RhPicks& own = by_peer[i];
            if (own.empty()) continue;
            RhPoolPeer& p = rh_peers[i];
            const auto h = p.hdr->head;
            if (h - p.hdr->tail >= kRhJobs) {
                picks.insert(picks.end(), own.begin(), own.end());
                continue;
            }
            Req& dst = ((Req*) (p.base + rh_off_reqs))[seq % kRing];
            dst.T = T;
            std::array<bool, kWin> copied{};
            for (int t = 0; t < T; ++t) std::fill_n(dst.ids[t], kPicks, -1);
            for (const auto& pick : own) {
                const int t = pick.second / kPicks, j = pick.second % kPicks;
                if (!copied[t]) {
                    std::memcpy(dst.x[t], r.x[t], (size_t) g.dim * sizeof(float));
                    copied[t] = true;
                }
                dst.ids[t][j] = pick.first;
                dst.w[t][j] = r.w[t][j];
            }
            for (int t = 0; t < T; ++t)
                if (!copied[t]) std::fill_n(dst.x[t], g.dim, 0.0f);
            auto* queue = (RhJob*) (p.base + 4096);
            dst.seq = seq;
            queue[h % kRhJobs] = {il, T, seq, 0};
            std::atomic_thread_fence(std::memory_order_release);
            p.hdr->head = h + 1;
            ++p.jobs;
            jobs.push_back({i, std::move(own), deadline});
        }
        return jobs;
    }

    void rh_pool_join(const Layer& l, const Req& r, Resp& rp, unsigned seq, int T,
                      std::vector<RhPoolJob>& jobs, std::vector<Ent>& ents) {
        const size_t slot = seq % kRing, D = (size_t) g.dim;
        for (auto& job : jobs) {
            RhPoolPeer& p = rh_peers[job.peer];
            const auto* flag = (volatile unsigned*) (p.base + rh_off_flags) + kRing + slot;
            const double start = now_ms();
            while (*flag != seq && !p.hdr->dead && now_ms() < job.deadline)
                std::this_thread::sleep_for(std::chrono::microseconds(10));
            st.helper_ms += now_ms() - start;
            if (*flag != seq) {
                p.healthy = false;  // never reuse this worker's slots after a timeout
                std::fprintf(stderr, "ds4: expert pool: %s stopped answering at %u; CPU fallback\n", p.name.c_str(), seq);
                std::sort(job.picks.begin(), job.picks.end());
                helper_cpu_fallback(l, r, rp, T, job.picks, ents);
                continue;
            }
            std::atomic_thread_fence(std::memory_order_acquire);
            std::array<bool, kWin> used{};
            for (const auto& pick : job.picks) used[pick.second / kPicks] = true;
            const float* y = (const float*) (p.base + rh_off_res) + slot * kWin * D;
            for (int t = 0; t < T; ++t) {
                if (!used[t]) continue;
                for (size_t j = 0; j < D; ++j)
                    rp.part[t][j] = (rp.cpu[t] ? rp.part[t][j] : 0.0f) + y[(size_t) t * D + j];
                rp.cpu[t] = 1;
            }
            if (p.picks == 0)
                std::fprintf(stderr, "ds4: expert pool: %s completed its first job (%zu picks)\n",
                             p.name.c_str(), job.picks.size());
            p.picks += job.picks.size();
            st.helper_experts += (int64_t) job.picks.size();
        }
    }

    void rh_pool_close() {
#ifndef _WIN32
        if (!rh_peers.empty() && !devs.empty() && devs[0].st != nullptr) {
            cudaSetDevice(devs[0].id);
            (void) cudaStreamSynchronize(devs[0].st);
        }
        if (rh_pool_copy != nullptr) {
            (void) cudaStreamSynchronize(rh_pool_copy);
            cudaStreamDestroy(rh_pool_copy);
        }
        if (rh_pool_route != nullptr) cudaEventDestroy(rh_pool_route);
        for (RhPoolPeer& p : rh_peers) {
            if (p.hdr == nullptr) continue;
            if (p.hdr->magic == kRhPoolMagic) p.hdr->quit = 1;
            if (p.pinned_out) cudaHostUnregister(p.base + rh_off_pout);
            ::munmap(p.base, rh_bytes);
            std::fprintf(stderr, "ds4: expert pool: %s %llu jobs, %llu picks answered\n", p.name.c_str(),
                         (unsigned long long) p.jobs, (unsigned long long) p.picks);
            if (p.prompt_jobs)
                std::fprintf(stderr, "ds4: expert pool: %s %llu prompt jobs, %llu prompt picks\n", p.name.c_str(),
                             (unsigned long long) p.prompt_jobs, (unsigned long long) p.prompt_picks);
        }
#endif
    }
