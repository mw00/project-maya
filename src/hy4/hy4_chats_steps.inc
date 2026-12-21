// src/hy4/hy4_chats_steps.inc - inside struct Model::Impl, for tests alone (ChatRun::kSerial, kShuffle): the steps of
// hy4_chats_run.inc one after another on one thread, in the order the chats came or in a random one with garbage in between
    // Everything that belongs to no chat filled with garbage, the free windows' buffers too: a value one chat left for another
    // shows at once.  `stage`'s GPU is idle and no window is inside that stage
    bool chat_poison(int stage, std::string& err) {
        constexpr int kFill = 255;
        Gpu& gp = G[(size_t) (stage ? pp.g1 : pp.g0)];
        CK(cudaSetDevice(gp.dev));
        CK(cudaDeviceSynchronize());   // (every stream of it: the side ones too)
        size_t n = gp.arena_b;   // (not the staging slots at its end: a prompt's)
        if (gp.stage && (uint8_t*) gp.stage >= gp.arena && (uint8_t*) gp.stage < gp.arena + gp.arena_b)
            n = (size_t) ((uint8_t*) gp.stage - gp.arena);
        CK(cudaMemset(gp.arena, kFill, n));
        CK(cudaDeviceSynchronize());   // (cudaMemset returns before it is done, and no stream of the engine waits for it)
        StageHost& S = sh[stage];
        if (S.h_ids) std::memset(S.h_ids, kFill, sizeof(int) * W * 16);
        if (S.h_w) std::memset(S.h_w, kFill, sizeof(float) * W * 16);
        if (S.h_lat) std::memset(S.h_lat, kFill, sizeof(float) * W * g.n_lat);
        if (S.h_cpu) std::memset(S.h_cpu, kFill, sizeof(float) * W * g.n_lat);
        if (stage == 0) {
            if (runner.rows_in_use >= 0) CK(cudaEventSynchronize(runner.w[(size_t) runner.rows_in_use].ev_read));
            std::memset(h_x, kFill, sizeof(float) * W * g.n_embd);
            rk.p0 = -1;
            return true;
        }
        std::memset(df.h_pos, kFill, sizeof(int) * W);
        std::memset(df.h_emb, kFill, sizeof(float) * W * g.n_embd);
        for (float* p : {df.x, df.h}) CK(cudaMemset(p, kFill, sizeof(float) * W * g.n_embd));
        CK(cudaMemset(df.keys, kFill, sizeof(int) * (size_t) df.n * W * df.ldk));
        CK(cudaMemset(df.nk, kFill, sizeof(int) * (size_t) df.n * W));
        CK(cudaDeviceSynchronize());
        return true;
    }
    // one step at a time on this thread.  Shuffled: any chat that can go on, in an order the seed gives, stage 1's three
    // steps apart from each other, with garbage before each
    bool chats_steps(std::vector<ChatJob>& jobs, bool shuffle, uint64_t seed, std::string& err) {
        std::mt19937_64 rng(seed);
        std::vector<int> at(jobs.size(), 3);   // (the next step: 0 stage 0, 1 stage 1, 2 accept, 3 draft)
        size_t turn = 0;
        for (;;) {
            std::vector<size_t> can;
            for (size_t i = 0; i < jobs.size(); ++i)
                if (!jobs[i].ended && !jobs[i].parked) can.push_back(i);
            if (can.empty()) return true;
            const size_t i = shuffle ? can[rng() % can.size()] : can[turn % can.size()];
            ChatJob& j = jobs[i];
            ChatWin& w = runner.w[(size_t) j.chat];
            for (int n = shuffle ? 1 : 4; n > 0 && !j.ended && !j.parked; --n) {
                const int step = at[i];
                t_pp_stage = step != 0;
                bool ok = !shuffle || step == 2 || chat_poison(step != 0, err);
                if (ok)
                    ok = step == 0   ? chat_stage0(w, err)
                         : step == 1 ? chat_stage1(w, err)
                         : step == 2 ? chat_accept(w, j, err)
                                     : chat_draft(w, j, err);
                t_pp_stage = 0;
                if (ok && shuffle && step != 2) {   // (a kernel's fault named at its own step)
                    ok = cudaDeviceSynchronize() == cudaSuccess && !k::errors();
                    if (!ok && err.empty()) err = "a kernel failed";
                }
                if (!ok) {
                    static const char* what[4] = {"its first GPU's layers", "its second GPU's layers", "the accept", "its draft step"};
                    name_fault(err);
                    err = "chat " + std::to_string(j.chat) + ", round " + std::to_string(j.rounds) + ", " + what[step] + " (a window of " +
                          std::to_string(w.T) + " at " + std::to_string(w.p0) + "): " + err;
                    return false;
                }
                // (kFaultMove)
                if (chat_break == kFaultMove && step == 0 && runner.broke++ == 4 && !hot_rebalance(hot.max_swaps, err)) return false;
                at[i] = (step + 1) % 4;
            }
            ++turn;
        }
    }
