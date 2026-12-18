// src/hy4/hy4_rows_check.inc - inside struct Model::Impl: --rows-check (hy4_main's driver, Model::rows_check), tests only.
// One Rows window of several requests' rows against the same rows each alone, every buffer of every layer bitwise: what
// each layer's attention hands on (gp.o, gp.ob, gp.y a row), the cache rows the window wrote (latent rows, the indexer's
// value | gate rows, the pools it completed) and the logits.  No answer runs any of it: rc.on is false outside the check.
// HY4_ROWS_CHECK_FAULT=1..3 plants a fault in the Rows arm (each has to be found): 1 segment 0's attention reads segment
// 1's cache, 2 the first row's position one on, 3 segment 0's first int8 row of q_b's input taken from segment 1's first
struct RowsCheck {
    bool on = false;                 // (capturing: attention() hands its rows over)
    bool rows_arm = false;           // (a Rows arm runs: the planted fault acts)
    int fault = 0;
    int T = 0;                       // (the window's rows: other windows are not the check's)
    std::vector<int> req, k;         // row t's request and its row in that request's segment
    std::map<std::array<int, 4>, std::vector<uint8_t>>* got = nullptr;   // [layer, buffer, request, row] -> bytes
    int att = 0;                     // (attn_rows' calls in the arm: what ran)
} rc;
enum RcBuf { kRcO = 0, kRcOb, kRcY, kRcKv, kRcIvg, kRcPool, kRcLogits, kRcBufs };
static const char* rc_name(int b) {
    static const char* n[kRcBufs] = {"gp.o", "gp.ob", "gp.y", "latent cache row", "indexer row", "pooled keys", "logits"};
    return b >= 0 && b < kRcBufs ? n[b] : "?";
}
// attention()'s rows of a trunk layer of the check's window, into the arm's store
bool rows_check_take(const Layer& l, Gpu& gp, int T, std::string& err) {
    if (!rc.on || rc.got == nullptr || l.ext || l.mtp || l.il < 0 || l.il >= g.n_layer || T != rc.T) return true;
    CK(cudaStreamSynchronize(gp.s));
    const size_t n[3] = {(size_t) l.H * g.kv_lora, (size_t) l.H * g.v_mla, (size_t) g.n_embd};
    const float* src[3] = {gp.o, gp.ob, gp.y};
    for (int b = 0; b < 3; ++b)
        for (int t = 0; t < T; ++t) {
            std::vector<uint8_t>& v = (*rc.got)[{l.il, b, rc.req[(size_t) t], rc.k[(size_t) t]}];
            v.resize(n[b] * sizeof(float));
            CK(cudaMemcpy(v.data(), src[b] + (size_t) t * n[b], v.size(), cudaMemcpyDeviceToHost));
        }
    return true;
}
// the cache rows request i's window writes (positions pos .. pos + rows - 1 at its place, the pools it completes), every
// trunk layer: into got, or (got nullptr) poisoned before an arm - 0xff bytes, F16 NaN - so a row the arm does not write
// is not the arm before's, and a row read before it is written spoils what reads it
bool rows_check_kv(int i, int place, int64_t pos, int rows, std::map<std::array<int, 4>, std::vector<uint8_t>>* got,
                   std::string& err) {
    for (auto& gp : G) {
        CK(cudaSetDevice(gp.dev));
        CK(cudaDeviceSynchronize());
    }
    const size_t kvb = kv_q8 ? k::kv_q8_row_bytes(g.kv_lora, g.rope) : (size_t) g.kv_row() * 2;
    const size_t el = kv_q8 ? 2 : 4, D = (size_t) g.ix_dim;
    for (const Layer& l : L) {
        if (l.ext || l.mtp || l.il < 0 || l.il >= g.n_layer) continue;
        CK(cudaSetDevice(G[(size_t) l.gpu].dev));
        const ChatRows c = place_rows(place, l.il);
        for (int r = 0; r < rows; ++r) {
            const int64_t p = pos + r;
            uint8_t* a = (uint8_t*) c.kv + (size_t) (c.ring > 0 ? p % c.ring : p) * kvb;
            if (!rc_row(got, {l.il, kRcKv, i, r}, a, kvb, err)) return false;
            if (l.ix && !rc_row(got, {l.il, kRcIvg, i, r}, (uint8_t*) c.ivg + (size_t) (p % c.ivr) * 2 * D * el, 2 * D * el,
                                err))
                return false;
        }
        if (!l.ix) continue;
        const SegPools sp = seg_pools(pos, rows, g.ix_kpool);
        for (int64_t q = sp.g0; q < sp.g1; ++q)
            if (!rc_row(got, {l.il, kRcPool, i, (int) (q - sp.g0)}, (uint8_t*) c.pooled + (size_t) q * D * el, D * el, err))
                return false;
    }
    return true;
}
bool rc_row(std::map<std::array<int, 4>, std::vector<uint8_t>>* got, std::array<int, 4> key, uint8_t* a, size_t n,
            std::string& err) {
    if (got == nullptr) {
        CK(cudaMemset(a, 0xff, n));
        return true;
    }
    std::vector<uint8_t>& v = (*got)[key];
    v.resize(n);
    CK(cudaMemcpy(v.data(), a, n, cudaMemcpyDeviceToHost));
    return true;
}
// One Rows window r through the runner's own stages (one GPU: rows_one; the layer split: stage 0, then stage 1 on this
// thread); its logits rows and every segment's cache rows into got
// (req0: the request of segment 0 - a request alone is a Rows of one segment.  fault 2 moves the first row's position)
bool rows_check_rows(const Rows& r0, int req0, std::map<std::array<int, 4>, std::vector<uint8_t>>& got, std::string& err) {
    if (!rows_windows(err)) return false;
    for (int i = 0; i < r0.n; ++i)
        if (!rows_check_kv(req0 + i, r0.seg[i].place, r0.seg[i].pos, r0.seg[i].rows, nullptr, err)) return false;
    Rows r = r0;
    if (rc.fault == 2 && r.n > 1) ++r.row_pos[0];
    RowsBuf& b = rr.b[0];
    b.r = r;
    b.jobs.clear();
    rr.jp.assign((size_t) r.n, WindowPicks());
    for (int i = 0; i < r.n; ++i) {
        b.jobs.push_back(i);
        rr.jp[(size_t) i].pend.assign((size_t) g.n_layer * W * g.n_used, 0);
        rr.jp[(size_t) i].on.assign((size_t) g.n_layer, 0);
    }
    rr.rows_in_use = -1;
    rc.on = rc.rows_arm = true;
    rc.att = 0;
    rc.got = &got;
    rc.T = r.T;
    rc.req.assign((size_t) r.T, 0);
    rc.k.assign((size_t) r.T, 0);
    for (int t = 0; t < r.T; ++t) {
        rc.req[(size_t) t] = req0 + r.row_seg[t];
        rc.k[(size_t) t] = t - r.seg[r.row_seg[t]].first;
    }
    const bool ok = pp.on ? rows_stage0(0, err) && rows_stage1(0, err) : rows_one(0, err);
    rc.on = rc.rows_arm = false;
    rc.got = nullptr;
    b.r = Rows();
    if (!ok) return false;
    const size_t V = (size_t) g.n_vocab;
    for (int t = 0; t < r.T; ++t) {
        std::vector<uint8_t>& v = got[{-1, kRcLogits, rc.req[(size_t) t], rc.k[(size_t) t]}];
        v.resize(V * sizeof(float));
        std::memcpy(v.data(), b.logits + (size_t) t * V, v.size());
    }
    for (int i = 0; i < r0.n; ++i)
        if (!rows_check_kv(req0 + i, r0.seg[i].place, r0.seg[i].pos, r0.seg[i].rows, &got, err)) return false;
    return true;
}
// (attn_rows, check runs only) its calls counted, the planted faults
void rc_count() {
    if (rc.rows_arm) ++rc.att;
}
int rc_att_seg(const Rows& rw, int si) const { return rc.rows_arm && rc.fault == 1 && si == 0 && rw.n > 1 ? 1 : si; }
// fault 3: segment 0's first row of q_b's input takes segment 1's first (its int8 row where the norm made them, else
// its F32 row)
void rc_fault_q8(const Rows& rw, Gpu& gp, bool qr_pre) {
    if (rc.fault != 3 || rw.n < 2) return;
    const size_t K = (size_t) g.q_lora, a = (size_t) rw.seg[0].first, b = (size_t) rw.seg[1].first;
    if (qr_pre) {
        cudaMemcpyAsync(gp.xq + a * K, gp.xq + b * K, K, cudaMemcpyDeviceToDevice, gp.s);
        cudaMemcpyAsync(gp.xd + a * K / 32, gp.xd + b * K / 32, K / 32 * sizeof(float), cudaMemcpyDeviceToDevice, gp.s);
    } else {
        cudaMemcpyAsync(gp.qr + a * K, gp.qr + b * K, K * sizeof(float), cudaMemcpyDeviceToDevice, gp.s);
    }
}

// The check (Model::rows_check): win[i] request i's window (its token, then its drafts) at position pos[i] of place i,
// whose prompt was read alone before.  Arms, one placement, every place back at its window's start in between: A each
// request alone (a Rows of its one segment: the runner's window alone, attn_core on its bound place), B the Rows.  0: B the
// same as A in every buffer, 1: not (the first named), -1: err
int rows_check_run(const std::vector<std::vector<int>>& win, const std::vector<int64_t>& pos, std::string& err) {
    using Got = std::map<std::array<int, 4>, std::vector<uint8_t>>;
    err = chats_why_not();
    if (!err.empty()) {
        err = "rows check: several chats not here: " + err;
        return -1;
    }
    for (const Layer& l : L)
        if (l.res > 0) {
            err = "rows check: KV streaming is on (its rows by position are not checked here)";
            return -1;
        }
    const int N = (int) win.size();
    std::vector<RowWant> want;
    std::vector<int> rows;
    for (int i = 0; i < N; ++i) {
        want.push_back(RowWant{i, i, pos[(size_t) i], win[(size_t) i][0], (int) win[(size_t) i].size() - 1});
        rows.push_back((int) win[(size_t) i].size());
    }
    auto ids = [&win](int base) { return [&win, base](int i, int d) { return win[(size_t) (base + i)][(size_t) d + 1]; }; };
    Rows all;
    err = rows_build(want, rows, 0, ids(0), all);
    if (!err.empty()) {
        err = "rows check: " + err;
        return -1;
    }
    ahead_drop();
    if (!ahead_settle(err)) return -1;
    hot.rec = false;
    rk.p0 = -1;
    const char* fe = std::getenv("HY4_ROWS_CHECK_FAULT");
    rc.fault = fe != nullptr ? std::atoi(fe) : 0;
    std::string sizes;
    for (int i = 0; i < N; ++i) sizes += (i ? "+" : "") + std::to_string(rows[(size_t) i]);
    const std::string planted = rc.fault ? ", planted fault " + std::to_string(rc.fault) : "";
    std::printf("rows check: %d segments of rows %s in one window, %s%s\n", N, sizes.c_str(),
                pp.on ? "two stages" : "one GPU", planted.c_str());
    Got A, B;
    int a_att = 0;
    for (int i = 0; i < N; ++i) {
        Rows one;
        err = rows_build({want[(size_t) i]}, {rows[(size_t) i]}, 0, ids(i), one);
        if (!err.empty() || !rows_check_rows(one, i, A, err)) {
            rc.fault = 0;
            return -1;
        }
        a_att += rc.att;
    }
    const bool ok = rows_check_rows(all, 0, B, err);
    const int b_att = rc.att;
    const int fault = rc.fault;
    rc.fault = 0;
    if (!ok) return -1;
    std::printf("rows check: attn_rows ran alone %d, in the Rows %d of %d layers\n", a_att, b_att, g.n_layer);
    if (a_att != 0 || b_att != g.n_layer) {
        err = "rows check: the arms did not run as asked (alone 0, the Rows all layers)";
        return -1;
    }
    const char* dump = std::getenv("HY4_ROWS_CHECK_DUMP");
    auto put = [&](const std::string& name, const std::vector<uint8_t>& v) {
        if (dump == nullptr || !*dump) return;
        if (FILE* f = std::fopen((std::string(dump) + "/" + name).c_str(), "wb")) {
            std::fwrite(v.data(), 1, v.size(), f);
            std::fclose(f);
        }
    };
    std::string first;
    int bad_rows = 0;
    int layer = -2, n = 0, nd = 0;
    auto line = [&] {
        if (layer >= -1)
            std::printf("rows check: %s: %d rows, %d differ\n",
                        layer < 0 ? "logits" : ("layer " + std::to_string(layer)).c_str(), n, nd);
    };
    for (int pass = 0; pass < 2; ++pass)   // (the layers in order, the logits last: the first difference is the earliest)
    for (const auto& [key, v] : A) {
        if ((key[0] < 0) != (pass == 1)) continue;
        if (key[0] != layer) {
            line();
            layer = key[0], n = nd = 0;
        }
        ++n;
        const auto it = B.find(key);
        if (it != B.end() && it->second == v) continue;
        ++nd, ++bad_rows;
        const std::string where = (key[0] < 0 ? std::string("logits") : "layer " + std::to_string(key[0])) + " row " +
                                  std::to_string(all.seg[key[2]].first + key[3]) + " (request " +
                                  std::to_string(key[2]) + ", its row " + std::to_string(key[3]) + ") " +
                                  rc_name(key[1]);
        if (first.empty()) first = where;
        const std::string f = "L" + std::to_string(key[0]) + "-b" + std::to_string(key[1]) + "-q" +
                              std::to_string(key[2]) + "-k" + std::to_string(key[3]);
        put(f + "-alone.bin", v);
        if (it != B.end()) put(f + "-rows.bin", it->second);
    }
    line();
    if (B.size() != A.size() && first.empty()) first = "the Rows arm holds other rows";
    if (!first.empty()) {
        std::printf("ROWS CHECK DIFFERENT: %s (%d rows in all%s)\n", first.c_str(), bad_rows,
                    fault ? (", planted fault " + std::to_string(fault)).c_str() : "");
        return 1;
    }
    std::printf("ROWS CHECK SAME: %zu rows an arm (attention out, cache rows, logits)\n", A.size());
    return 0;
}
