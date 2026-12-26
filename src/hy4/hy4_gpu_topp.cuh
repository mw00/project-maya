#if defined(__CUDACC__) && !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
bool Model::gpu_topp() const { return m->h_topk && m->h_samp && !has_draft() && n_seq() == 1; }

static __global__ void topp_mass(const float* logits, int n, int start, float t, ToppCut cut, double* out) {
    __shared__ double mass[256], ranks[256];
    const int lane = threadIdx.x;
    double z = 0;
    int rank = 0;
    if (lane < cut.count) {
        const int i = cut.ids[lane] - start;
        if (i >= 0 && i < n && logits[i] != cut.values[lane]) z = -INFINITY;
    }
    for (int i = lane; i < n; i += 256) {
        const float x = logits[i];
        if (x == -INFINITY || x < cut.floor) continue;
        const float v = __fdiv_rn(x, t);
        if (!isfinite(v) || x > cut.mx || v > cut.best) { z = -INFINITY; continue; }
        z += exp(double(__fsub_rn(v, cut.best)));
        rank += v > cut.last || (v == cut.last && start + i <= cut.id);
    }
    mass[lane] = z;
    ranks[lane] = rank;
    for (int stride = 128; stride; stride >>= 1) {
        __syncthreads();
        if (lane < stride) {
            mass[lane] += mass[lane + stride];
            ranks[lane] += ranks[lane + stride];
        }
    }
    if (!lane) { out[0] = mass[0]; out[1] = ranks[0]; }
}

bool Model::forward_topp(int tok, int64_t pos, float t, float p, ToppList& c, float* row, std::string& err) {
    const SampleSpec ss{t, 0, 0, 64};  // Extract candidates only. No seed or draw.
    if (!forward(&tok, 1, pos, 1, nullptr, err, &ss)) return false;
    const int lead = m->head_tp && m->head_member(), peers = m->head_tp ? m->tp - lead : 0;
    auto gpu = [&](int i) -> Gpu& { return m->G[i == peers ? m->head_gpu : m->mem[i + lead]]; };
    auto start = [&](int i) { return i * m->head_rows; };
    auto width = [&](int i) { return i == peers ? vocab() - start(i) : m->head_rows; };
    // One live row out of W. The double-aligned result stays on the producing stream's device.
    static_assert(W >= 6);
    auto result = [&](int i) { return reinterpret_cast<double*>(gpu(i).logits + 2ULL * width(i)); };
    int saved;
    CK(cudaGetDevice(&saved));
    cudaError_t first = cudaSuccess;
    auto check = [&](cudaError_t rc) { if (first == cudaSuccess) first = rc; return rc == cudaSuccess; };
    bool hit = false;
    ToppCut cut{};
    if (row_topk(0, c) && topp_propose(c, t, vocab(), cut)) {
        int issued = 0, rank = 0;
        double z = 0;
        for (int i = 0; i <= peers; ++i) {
            auto& gp = gpu(i);
            if (!check(cudaSetDevice(gp.dev))) break;
            topp_mass<<<1, 256, 0, gp.s>>>(gp.logits, width(i), start(i), t, cut, result(i));
            ++issued;
            if (!check(cudaGetLastError())) break;
        }
        // Always drain all issued streams, even after a failed launch or device switch.
        for (int i = 0; i < issued; ++i) {
            check(cudaSetDevice(gpu(i).dev));
            check(cudaStreamSynchronize(gpu(i).s));
            double part[2];
            if (first != cudaSuccess || !check(cudaMemcpy(part, result(i), sizeof(part), cudaMemcpyDeviceToHost))) continue;
            z += part[0];
            rank += (int) part[1];
        }
        hit = first == cudaSuccess && topp_certify(c, t, p, z, rank);
    }
    if (!hit) c.clear();
    for (int i = 0; !hit && i <= peers && first == cudaSuccess; ++i) {
        if (!check(cudaSetDevice(gpu(i).dev))) break;
        check(cudaMemcpy(row + start(i), gpu(i).logits, width(i) * sizeof(float), cudaMemcpyDeviceToHost));
    }
    check(cudaSetDevice(saved));
    if (first != cudaSuccess) { c.clear(); err = std::string("GPU nucleus: ") + cudaGetErrorString(first); return false; }
    return true;
}
#else
bool Model::gpu_topp() const { return false; }
bool Model::forward_topp(int, int64_t, float, float, ToppList&, float*, std::string&) { return false; }
#endif
