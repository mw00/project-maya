// src/hy4/hy4_chats_probe.inc - end of hy4_model.cu: what hy4_chats_probe.hpp declares
std::vector<uint32_t> ChatsProbe::picks(const Model& m) { return m.m->hot.on ? m.m->hot.win : std::vector<uint32_t>(); }
int ChatsProbe::layers(const Model& m) { return m.m->g.n_layer; }
bool ChatsProbe::staged(const Model& m) { return m.m->pp.on; }
uint64_t ChatsProbe::place(const Model& m) { return m.m->scores_hash(Model::Impl::slots_hash(m.m->L, Model::Impl::kFnv)); }
bool ChatsProbe::spoil_row(Model& m, int64_t a, int64_t b, std::string& err) {
    Model::Impl& x = *m.m;
    for (auto& l : x.L) {
        if (!l.swa || l.ring <= 0) continue;
        const size_t rb = x.kv_rb();
        uint8_t* const kv = (uint8_t*) l.kv;
        if (cudaSetDevice(x.G[(size_t) l.gpu].dev) == cudaSuccess &&
            cudaMemcpy(kv + (size_t) (a % l.ring) * rb, kv + (size_t) (b % l.ring) * rb, rb, cudaMemcpyDeviceToDevice) == cudaSuccess)
            return true;
        err = "a row's copy failed";
        return false;
    }
    err = "no sliding-window layer";
    return false;
}
