// tests/hy4_read_one_test.cpp - a prompt read between answers on ONE GPU (--parallel N): what rd1_turn tells the serving side.
// The engine's own lines: tools/test_hy4_read_one.py cuts Rd1, rd1_join and rd1_turn out of src/hy4/hy4_model.cu
// (read_one_turn.inc).  Reads of 1 to 6 chunks, stopped at every chunk or not at all, or refused: told after each chunk but
// the last one, then joined once, nothing after it.  No GPU, no model
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <mutex>
#include <string>
#include <vector>

#include "hy4_chats.hpp"

using namespace hy4;

static double now_s() { return 0; }

struct Engine {
    static constexpr int kChunk = 64;
    struct {
        std::mutex mu;
        const ChatJoin* join = nullptr;
    } runner;
    std::vector<int> tokens;
    int64_t end = 0;
    bool refused = false;
    int joined = 0, stop_at = -1;   // (the chunk during which the STOP comes)
    std::atomic<bool> stop{false};
    void chat_bind_all(int) {}
    bool rows_join(ChatJob&&, std::string&) { return ++joined > 0; }
    bool rd_parked() const { return false; }
    bool rows_free_place(int, std::string&) { return true; }
#include "read_one_turn.inc"
    bool rd1_can(int) const { return !refused; }
    bool rd1_chunk(std::string&) {
        if (rd1.done / kChunk == stop_at) stop = true;
        rd1.done += std::min(kChunk, (int) rd1.ids.size() - rd1.done);
        return true;
    }
};

int main() {
    int reads = 0, bad = 0;
    for (int n = 10; n <= 6 * Engine::kChunk; n += 54)
        for (int at = -2; at * Engine::kChunk < n; ++at) {   // (-2: refused, -1: no STOP)
            Engine m;
            m.refused = at == -2;
            m.stop_at = at;
            std::vector<int> got, want;   // (told, then the join as -1000 - read)
            std::atomic<bool> line{true};
            ChatJoin j;
            j.line = &line;
            j.ask = [&](ChatRead& r, bool) {
                line = false;
                r.chat = 1;
                r.ids.assign((size_t) n, 5);
                r.stop = &m.stop;
                return true;
            };
            j.join = [&](const ChatRead&, int read, bool, ChatJob&) {
                got.push_back(-1000 - read);
                return read == n && !m.stop;
            };
            j.told = [&](int read) { got.push_back(read); };
            m.runner.join = &j;
            std::string err;
            bool ok = true;
            for (int i = 0; i < 12; ++i) ok = ok && m.rd1_turn(err);
            const int all = at >= 0 ? std::min(n, (at + 1) * Engine::kChunk) : n;
            for (int a = Engine::kChunk; at != -2 && a < all; a += Engine::kChunk) want.push_back(a);
            want.push_back(at == -2 ? -999 : -1000 - all);
            ++reads;
            if (!ok || got != want || m.joined != (at == -1)) {
                if (++bad <= 5) std::fprintf(stderr, "FAIL %d tokens, STOP at chunk %d: told %zu times\n", n, at, got.size());
            }
        }
    std::printf("hy4_read_one_test: %d reads, %d not as they should: %s\n", reads, bad, bad ? "FAILED" : "OK");
    return bad ? 1 : 0;
}
