// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/test-runner.md
// PAUSE keep during a multi-slot prompt append (docs/maya-core/PROTOCOL.md, section 7).
#include "q4_fake_backend.h"
#include "q4_serve.h"

#include <atomic>
#include <cstdio>
#include <future>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {
using tokens = std::vector<int32_t>;
using bytes = std::vector<uint8_t>;
int failures = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); ++failures; } } while (0)

const tokens a{10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21};
const tokens sibling{42, 43, 44, 45, 46, 47, 48};
const tokens b{60, 61, 62, 63, 64};

struct gated_backend final : q4::backend {
    q4test::fake_backend fake;
    std::promise<void> entered, resume;
    bool short_on_cancel = false;
    bool gated = false, saw_cancel = false;
    int64_t committed = 0;

    q4::append_result append(int32_t s, const q4::seq_input &in, const q4::append_options &opt) override {
        // A's second chunk. Use the fake's progress callback so the actual backend state,
        // n_done and any snapshots all describe exactly the same committed prefix.
        if (gated || in.n != 4 || in.tokens[0] != a[4] || seq_len(s) != 4) return fake.append(s, in, opt);
        gated = true;
        auto part = opt;
        part.chunk = 2;
        part.progress = [&](int64_t done, int64_t total) {
            if (done == total) return true;
            entered.set_value();
            resume.get_future().wait();
            saw_cancel = opt.cancel && opt.cancel->load();
            return !(short_on_cancel && saw_cancel);
        };
        auto result = fake.append(s, in, part);
        committed = seq_len(s);
        return result;
    }

    const q4::backend_info &info() const override { return fake.info(); }
    q4::backend_memory memory() const override { return fake.memory(); }
    q4::backend_counters counters() const override { return fake.counters(); }
    int32_t seq_new() override { return fake.seq_new(); }
    void seq_free(int32_t s) override { fake.seq_free(s); }
    void seq_clear(int32_t s) override { fake.seq_clear(s); }
    void seq_copy(int32_t from, int32_t to) override { fake.seq_copy(from, to); }
    int64_t seq_len(int32_t s) const override { return fake.seq_len(s); }
    q4::restore_point rp_take(int32_t s) override { return fake.rp_take(s); }
    void rp_free(int32_t r) override { fake.rp_free(r); }
    void seq_restore(int32_t s, int32_t r) override { fake.seq_restore(s, r); }
    bool state_io() const override { return true; }
    void seq_write(int32_t s, bytes &out) const override { fake.seq_write(s, out); }
    void seq_read(int32_t s, const uint8_t *p, size_t n) override { fake.seq_read(s, p, n); }
    void rp_write(int32_t r, bytes &out) const override { fake.rp_write(r, out); }
    q4::restore_point rp_read(const uint8_t *p, size_t n) override { return fake.rp_read(p, n); }
};

std::string gen(int rid, int slot, const tokens &ids) {
    std::ostringstream line;
    line << "GEN 8 rid=" << rid << " slot=" << slot << " keep=1 temp=0 logit_bias=1:-100,2:-100 ";
    for (size_t i = 0; i < ids.size(); ++i) line << (i ? "," : "") << ids[i];
    return line.str() + "\n";
}

tokens cold(const tokens &prompt) {
    return q4test::fake_greedy(prompt, 96, 8, {{1, -100.0f}, {2, -100.0f}});
}

struct reply {
    tokens generated;
    std::string finish;
    int reused = -1, dones = 0;
};

void collect(q4test::pipe_out &out, std::map<int, reply> &replies, int remaining) {
    q4test::pipe_out::line line;
    while (remaining > 0) {
        if (!out.next(line)) {
            std::fprintf(stderr, "line %d: missing DONE\n", __LINE__);
            ++failures;
            return;
        }
        std::istringstream fields(line.text);
        std::string kind;
        int rid = 0;
        fields >> kind;
        if (kind != "T" && kind != "DONE") {
            CHECK(kind != "ERR");
            continue;
        }
        CHECK(fields >> rid);
        auto &r = replies[rid];
        CHECK(r.dones == 0);
        if (kind == "T") {
            int32_t t = -1;
            CHECK(fields >> t);
            r.generated.push_back(t);
        } else {
            std::string skip;
            int count = -1;
            CHECK(fields >> count >> skip >> skip >> skip >> r.finish >> skip >> skip >> r.reused);
            CHECK(count == static_cast<int>(r.generated.size()));
            ++r.dones;
            --remaining;
        }
    }
}

void exercise(const std::string &control, bool short_return, int expected_reuse, const std::string &reason) {
    gated_backend be;
    be.short_on_cancel = short_return;
    q4::serve_options opt;
    opt.parallel = 2;
    opt.prefill_chunk = 4;
    opt.keep_max = 0;
    opt.end_ids = {1, 2};
    q4test::pipe_in input;
    q4test::pipe_out output;
    std::istream in(&input);
    std::ostream out(&output);
    std::ostringstream log;
    q4::serve_session session(be, opt, in, out, log);
    int rc = -1;
    std::thread worker([&] { rc = session.run(); });

    input.write(gen(1, 0, a) + gen(2, 1, sibling));
    be.entered.get_future().wait();  // Barrier 1: after the round's halt check, inside append.
    if (!control.empty()) input.write(control + "\n");
    CHECK(input.wait_drained());     // Barrier 2: the reader applied the control to rid 1.
    be.resume.set_value();

    std::map<int, reply> replies;
    collect(output, replies, 2);
    // B replaces the live sequence in slot 0. With keep_max=0 only a pin survives.
    input.write(gen(3, 0, b));
    collect(output, replies, 1);
    tokens again = a;
    again.push_back(22);
    input.write(gen(4, 0, again));
    collect(output, replies, 1);
    input.write("QUIT\n");
    worker.join();
    CHECK(rc == 0 && output.queued() == 0);
    CHECK(be.saw_cancel == !control.empty());
    CHECK(be.committed == (short_return ? 6 : 8));
    CHECK(replies.size() == 4);
    for (int rid = 1; rid <= 4; ++rid) CHECK(replies[rid].dones == 1);
    if (control.empty()) {
        CHECK(replies[1].finish == "length" && replies[1].generated == cold(a));
    } else {
        CHECK(replies[1].finish == "cancel" && replies[1].generated.empty());
        CHECK(log.str().find("cancel (" + reason + ")") != std::string::npos);
    }
    CHECK(replies[2].finish == "length" && replies[2].generated == cold(sibling));
    CHECK(replies[3].reused == 0 && replies[3].finish == "length" && replies[3].generated == cold(b));
    CHECK(replies[4].finish == "length" && replies[4].generated == cold(again));
    CHECK(replies[4].reused == expected_reuse);
    std::printf("%s %s: committed=%lld reused=%d expected=%d\n", control.empty() ? "normal" : control.c_str(),
                short_return ? "short" : "full", static_cast<long long>(be.committed), replies[4].reused, expected_reuse);
}
}  // namespace

int main() {
    exercise("PAUSE 1 keep", true, 6, "PAUSE keep");
    exercise("STOP 1", true, 0, "STOP");
    exercise("PAUSE 1 keep", false, 8, "PAUSE keep");  // Next round consumes the halt.
    exercise("", false, 0, "");
    return failures ? 1 : 0;
}
