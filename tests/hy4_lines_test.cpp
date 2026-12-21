// maya-hy4 --serve's stdin (src/hy4/hy4_lines.hpp): a STOP or WRAP reaches the request it was sent after, also one that
// still waits (it was lost: the request cleared it as it began), and no other.
#include "../src/hy4/hy4_lines.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

int main() {
    std::string l;
    {   // a request that runs
        hy4::Lines in;
        in.take("GEN 1 5");
        CHECK(in.next(l) && l == "GEN 1 5" && !in.stop.load() && !in.wrap.load());
        in.take("WRAP");
        CHECK(in.wrap.load() && !in.stop.load());
        in.take("STOP 7");
        CHECK(in.stop.load());
        in.take("GEN 2 5");   // (the next one starts without them)
        CHECK(in.stop.load() && in.wrap.load());
        CHECK(in.next(l) && l == "GEN 2 5" && !in.stop.load() && !in.wrap.load());
    }
    {   // sent and stopped while the one before it is being ended: not lost, and the one after it runs
        hy4::Lines in;
        in.take("GEN 1 5");
        CHECK(in.next(l));
        in.take("GEN 2 5");
        in.take("STOP");
        CHECK(!in.stop.load());
        in.take("GEN 3 5");
        in.take("WRAP");
        CHECK(in.next(l) && l == "GEN 2 5" && in.stop.load() && !in.wrap.load());
        CHECK(in.next(l) && l == "GEN 3 5" && !in.stop.load() && in.wrap.load());
    }
    {   // one that comes after the answer's end stops nothing later
        hy4::Lines in;
        in.take("STOP");
        in.take("GEN 1 5");
        CHECK(in.next(l) && !in.stop.load());
    }
    {   // waiting() takes nothing and loses nothing
        hy4::Lines in;
        CHECK(!in.waiting());
        in.take("STOP");
        CHECK(!in.waiting());
        in.take("GEN 1 5");
        in.take("STOP");
        CHECK(in.waiting() && in.waiting() && in.next(l) && l == "GEN 1 5" && in.stop.load() && !in.waiting());
        in.take("QUIT");
        CHECK(in.waiting() && in.next(l) && l == "QUIT" && !in.waiting());
        in.end();
        CHECK(in.waiting() && !in.next(l));
    }
    {   // several at once: a STOP reaches its own request, running, waiting or not read yet, and no other
        hy4::Lines in;
        in.several = true;
        hy4::Lines::Flags a, b, c, d;
        CHECK(!in.line_waits.load());
        in.take("GEN 1 rid=1 5");
        CHECK(in.line_waits.exchange(false) && in.try_next(l) && l == "GEN 1 rid=1 5" && !in.try_next(l));
        in.join(1, &a);
        in.take("GEN 2 rid=2 5");
        in.take("STOP 1");
        CHECK(a.stop.load() && !a.wrap.load());
        in.leave(1);
        in.take("GEN 3 rid=3 5");
        in.take("STOP 3");   // (it still waits)
        CHECK(in.try_next(l));
        in.join(2, &b);
        CHECK(!b.stop.load() && in.try_next(l));
        in.join(3, &c);
        CHECK(c.stop.load() && !b.stop.load());
        in.line_waits.store(false);
        hy4::Lines::Flags w;   // (read and waiting for a conversation: its STOP wakes the loop, nobody else looks at it)
        in.join(7, &w);
        CHECK(!in.line_waits.load());
        in.take("STOP 7");
        CHECK(w.stop.load() && !b.stop.load() && in.line_waits.load());
        in.leave(7);
        in.leave(3);
        in.take("STOP 1");   // (ended long ago)
        CHECK(!b.stop.load());
        in.line_waits.store(false);
        in.take("GEN 4 rid=4 5");
        in.take("STOP");   // (all: the running one and the waiting one)
        CHECK(b.stop.load() && in.line_waits.load() && in.try_next(l));
        in.join(4, &d);
        CHECK(d.stop.load() && !d.wrap.load());
        in.take("WRAP");
        hy4::Lines::Flags e;
        in.join(5, &e);
        CHECK(d.wrap.load() && e.wrap.load() && !e.stop.load());
    }
    {   // the reader's thread: lines cut anywhere, \r\n, the end with lines still waiting.  (Its thread is detached: never freed)
        static hy4::Lines& in = *new hy4::Lines;
        const std::string all = "GEN 1 5\r\nSTOP\nGEN 2 5\nQUIT\n";
        auto at = std::make_shared<size_t>(0);
        in.start([all, at](char* p, size_t n) -> long {
            const size_t k = std::min<size_t>({n, (size_t) 3, all.size() - *at});
            std::memcpy(p, all.data() + *at, k);
            *at += k;
            return (long) k;
        });
        CHECK(in.next(l) && l == "GEN 1 5");
        CHECK(in.next(l) && l == "GEN 2 5" && in.next(l) && l == "QUIT" && !in.next(l));
    }
    {   // several at once, for the thread checker: two threads look at their requests' flags and send lines out while a third
        // brings requests, STOPs and one for all.  A STOP is seen by its own request, whichever side comes first
        static hy4::Lines& in = *new hy4::Lines;
        in.several = true;
        constexpr int kN = 400;
        std::atomic<int> missed{0}, ended{0};
        std::thread bring([&] {
            for (int i = 0; i < 2 * kN; ++i) {
                while (i - ended.load() > 100) std::this_thread::yield();   // (Lines remembers 256 STOPs that came early)
                in.take("GEN 9 rid=" + std::to_string(i) + " 5");
                in.take("STOP " + std::to_string(i));
            }
        });
        std::mutex out;
        long long written = 0;
        auto write = [&](int side) {
            for (int i = 0; i < kN; ++i) {
                const int rid = 2 * i + side;
                hy4::Lines::Flags f;
                in.join(rid, &f);
                for (long n = 0; !f.stop.load(); ++n) {
                    if (n > 5000000) {
                        ++missed;
                        break;
                    }
                    if (in.line_waits.exchange(false)) {
                        std::string x;
                        (void) in.try_next(x);
                    }
                    std::lock_guard<std::mutex> lk(out);
                    ++written;
                }
                in.leave(rid);
                ++ended;
            }
        };
        std::thread a([&] { write(0); }), b([&] { write(1); });
        bring.join();
        a.join();
        b.join();
        CHECK(missed.load() == 0 && ended.load() == 2 * kN);
    }
    std::puts("hy4_lines_test: ok");
    return 0;
}
