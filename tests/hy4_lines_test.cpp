// maya-hy4 --serve's stdin (src/hy4/hy4_lines.hpp): a STOP or WRAP reaches the request it was sent after, also one that
// still waits (it was lost: the request cleared it as it began), and no other.
#include "../src/hy4/hy4_lines.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>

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
    std::puts("hy4_lines_test: ok");
    return 0;
}
