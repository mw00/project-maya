// Unit tests for GLM link-mode helper health tracking and fault injection (CPU only).
// Prints PASS and exits 0 on success, or prints the failed check line and exits 1.
#include "../src/core/glm_helper_health.hpp"

#include <cstdlib>
#include <iostream>
#include <string>

using namespace maya::core::glmhh;

static int bad = 0;
#define CHECK(c) do { if (!(c)) { std::cerr << "FAIL line " << __LINE__ << ": " #c "\n"; ++bad; } } while (0)

int main() {
    // 1. Healthy state leaves err untouched and returns true.
    {
        std::atomic<bool> failed{false};
        std::string err = "untouched";
        CHECK(ok(failed, "", err));
        CHECK(err == "untouched");
    }
    // 2. First failure logs once and remains sticky across subsequent calls and error checks.
    {
        std::FILE* f = std::tmpfile();
        CHECK(f != nullptr);
        if (f == nullptr) return 1;
        std::atomic<bool> failed{false};
        std::string slot;
        CHECK(mark_failed(failed, slot, "glm link window: a helper expert outside the shared RAM tier", f));
        CHECK(!mark_failed(failed, slot, "second failure", f));
        CHECK(slot == "glm link window: a helper expert outside the shared RAM tier");
        CHECK(failed.load());
        std::rewind(f);
        char buf[512] = {};
        const size_t n = std::fread(buf, 1, sizeof buf - 1, f);
        std::fclose(f);
        CHECK(n > 0);
        CHECK(std::string(buf) == "glm helper link: FAILED: glm link window: a helper expert outside the shared RAM tier\n");
        std::string err;
        CHECK(!ok(failed, slot, err));
        CHECK(err == "glm helper link: FAILED: glm link window: a helper expert outside the shared RAM tier");
        CHECK(!ok(failed, slot, err));
        std::string err2;
        CHECK(!ok(failed, "", err2));
        CHECK(err2.rfind(kFailedPrefix, 0) == 0);
    }
    // 3. Fault injector fires once on the 1-based N-th call and stays disabled for non-positive or null inputs.
    {
        Fault off;
        for (int i = 0; i < 5; ++i) CHECK(!off.hit());
        for (const char* v : {static_cast<const char*>(nullptr), "", "0", "-3"}) {
            Fault f(v);
            for (int i = 0; i < 5; ++i) CHECK(!f.hit());
        }
        Fault third("3");
        CHECK(!third.hit());
        CHECK(!third.hit());
        CHECK(third.hit());
        CHECK(!third.hit());
        CHECK(third.at == 3);
    }
    // 4. Local-error callers (token, window, prefill thread) preserve the first error without overwriting slot.
    {
        std::FILE* f = std::tmpfile();
        CHECK(f != nullptr);
        if (f == nullptr) return 1;
        std::atomic<bool> failed{false};
        std::string shared;
        std::string thread_err = "glm helper: the prompt exchange failed";
        CHECK(mark_failed(failed, shared, thread_err, f));
        std::string again = "later";
        CHECK(!mark_failed(failed, shared, again, f));
        CHECK(shared == "glm helper: the prompt exchange failed");
        std::string err;
        CHECK(!ok(failed, shared, err) && err == "glm helper link: FAILED: glm helper: the prompt exchange failed");
        // Direct slot reference form remains compatible with mark_failed().
        std::atomic<bool> failed2{false};
        std::string slot2 = "slot error";
        CHECK(mark_failed(failed2, slot2, slot2, f));
        CHECK(slot2 == "slot error" && failed2.load());
        // Empty reason still records a non-empty fallback message.
        std::atomic<bool> failed3{false};
        std::string slot3;
        CHECK(mark_failed(failed3, slot3, slot3, f));
        CHECK(!slot3.empty());
        std::rewind(f);
        char buf[512] = {};
        std::fread(buf, 1, sizeof buf - 1, f);
        std::fclose(f);
        int lines = 0;
        for (const char* q = buf; *q; ++q) lines += *q == '\n';
        CHECK(lines == 3);
    }
    // 5. Fault counter spans token, window, and prefill paths uniformly.
    {
        Fault k("2");
        CHECK(!k.hit());
        CHECK(k.hit());
        CHECK(!k.hit());
        Fault off(std::getenv("MAYA_GLM_HELPER_FAULT_INJECT_UNSET_FOR_TEST"));
        CHECK(!off.hit() && off.at == 0);
    }
    if (bad) return 1;
    std::cout << "PASS\n";
    return 0;
}
