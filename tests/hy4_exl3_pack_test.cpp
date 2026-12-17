// tests/hy4_exl3_pack_test.cpp - the EXL3 experts' lines of tensors.txt (src/hy4/hy4_exl3_pack.hpp): a good pack at
// K 1.5, 2, 2.5 and 3 and one with another K in each layer, the experts in text order (0, 1, 10, 11, 2 ...) on odd
// addresses, and each fault refused.
#include "../src/hy4/hy4_exl3_pack.hpp"

#include <cstdio>
#include <functional>

using namespace hy4;

static int fails = 0;
static void ok(bool c, const std::string& what) {
    if (!c) ++fails, std::printf("FAIL %s\n", what.c_str());
}

static constexpr int kExp = 12, kLat = 256, kFf = 384, kFirst = 1, kLayers = 4;

struct Made {
    std::vector<std::string> lines;
    std::vector<size_t> files;
    std::vector<uint64_t> at;   // [layer - kFirst][expert]
    std::vector<size_t> bytes;   // [layer - kFirst]
};

static Made make(const std::vector<int>& k2s) {   // (the layers' K in turn)
    Made m;
    m.at.assign((size_t) (kLayers - kFirst) * kExp, 0);
    std::vector<std::pair<std::string, int>> order;   // (the files' order: by text)
    for (int e = 0; e < kExp; ++e) order.emplace_back(std::to_string(e), e);
    std::sort(order.begin(), order.end());
    for (int il = kFirst; il < kLayers; ++il) {
        const int k2 = k2s[(size_t) (il - kFirst) % k2s.size()];
        const size_t tr = (size_t) (kLat / 16) * (kFf / 16) * 16 * (size_t) k2, v = 2 * (kLat + kFf) + 4, one = v + tr;   // (4 bytes of mark before a trellis, as in the files)
        m.bytes.push_back(3 * one);
        // (in the file: down, gate, up)
        const size_t first[3] = {one, 2 * one, 0};
        std::string x = "x " + std::to_string(il) + " " + std::to_string(k2) + " 2 " + std::to_string(kLat) + " " +
                        std::to_string(kFf) + " " + std::to_string(m.bytes.back());
        for (int r = 0; r < 3; ++r) {
            const size_t in = 2 * (size_t) (r == 2 ? kFf : kLat);
            x += " " + std::to_string(first[r]) + " " + std::to_string(first[r] + in) + " " + std::to_string(first[r] + v);
        }
        m.lines.push_back(x);
        uint64_t off = 1001 + (uint64_t) il;
        for (const auto& [s, e] : order) {
            m.lines.push_back("e " + std::to_string(il) + " " + s + " " + std::to_string(il - kFirst) + " " + std::to_string(off));
            m.at[(size_t) (il - kFirst) * kExp + (size_t) e] = off;
            off += m.bytes.back();
        }
        m.files.push_back((size_t) off);
    }
    return m;
}

static bool read(const Made& m, Exl3Experts& x, std::string& err) {
    for (const std::string& l : m.lines) {
        std::istringstream is(l);
        std::string tag;
        is >> tag;
        if (!x.line(tag, is, kExp, err)) return false;
    }
    return x.check(kFirst, kLayers, kLat, kFf, m.files, err);
}

int main() {
    std::string err;
    for (const std::vector<int>& k2s : std::vector<std::vector<int>>{{3}, {4}, {5}, {6}, {3, 4, 5}, {5, 3, 4}, {6, 6, 3}}) {
        const Made m = make(k2s);
        Exl3Experts x;
        err.clear();
        ok(read(m, x, err), "a good pack: " + err);
        std::vector<std::vector<uint8_t>> mem;
        std::vector<const uint8_t*> map;
        for (const size_t n : m.files) mem.emplace_back(n);
        for (const auto& f : mem) map.push_back(f.data());
        x.bind(map);
        for (int il = kFirst; il < kLayers; ++il) {
            const Exl3Layer* l = x.get(il);
            ok(l && l->k2 == k2s[(size_t) (il - kFirst) % k2s.size()] && l->bytes == m.bytes[(size_t) (il - kFirst)] && l->slot() % 256 == 0 && l->slot() >= l->bytes && l->slot() < l->bytes + 256, "slot");
            for (int e = 0; l && e < kExp; ++e)
                ok(l->at[(size_t) e] == map[(size_t) (il - kFirst)] + m.at[(size_t) (il - kFirst) * kExp + (size_t) e],
                   "expert " + std::to_string(e) + " by its number, not by its place");
        }
        const std::string mix = k2s.size() == 1 ? "" : k2s[0] == 3 ? "1-1:3,2-2:4,3-3:5" : k2s[0] == 5 ? "1-1:5,2-2:3,3-3:4" : "1-2:6,3-3:3";
        ok(x.k2_mix() == mix, "which layers have which K: " + x.k2_mix());   // (the first two have the same largest expert)
        ok(x.get(0) == nullptr && x.get(kLayers) == nullptr, "layers without experts");
    }

    // each fault alone, and the word its message has to hold
    auto fault = [&](const char* what, const char* word, const std::function<void(Made&)>& f) {
        Made m = make({5, 3, 4});
        f(m);
        Exl3Experts x;
        std::string e;
        const bool took = read(m, x, e);
        ok(!took && e.find(word) != std::string::npos, std::string(what) + (took ? " was taken" : ": " + e));
    };
    auto word = [](std::string& l, int i, const std::string& to) {   // (word i of the line exchanged)
        std::istringstream is(l);
        std::string out, w;
        for (int k = 0; is >> w; ++k) out += (k ? " " : "") + (k == i ? to : w);
        l = out;
    };
    fault("an expert missing", "missing", [](Made& m) { m.lines.pop_back(); });
    fault("an expert twice", "twice", [](Made& m) { m.lines.push_back(m.lines.back()); });
    fault("a layer twice", "twice", [](Made& m) { m.lines.push_back(m.lines.front()); });
    fault("a layer missing", "no EXL3 experts", [](Made& m) { m.lines.resize(1 + kExp); });
    fault("an expert before its layer", "before its x line", [](Made& m) { m.lines.erase(m.lines.begin()); });
    fault("a number too high", "is not one of", [&](Made& m) { word(m.lines[1], 2, "12"); });
    fault("a file that is not there", "outside its file", [&](Made& m) { word(m.lines[1], 3, "7"); });
    fault("a file cut short", "outside its file", [](Made& m) { m.files[0] -= 1; });
    fault("an offset that wraps", "outside its file", [&](Made& m) { word(m.lines[1], 4, "18446744073709551615"); });
    fault("two experts at one place", "overlap in file", [&](Made& m) { word(m.lines[2], 4, "1002"); });
    fault("K 3.5", "made at K 3.5.  maya-hy4 runs EXL3 experts at K 1.5, 2, 2.5 and 3", [&](Made& m) { word(m.lines[0], 2, "7"); });
    fault("another codebook", "made with codebook 1.  maya-hy4 runs EXL3 experts with codebook 2 (mul1)", [&](Made& m) { word(m.lines[0], 3, "1"); });
    fault("a higher K than the bytes hold", "overlap or leave", [&](Made& m) { word(m.lines[0], 2, "6"); });
    fault("a lower K than the bytes hold", "K too low", [&](Made& m) { word(m.lines[0], 2, "4"); });
    fault("the K of the layer after", "K too low", [&](Made& m) { word(m.lines[0], 2, "3"); });
    fault("the K of the layer after, a higher one", "overlap or leave", [&](Made& m) { word(m.lines[1 + kExp], 2, "4"); });
    fault("K 1", "made at K 1.  maya-hy4", [&](Made& m) { word(m.lines[0], 2, "2"); });
    fault("another shape", "experts of", [&](Made& m) { word(m.lines[0], 4, "384"); });
    fault("a trellis on an odd place", "address", [&](Made& m) { word(m.lines[0], 9, "1"); });
    fault("parts over each other", "overlap or leave", [&](Made& m) { word(m.lines[0], 7, "0"); });
    fault("a line cut short", "cut short", [](Made& m) { m.lines[0] = "x 1 5 2 256"; });

    // the packs' own layout (1536 x 1536, down | gate | up): their numbers, an expert's slot, and one byte too few
    const size_t real[4][11] = {{3, 1345548, 448516, 451588, 454664, 897032, 900104, 903180, 0, 3072, 6148},
                                {4, 1787916, 595972, 599044, 602120, 1191944, 1195016, 1198092, 0, 3072, 6148},
                                {5, 2230284, 743428, 746500, 749576, 1486856, 1489928, 1493004, 0, 3072, 6148},
                                {6, 2672652, 890884, 893956, 897032, 1781768, 1784840, 1787916, 0, 3072, 6148}};
    for (const auto& r : real)
        for (const size_t less : {0, 1}) {
            std::string l = "0 " + std::to_string(r[0]) + " 2 1536 1536 " + std::to_string(r[1] - less);
            for (int i = 2; i < 11; ++i) l += " " + std::to_string(r[i]);
            Exl3Experts x;
            std::istringstream a(l), b("0 0 0 " + std::to_string(less));
            std::string e;
            const bool took = x.line("x", a, 1, e) && x.line("e", b, 1, e) && x.check(0, 1, 1536, 1536, {4000000}, e);
            ok(took == (less == 0), "the packs' layout" + std::string(less ? ", a byte short, was taken" : ": " + e));
            if (took) ok(x.get(0)->slot() == (r[0] == 3 ? 1345792u : r[0] == 4 ? 1788160u : r[0] == 5 ? 2230528u : 2672896u), "the packs' slot");
        }

    for (const int n : {-1, 0}) {   // (a pack that names no experts: an error, not an allocation of 2^64)
        Exl3Experts x;
        std::istringstream a("0 5 2 1536 1536 2230284 0 0 0 0 0 0 0 0 0");
        std::string e;
        ok(!x.line("x", a, n, e) && e.find("a model of") != std::string::npos, "a model of " + std::to_string(n) + " experts was taken");
    }

    // the old kernels asked for: a GPU's own setting counts before the one for all, an unknown word counts as none
    ok(exl3_old_kernels(nullptr, "legacy") && exl3_old_kernels(nullptr, "legacy-f32") && exl3_old_kernels("legacy", "new") &&
       exl3_old_kernels("x", "legacy"), "the old kernels were asked for and not seen");
    ok(!exl3_old_kernels(nullptr, nullptr) && !exl3_old_kernels("", "") && !exl3_old_kernels(nullptr, "new") &&
       !exl3_old_kernels("new", "legacy") && !exl3_old_kernels(nullptr, "Legacy"), "the old kernels were not asked for");
    // the cards: compute capability 8.0 (A100) and up.  V100 7.0, RTX 20 7.5, GTX 10 6.1, and no NVIDIA GPU at all: refused
    for (const auto& [major, minor] : std::vector<std::pair<int, int>>{{8, 0}, {8, 6}, {8, 9}, {9, 0}, {12, 0}})
        ok(exl3_card_why_not(major, minor, nullptr, nullptr).empty(), "a card of " + std::to_string(major) + "." + std::to_string(minor) + " was refused");
    for (const auto& [major, minor] : std::vector<std::pair<int, int>>{{7, 5}, {7, 0}, {6, 1}})
        ok(exl3_card_why_not(major, minor, "new", "new").find("this one has " + std::to_string(major) + "." + std::to_string(minor)) != std::string::npos,
           "an older card was taken");
    ok(exl3_card_why_not(0, 0, nullptr, nullptr).find("NVIDIA GPUs only") != std::string::npos, "AMD or Intel was taken");
    ok(exl3_card_why_not(8, 6, nullptr, "legacy").find("=legacy") != std::string::npos, "the old kernels on a new card were taken");

    // the model's files against sources.json, written as Python's json.dumps(indent=1) does
    const std::string js = "{\n \"exl3\": \"/m/a \\\"size\\\": 1\",\n \"files\": [\n  {\n   \"name\": \"a\\\"size\\\": 9.gguf\",\n   \"size\": 4,\n"
                           "   \"mtime_ns\": 1797512345678901234\n  },\n  {\n   \"name\": \"b\",\n   \"size\": 8589934592,\n   \"mtime_ns\": 7\n  }\n ]\n}";
    const std::vector<Exl3File> same = {{"/m/a", 4, 1797512345678901234}, {"/m/b", 8589934592u, 7}};
    auto kept = [&](const std::string& j, std::vector<Exl3File> f, const char* word, const char* what) {
        std::string e;
        const bool took = exl3_files_kept(j, f, e);
        ok(*word ? !took && e.find(word) != std::string::npos : took, std::string(what) + ": " + (took ? "taken" : e));
    };
    kept(js, same, "", "the files as they were");
    auto swapped = same;
    swapped[0].mtime_ns += 1;
    kept(js, swapped, "/m/a changed", "same size, other time");
    swapped = same, swapped[1].bytes += 1;
    kept(js, swapped, "/m/b changed", "same time, longer");
    swapped = {same[1], same[0]};
    kept(js, swapped, "changed", "the two exchanged");
    swapped = same, swapped.push_back(same[1]);
    kept(js, swapped, "does not name every", "a file it does not name");
    kept("", same, "does not name every", "an empty sources.json");

    std::printf(fails ? "%d checks failed\n" : "hy4_exl3_pack_test: ok\n", fails);
    return fails != 0;
}
