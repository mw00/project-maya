// tests/slot_pieces_test.cpp - kept conversations that share a start store it once (CPU only): the store
// (include/maya/core/slot_pieces.hpp) and where a DeepSeek slot's pieces are (src/ds4/ds4_slot_pieces.hpp), with fake
// slots in a scratch folder under $TMPDIR.  A fake slot is laid out as Model::slot_save lays one out, small: its rows
// and checkpoints are made from the tokens up to their position (so conversations with a common start hold the same
// bytes there, as the model's do), its rings from all of them.
//   1. the pieces: each full chunk's rows of every source, each checkpoint; none for bytes that are not a slot;
//   2. a buffer written and read back is the buffer, byte for byte - with pieces, and with none (a whole file, also
//      for ranges that are not a piece list of it);
//   3. two conversations that continue a third: what they share is written once, and stays when the third goes;
//      a piece goes with the last slot that lists it; bytes() counts a piece once;
//   4. a slot written before this store (a whole .bin, no pieces) reads as it is;
//   5. a piece that is missing, cut short or without its magic at an end (a file of the right size whose bytes never
//      reached the disk): the slots that list it do not read, the others do, and the next write of it replaces it;
//      a list that claims more than the files hold is refused before any room is taken;
//   6. a write that fails - at the .bin, or at a piece in the middle - leaves nothing behind, and nothing listed;
//   7. the start: a slot is listed only when every piece it lists is there with its size (missing()); the pieces no
//      slot lists and the .tmp files are removed;
//   8. a conversation taken back, continued and saved again, in a folder at its cap: the slot in RAM that supersedes
//      the one in the folder keeps that one's pieces listed, the cap takes another conversation meanwhile, and its
//      own write adds only its new pieces; a RAM slot that is dropped releases them.
#include "../src/ds4/ds4_slot_pieces.hpp"
#include "maya/core/slot_pieces.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <set>
#include <string>
#include <vector>

using maya::core::is_piece_file;
using maya::core::kPieceEnds;
using maya::core::Piece;
using maya::core::piece_name;
using maya::core::piece_rest_bytes;
using maya::core::PieceStore;
using maya::ds4::slot_pieces;
using maya::ds4::SlotShape;
namespace fs = std::filesystem;

namespace {

int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}

constexpr uint64_t kChunk = 8;   // (tokens a piece of rows, here)
constexpr uint64_t kMagic = 0x32544f4c53345344ull;

// `n` bytes that follow from `seed`
void fill(std::vector<uint8_t>& out, uint64_t n, uint64_t seed) {
    for (uint64_t i = 0; i < n; ++i) {
        seed = seed * 6364136223846793005ull + 1442695040888963407ull;
        out.push_back((uint8_t) (seed >> 56));
    }
}
void word(std::vector<uint8_t>& out, uint64_t w) {
    out.insert(out.end(), (const uint8_t*) &w, (const uint8_t*) &w + 8);
}

// the fake model: four sources (three with a row every 2 tokens, one with a row a token), rows of 12 + 5 bytes
struct Fake {
    SlotShape shape;
    std::string id = "fake-ds4 hd=3";
    Fake() {
        shape.state = 3 * (8 + 20 + 8 + 6);
        shape.ratios = {2, 2, 2, 1};
        shape.row = 12;
        shape.key = 5;
        shape.check = 3 * (20 + 6);
    }
    // what the state at position `pos` of `t` is made from: its tokens so far
    static uint64_t at(const std::vector<int32_t>& t, uint64_t pos) {
        return maya::core::piece_hash((const uint8_t*) t.data(), pos * 4);
    }
    // the slot of conversation `t` with checkpoints at `cks` (role, position), as slot_save writes it
    std::vector<uint8_t> save(const std::vector<int32_t>& t,
                              const std::vector<std::pair<uint64_t, uint64_t>>& cks) const {
        std::vector<uint8_t> b;
        const uint64_t n = t.size();
        word(b, kMagic);
        word(b, id.size());
        b.insert(b.end(), id.begin(), id.end());
        word(b, n);
        b.insert(b.end(), (const uint8_t*) t.data(), (const uint8_t*) t.data() + n * 4);
        word(b, 0);                           // (no pictures)
        fill(b, shape.state, at(t, n) + 1);   // (the rings at the slot's position)
        for (size_t s = 0; s < shape.ratios.size(); ++s) {
            const uint64_t r = (uint64_t) shape.ratios[s], rows = n / r;
            word(b, rows);
            for (uint64_t j = 0; j < rows; ++j) fill(b, shape.row, at(t, (j + 1) * r) + 16 * s + 2);
            for (uint64_t j = 0; j < rows; ++j) fill(b, shape.key, at(t, (j + 1) * r) + 16 * s + 3);
        }
        word(b, cks.size());
        for (const auto& c : cks) {
            word(b, c.first);
            word(b, c.second);
            fill(b, shape.check, at(t, c.second) + 4);
        }
        word(b, kMagic);
        return b;
    }
    std::vector<Piece> pieces(const std::vector<uint8_t>& b) const {
        std::vector<Piece> v;
        for (auto& at : slot_pieces(b.data(), b.size(), shape, kChunk)) v.push_back({0, 0, std::move(at)});
        return v;
    }
};

std::vector<int32_t> seq(size_t n, int32_t base) {
    std::vector<int32_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = base + (int32_t) i * 7;
    return v;
}
std::vector<int32_t> cat(std::vector<int32_t> a, const std::vector<int32_t>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}
std::set<std::string> names(const std::vector<Piece>& v) {
    std::set<std::string> s;
    for (const Piece& p : v) s.insert(piece_name(p));
    return s;
}
// the bytes of the files of the pieces of `lists`, each piece once (a piece's bytes between its two magics)
uint64_t once(std::initializer_list<const std::vector<Piece>*> lists) {
    std::set<std::string> seen;
    uint64_t n = 0;
    for (const auto* v : lists)
        for (const Piece& p : *v)
            if (seen.insert(piece_name(p)).second) n += p.bytes + kPieceEnds;
    return n;
}
// the folder's files whose names end with `ext`: how many, and their bytes
std::pair<size_t, uint64_t> files(const std::string& dir, const std::string& ext) {
    std::pair<size_t, uint64_t> r{0, 0};
    std::error_code ec;
    for (const auto& de : fs::directory_iterator(dir, ec)) {
        const std::string fn = de.path().filename().string();
        if (fn.size() < ext.size() || fn.compare(fn.size() - ext.size(), ext.size(), ext) != 0) continue;
        ++r.first;
        r.second += (uint64_t) fs::file_size(de.path(), ec);
    }
    return r;
}
std::vector<uint8_t> slurp(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}
void spit(const std::string& path, const std::vector<uint8_t>& bytes) {
    std::ofstream(path, std::ios::binary).write((const char*) bytes.data(), (std::streamsize) bytes.size());
}
// one of a piece file's own bytes changed, its magics left: the file as it was (seen later if it is written again)
std::vector<uint8_t> mark(const std::string& path) {
    const std::vector<uint8_t> was = slurp(path);
    std::vector<uint8_t> now = was;
    now[8 + 3] ^= 0x55;
    spit(path, now);
    return was;
}

void test_pieces(const Fake& m) {
    std::printf("[1. where a slot's pieces are]\n");
    const std::vector<int32_t> t = seq(43, 100);
    const std::vector<uint8_t> b = m.save(t, {{0, 43}, {1, 42}, {3, 17}});
    const std::vector<Piece> v = m.pieces(b);
    check(v.size() == 43 / kChunk + 3, "43 tokens, 3 checkpoints: 5 full chunks' rows and 3 checkpoints");
    bool rows = v.size() == 8, cks = rows;
    for (uint64_t k = 0; rows && k < 5; ++k) {   // (a chunk: every source's rows of its tokens, the KV then the keys)
        std::vector<uint8_t> want, got;
        for (size_t s = 0; s < m.shape.ratios.size(); ++s) {
            const uint64_t r = (uint64_t) m.shape.ratios[s], lo = k * kChunk / r, hi = (k + 1) * kChunk / r;
            for (uint64_t j = lo; j < hi; ++j) fill(want, 12, Fake::at(t, (j + 1) * r) + 16 * s + 2);
            for (uint64_t j = lo; j < hi; ++j) fill(want, 5, Fake::at(t, (j + 1) * r) + 16 * s + 3);
        }
        for (const auto& r : v[k].at) got.insert(got.end(), b.data() + r.first, b.data() + r.first + r.second);
        rows = v[k].at.size() == 8 && got == want;
    }
    check(rows, "a chunk is its 8 tokens' rows of all four sources, in the slot's order (8 ranges)");
    const uint64_t at[3] = {43, 42, 17};
    for (size_t c = 0; cks && c < 3; ++c) {
        std::vector<uint8_t> want;
        fill(want, m.shape.check, Fake::at(t, at[c]) + 4);
        const auto& r = v[5 + c].at;
        cks = r.size() == 1 && std::vector<uint8_t>(b.data() + r[0].first, b.data() + r[0].first + r[0].second) == want;
    }
    check(cks, "a checkpoint is its rings and groups, without its role and position");
    std::vector<uint8_t> cut = b;
    cut.pop_back();
    SlotShape other = m.shape;
    other.row += 1;
    check(slot_pieces(cut.data(), cut.size(), m.shape, kChunk).empty() &&
              slot_pieces(b.data(), b.size(), other, kChunk).empty() &&
              slot_pieces(b.data(), 12, m.shape, kChunk).empty(),
          "bytes that do not add up to a slot of this shape have no pieces");
    check(m.pieces(m.save(seq(7, 1), {})).empty(), "a slot shorter than a chunk, without checkpoints, has none");
    {
        Fake none;   // (a model whose sources have no rows: its chunks are no pieces, its checkpoints are)
        none.shape.row = none.shape.key = 0;
        const std::vector<Piece> p = none.pieces(none.save(t, {{0, 43}, {1, 42}}));
        check(p.size() == 2 && p[0].at.size() == 1 && p[1].at.size() == 1, "a chunk without rows is no piece");
    }
}

void test_store(const Fake& m, const std::string& dir) {
    std::printf("[2. a buffer written and read back]\n");
    fs::remove_all(dir);
    fs::create_directories(dir);
    PieceStore st;
    st.open(dir);
    const std::vector<int32_t> ta = seq(43, 100);
    const std::vector<uint8_t> a = m.save(ta, {{0, 43}, {1, 42}});
    std::vector<Piece> pa = m.pieces(a);
    const std::string fa = dir + "/slot-1-1.bin";
    check(st.write(fa, a.data(), a.size(), pa), "A (43 tokens, 2 checkpoints) is written");
    const uint64_t in_pieces = once({&pa});
    check(files(dir, ".piece") == std::make_pair((size_t) 7, in_pieces) && st.bytes() == in_pieces,
          "5 chunks and 2 checkpoints: 7 piece files, bytes() their sizes");
    check(fs::file_size(fa) == a.size() - (in_pieces - 7 * kPieceEnds) &&
              fs::file_size(fa) == piece_rest_bytes(a.size(), pa),
          "A's .bin holds the rest");
    {
        const std::vector<uint8_t> f = slurp(dir + "/" + piece_name(pa[5])),
                                   want(a.data() + pa[5].at[0].first, a.data() + pa[5].at[0].first + pa[5].bytes);
        check(f.size() == pa[5].bytes + kPieceEnds && std::memcmp(f.data(), "MAYAPIEC", 8) == 0 &&
                  std::memcmp(f.data() + f.size() - 8, "MAYAPIEC", 8) == 0 &&
                  std::vector<uint8_t>(f.begin() + 8, f.end() - 8) == want,
              "a piece file is its bytes between two magics");
    }
    check(files(dir, ".tmp").first == 0, "no .tmp is left");
    std::vector<uint8_t> back;
    std::string err;
    check(st.read(fa, a.size(), pa, back, err) && back == a, "A reads back byte for byte");
    {
        std::vector<Piece> none;
        const std::string fw = dir + "/slot-1-2.bin";
        check(st.write(fw, a.data(), a.size(), none) && slurp(fw) == a && st.bytes() == in_pieces,
              "a buffer with no pieces is written whole");
        check(st.read(fw, a.size(), none, back, err) && back == a, "... and reads back");
        fs::remove(fw);
        std::vector<Piece> bad = m.pieces(a);
        bad[1].at[0].second += 1;   // (it now runs into the next range)
        check(st.write(fw, a.data(), a.size(), bad) && bad.empty() && slurp(fw) == a && st.bytes() == in_pieces &&
                  st.read(fw, a.size(), bad, back, err) && back == a,
              "ranges that overlap are no piece list: the buffer is written whole, and reads back");
        fs::remove(fw);
    }

    std::printf("[3. conversations that share a start]\n");
    // B and C continue A differently (B went on from A's end, C from token 40 of it); each keeps A's checkpoint at 42
    // or not, as a conversation does
    const std::vector<int32_t> tb = cat(ta, seq(30, 5000)),
                               tc = cat(std::vector<int32_t>(ta.begin(), ta.begin() + 40), seq(33, 9000));
    const std::vector<uint8_t> b = m.save(tb, {{0, 73}, {1, 72}, {2, 42}}), c = m.save(tc, {{0, 73}, {1, 72}});
    std::vector<Piece> pb = m.pieces(b), pc = m.pieces(c);
    const std::string fb = dir + "/slot-2-1.bin", fc = dir + "/slot-3-1.bin";
    const auto before = files(dir, ".piece");
    const std::string first = dir + "/" + piece_name(pa[0]);
    const std::vector<uint8_t> first_bytes = mark(first);
    check(st.write(fb, b.data(), b.size(), pb) && st.write(fc, c.data(), c.size(), pc), "B and C are written");
    check(slurp(first) != first_bytes, "a piece that is there whole is not written again");
    spit(first, first_bytes);
    const std::set<std::string> na = names(pa), nb = names(pb), nc = names(pc);
    size_t ab = 0, ac = 0;
    for (const std::string& s : na) ab += nb.count(s), ac += nc.count(s);
    check(ab == 6 && ac == 5, "B lists A's 5 chunks and its checkpoint at 42; C lists A's 5 chunks");
    uint64_t listed = 0;
    for (const auto* v : {&pa, &pb, &pc})
        for (const Piece& p : *v) listed += p.bytes + kPieceEnds;
    const uint64_t distinct = once({&pa, &pb, &pc});
    const auto after = files(dir, ".piece");
    check(after.first == before.first + 4 + 2 + 4 + 2 && after.second == distinct,
          "only what is new is written: B's and C's 4 chunks and 2 checkpoints each past A's");
    check(st.bytes() == distinct && distinct < listed, "bytes() counts a shared piece once");
    check(st.read(fb, b.size(), pb, back, err) && back == b && st.read(fc, c.size(), pc, back, err) && back == c,
          "B and C read back byte for byte");
    st.drop(pa);   // (A goes: superseded, or the folder's least recently used)
    fs::remove(fa);
    const uint64_t a_only = distinct - once({&pb, &pc});
    check(a_only > 0 && files(dir, ".piece").second == distinct - a_only && st.bytes() == distinct - a_only,
          "A dropped: only its checkpoint at 43, which no other slot lists, is removed");
    check(st.read(fb, b.size(), pb, back, err) && back == b && st.read(fc, c.size(), pc, back, err) && back == c,
          "B and C still read back byte for byte");
    st.drop(pb);
    fs::remove(fb);
    check(st.read(fc, c.size(), pc, back, err) && back == c, "B dropped: C still reads back");
    check(files(dir, ".piece") == std::make_pair(nc.size(), once({&pc})) && st.bytes() == once({&pc}),
          "... and only C's pieces are left");
    {   // (the same checkpoint twice in one slot - the end of a prompt that is also a mark: one file, listed twice)
        const std::vector<uint8_t> d = m.save(seq(20, 77), {{0, 20}, {3, 20}});
        std::vector<Piece> pd = m.pieces(d);
        const std::string fd = dir + "/slot-4-1.bin";
        const size_t n0 = files(dir, ".piece").first;
        check(st.write(fd, d.data(), d.size(), pd) && pd.size() == 4 && files(dir, ".piece").first == n0 + 3 &&
                  st.read(fd, d.size(), pd, back, err) && back == d,
              "a slot that holds one checkpoint twice writes it once and reads back");
        st.drop(pd);
        fs::remove(fd);
        check(files(dir, ".piece").first == n0, "... and it goes with the slot");
    }
    st.drop(pc);
    fs::remove(fc);
    check(files(dir, ".piece").first == 0 && st.bytes() == 0, "C dropped: no piece is left");

    std::printf("[4. a slot from before this store]\n");
    const std::string fo = dir + "/slot-5-1.bin";
    spit(fo, a);
    check(st.read(fo, a.size(), {}, back, err) && back == a, "a whole .bin with no pieces reads as it is");
    check(!st.read(fo, a.size() + 1, {}, back, err) && !err.empty(), "... and not as a buffer of another size");

    std::printf("[5. a piece missing or cut short]\n");
    pa = m.pieces(a);
    pb = m.pieces(b);
    const std::vector<uint8_t> e = m.save(seq(30, 31000), {{0, 30}});
    std::vector<Piece> pe = m.pieces(e);
    const std::string fe = dir + "/slot-6-1.bin";
    check(st.write(fa, a.data(), a.size(), pa) && st.write(fb, b.data(), b.size(), pb) &&
              st.write(fe, e.data(), e.size(), pe),
          "A, B (which continues A) and E (another conversation) are written");
    const std::string shared = dir + "/" + piece_name(pa[2]), own = dir + "/" + piece_name(pb[7]);
    fs::resize_file(own, pb[7].bytes + kPieceEnds - 1);
    err.clear();
    const bool short_read = st.read(fb, b.size(), pb, back, err);
    check(!short_read && !err.empty() && st.missing(pb) == &pb[7] && st.missing(pa) == nullptr,
          "B's own piece a byte short: B does not read (" + err + "), and missing() names that piece");
    check(st.read(fa, a.size(), pa, back, err) && back == a && st.read(fe, e.size(), pe, back, err) && back == e,
          "A and E read back");
    fs::remove(shared);
    check(!st.read(fa, a.size(), pa, back, err) && !st.read(fb, b.size(), pb, back, err),
          "a piece of A and B missing: neither reads");
    check(st.read(fe, e.size(), pe, back, err) && back == e, "E reads back");
    fs::resize_file(fe, piece_rest_bytes(e.size(), pe) + 1);
    check(!st.read(fe, e.size(), pe, back, err), "a .bin a byte too long does not read");
    fs::resize_file(fe, piece_rest_bytes(e.size(), pe));
    {
        std::vector<Piece> bad = pe;
        bad[0].at[0].first += 1;   // (it now runs into the next range)
        std::vector<Piece> out = pe;
        out.back().at[0].second = e.size();
        out.back().bytes = e.size();
        check(piece_rest_bytes(e.size(), bad) == 0 && piece_rest_bytes(e.size(), out) == 0 &&
                  !st.read(fe, e.size(), bad, back, err),
              "a piece list whose ranges overlap or leave the buffer is not read");
    }
    // (a later conversation with the same start writes the missing piece again: A reads back)
    st.drop(pb);
    fs::remove(fb);
    pb = m.pieces(b);
    check(st.write(fb, b.data(), b.size(), pb) && st.read(fa, a.size(), pa, back, err) && back == a &&
              st.read(fb, b.size(), pb, back, err) && back == b,
          "B written again: the missing piece is back, A and B read back");

    {
        // a power loss can leave a file of the right size whose bytes never reached the disk: all zeros, or its end
        // or its start only.  E does not read then, and the next conversation with that content - E again, from RAM -
        // writes the piece again
        const std::string torn = dir + "/" + piece_name(pe[1]), fe2 = dir + "/slot-6-2.bin";
        const std::vector<uint8_t> good = slurp(torn);
        bool reads = st.read(fe, e.size(), pe, back, err) && back == e, torn_reads = false, replaced = true;
        for (int how = 0; how < 3; ++how) {
            std::vector<uint8_t> bad = how == 0 ? std::vector<uint8_t>(good.size(), 0) : good;
            if (how == 1) std::fill(bad.end() - 8, bad.end(), (uint8_t) 0);
            if (how == 2) std::fill(bad.begin(), bad.begin() + 8, (uint8_t) 0);
            spit(torn, bad);
            torn_reads = torn_reads || st.read(fe, e.size(), pe, back, err);
            const std::vector<Piece> old = pe;
            pe = m.pieces(e);
            const bool written = st.write(fe2, e.data(), e.size(), pe);
            replaced = replaced && written && slurp(torn) == good;
            st.drop(old);
            fs::rename(fe2, fe);   // (over the old .bin)
            spit(torn, good);      // (whatever the write did: the next round starts from a whole piece)
            reads = reads && st.read(fe, e.size(), pe, back, err) && back == e;
        }
        check(!torn_reads, "a piece of E of the right size - all zeros, without its last magic, without its first - "
                           "is no piece: E does not read (" + err + ")");
        check(replaced && reads, "E written again each time: the piece is replaced by a whole one, and E reads back");
        check(st.read(fa, a.size(), pa, back, err) && back == a, "A reads back");
    }
    {
        // a list that claims a buffer of 2^60 bytes: the .bin is the rest's size, one piece is said to hold the rest
        const uint64_t have = (uint64_t) fs::file_size(fe), huge = 1ull << 60;
        std::vector<Piece> claim(1);
        claim[0].at = {{have, huge - have}};
        claim[0].bytes = huge - have;
        bool threw = false, read = true;
        try {
            read = st.read(fe, huge, claim, back, err);
        } catch (const std::exception&) {
            threw = true;
        }
        check(piece_rest_bytes(huge, claim) == have && !read && !threw,
              "a list that claims 2^60 bytes is refused by the files' sizes, before any room is taken");
        // ... and one whose missing piece is 2^64 - 17 bytes beside a .bin of 10 (its file would be 2^64 - 1 bytes,
        // the count a size that is not there must not pass for), or more (the 16 bytes of its ends wrap the count)
        const std::string tiny = dir + "/slot-6-3.bin";
        spit(tiny, std::vector<uint8_t>(10, 7));
        bool any = false;
        threw = false;
        for (const uint64_t n : {~(uint64_t) 0 - 16, ~(uint64_t) 0 - 15, ~(uint64_t) 0 - 10}) {
            claim[0].at = {{10, n}};
            claim[0].bytes = n;
            try {
                any = any || st.read(tiny, 10 + n, claim, back, err);
            } catch (const std::exception&) {
                threw = true;
            }
        }
        check(!any && !threw, "a list whose missing piece is 2^64 - 17 bytes or more is refused the same way");
        // ... and a piece of 2^64 - 11 bytes whose file is there with 5 (the count and its ends' 16 bytes wrap to 5)
        const uint64_t n = ~(uint64_t) 0 - 10;
        claim[0].at = {{10, n}};
        claim[0].bytes = n;
        const std::string five = dir + "/" + piece_name(claim[0]);
        spit(five, std::vector<uint8_t>(5, 7));
        any = threw = false;
        try {
            any = st.read(tiny, 10 + n, claim, back, err);
        } catch (const std::exception&) {
            threw = true;
        }
        check(!any && !threw && st.missing(claim) == &claim[0],
              "a piece of 2^64 - 11 bytes is not the 5-byte file of its name: refused, and missing() names it");
        fs::remove(five);
        fs::remove(tiny);
    }

    std::printf("[6. a write that fails]\n");
    {
        const uint64_t bytes0 = st.bytes();
        const auto files0 = files(dir, ".piece");
        const std::vector<uint8_t> g = m.save(seq(50, 64000), {{0, 50}});
        std::vector<Piece> pg = m.pieces(g);
        const std::string fg = dir + "/slot-7-1.bin";
        fs::create_directory(fg);   // (in the .bin's way: the pieces are written, its .tmp too, the .bin cannot be)
        check(!st.write(fg, g.data(), g.size(), pg), "a .bin that cannot be written: the write fails");
        fs::remove(fg);
        check(st.bytes() == bytes0 && files(dir, ".piece") == files0 && files(dir, ".tmp").first == 0,
              "... its pieces are removed again, no .tmp is left");
        // (a piece in the middle cannot be written: a folder is in its file's way - its name from a store elsewhere)
        std::vector<Piece> named = m.pieces(g);
        PieceStore other;
        fs::create_directories(dir + "/elsewhere");
        other.open(dir + "/elsewhere");
        other.write(dir + "/elsewhere/slot-7-3.bin", g.data(), g.size(), named);
        fs::remove_all(dir + "/elsewhere");
        const std::string blocked = dir + "/" + piece_name(named[3]);
        fs::create_directory(blocked);
        pg = m.pieces(g);
        check(named.size() == 7 && !st.write(dir + "/slot-7-2.bin", g.data(), g.size(), pg) &&
                  !fs::exists(dir + "/slot-7-2.bin"),
              "the fourth of 7 pieces cannot be written: the write fails, there is no .bin");
        fs::remove(blocked);
        check(st.bytes() == bytes0 && files(dir, ".piece") == files0 && files(dir, ".tmp").first == 0,
              "... the three pieces before it are removed again, no .tmp is left");
    }

    std::printf("[7. the start]\n");
    {
        std::ofstream(dir + "/slot-00000000deadbeef-9.piece") << "leftover!";            // no slot lists it
        std::ofstream(dir + "/" + piece_name(pa[0]) + ".tmp") << "half";     // an interrupted write
        std::ofstream(dir + "/slot-9-9.bin.tmp") << "a slot's own leftover";             // (not this store's)
        const size_t n_pieces = files(dir, ".piece").first - 1;
        PieceStore s2;
        s2.open(dir);
        s2.list(pa);   // (the slots a start finds: their .meta's lists)
        s2.list(pb);
        s2.list(pe);
        // (what a start asks before it lists a slot: are its pieces there with their sizes - a list is not the folder)
        std::vector<Piece> claim(1), cut = pb;
        claim[0].at = {{10, 1ull << 60}};
        claim[0].bytes = 1ull << 60;
        cut[7].bytes -= 1;   // (another count than the file's, whatever the name says)
        check(s2.missing(pa) == nullptr && s2.missing(pb) == nullptr && s2.missing(claim) == &claim[0] &&
                  s2.missing(cut) == &cut[7],
              "missing(): none of A's and B's pieces; a piece of 2^60 bytes that is not there; one of another size");
        check(s2.bytes() == st.bytes() && s2.bytes() == files(dir, ".piece").second - 9,
              "the slots found are listed: the same bytes() as before the restart, the piece files' bytes on disk");
        check(s2.sweep() == 2 && files(dir, ".piece").first == n_pieces && files(dir, ".piece.tmp").first == 0,
              "the piece no slot lists and the piece's .tmp are removed, the listed pieces stay");
        check(fs::exists(dir + "/slot-9-9.bin.tmp") && fs::exists(fa) && fs::exists(fb),
              "the slots' own files are not touched");
        check(s2.read(fa, a.size(), pa, back, err) && back == a && s2.read(fb, b.size(), pb, back, err) && back == b,
              "A and B read back after it");
        s2.drop(pa);
        s2.drop(pb);
        s2.drop(pe);
        check(files(dir, ".piece").first == 0 && s2.bytes() == 0, "every slot dropped: no piece is left");
        // (E's .bin and .meta survived, its pieces did not: a start sees that before it lists them)
        PieceStore s3;
        s3.open(dir);
        check(s3.missing(pe) == &pe[0] && !s3.read(fe, e.size(), pe, back, err),
              "a slot whose pieces are gone: missing() names the first, and it does not read");
    }
    std::printf("[8. a conversation that goes on, in a full folder]\n");
    {
        // maya-ds4's slots, as far as the store sees them: A and X are in the folder and the folder is full.  A is
        // taken back and goes on as A2, which is set aside in RAM and supersedes A: A's .bin goes, its pieces are
        // A2's to keep until A2 is written.  Another conversation is written meanwhile and the cap takes X.
        PieceStore s;
        s.open(dir);
        pa = m.pieces(a);
        const std::vector<uint8_t> x = m.save(seq(60, 47000), {{0, 60}, {1, 59}}),
                                   y = m.save(seq(25, 53000), {{0, 25}});
        std::vector<Piece> px = m.pieces(x), py = m.pieces(y);
        const std::string fx = dir + "/slot-8-1.bin", fy = dir + "/slot-8-2.bin", fa2 = dir + "/slot-8-3.bin";
        check(s.write(fx, x.data(), x.size(), px) && s.write(fa, a.data(), a.size(), pa), "X and A are in the folder");
        const auto folder = [&] { return files(dir, ".bin").second + s.bytes(); };
        const uint64_t cap = folder();
        std::vector<Piece> taken = pa;   // (A2 in RAM supersedes A: its list is A2's now, nothing is dropped)
        fs::remove(fa);
        check(s.write(fy, y.data(), y.size(), py) && folder() > cap, "Y is written: the folder is over its cap");
        s.drop(px);   // (the least recently used goes)
        fs::remove(fx);
        check(folder() <= cap &&
                  files(dir, ".piece") == std::make_pair(names(pa).size() + names(py).size(), once({&pa, &py})),
              "X goes for room: A's pieces stay, kept by A2");
        const std::vector<int32_t> ta2 = cat(ta, seq(21, 71000));
        const std::vector<uint8_t> a2 = m.save(ta2, {{0, 64}, {1, 63}, {2, 42}});
        std::vector<Piece> pa2 = m.pieces(a2);
        const std::string first = dir + "/" + piece_name(pa[0]);
        const std::vector<uint8_t> first_bytes = mark(first);
        const auto before = files(dir, ".piece");
        check(s.write(fa2, a2.data(), a2.size(), pa2), "A2 is written");
        const auto with_a = files(dir, ".piece");
        s.drop(taken);   // (its own are listed now: what it kept of A is released)
        // (A2 = A's 43 tokens + 21: 8 chunks - A's 5 and 3 new ones - and 3 checkpoints, A's at 42 and 2 new ones)
        check(with_a.first == before.first + 5 && with_a.second - before.second == once({&pa, &pa2}) - once({&pa}) &&
                  slurp(first) != first_bytes,
              "... only its 3 new chunks and 2 new checkpoints, none of A's pieces again");
        spit(first, first_bytes);
        check(files(dir, ".piece") == std::make_pair(names(pa2).size() + names(py).size(), once({&pa2, &py})) &&
                  s.bytes() == once({&pa2, &py}) && s.sweep() == 0,
              "what A2 no longer holds of A (its checkpoint at 43) is removed: no piece is unlisted");
        check(s.read(fa2, a2.size(), pa2, back, err) && back == a2 && s.read(fy, y.size(), py, back, err) && back == y,
              "A2 and Y read back byte for byte");
        // A2 is taken back and goes on as A3 in RAM (A2's list is A3's), and that as A4 in RAM (A3's list - A2's -
        // is A4's); A4 cannot be written and is dropped: the list is released
        taken = pa2;
        fs::remove(fa2);
        check(files(dir, ".piece").second == once({&pa2, &py}), "A2 superseded in RAM, twice: its pieces stay");
        s.drop(taken);
        check(files(dir, ".piece") == std::make_pair(names(py).size(), once({&py})) && s.bytes() == once({&py}) &&
                  s.sweep() == 0,
              "the RAM slot dropped: the pieces it kept are removed, no piece is unlisted");
        s.drop(py);
        fs::remove(fy);
    }
    check(is_piece_file("slot-0123456789abcdef-42.piece") && is_piece_file("slot-0123456789abcdef-42.piece.tmp") &&
              !is_piece_file("slot-1795860026170-22.bin") && !is_piece_file("slot-1795860026170-22.meta") &&
              !is_piece_file("slot-1795860026170-22.bin.tmp") && !is_piece_file("x.piece"),
          "the store's files by name: slot-*.piece and its .tmp, not a slot's .bin, .meta or .tmp");
    fs::remove_all(dir);
}

}  // namespace

int main() {
    const char* tmp = std::getenv("TMPDIR");
    std::error_code ec;
    const fs::path base = tmp != nullptr && *tmp ? fs::path(tmp) : fs::temp_directory_path(ec);
    const std::string dir = (base / "maya-slot-pieces-test").string();
    const Fake m;
    test_pieces(m);
    test_store(m, dir);
    std::printf(g_fail == 0 ? "PASS\n" : "FAIL: %d check(s)\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
