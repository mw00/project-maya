// Project Maya - qwen4moe
//
// The conversation state of the protocol loop: see nc_convo.h. The file layout is docs/qwen4moe/STATE.md section 4.

#include "nc_convo.h"

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <system_error>
#include <utility>
#include <cstdlib>
#include <string>
#include <vector>
#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace nc {

namespace {

std::string fmt(const char * f, ...) {
    char    b[512];
    va_list ap;
    va_start(ap, f);
    const int n = std::vsnprintf(b, sizeof b, f, ap);
    va_end(ap);
    return n < 0 ? std::string() : std::string(b, (size_t) std::min<int>(n, (int) sizeof b - 1));
}

double mib(uint64_t b) {
    return (double) b / (1024.0 * 1024.0);
}

const char     FILE_MAGIC[4] = {'Q', '4', 'C', 'V'};
const uint32_t FILE_VERSION  = 1;

// --- little-endian bytes ---------------------------------------------------------------------------------------
void put_u8(std::vector<uint8_t> & o, uint8_t v) {
    o.push_back(v);
}

void put_u32(std::vector<uint8_t> & o, uint32_t v) {
    for (int i = 0; i < 4; ++i) {
        o.push_back((uint8_t) (v >> (8 * i)));
    }
}

void put_u64(std::vector<uint8_t> & o, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        o.push_back((uint8_t) (v >> (8 * i)));
    }
}

void put_bytes(std::vector<uint8_t> & o, const std::vector<uint8_t> & b) {
    put_u64(o, (uint64_t) b.size());
    o.insert(o.end(), b.begin(), b.end());
}

// A reader that checks every length against the bytes left before it uses it.
struct reader {
    const uint8_t * p;
    size_t          left;

    void need(uint64_t n) const {
        if (n > (uint64_t) left) {
            throw error("cut short");
        }
    }
    uint8_t u8() {
        need(1);
        const uint8_t v = p[0];
        ++p;
        --left;
        return v;
    }
    uint32_t u32() {
        need(4);
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            v |= (uint32_t) p[i] << (8 * i);
        }
        p += 4;
        left -= 4;
        return v;
    }
    uint64_t u64() {
        need(8);
        uint64_t v = 0;
        for (int i = 0; i < 8; ++i) {
            v |= (uint64_t) p[i] << (8 * i);
        }
        p += 8;
        left -= 8;
        return v;
    }
    // n bytes in place
    const uint8_t * take(uint64_t n) {
        need(n);
        const uint8_t * at = p;
        p += n;
        left -= (size_t) n;
        return at;
    }
};

// the kept conversations' file, mapped read-only (Linux) or read into memory
struct file_view {
    std::vector<uint8_t> mem;
    const uint8_t *      map   = nullptr;
    size_t               bytes = 0;
    file_view() = default;
    file_view(const file_view &) = delete;
    file_view & operator=(const file_view &) = delete;
    ~file_view() {
#if defined(__linux__)
        if (map != nullptr) { munmap(const_cast<uint8_t *>(map), bytes); }
#endif
    }
    bool open(const std::filesystem::path & p, size_t size) {
        bytes = size;
#if defined(__linux__)
        if (size > 0) {
            const int fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC);
            if (fd >= 0) {
                void * m = mmap(nullptr, size, PROT_READ, MAP_PRIVATE | MAP_POPULATE, fd, 0);
                ::close(fd);
                if (m != MAP_FAILED) {
                    (void) madvise(m, size, MADV_SEQUENTIAL);
                    map = static_cast<const uint8_t *>(m);
                    return true;
                }
            }
        }
#endif
        mem.resize(size);
        std::ifstream f(p, std::ios::binary);
        f.read((char *) mem.data(), (std::streamsize) mem.size());
        return (bool) f;
    }
    const uint8_t * data() const { return map != nullptr ? map : mem.data(); }
};

bool slot_check_at_load() {
    static const bool on = [] {
        const char * e = std::getenv("MAYA_NC_SLOT_CHECK_AT_LOAD");
        return !(e != nullptr && std::string(e) == "0");   // default on; opt-in =0 defers backend validation to take-back
    }();
    return on;
}

}  // namespace

// slice-by-8 (the same CRC-32, IEEE 802.3, as the byte-at-a-time table: files written before still
// read; about 5x faster)
uint32_t crc32_of(const uint8_t * data, size_t n, uint32_t crc) {
    static uint32_t T[8][256];
    static bool     made = [] {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            }
            T[0][i] = c;
        }
        for (uint32_t i = 0; i < 256; ++i) {
            for (int k = 1; k < 8; ++k) {
                T[k][i] = (T[k - 1][i] >> 8) ^ T[0][T[k - 1][i] & 0xFFu];
            }
        }
        return true;
    }();
    (void) made;
    crc = ~crc;
#if defined(_WIN32) || (defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
    while (n >= 8) {
        uint32_t a, b;
        std::memcpy(&a, data, 4);
        std::memcpy(&b, data + 4, 4);
        a ^= crc;
        crc = T[7][a & 0xFFu] ^ T[6][(a >> 8) & 0xFFu] ^ T[5][(a >> 16) & 0xFFu] ^ T[4][a >> 24] ^
              T[3][b & 0xFFu] ^ T[2][(b >> 8) & 0xFFu] ^ T[1][(b >> 16) & 0xFFu] ^ T[0][b >> 24];
        data += 8;
        n -= 8;
    }
#endif
    for (size_t i = 0; i < n; ++i) {
        crc = T[0][(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
    }
    return ~crc;
}

// What the conversations of one engine share (convo_pool): the ones set aside, their clock, and each other.
struct convo_pool::state {
    struct kept_point {
        int64_t              pos  = 0;
        bool                 root = false;
        std::vector<uint8_t> bytes;
    };
    struct kept_conv {
        std::vector<int32_t>      hist;
        std::vector<picture_mark> pics;
        std::vector<uint8_t>      state;
        std::vector<kept_point>   pts;
        uint64_t                  used   = 0;
        bool                      pinned = false;

        uint64_t bytes() const {
            uint64_t b = state.size() + hist.size() * sizeof(int32_t);
            for (const kept_point & k : pts) {
                b += k.bytes.size();
            }
            return b;
        }
    };
    std::vector<kept_conv>     kept;
    uint64_t                   kept_b = 0;
    uint64_t                   tick   = 0;
    std::vector<convo::impl *> peers;
    bool                       shared = false;
};

convo_pool::convo_pool() : s_(new state()) {
    s_->shared = true;
}
convo_pool::~convo_pool() = default;

struct convo::impl {
    struct point {
        int32_t  id    = -1;
        int64_t  pos   = 0;
        uint64_t used  = 0;
        uint64_t bytes = 0;
        bool     root  = false;
        bool     prot  = false;  // the current prompt's len - 1 or last-turn point: given up just before the root
    };
    using kept_point = convo_pool::state::kept_point;
    using kept_conv  = convo_pool::state::kept_conv;

    backend &     be;
    convo_options o;
    log_fn        log;

    // the conversations set aside: this conversation's own, or the ones every conversation of the engine shares
    std::shared_ptr<convo_pool::state> pool;
    std::vector<kept_conv> &           kept;
    uint64_t &                         kept_b;
    uint64_t &                         tick;

    bool     io       = false;
    uint64_t fallback = 1;  // a point's size when the backend does not say

    int32_t                   seq = -1;
    std::vector<int32_t>      live;
    std::vector<picture_mark> live_pics;
    std::vector<picture_mark> pending_pics;
    std::vector<point>        pts;
    uint64_t             pts_bytes = 0;
    bool                 pinned    = false;
    int64_t              written_n = 0;
    std::vector<int64_t> plan_roots;  // the root points planned for the read in flight
    std::vector<int64_t> plan_prot;   // its len - 1 and last-turn points

    // the steering setting the live and kept conversations were read with (set_steer); 0 = none
    uint32_t steer_key  = 0;
    bool     steer_seen = false;

    impl(backend & b, const convo_options & opt, log_fn l, std::shared_ptr<convo_pool::state> p)
        : be(b), o(opt), log(std::move(l)), pool(std::move(p)), kept(pool->kept), kept_b(pool->kept_b),
          tick(pool->tick) {
        io       = be.state_io();
        fallback = std::max<uint64_t>(1, be.memory().state_per_seq);
        pool->peers.push_back(this);
    }
    ~impl() { pool->peers.erase(std::find(pool->peers.begin(), pool->peers.end(), this)); }

    void say(const std::string & s) {
        if (log) {
            log(s);
        }
    }

    int32_t get_seq() {
        if (seq < 0) {
            seq = be.seq_new();
            live.clear();
        }
        return seq;
    }

    // --- restore points ----------------------------------------------------------------------------------------
    bool points_on() const { return o.points_max > 0 && o.points_bytes > 0; }

    uint64_t cost_at(int64_t pos) const {
        const uint64_t b = be.rp_bytes_at(pos);
        return b > 0 ? b : fallback;
    }

    void free_point(size_t i) {
        const int32_t id = pts[i].id;
        pts_bytes -= std::min(pts_bytes, pts[i].bytes);
        pts.erase(pts.begin() + (ptrdiff_t) i);
        be.rp_free(id);
    }

    void free_above(int64_t p) {
        for (size_t i = 0; i < pts.size();) {
            if (pts[i].pos > p) {
                free_point(i);
            } else {
                ++i;
            }
        }
    }

    void free_all_points() {
        try {
            free_above(-1);
        } catch (...) {
            pts.clear();
            pts_bytes = 0;
        }
    }

    // gives up the least recently used point: the current prompt's len - 1 and last-turn points only when no other
    // is left, a root one after them; passes < 3 stops earlier (1: neither, 2: no root); false: none left
    bool evict_one(size_t keep = SIZE_MAX, int passes = 3) {
        size_t lru = SIZE_MAX;
        for (int pass = 0; pass < passes && lru == SIZE_MAX; ++pass) {
            for (size_t i = 0; i < pts.size(); ++i) {
                if (i == keep || (pass < 2 && pts[i].root) || (pass == 0 && pts[i].prot)) {
                    continue;
                }
                if (lru == SIZE_MAX || pts[i].used < pts[lru].used) {
                    lru = i;
                }
            }
        }
        if (lru == SIZE_MAX) {
            return false;
        }
        free_point(lru);
        return true;
    }

    bool over(size_t n_more, uint64_t b_more) const {
        return pts.size() + n_more > (size_t) std::max(0, o.points_max) || b_more > o.points_bytes ||
               pts_bytes > o.points_bytes - b_more;
    }

    // Room for n_more points holding b_more bytes, by giving up points; false when even none left is not enough.
    bool make_room(size_t n_more, uint64_t b_more, int passes = 3) {
        while (over(n_more, b_more)) {
            if (!evict_one(SIZE_MAX, passes)) {
                return false;
            }
        }
        return true;
    }

    // Keeps a point the backend took (room was made for it); a backend that says more than it planned is held to the
    // budget at once, the new point given up last.
    void add_point(const restore_point & rp, bool root, bool prot = false, int passes = 3) {
        for (size_t i = 0; i < pts.size(); ++i) {
            if (pts[i].pos == rp.pos) {  // (a newer copy of the same state)
                free_point(i);
                break;
            }
        }
        const uint64_t bytes = rp.bytes > 0 ? rp.bytes : fallback;
        if (!points_on() || bytes > o.points_bytes) {
            be.rp_free(rp.id);
            return;
        }
        pts.push_back(point{rp.id, rp.pos, ++tick, bytes, root, prot});
        pts_bytes += bytes;
        while (over(0, 0) && evict_one(pts.size() - 1, passes)) {
        }
        if (over(0, 0)) {
            free_point(pts.size() - 1);
        }
    }

    // takes a point at the live sequence's length, room made first (by the points evict_one's passes may give up)
    void take_here(bool root, bool prot = false, int passes = 3) {
        const int64_t  len  = (int64_t) live.size();
        const uint64_t cost = cost_at(len);
        if (!points_on() || len <= 0 || cost > o.points_bytes) {
            return;
        }
        for (size_t i = 0; i < pts.size(); ++i) {
            if (pts[i].pos == len) {  // the same state: freed before its replacement is taken
                free_point(i);
                break;
            }
        }
        if (!make_room(1, cost, passes)) {
            return;
        }
        add_point(be.rp_take(get_seq()), root, prot, passes);
    }

    static std::vector<picture_mark> filter_pics_before(const std::vector<picture_mark> & pics, int64_t len) {
        std::vector<picture_mark> out;
        for (const picture_mark & p : pics) {
            if (p.start < len) {
                out.push_back(p);
            }
        }
        return out;
    }

    // --- where a prompt can go on from -------------------------------------------------------------------------
    // the longest usable prefix of ids (shorter than ids, and not past reuse_cap) that a history and its points reach;
    // *at_point: the position of the point used (-1: the history goes on as it is)
    static int64_t reach(const std::vector<int32_t> & hist, const std::vector<int64_t> & positions,
                         const std::vector<int32_t> & ids, int64_t * at_point, int64_t reuse_cap = INT64_MAX) {
        const int64_t n   = (int64_t) ids.size();
        const int64_t cap = std::max<int64_t>(0, std::min<int64_t>(reuse_cap, n));
        const int64_t m   = std::min<int64_t>((int64_t) hist.size(), cap);
        int64_t       lcp = 0;
        while (lcp < m && hist[(size_t) lcp] == ids[(size_t) lcp]) {
            ++lcp;
        }
        *at_point = -1;
        if (lcp == (int64_t) hist.size() && lcp < n) {
            return lcp;
        }
        int64_t best = -1;
        for (int64_t p : positions) {
            if (p <= lcp && p < n && p > best) {
                best = p;
            }
        }
        if (best >= 0) {
            *at_point = best;
            return best;
        }
        return 0;
    }

    std::vector<int64_t> live_positions() const {
        std::vector<int64_t> v;
        for (const point & p : pts) {
            v.push_back(p.pos);
        }
        return v;
    }

    static std::vector<int64_t> kept_positions(const kept_conv & c) {
        std::vector<int64_t> v;
        for (const kept_point & p : c.pts) {
            v.push_back(p.pos);
        }
        return v;
    }

    // --- conversations set aside -------------------------------------------------------------------------------
    void kept_erase(size_t i) {
        kept_b -= std::min(kept_b, kept[i].bytes());
        kept.erase(kept.begin() + (ptrdiff_t) i);
    }

    // the limits: keep_max unpinned ones (and one pinned beyond), keep_bytes (one is kept even when it alone is
    // over); the least recently used given up first, the pinned ones last, never `newest`
    // (extra: more allowed, as when the file is read: save() writes the live conversation and a pinned one too)
    void kept_limit(size_t newest, size_t extra = 0) {
        const size_t cap = (size_t) std::max(0, o.keep_max) + extra;
        for (;;) {
            size_t unpinned = 0;
            for (const kept_conv & c : kept) {
                unpinned += c.pinned ? 0 : 1;
            }
            const bool too_many = unpinned > cap || kept.size() > cap + 1;
            const bool too_big  = kept_b > o.keep_bytes && kept.size() > 1;
            if (!too_many && !too_big) {
                return;
            }
            size_t lru = SIZE_MAX;
            for (int pass = 0; pass < 2 && lru == SIZE_MAX; ++pass) {
                for (size_t i = 0; i < kept.size(); ++i) {
                    if (i == newest || (pass == 0 && kept[i].pinned)) {
                        continue;
                    }
                    if (lru == SIZE_MAX || kept[i].used < kept[lru].used) {
                        lru = i;
                    }
                }
            }
            if (lru == SIZE_MAX) {
                if (newest < kept.size() && kept.size() == 1 && too_many) {
                    kept_erase(newest);  // (keep_max 0 and not pinned)
                }
                return;
            }
            say(fmt("maya-nemochonk: slots: gave up a kept conversation of %zu tokens (%.1f MiB; the least recently "
                    "used)", kept[lru].hist.size(), mib(kept[lru].bytes())));
            kept_erase(lru);
            if (newest != SIZE_MAX && lru < newest) {
                --newest;
            }
        }
    }

    // The points a conversation set aside takes along, at most keep_points: where its next turn goes on from (the last
    // prompt's len - 1 and last turn), its root, then the latest. (Each is a full recurrent state: tens of MiB.)
    std::vector<point> points_to_keep() const {
        std::vector<point> v = pts;
        if (o.keep_points <= 0 || v.size() <= (size_t) o.keep_points) {
            return v;
        }
        std::sort(v.begin(), v.end(), [](const point & a, const point & b) {
            const int ra = a.prot ? 0 : a.root ? 1 : 2, rb = b.prot ? 0 : b.root ? 1 : 2;
            return ra != rb ? ra < rb : a.pos > b.pos;
        });
        v.resize((size_t) o.keep_points);
        std::sort(v.begin(), v.end(), [](const point & a, const point & b) { return a.pos < b.pos; });
        return v;
    }

    // Sets the live conversation aside as bytes. move: the live sequence is emptied (its points freed); else a copy
    // is kept and the live one goes on as it is.
    void set_aside(bool move) {
        if (live.empty() || seq < 0 || steer_key != 0) {  // (a steered conversation is not set aside)
            return;
        }
        kept_conv c;
        try {
            c.hist = live;
            c.pics = filter_pics_before(live_pics, (int64_t) live.size());
            be.seq_write(seq, c.state);
            for (const point & p : points_to_keep()) {
                kept_point k;
                k.pos  = p.pos;
                k.root = p.root;
                be.rp_write(p.id, k.bytes);
                c.pts.push_back(std::move(k));
            }
        } catch (const std::exception & e) {
            say(std::string("maya-nemochonk: slots: could not set a conversation aside: ") + e.what());
            if (move) {
                drop();
            }
            return;
        }
        c.used   = ++tick;
        c.pinned = pinned;
        say(fmt("maya-nemochonk: slots: set aside a conversation of %zu tokens (%.1f MiB, %zu restore points%s)",
                c.hist.size(), mib(c.bytes()), c.pts.size(), c.pinned ? ", kept for its next turn" : ""));
        kept_b += c.bytes();
        kept.push_back(std::move(c));
        kept_limit(kept.size() - 1);
        if (move) {
            free_all_points();
            be.seq_clear(seq);
            live.clear();
            live_pics.clear();
            pinned = false;
        }
    }

    // The live sequence becomes c (taken out of the list by the caller). Throws after cleaning up: the live
    // sequence is then empty.
    void take_back(const kept_conv & c) {
        free_all_points();
        try {
            be.seq_read(get_seq(), c.state.data(), c.state.size());
            if (be.seq_len(seq) != (int64_t) c.hist.size()) {
                throw error(fmt("it holds %lld inputs, its history %zu", (long long) be.seq_len(seq), c.hist.size()));
            }
            live = c.hist;
            live_pics = filter_pics_before(c.pics, (int64_t) live.size());
            for (const kept_point & k : c.pts) {
                const restore_point rp = be.rp_read(k.bytes.data(), k.bytes.size());
                if (rp.pos > (int64_t) live.size() || rp.pos != k.pos) {   // load no longer checks the position
                    be.rp_free(rp.id);
                    throw error(rp.pos != k.pos ? "a restore point at another position"
                                                : "a restore point past its conversation");
                }
                add_point(rp, k.root);
            }
        } catch (...) {
            free_all_points();
            live.clear();
            live_pics.clear();
            try {
                be.seq_clear(seq);
            } catch (...) {
            }
            throw;
        }
        pinned = false;
        say(fmt("maya-nemochonk: slots: took back a conversation of %zu tokens (%zu restore points)", live.size(),
                pts.size()));
    }

    // The live sequence becomes src's first `at` inputs (src has a point there). false: nothing of src was taken, the
    // live sequence is empty.
    bool fork_from(impl & src, int64_t at, bool keep_on) {
        const point * sp = nullptr;
        for (const point & p : src.pts) {
            sp = p.pos == at ? &p : sp;
        }
        if (sp == nullptr) {
            return false;
        }
        const int32_t rp = sp->id;
        const bool    root = sp->root;
        if (keep_on && ((int64_t) live.size() >= o.keep_min || pinned)) {
            set_aside(true);
        }
        free_all_points();
        live.clear();
        live_pics.clear();
        pinned = false;
        try {
            be.seq_fork(src.get_seq(), get_seq(), rp);
        } catch (const std::exception & e) {
            say(std::string("maya-nemochonk: slots: a shared prefix could not be copied (read from 0): ") + e.what());
            be.seq_clear(get_seq());
            return true;  // (the live one is gone already: an empty conversation goes on)
        }
        live.assign(src.live.begin(), src.live.begin() + (ptrdiff_t) at);
        live_pics = filter_pics_before(src.live_pics, at);
        take_here(root);
        say(fmt("maya-nemochonk: slots: copied the first %lld tokens of another conversation (%zu tokens)",
                (long long) at, src.live.size()));
        return true;
    }

    // --- the prompt path ---------------------------------------------------------------------------------------
    int64_t prepare(const std::vector<int32_t> & ids, const convo_marks & mk, std::vector<int64_t> & snap_at,
                    bool cold, const std::vector<picture_mark> & pics) {
        snap_at.clear();
        plan_roots.clear();
        plan_prot.clear();
        written_n = 0;
        get_seq();
        if (!live.empty()) {
            be.seq_idx_restore(seq);   // admission - this conversation's index rows back in VRAM (never refuses)
        }
        for (point & p : pts) {
            p.prot = false;  // (the last prompt's; plan() marks this one's)
        }
        const int64_t n = (int64_t) ids.size();

        int64_t at_live = -1;
        int64_t r_live  = cold ? 0 : reach(live, live_positions(), ids, &at_live, picture_reuse_cap(live_pics, pics));

        // a kept conversation that goes further (never for a cold request: every prompt is read from token 0)
        size_t  best   = SIZE_MAX;
        int64_t r_best = r_live;
        if (io && !cold && (steer_key == 0 || !pool->shared)) {
            for (size_t i = 0; i < kept.size(); ++i) {
                int64_t       at = -1;
                const int64_t r  = reach(kept[i].hist, kept_positions(kept[i]), ids, &at,
                                         picture_reuse_cap(kept[i].pics, pics));
                if (r > r_best || (r == r_best && best != SIZE_MAX && r > 0 && kept[i].used > kept[best].used)) {
                    best   = i;
                    r_best = r;
                }
            }
        }
        const bool keep_on = io && (o.keep_max > 0 || pinned);

        // a kept conversation that this prompt would cut (it shares only its start)
        const bool partial = pool->shared && best != SIZE_MAX && (int64_t) kept[best].hist.size() - r_best >= o.keep_min;

        // another conversation of the engine shares more of the prompt (the same system prompt and tools): its state
        // there is copied, and it goes on undisturbed
        impl *  src    = nullptr;
        int64_t src_at = 0;
        if (pool->shared && !cold && points_on()) {
            for (impl * p : pool->peers) {
                if (p == this || p->seq < 0 || p->live.empty() || p->steer_key != steer_key) {
                    continue;
                }
                int64_t       at  = -1;
                const int64_t cap = std::min<int64_t>(picture_reuse_cap(p->live_pics, pics),
                                                      (int64_t) p->live.size() - 1);  // (a point, never its open end)
                const int64_t r   = reach(p->live, p->live_positions(), ids, &at, cap);
                if (at > 0 && r > src_at && r >= r_best && r >= (partial ? r_live : r_best) + o.keep_min) {
                    src    = p;
                    src_at = r;
                }
            }
        }
        if (src != nullptr && fork_from(*src, src_at, keep_on)) {
            r_live  = (int64_t) live.size();
            at_live = -1;
        } else if (best != SIZE_MAX) {
            kept_conv c = std::move(kept[best]);
            kept_b -= std::min(kept_b, c.bytes());
            kept.erase(kept.begin() + (ptrdiff_t) best);
            if (keep_on && ((int64_t) live.size() >= o.keep_min || pinned)) {
                set_aside(true);
            } else {
                free_all_points();
                be.seq_clear(seq);
                live.clear();
                live_pics.clear();
                pinned = false;
            }
            try {
                take_back(c);
                if (partial) {  // (only its start is used: it stays for its own next turn)
                    kept_b += c.bytes();
                    kept.push_back(std::move(c));
                }
            } catch (const std::exception & e) {
                say(std::string("maya-nemochonk: slots: a kept conversation was refused (read from 0): ") + e.what());
            }
            r_live = reach(live, live_positions(), ids, &at_live, picture_reuse_cap(live_pics, pics));
            kept_limit(SIZE_MAX);  // (the file's reading may have kept more)
        } else {
            int64_t root_at = 0;
            for (const point & p : pts) {
                root_at = p.root ? std::max(root_at, p.pos) : root_at;
            }
            if (pinned && r_live > root_at) {
                pinned = false;  // PAUSE keep's follow-up: it goes on past the root (a prompt that only shares the
                                 // root is another conversation, and the pinned one is set aside below)
            }
            if (keep_on && r_live < (int64_t) live.size() &&
                (pinned || ((int64_t) live.size() - r_live >= o.keep_min && o.keep_max > 0))) {
                set_aside(r_live == 0);  // a copy, unless nothing of it is reused
                pinned = false;          // (the copy holds the pin)
                r_live = reach(live, live_positions(), ids, &at_live, picture_reuse_cap(live_pics, pics));
            }
        }

        // bring the live sequence there
        if (at_live >= 0) {
            for (point & p : pts) {
                if (p.pos == at_live) {
                    be.seq_restore(seq, p.id);
                    p.used = ++tick;
                    break;
                }
            }
            live.resize((size_t) at_live);
            free_above(at_live);
        } else if (r_live == 0 && !live.empty()) {
            be.seq_clear(seq);
            live.clear();
            live_pics.clear();
            free_all_points();
        } else if (live.empty()) {
            free_all_points();
        }
        const int64_t reused = (int64_t) live.size();
        live_pics            = filter_pics_before(live_pics, reused);
        pending_pics         = pics;

        // len - 1, and a picture starting exactly at the live length, when the state ends right there. The latter
        // cannot be a snap_at point (append only takes points above its starting length), so take it now.
        bool have = false;
        for (const point & p : pts) {
            have = have || p.pos == reused;
        }
        bool picture_here = false;
        for (const picture_mark & p : pics) {
            picture_here = picture_here || p.start == reused;
        }
        if (reused > 0 && (reused == n - 1 || picture_here) && !have) {
            take_here(false, reused == n - 1);
        }
        plan(ids, mk, reused, snap_at, picture_reuse_cap(live_pics, pics), pics);
        return reused;
    }

    void plan(const std::vector<int32_t> & ids, const convo_marks & mk, int64_t from, std::vector<int64_t> & at,
              int64_t picture_cap, const std::vector<picture_mark> & pics) {
        at.clear();
        if (!points_on()) {
            return;
        }
        const int64_t                         n = (int64_t) ids.size();
        std::vector<std::pair<int64_t, bool>> cand;
        auto want = [&](int64_t p, bool root) {
            if (p <= from || p > n - 1 || p <= 0) {
                return;
            }
            for (auto & c : cand) {
                if (c.first == p) {
                    c.second = c.second || root;
                    return;
                }
            }
            cand.emplace_back(p, root);
        };
        want(n - 1, false);
        int64_t second = -1, last = -1, seen = 0;
        if (o.turn_id >= 0) {
            for (int64_t i = 0; i < n; ++i) {
                if (ids[(size_t) i] == o.turn_id) {
                    if (++seen == 2) {
                        second = i;
                    }
                    last = i;
                }
            }
        }
        want(mk.shared > 0 ? mk.shared : second, true);
        want(last, false);
        for (point & p : pts) {  // the points the next turn goes on from: given up after the others (written ones too)
            p.prot = p.prot || p.pos == n - 1 || (last > 0 && p.pos == last);
        }
        for (int32_t m : mk.marks) {
            want(m, false);
        }
        if (mk.tail > 0) {
            want(mk.tail, false);  // (the server's tail=<pos>: a position of this prompt, as marks and shared are)
        }
        // Picture boundaries: the first differing picture, and every picture after it, so a later content or
        // position change can resume at that picture's start after a cold or truncated read.
        if (picture_cap > 0) {
            want(picture_cap, false);
        }
        for (const picture_mark & p : pics) {
            if (p.start != picture_cap) {
                want(p.start, false);
            }
        }
        if (o.every > 0 && n >= 2) {
            int64_t p = ((n - 2) / o.every) * o.every;
            for (int k = 0; p > from && k < o.points_max; p -= o.every, ++k) {
                want(p, false);
            }
        }
        // within the budget, in that order of priority
        uint64_t total = 0;
        // (shared: the root points held stay - other conversations start from them - so the plan leaves them their room)
        size_t   roots   = 0;
        uint64_t roots_b = 0;
        for (const point & p : pts) {
            if (pool->shared && p.root) {
                ++roots;
                roots_b += p.bytes;
            }
        }
        if (roots >= (size_t) std::max(0, o.points_max) || roots_b >= o.points_bytes) {
            roots   = 0;
            roots_b = 0;
        }
        for (const auto & c : cand) {
            if ((int64_t) (at.size() + roots) >= o.points_max) {
                break;
            }
            const uint64_t b = cost_at(c.first);
            if (b > o.points_bytes - roots_b || total > o.points_bytes - roots_b - b) {
                continue;
            }
            total += b;
            at.push_back(c.first);
            if (c.second) {
                plan_roots.push_back(c.first);
            }
            if (c.first == n - 1 || c.first == last) {
                plan_prot.push_back(c.first);
            }
        }
        std::sort(at.begin(), at.end());
        if (!at.empty() && !make_room(at.size(), total)) {
            at.clear();  // (cannot happen: the plan fits an empty budget)
            plan_roots.clear();
            plan_prot.clear();
        }
    }

    void read(const std::vector<int32_t> & ids, int64_t from, int64_t n_done, const std::vector<restore_point> & rps) {
        live.insert(live.end(), ids.begin() + (ptrdiff_t) from, ids.begin() + (ptrdiff_t) (from + n_done));
        live_pics = filter_pics_before(pending_pics, (int64_t) live.size());
        for (size_t i = 0; i < rps.size(); ++i) {
            const bool root = std::find(plan_roots.begin(), plan_roots.end(), rps[i].pos) != plan_roots.end();
            const bool prot = std::find(plan_prot.begin(), plan_prot.end(), rps[i].pos) != plan_prot.end();
            try {
                add_point(rps[i], root, prot);
            } catch (...) {
                for (size_t k = i + 1; k < rps.size(); ++k) {
                    be.rp_free(rps[k].id);
                }
                throw;
            }
        }
        plan_roots.clear();
        plan_prot.clear();
    }

    void written(int32_t tok) {
        live.push_back(tok);
        ++written_n;
        if (o.written_every > 0 && written_n % o.written_every == 0) {
            take_here(false, false, 1);  // gives up only points that are neither root nor the prompt's len - 1 or
                                         // last turn: a long answer keeps where the next turn goes on from
        }
    }

    void drop() {
        live.clear();
        live_pics.clear();
        pending_pics.clear();
        pinned = false;
        free_all_points();
        if (seq >= 0) {
            try {
                be.seq_clear(seq);
            } catch (...) {
                try {
                    be.seq_free(seq);
                } catch (...) {
                }
                seq = -1;  // a new one on the next request
            }
        }
    }

    // --- the file ----------------------------------------------------------------------------------------------
    std::filesystem::path path() const { return std::filesystem::u8path(o.file); }

    static void put_conv(std::vector<uint8_t> & body, const kept_conv & c) {
        put_u64(body, c.used);
        put_u8(body, c.pinned ? 1 : 0);
        put_u64(body, (uint64_t) c.hist.size());
        for (int32_t t : c.hist) {
            put_u32(body, (uint32_t) t);
        }
        put_bytes(body, c.state);
        put_u32(body, (uint32_t) c.pts.size());
        for (const kept_point & k : c.pts) {
            put_u64(body, (uint64_t) k.pos);
            put_u8(body, k.root ? 1 : 0);
            put_bytes(body, k.bytes);
        }
    }

    void save() {
        if (o.file.empty() || !io) {
            return;
        }
        if (steer_key != 0) {  // (a steered conversation is not written: its setting is not recorded in the file)
            say("maya-nemochonk: slots: the conversation is steered: nothing is written to the file");
            return;
        }
        std::vector<kept_conv> all;
        if (!live.empty() && seq >= 0 && live_pics.empty()) {
            kept_conv c;
            try {
                c.hist = live;
                be.seq_write(seq, c.state);
                for (const point & p : pts) {
                    kept_point k;
                    k.pos  = p.pos;
                    k.root = p.root;
                    be.rp_write(p.id, k.bytes);
                    c.pts.push_back(std::move(k));
                }
                c.used   = ++tick;
                c.pinned = pinned;  // (PAUSE keep's pin, as the record says; a reader ignores it)
                all.push_back(std::move(c));
            } catch (const std::exception & e) {
                say(std::string("maya-nemochonk: slots: the live conversation could not be written: ") + e.what());
            }
        }
        std::vector<size_t> order;
        for (size_t i = 0; i < kept.size(); ++i) {
            order.push_back(i);
        }
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return kept[a].used > kept[b].used; });

        std::vector<uint8_t> head;
        head.insert(head.end(), FILE_MAGIC, FILE_MAGIC + 4);
        put_u32(head, FILE_VERSION);
        put_u32(head, (uint32_t) o.key.size());
        head.insert(head.end(), o.key.begin(), o.key.end());

        std::vector<std::vector<uint8_t>> recs;
        uint64_t                          total = head.size() + 8;
        size_t                            n_tok = 0;
        auto                              add   = [&](const kept_conv & c) {
            std::vector<uint8_t> body;
            put_conv(body, c);
            std::vector<uint8_t> r;
            put_u64(r, (uint64_t) body.size());
            put_u32(r, crc32_of(body.data(), body.size()));
            r.insert(r.end(), body.begin(), body.end());
            if (r.size() > o.file_bytes || total > o.file_bytes - r.size()) {
                say(fmt("maya-nemochonk: slots: a conversation of %zu tokens (%.1f MiB) is not written: the file "
                                                   "would be over its %.0f MiB",
                                                   c.hist.size(), mib(r.size()), mib(o.file_bytes)));
                return;
            }
            total += r.size();
            n_tok += c.hist.size();
            recs.push_back(std::move(r));
        };
        for (const kept_conv & c : all) {
            add(c);
        }
        for (size_t i : order) {
            if (kept[i].pics.empty()) {
                add(kept[i]);
            }
        }
        put_u32(head, (uint32_t) recs.size());
        put_u32(head, crc32_of(head.data(), head.size()));

        const std::filesystem::path p   = path();
        std::filesystem::path       tmp = p;
        tmp += ".tmp";
        std::error_code ec;
        {
            std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
            f.write((const char *) head.data(), (std::streamsize) head.size());
            for (const auto & r : recs) {
                f.write((const char *) r.data(), (std::streamsize) r.size());
            }
            f.flush();
            if (!f) {
                f.close();
                std::filesystem::remove(tmp, ec);
                say("maya-nemochonk: slots: could not write " + o.file + " (kept conversations not saved)");
                return;
            }
        }
        std::filesystem::rename(tmp, p, ec);
        if (ec) {
            std::error_code ec2;
            std::filesystem::remove(tmp, ec2);
            say("maya-nemochonk: slots: could not rename the kept conversations' file to " + o.file + ": " +
                ec.message());
            return;
        }
        say(fmt("maya-nemochonk: slots: wrote %zu conversation%s (%zu tokens, %.1f MiB) to ", recs.size(),
                recs.size() == 1 ? "" : "s", n_tok, mib(total)) +
            o.file);
    }

    void load() {
        if (o.file.empty() || !io) {
            return;
        }
        const std::filesystem::path p = path();
        std::error_code             ec;
        std::filesystem::path       tmp = p;
        tmp += ".tmp";
        std::filesystem::remove(tmp, ec);  // a save cut short (the engine was killed while writing)
        if (!std::filesystem::exists(p, ec)) {
            return;
        }
        const uintmax_t size = std::filesystem::file_size(p, ec);
        if (ec || size > o.file_bytes || size > (uintmax_t) SIZE_MAX / 2) {
            say("maya-nemochonk: slots: " + o.file + " is not read (its size is unknown or over the cap)");
            return;
        }
        // the file is mapped (read once, in place) where it can be; read into memory otherwise
        file_view fv;
        if (!fv.open(p, (size_t) size)) {
            say("maya-nemochonk: slots: could not read " + o.file);
            return;
        }
        const uint8_t * buf_data = fv.data();
        reader          r{buf_data, (size_t) size};
        uint32_t n_rec = 0;
        try {
            const uint8_t * magic = r.take(4);
            if (std::memcmp(magic, FILE_MAGIC, 4) != 0) {
                throw error("not a kept conversations' file");
            }
            if (r.u32() != FILE_VERSION) {
                throw error("another version of the layout");
            }
            const uint32_t kl  = r.u32();
            const uint8_t * kp = r.take(kl);
            n_rec              = r.u32();
            const size_t   hn  = (size_t) (r.p - buf_data);
            if (r.u32() != crc32_of(buf_data, hn)) {
                throw error("its header is damaged");
            }
            if (std::string((const char *) kp, kl) != o.key) {
                throw error("another model's, engine's or settings'");
            }
        } catch (const std::exception & e) {
            say("maya-nemochonk: slots: " + o.file + " is not read: " + e.what());
            return;
        }
        size_t taken = 0, refused = 0;
        for (uint32_t i = 0; i < n_rec && r.left > 0; ++i) {
            kept_conv       c;
            uint64_t        len = 0;
            uint32_t        crc = 0;
            const uint8_t * b   = nullptr;
            try {
                len = r.u64();
                crc = r.u32();
                b   = r.take(len);
            } catch (const std::exception &) {
                ++refused;
                say(fmt("maya-nemochonk: slots: ") + o.file + " is cut short: its other conversations are not read");
                break;
            }
            try {
                if (crc32_of(b, (size_t) len) != crc) {
                    throw error("damaged (CRC-32)");
                }
                reader q{b, (size_t) len};
                q.u64();
                q.u8();
                const uint64_t nh = q.u64();
                if (nh == 0 || nh > (uint64_t) q.left / 4) {
                    throw error("a history of a wrong length");
                }
                c.hist.resize((size_t) nh);
                for (auto & t : c.hist) {
                    t = (int32_t) q.u32();
                }
                const uint64_t sl = q.u64();
                const uint8_t * s = q.take(sl);
                c.state.assign(s, s + sl);
                const uint32_t np = q.u32();
                if (np > (uint32_t) std::max(0, o.points_max) + 64u) {
                    throw error("too many restore points");
                }
                for (uint32_t k = 0; k < np; ++k) {
                    kept_point kp;
                    kp.pos = (int64_t) q.u64();
                    kp.root = q.u8() != 0;
                    const uint64_t bl = q.u64();
                    const uint8_t * bb = q.take(bl);
                    kp.bytes.assign(bb, bb + bl);
                    if (kp.pos <= 0 || kp.pos > (int64_t) nh) {
                        throw error("a restore point past its conversation");
                    }
                    c.pts.push_back(std::move(kp));
                }
                if (q.left != 0) {
                    throw error("bytes past its end");
                }
                // what the backend says of the bytes (it checks the model, the geometry and every length): 0016 -
                // when the conversation is taken back (take_back checks the same and refuses it then; the request
                // reads from 0), not here, so a start does not read every kept state into the GPUs and out again.
                // MAYA_NC_SLOT_CHECK_AT_LOAD=1: here, as before.
                if (slot_check_at_load()) {
                    be.seq_read(get_seq(), c.state.data(), c.state.size());
                    const int64_t got = be.seq_len(seq);
                    be.seq_clear(seq);
                    if (got != (int64_t) nh) {
                        throw error("its state and its history differ in length");
                    }
                    for (const kept_point & k : c.pts) {
                        const restore_point rp = be.rp_read(k.bytes.data(), k.bytes.size());
                        be.rp_free(rp.id);
                        if (rp.pos != k.pos) {
                            throw error("a restore point at another position");
                        }
                    }
                }
            } catch (const std::exception & e) {
                ++refused;
                say(fmt("maya-nemochonk: slots: conversation %u of ", i + 1) + o.file + " is not read: " + e.what());
                continue;
            }
            c.used   = (uint64_t) (n_rec - i);
            c.pinned = false;
            kept_b += c.bytes();
            kept.push_back(std::move(c));
            ++taken;
        }
        tick = std::max<uint64_t>(tick, n_rec);
        kept_limit(SIZE_MAX, 2);  // all save() wrote: the live conversation, keep_max kept ones and a pinned one
        live.clear();
        say(fmt("maya-nemochonk: slots: read %zu conversation%s from ", taken, taken == 1 ? "" : "s") + o.file +
            (refused ? fmt(" (%zu refused)", refused) : std::string()));
    }
};

convo::convo(backend & be, const convo_options & o, log_fn log, convo_pool * pool)
    : p_(new impl(be, o, std::move(log), pool ? pool->s_ : std::make_shared<convo_pool::state>())) {}

convo::~convo() {
    try {
        p_->free_all_points();
        if (p_->seq >= 0) {
            p_->be.seq_free(p_->seq);
        }
    } catch (...) {
    }
}

const std::vector<int32_t> & convo::live() const {
    return p_->live;
}

int32_t convo::seq() {
    return p_->get_seq();
}

int64_t convo::reach(const std::vector<int32_t> & ids) const {
    int64_t at = -1;
    return impl::reach(p_->live, p_->live_positions(), ids, &at);
}

int64_t convo::reach_of(const std::vector<int32_t> & ids) const {
    const impl & P  = *p_;
    int64_t      at = -1;
    int64_t      r  = impl::reach(P.live, P.live_positions(), ids, &at);
    if (P.io) {
        for (const impl::kept_conv & c : P.kept) {
            r = std::max(r, impl::reach(c.hist, impl::kept_positions(c), ids, &at));
        }
    }
    return r;
}

int64_t convo::prepare(const std::vector<int32_t> & ids, const convo_marks & m, std::vector<int64_t> & snap_at,
                       bool cold, const std::vector<picture_mark> & pics) {
    return p_->prepare(ids, m, snap_at, cold, pics);
}

void convo::read(const std::vector<int32_t> & ids, int64_t from, int64_t n_done,
                 const std::vector<restore_point> & rps) {
    p_->read(ids, from, n_done, rps);
}

void convo::written(int32_t tok) {
    p_->written(tok);
}

void convo::set_steer(uint32_t key) {
    impl & P = *p_;
    if (!P.steer_seen) {
        P.steer_seen = true;
        P.steer_key  = key;
        if (key != 0 && !P.kept.empty() && !P.pool->shared) {  // (the file keeps no record of a conversation's setting)
            while (!P.kept.empty()) {
                P.kept_erase(P.kept.size() - 1);
            }
            P.say("maya-nemochonk: slots: a steered request: the conversations read from the file are given up");
        }
        return;
    }
    if (key == P.steer_key) {
        return;
    }
    P.steer_key = key;
    P.drop();
    if (P.pool->shared) {  // (the shared ones were all read without steering, and only such a prompt takes one back)
        return;
    }
    const size_t n = P.kept.size();
    while (!P.kept.empty()) {
        P.kept_erase(P.kept.size() - 1);
    }
    if (n > 0) {
        P.say("maya-nemochonk: slots: the steering setting changed: gave up " + std::to_string(n) +
              " kept conversation(s) and the live one");
    }
}

void convo::keep() {
    p_->pinned = !p_->live.empty();
}

void convo::drop() {
    p_->drop();
}

void convo::load() {
    try {
        p_->load();
    } catch (const std::exception & e) {
        p_->say(std::string("maya-nemochonk: slots: the file was not read: ") + e.what());
    }
}

void convo::save() {
    try {
        p_->save();
    } catch (const std::exception & e) {
        p_->say(std::string("maya-nemochonk: slots: the file was not written: ") + e.what());
    }
}

size_t convo::kept() const {
    return p_->kept.size();
}

uint64_t convo::kept_bytes() const {
    return p_->kept_b;
}

std::vector<int64_t> convo::point_positions() const {
    std::vector<int64_t> v = p_->live_positions();
    std::sort(v.begin(), v.end());
    return v;
}

uint64_t convo::point_bytes() const {
    return p_->pts_bytes;
}

}  // namespace nc
