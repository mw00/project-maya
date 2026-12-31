// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
#include "include/maya/drafter.h"

#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace maya::draft;

void require(bool ok, const char * what) {
    if (!ok) throw std::runtime_error(std::string("drafter test failed: ") + what);
}

template<class F>
void refuses(F action) {
    try {
        action();
    } catch (const std::exception &) {
        return;
    }
    throw std::runtime_error("expected drafter refusal");
}

config make_config(uint32_t family, const uint32_t *taps, uint32_t n_taps, float temperature = 0.0f) {
    config c{};
    c.family = family;
    c.max_drafts = 4;
    c.vocab = 512;
    c.n_embd = 8;
    c.n_layer = 4;
    c.tap_layers = taps;
    c.n_taps = n_taps;
    c.temperature = temperature;
    c.seed = 11;
    return c;
}

std::vector<float> hidden(uint32_t n, float salt) {
    std::vector<float> h(n);
    for (uint32_t i = 0; i < n; ++i) {
        h[i] = static_cast<float>(std::sin(static_cast<double>(i + 1) * 0.7 + salt));
    }
    return h;
}

void config_checks() {
    uint32_t taps[2] = {1, 3};
    require(check_config(make_config(dfly2, taps, 2)).empty(), "valid dfly2 config");
    require(check_config(make_config(dflash2, taps, 1)).empty(), "valid dflash2 config");
    require(check_config(make_config(dspark, nullptr, 0)).empty(), "valid dspark config");
    config bad = make_config(99, taps, 2);
    require(!check_config(bad).empty(), "unknown family refused");
    bad = make_config(dfly2, nullptr, 0);
    require(!check_config(bad).empty(), "dfly2 needs taps");
    bad = make_config(dflash2, nullptr, 0);
    require(!check_config(bad).empty(), "dflash2 needs taps");
    bad = make_config(dfly2, taps, 2);
    bad.max_drafts = 0;
    require(!check_config(bad).empty(), "zero max drafts refused");
    bad = make_config(dfly2, taps, 2);
    bad.vocab = 0;
    require(!check_config(bad).empty(), "zero vocab refused");
    bad = make_config(dfly2, taps, 2);
    bad.temperature = -1.0f;
    require(!check_config(bad).empty(), "negative temperature refused");
    uint32_t bad_taps[2] = {1, 1};
    bad = make_config(dfly2, bad_taps, 2);
    require(!check_config(bad).empty(), "duplicate taps refused");
    uint32_t out_tap[1] = {9};
    bad = make_config(dfly2, out_tap, 1);
    require(!check_config(bad).empty(), "tap out of range refused");
}

void family_checks() {
    uint32_t taps2[2] = {1, 3};
    uint32_t taps1[2] = {2, 3};
    for (uint32_t fam : {static_cast<uint32_t>(dfly2), static_cast<uint32_t>(dspark),
                         static_cast<uint32_t>(dflash2), static_cast<uint32_t>(mtp),
                         static_cast<uint32_t>(lookup)}) {
        const uint32_t *taps = fam == dflash2 ? taps1 : taps2;
        const uint32_t n_taps = (fam == dfly2 || fam == dspark || fam == dflash2 || fam == mtp || fam == lookup)
                                    ? (fam == dspark || fam == mtp || fam == lookup ? 1u : 2u)
                                    : 0u;
        config cfg = make_config(fam, taps, fam == dflash2 ? 1u : n_taps);
        Drafter drafter(cfg);
        require(drafter.drafter_family() == static_cast<family>(fam), "family accessor");
        require(!drafter.has_evidence(), "no evidence at start");
        uint32_t tok[4] = {};
        float conf[4] = {};
        require(drafter.propose(4, tok, conf) == 0, "no drafts before begin");
        drafter.begin(17, 5);
        require(!drafter.has_evidence(), "no evidence after begin");
        auto h = hidden(8, 0.3f);
        if (fam == dspark || fam == mtp || fam == lookup) {
            drafter.observe_token(21);
            require(drafter.has_evidence(), "token evidence");
        } else {
            if (fam == dflash2) drafter.observe_layer(2, h.data());
            else {
                drafter.observe_layer(1, h.data());
                drafter.observe_layer(3, hidden(8, 1.2f).data());
            }
            require(drafter.has_evidence(), "hidden evidence");
        }
        require(drafter.propose(0, tok, conf) == 0, "zero k returns zero");
        const uint32_t got = drafter.propose(4, tok, conf);
        require(got == 4, "proposes requested drafts");
        for (uint32_t i = 0; i < got; ++i) {
            require(tok[i] < cfg.vocab, "token in vocab");
            require(conf[i] >= 0.0f && conf[i] <= 1.0f && std::isfinite(conf[i]), "confidence range");
            if (i > 0) require(conf[i] <= conf[i - 1] + 1e-6f, "confidence decreasing");
            for (uint32_t j = 0; j < i; ++j) require(tok[i] != tok[j], "unique chain tokens");
        }
        // Determinism across instances.
        Drafter again(cfg);
        again.begin(17, 5);
        if (fam == dspark || fam == mtp || fam == lookup) again.observe_token(21);
        else if (fam == dflash2) again.observe_layer(2, h.data());
        else {
            again.observe_layer(1, h.data());
            auto h2 = hidden(8, 1.2f);
            again.observe_layer(3, h2.data());
        }
        uint32_t tok2[4] = {};
        float conf2[4] = {};
        require(again.propose(4, tok2, conf2) == 4, "second drafter proposes");
        require(std::memcmp(tok, tok2, 4 * sizeof(uint32_t)) == 0, "deterministic tokens");
        require(std::memcmp(conf, conf2, 4 * sizeof(float)) == 0, "deterministic confidence");
        refuses([&] { drafter.propose(5, tok, conf); });
        refuses([&] { drafter.observe_layer(9, h.data()); });
        refuses([&] { drafter.observe_token(cfg.vocab); });
        refuses([&] { drafter.observe_layer(1, nullptr); });
        require(drafter.stats().proposed == 4, "proposed metric");
        drafter.reset();
        require(!drafter.has_evidence() && drafter.stats().resets == 1, "reset clears evidence");
    }
}

void family_difference_checks() {
    uint32_t taps[1] = {1};
    config df = make_config(dfly2, taps, 1);
    config ds = make_config(dspark, taps, 1);
    config dfa = make_config(dflash2, taps, 1);
    auto h = hidden(8, 0.5f);
    uint32_t tokens[3][4] = {};
    float conf[4];
    int idx = 0;
    for (config cfg : {df, ds, dfa}) {
        Drafter d(cfg);
        d.begin(33, 2);
        d.observe_layer(1, h.data());
        d.observe_token(9);
        require(d.propose(4, tokens[idx], conf) == 4, "family proposes");
        ++idx;
    }
    require(std::memcmp(tokens[0], tokens[1], 4 * sizeof(uint32_t)) != 0, "dfly2 differs from dspark");
    require(std::memcmp(tokens[0], tokens[2], 4 * sizeof(uint32_t)) != 0, "dfly2 differs from dflash2");
    require(std::memcmp(tokens[1], tokens[2], 4 * sizeof(uint32_t)) != 0, "dspark differs from dflash2");

    // Untapped layer changes do not affect dfly2; tapped layer changes do.
    Drafter base(df), changed(df), ignored(df);
    for (Drafter *d : {&base, &changed, &ignored}) {
        d->begin(4, 1);
        d->observe_layer(1, h.data());
    }
    auto other = hidden(8, 2.2f);
    other[0] += 3.0f;
    changed.observe_layer(1, other.data());
    ignored.observe_layer(0, other.data());
    uint32_t ta[4], tb[4], tc[4];
    float c[4];
    require(base.propose(4, ta, c) == 4 && changed.propose(4, tb, c) == 4 && ignored.propose(4, tc, c) == 4,
            "tap probes");
    require(std::memcmp(ta, tb, 4 * sizeof(uint32_t)) != 0, "tapped change affects output");
    require(std::memcmp(ta, tc, 4 * sizeof(uint32_t)) == 0, "untapped layer ignored");

    // Sampled mode is deterministic and distinct from greedy.
    config sampled = df;
    sampled.temperature = 0.8f;
    Drafter g(df), s1(sampled), s2(sampled);
    for (Drafter *d : {&g, &s1, &s2}) {
        d->begin(4, 1);
        d->observe_layer(1, h.data());
    }
    uint32_t tg[4], ts1[4], ts2[4];
    require(g.propose(4, tg, c) == 4 && s1.propose(4, ts1, c) == 4 && s2.propose(4, ts2, c) == 4, "sampled");
    require(std::memcmp(ts1, ts2, 4 * sizeof(uint32_t)) == 0, "sampled deterministic");
    require(std::memcmp(tg, ts1, 4 * sizeof(uint32_t)) != 0, "sampled differs from greedy");

    // Small vocabulary bounds unique drafts.
    config tiny = make_config(dfly2, taps, 1);
    tiny.vocab = 2;
    Drafter td(tiny);
    td.begin(0, 0);
    td.observe_layer(1, h.data());
    uint32_t small[4] = {};
    require(td.propose(4, small, c) == 2, "tiny vocab caps unique drafts");
}

void verify_checks() {
    uint32_t taps[1] = {1};
    config cfg = make_config(dfly2, taps, 1);
    Drafter d(cfg);
    uint32_t accepted = 99, emitted[8] = {};
    // All accepted plus a bonus token.
    const uint32_t drafts[3] = {1, 2, 3};
    const int32_t model_ok[4] = {1, 2, 3, 9};
    require(d.verify(drafts, 3, model_ok, &accepted, emitted, 4) == 4, "all accepted emits bonus");
    require(accepted == 3 && emitted[0] == 1 && emitted[1] == 2 && emitted[2] == 3 && emitted[3] == 9,
            "all accepted contents");
    require(d.stats().accepted == 3 && d.stats().rejected == 0 && d.stats().bonus_emitted == 1, "all accepted stats");
    // Mismatch in the middle: accepted prefix plus correction.
    const int32_t model_miss[4] = {1, 7, 3, 9};
    require(d.verify(drafts, 3, model_miss, &accepted, emitted, 4) == 2, "mismatch emits correction");
    require(accepted == 1 && emitted[0] == 1 && emitted[1] == 7, "mismatch contents");
    require(d.stats().accepted == 4 && d.stats().rejected == 2, "mismatch stats");
    // First mismatch.
    const int32_t model_first[4] = {5, 2, 3, 9};
    require(d.verify(drafts, 3, model_first, &accepted, emitted, 4) == 1, "first mismatch");
    require(accepted == 0 && emitted[0] == 5, "first mismatch contents");
    // Non-finite model row rejects without emitting a correction.
    const int32_t model_nan[4] = {1, -1, 3, 9};
    require(d.verify(drafts, 3, model_nan, &accepted, emitted, 4) == 1, "non-finite stops");
    require(accepted == 1 && emitted[0] == 1, "non-finite contents");
    // No drafts: emits the bonus row only.
    const int32_t model_bonus[1] = {4};
    require(d.verify(nullptr, 0, model_bonus, &accepted, emitted, 1) == 1, "zero drafts bonus");
    require(accepted == 0 && emitted[0] == 4, "zero drafts contents");
    // Refusals.
    refuses([&] { d.verify(drafts, 3, model_ok, &accepted, emitted, 2); });
    refuses([&] { d.verify(drafts, 3, model_ok, nullptr, emitted, 4); });
    refuses([&] { d.verify(drafts, 5, model_ok, &accepted, emitted, 8); });
    require(d.stats().accepted == 5 && d.stats().rejected == 7 && d.stats().bonus_emitted == 2, "verify totals");
}

void name_checks() {
    require(std::string(family_name(dfly2)) == "dfly2", "dfly2 name");
    require(std::string(family_name(dspark)) == "dspark", "dspark name");
    require(std::string(family_name(dflash2)) == "dflash2", "dflash2 name");
    require(std::string(family_name(mtp)) == "mtp" && std::string(family_name(lookup)) == "lookup", "shared names");
    require(std::string(family_name(static_cast<family>(77))) == "unknown", "unknown name");
}
}  // namespace

int main() {
    try {
        config_checks();
        family_checks();
        family_difference_checks();
        verify_checks();
        name_checks();
        std::cout << "Drafter family checks passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
