// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/grammar.md
#include "q4_grammar.h"
#include "q4_sampler.h"
#include "q4_serve.h"
#include "q4_fake_backend.h"
#include <sstream>
#include <thread>
#include <cstdio>
#include <limits>
#include <stdexcept>

namespace {
int failures = 0;
void check(bool ok, const char *why) { if (!ok) { ++failures; std::fprintf(stderr, "%s\n", why); } }
void rejects(const std::string &text) {
    try { q4::grammar g(text); check(false, "invalid grammar accepted"); } catch (const std::exception &) {}
}
std::string hex(const std::string &text) {
    const char *digits = "0123456789abcdef"; std::string out;
    for (uint8_t b : text) { out += digits[b >> 4]; out += digits[b & 15]; } return out;
}
void protocol(int parallel) {
    q4test::fake_options options; options.n_vocab = 8; options.n_seq_max = 2;
    q4test::fake_backend be(options);
    q4::serve_options opt; opt.parallel = parallel; opt.end_ids = {1};
    opt.grammar_pieces = std::make_shared<const std::vector<std::string>>(std::vector<std::string>{"a","","b","x","c","d","e","f"});
    q4test::pipe_in input; q4test::pipe_out output; std::ostringstream log;
    std::istream in(&input); std::ostream out(&output);
    q4::serve_session session(be,opt,in,out,log);
    int result = -1; std::thread worker([&] { result = session.run(); });
    q4test::pipe_out::line line;
    bool ready = false;
    while (output.next(line,5)) if (line.text.rfind("READY",0) == 0) { ready = true; break; }
    check(ready,"protocol ready timeout");
    int rid = 0;
    auto request = [&](const std::string &keys, const std::string &prompt = "7,7") {
        ++rid;
        input.write("GEN 32 " + (parallel > 1 ? "rid=" + std::to_string(rid) + " " : "") + keys + " " + prompt + "\n");
        std::string response; bool done = false;
        while (output.next(line,5)) { response += line.text + "\n"; if (line.text.rfind("DONE",0)==0) { done=true; break; } }
        check(done,"protocol request timeout"); return response;
    };
    const auto normal = request("grammar_hex=" + hex("root ::= \"ab\""));
    check(normal.find("ERR") == std::string::npos && normal.find(" stop ") != std::string::npos,"constrained protocol did not stop");
    const auto changed = request("grammar_hex=" + hex("root ::= \"x\""));
    check(changed.find("ERR") == std::string::npos,"changed grammar with cached prompt failed");
    const auto replay = request("grammar_replay=1 grammar_hex=" + hex("root ::= \"ab\""), "7,0");
    check(replay.find("ERR") == std::string::npos && replay.find(" stop ") != std::string::npos,"final suffix replay failed");
    const auto reasoning = request("logit_bias=4:1000 grammar_after=3 think_budget=1 think_end=3 grammar_hex=" + hex("root ::= \"ab\""));
    check(reasoning.find("ERR") == std::string::npos && reasoning.find(" stop ") != std::string::npos,"delayed reasoning grammar failed");
    const auto invalid = request("grammar_hex=" + hex("root ::= missing"));
    check(invalid.find("ERR") != std::string::npos,"invalid request accepted");
    // Valid grammar whose ambiguity exceeds the frontier bound while decoding.
    const auto pathological = request("logit_bias=0:1000 grammar_hex=" + hex("root ::= \"a\" root? root? | \"\""));
    check(pathological.find("ERR") != std::string::npos && pathological.find(" grammar ") != std::string::npos,"runtime grammar exhaustion not isolated");
    const auto followup = request("grammar_hex=" + hex("root ::= \"x\""));
    check(followup.find("ERR") == std::string::npos && followup.find(" stop ") != std::string::npos,"request after grammar failure did not recover");

    if (parallel > 1) {
        std::atomic<bool> released{false};
        be.on_step = [&](int32_t seq, int64_t len, int64_t) {
            if (seq == 0 && len >= 2) while (!released.load()) std::this_thread::yield();
        };
        input.write("GEN 32 rid=101 slot=0 grammar_hex=" + hex("root ::= \"a\"{24}") + " 7,7\n");
        bool first = false;
        while (output.next(line,5)) if (line.text.rfind("T 101 ",0)==0) { first=true; break; }
        check(first,"cancel fixture produced no first token");
        input.write("GEN 8 rid=102 slot=1 grammar_hex=" + hex("root ::= \"x\"") + " 7,7\nSTOP 101\n");
        check(input.wait_drained(5),"cancel control not consumed"); released.store(true);
        int terminals = 0; bool sibling_ok = false, cancelled = false;
        while (terminals < 2 && output.next(line,5)) {
            if (line.text.rfind("T 102 ",0)==0) check(line.text=="T 102 3" || line.text=="T 102 1","grammar leaked across live slots");
            if (line.text.rfind("DONE 101 ",0)==0) { ++terminals; cancelled=line.text.find(" cancel ")!=std::string::npos; }
            if (line.text.rfind("DONE 102 ",0)==0) { ++terminals; sibling_ok=line.text.find(" stop ")!=std::string::npos; }
        }
        check(terminals==2 && cancelled && sibling_ok,"cancelled request affected sibling grammar");
        be.on_step = {};
        check(request("grammar_hex="+hex("root ::= \"b\"")).find("ERR")==std::string::npos,"cancelled grammar leaked into followup");
    }
    input.write("QUIT\n"); input.close(); worker.join(); check(result==0,"grammar failure killed worker");
}

}
int main() {
    q4::grammar g("root ::= \"{\" ws \"\\\"ok\\\"\" ws \":\" ws (\"true\" | \"false\") ws \"}\"\nws ::= [ \\t\\n\\r]*\n");
    check(!g.complete(), "premature complete");
    check(g.allows("{\"ok\":"), "JSON prefix rejected");
    check(!g.allows("{\"bad\":"), "invalid key accepted");
    check(g.feed("{\"ok\":"), "feed JSON prefix");
    auto sibling = g;
    check(g.feed("true}"), "true branch rejected");
    check(sibling.feed(" false }"), "false sibling rejected");
    check(g.complete() && sibling.complete(), "completion missing");
    check(!g.allows("x"), "postcompletion token accepted");
    q4::grammar recursive("root ::= \"[\" (root | [0-9]+) \" ]\" | \"x\"\n");
    check(recursive.allows("[[123 ] ]"), "right recursion");
    q4::grammar multiline("root ::= \"a\"\n  | \"b\"\n");
    check(multiline.allows("a") && multiline.allows("b"), "multiline alternatives");
    q4::grammar optional("root ::= (\"a\"? \"b\"?){2,3}\n");
    check(optional.complete() && optional.allows("ababab"), "nullable expansion");
    check(!optional.allows("abababab"), "bounded repetition");
    q4::grammar unicode("root ::= [α-ω]+ \"😀\"\n");
    check(unicode.feed("αβ"), "Unicode range");
    check(unicode.allows(std::string("\xf0", 1)), "partial astral prefix");
    check(!unicode.allows(std::string("\xe0\x80", 2)), "overlong partial UTF8 accepted");
    check(!unicode.allows(std::string("\xed\xa0", 2)), "surrogate prefix accepted");
    check(unicode.feed(std::string("\xf0\x9f", 2)) && !unicode.complete(), "split scalar first half");
    check(unicode.feed(std::string("\x98\x80", 2)) && unicode.complete(), "split scalar second half");
    q4::grammar ascii("root ::= [a-z]+\n");
    check(!ascii.allows(std::string("\xc2", 1)), "impossible partial scalar accepted");
    q4::grammar negative("root ::= [^a-c] .\n");
    check(negative.allows("d😀") && !negative.allows("a!"), "inverted class");
    for (const char *bad : {"root ::= missing", "root ::= root | \"a\"", "root ::= \"a\"* root | \"b\"", "x ::= \"a\"", "root ::= [z-a]", "root ::= \"\\q\"", "root ::= \"a\"{9,2}", "root ::= \"a\"\nroot ::= \"b\"", "root ::= \"a\"***", "root ::= [a] trailing"}) rejects(bad);
    rejects(std::string("root ::= \"a\"\0garbage", 22));
    auto pieces = std::make_shared<const std::vector<std::string>>(std::vector<std::string>{"a", "b", "ab", "", "x"});
    auto ends = std::make_shared<const std::vector<uint8_t>>(std::vector<uint8_t>{0,0,0,1,0});
    q4::sampler s(5); q4::sampling_params p;
    s.reset(p, 123); s.accept(4); // A prompt never enters grammar state.
    s.constrain(q4::grammar("root ::= \"ab\""), pieces, ends);
    check(!s.plain_greedy() && !s.gpu_eligible() && s.top_need() == 0, "unsafe sampler shortcut");
    float logits[] = {2,3,1,9,10};
    check(s.sample(logits) == 0, "mask before greedy");
    q4::sampler clone = s;
    s.accept(0); check(s.sample(logits) == 1, "grammar state advance");
    check(clone.sample(logits) == 0, "clone shares mutable grammar state");
    s.accept(1); check(s.sample(logits) == 3, "EOS after completion");
    s.reset(p,123); check(s.sample(logits) == 4 && s.plain_greedy(), "grammar leaked into next request");
    p.temperature = 1; p.top_k = 1;
    s.reset(p,123); s.constrain(q4::grammar("root ::= \"ab\""),pieces,ends);
    std::vector<std::pair<int32_t,double>> dist;
    s.distribution(logits,dist);
    check(dist.size() == 1 && dist[0].first == 0, "grammar missing in rejection distribution");
    check(s.sample(logits) == 0, "top-k ran before mask");
    p.logit_bias = {{0,-std::numeric_limits<float>::infinity()},{2,-std::numeric_limits<float>::infinity()}};
    s.reset(p,0); s.constrain(q4::grammar("root ::= \"ab\""),pieces,ends);
    check(s.sample(logits) == -1, "starvation must fail closed");

    s.reset(q4::sampling_params{},0);
    s.constrain(q4::grammar("root ::= \"ab\""), pieces, ends,4);
    check(s.sample(logits)==4,"reasoning prematurely constrained");
    s.accept(4); check(s.sample(logits)==0,"reasoning-close trigger missing");
    auto waiting = s; s.accept(0); check(waiting.sample(logits)==0,"trigger clone isolation");
    protocol(1); protocol(2);
    return failures ? 1 : 0;
}
