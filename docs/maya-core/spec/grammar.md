# Native request grammars

SPDX-License-Identifier: Apache-2.0

The optional DS4 grammar constrains decoded Unicode text. Enable it with
`MAYA_DS4_GRAMMAR=1`. A supported DS4 byte-BPE GGUF vocabulary advertises
`INFO grammar=1 grammar_replay=1`. Other starts advertise zero and reject requests.
No external grammar library, tokenizer implementation or model is loaded.

The immutable program maps named rules to alternatives of terminal predicates
and rule references. A request frontier contains stacks with the next symbol
at the end. Expand a rule into every alternative, retaining terminal-fronted
stacks. Consuming a Unicode scalar keeps matching terminal stacks and expands
their tails. An empty stack accepts termination. A partial UTF-8 scalar is
retained across token boundaries only if its possible scalar interval intersects
a next terminal. Overlong encodings, surrogates and out-of-range scalars fail.

GBNF supports named rules, root, alternatives, strings, Unicode classes/ranges,
negation, dot, groups, comments, `?`, `*`, `+`, and bounded `{m}`, `{m,n}`, `{m,}`.
Escapes include quote, backslash, bracket, hyphen, n/r/t and x/u/U hexadecimal.
Undefined, nonproductive, duplicate and left-recursive rules are rejected. This
includes nullable left recursion. Source is limited to 65536 UTF-8 bytes,
4096 rules, 4096 symbols per sequence/stack, nesting 64, repetition counts 256,
4096 frontier/pending stacks and 65536 expansions per scalar. Resource exhaustion
emits ERR and DONE grammar for only the affected request; the engine never removes grammar restrictions to continue.
Left recursion and limits are explicit restrictions of this initial implementation.

The sampler applies the grammar after bias/penalties and before top-k/top-p/min-p,
temperature and drawing. EOS is eligible only in an accepting state. Empty or
non-normal vocabulary pieces are banned. Forced starts and request stop-id overrides are refused. `grammar_after=ID`
delays masking until ID is accepted; the trigger does not enter the grammar.
Budget-forced reasoning closure can activate it too. GPU
sampling, top-list and native speculative shortcuts become ineligible while a
grammar is active. The normal speculative verifier uses the constrained target
distribution and advances state for emitted tokens only; proposal rejection and
KV rollback do not advance it. Sampler copies contain independent frontier state.
Reset removes the grammar before prompt history is accepted for penalties.

GEN carries `grammar_hex=<UTF-8 hex>` and optionally `grammar_replay=N`. Replay
consumes the last N prompt ids only, as previously emitted answer tokens; ordinary
prompt and prefix-cache ids never enter the grammar. Each request compiles and
validates its own state before prefill. A pending activation cannot include replay. Cancellation does not retain grammar state.

OpenAI chat completions and Anthropic messages accept explicit `grammar`,
`guided_grammar` or `structured_outputs.grammar`. Null means absent, conflicting
values fail, and legacy JSON/response-format aliases keep their current handling.
Preflight invokes the same native parser with `maya-core --grammar-check`, reading
GBNF from stdin without loading a model. Reasoning uses its explicit close-token trigger; replay includes only the final
answer suffix. Active tools are explicitly refused.
Responses currently rejects explicit grammar instead of silently ignoring it.
Output stopped by max_tokens or an external cancellation may remain a valid prefix.
Host masking currently tests vocabulary pieces individually and has a measurable
cost; no speed or cross-backend GPU equivalence claim is made.
