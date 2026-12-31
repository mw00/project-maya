#!/usr/bin/env bash
# Project Maya - qwen4moe
#
# make_iquant_fixtures.sh: the importance-matrix quantizations of the tiny test model q4tiny-wide.
# Specification: llama.cpp PR #33626 (commit c1ba741d), MIT
#
# usage: tools/qwen4/make_iquant_fixtures.sh LLAMA_BIN [OUT_DIR] [--manifest FILE | --check FILE] [--compare ORACLE]
#   LLAMA_BIN        directory with llama-imatrix and llama-quantize (and optionally llama-simple) of a llama.cpp
#                    build at c1ba741d: cmake --build <build> --target llama-imatrix llama-quantize llama-simple
#   OUT_DIR          directory holding q4tiny-wide.gguf (python3 tools/qwen4/make_tiny_gguf.py writes it to
#                    bench/qwen4moe, the default); the files below are written next to it
#   --manifest FILE  write the sha256, size and tensor types of every output as JSON
#                    (tests/maya-core/iquant_manifest.json)
#   --check FILE     compare the outputs with such a manifest; exit 4 on any difference
#   --compare ORACLE then compare the engine with llama.cpp on every output. ORACLE is the q4_oracle binary that
#                    tools/qwen4/oracle/build.sh builds; its batch run (a fixed 40-token prompt, logits at every
#                    position) goes over q4tiny-wide.gguf, each output, and each output dequantized to F32 by
#                    llama-quantize. tests/maya-core/quant/iquant_compare.cpp, linked with the engine (q4_core of
#                    cmake -S tests/maya-core), runs the same tokens and checks the differences against its bars
#                    (it documents them). Work files go to OUT_DIR/q4tiny-wide-compare/.
# environment: THREADS (default 2); JOBS (default 2) build jobs and CXX (default g++) for --compare;
#              Q4O_ALLOW_OTHER_COMMIT=1 accepts tools built at another commit.
#
# Writes, in OUT_DIR:
#   q4tiny-wide-imatrix.txt      the fixed calibration text (in this script)
#   q4tiny-wide.imatrix.gguf     llama-imatrix over it: 14 chunks of 128 tokens, the MTP block included (--nextn)
#   q4tiny-wide-<T>.gguf         llama-quantize --imatrix, mostly tensors of type T, for T in IQ1_S IQ1_M IQ2_XXS IQ2_XS
#                                IQ2_S IQ3_XXS IQ3_S: the file type T, except IQ2_S, which comes from the file type
#                                IQ2_M (llama-quantize's IQ2_S file type writes IQ2_XS tensors, src/llama-quant.cpp)
#   q4tiny-wide-UD-mix.gguf      the per-role types of unsloth's UD-IQ2_M file, mapped onto the tiny model
# Every file needs three overrides, as the published files have: output_hc_down / output_hc_up get Q8_0 and the MTP
# projections (nextn.eh_proj, nextn.hc_head_down, nextn.hc_head_up) Q4_K, because llama-imatrix collects nothing for
# them and llama-quantize refuses the very-low-bit types without importance data; ple_conv1d stays F32, because its
# importance entry (2048 values) does not fit the 4-wide tensor and llama-quantize stops on that for every type
# except a copy. The outputs are deterministic (fixed text, relative file names, one llama.cpp build): running the
# script twice gives the same bytes, which --check verifies against the manifest. The variants are also usable by
# tests/maya-core/test_ref.cpp (its "quant" check reads bench/qwen4moe/q4tiny-wide-*.gguf).

set -euo pipefail

COMMIT=c1ba741d4b2f9f4a05b3689f21ccfd74c59e3b06
SOURCE_SHA256=88756342cabc99ff00941e24614b97d174d0f2c4aee7ac520e203385283d99a7  # tests/maya-core/tiny_manifest.json
THREADS=${THREADS:-2}
JOBS=${JOBS:-2}
CXX=${CXX:-g++}
IQ_TYPES="IQ1_S IQ1_M IQ2_XXS IQ2_XS IQ2_S IQ3_XXS IQ3_S"
ftype_of() { if [ "$1" = IQ2_S ]; then echo IQ2_M; else echo "$1"; fi; }

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)

usage() { awk 'NR < 4 { next } /^#/ { sub(/^# ?/, ""); print; next } { exit }' "${BASH_SOURCE[0]}"; }
say() { printf 'make_iquant_fixtures.sh: %s\n' "$*"; }
die() { printf 'make_iquant_fixtures.sh: error: %s\n' "$*" >&2; exit 1; }

LLAMA_BIN=""
OUT_DIR=""
MANIFEST=""
CHECK=""
ORACLE=""
while [ $# -gt 0 ]; do
    case "$1" in
        -h | --help) usage; exit 0 ;;
        --manifest) [ $# -ge 2 ] || die "--manifest needs a file"; MANIFEST=$2; shift 2 ;;
        --check) [ $# -ge 2 ] || die "--check needs a file"; CHECK=$2; shift 2 ;;
        --compare) [ $# -ge 2 ] || die "--compare needs the q4_oracle binary"; ORACLE=$2; shift 2 ;;
        -*) usage >&2; exit 2 ;;
        *)
            if [ -z "$LLAMA_BIN" ]; then LLAMA_BIN=$1
            elif [ -z "$OUT_DIR" ]; then OUT_DIR=$1
            else usage >&2; exit 2
            fi
            shift ;;
    esac
done
[ -n "$LLAMA_BIN" ] || { usage >&2; exit 2; }
[ -d "$LLAMA_BIN" ] || die "no directory $LLAMA_BIN"
LLAMA_BIN=$(cd "$LLAMA_BIN" && pwd)
OUT_DIR=${OUT_DIR:-$REPO/bench/qwen4moe}
[ -z "$MANIFEST" ] || MANIFEST=$(cd "$(dirname "$MANIFEST")" && pwd)/$(basename "$MANIFEST")
[ -z "$CHECK" ] || CHECK=$(cd "$(dirname "$CHECK")" && pwd)/$(basename "$CHECK")
if [ -n "$ORACLE" ]; then
    [ -x "$ORACLE" ] || die "--compare: $ORACLE is not an executable (tools/qwen4/oracle/build.sh builds q4_oracle)"
    ORACLE=$(cd "$(dirname "$ORACLE")" && pwd)/$(basename "$ORACLE")
fi

IMATRIX=$LLAMA_BIN/llama-imatrix
QUANTIZE=$LLAMA_BIN/llama-quantize
SIMPLE=$LLAMA_BIN/llama-simple
if [ ! -x "$IMATRIX" ] || [ ! -x "$QUANTIZE" ]; then
    die "no llama-imatrix / llama-quantize in $LLAMA_BIN"
fi
version=$("$IMATRIX" --version 2>&1 | grep -m1 '^version' || true)
case "$version" in
    *"commit ${COMMIT:0:7}"*) ;;
    *)
        [ "${Q4O_ALLOW_OTHER_COMMIT:-0}" = 1 ] || die "llama-imatrix reports '$version', the fixtures need ${COMMIT:0:7}"
        say "warning: llama-imatrix reports '$version', not commit ${COMMIT:0:7}" ;;
esac

sha256_of() {
    if command -v sha256sum >/dev/null; then
        sha256sum "$1" | cut -d' ' -f1
    else
        shasum -a 256 "$1" | cut -d' ' -f1
    fi
}

cd "$OUT_DIR" || die "no directory $OUT_DIR"
OUT_DIR=$(pwd)
[ -f q4tiny-wide.gguf ] || die "no $OUT_DIR/q4tiny-wide.gguf (python3 tools/qwen4/make_tiny_gguf.py writes it)"
[ "$(sha256_of q4tiny-wide.gguf)" = "$SOURCE_SHA256" ] ||
    die "q4tiny-wide.gguf is not the file of tests/maya-core/tiny_manifest.json (sha256 $SOURCE_SHA256)"

# 1. the calibration text (English prose, numbers, a little code and Q&A, about 1,830 tokens of the tiny vocabulary)
cat >q4tiny-wide-imatrix.txt <<'EOF'
The lighthouse keeper wrote down the weather every morning: wind from the west, a little rain, the sea calm.
On the island there were three houses, a chapel with a green door, and a harbour that froze in hard winters.
Ships came twice a month with flour, lamp oil, letters and newspapers that were always a week old.
The children learned to count with shells and to read with the labels on the tins in the store room.
When the fog came in, the horn sounded every thirty seconds until the bell rope was wet and heavy.

A recipe for bread: five hundred grams of flour, ten grams of salt, seven grams of yeast, and warm water.
Mix it, knead it for ten minutes, leave it for an hour, fold it twice, shape it, and bake it hot.
Numbers in a table: 3, 14, 15, 92, 65, 35, 89, 79, 32, 38, 46, 26, 43, 38, 32, 79, 50, 28, 84, 19.
Dates and times: 1 January 2024 at 09:30; 29 February 2028 at 23:59; the meeting moved to Room 4B.

def mean(values):
    total = 0.0
    for v in values:
        total += v
    return total / max(len(values), 1)

if __name__ == "__main__":
    print(mean([1, 2, 3, 4]))

Question: How many legs do three spiders and two birds have together? Answer: 3 x 8 + 2 x 2 = 28.
Question: What is the capital of France? Answer: Paris, on the river Seine.
Question: Translate "good morning" into German, French and Spanish. Answer: Guten Morgen, bonjour, buenos dias.

The old map showed a road that no longer existed, a mill by a stream, and a forest marked with small trees.
Walkers still followed the line of the road across the fields, because the stiles had been kept in good repair.
In autumn the stream ran fast and brown; in summer it shrank to a few clear pools full of small fish.
A notice by the gate asked visitors to close it behind them and to keep dogs on a lead near the sheep.

Rules of the game: each player draws seven tiles, places a word on the board, and scores the letters.
A blank tile counts as any letter but scores nothing; a word across a red square scores three times.
The game ends when the bag is empty and one player has used every tile, or when nobody can move.

Notes from the workshop: the drill press needs a new belt; the bench vice is loose; order more sandpaper.
Measure twice, cut once. Label every box. Sweep the floor before the varnish goes on, not after.
The radio in the corner played old songs all afternoon, and the kettle was never quite empty.

Weather report for the coast: rain at first, clearing from the west later; winds moderate, becoming light.
Visibility good, occasionally poor in showers. Sea state slight or moderate. Outlook: fair for two days.

The library opened at nine, closed for lunch at one, and opened again until six on weekdays.
On Saturdays it opened only in the morning, and on Sundays the key was kept by the woman at the bakery.
Readers could borrow four books at a time for three weeks, and renew them once if nobody else was waiting.
EOF

# 2. the importance matrix (n_batch = n_ctx, as --nextn requires; no perplexity)
say "llama-imatrix"
"$IMATRIX" -m q4tiny-wide.gguf -f q4tiny-wide-imatrix.txt -o q4tiny-wide.imatrix.gguf -c 128 -b 128 --no-ppl \
    --nextn -t "$THREADS" >q4tiny-wide.imatrix.log 2>&1 || die "llama-imatrix failed (see $OUT_DIR/q4tiny-wide.imatrix.log)"

# 3. the quantizations
COMMON=(--tensor-type 'output_hc_(down|up)=q8_0' --tensor-type 'nextn\.=q4_k' --tensor-type 'ple_conv1d=f32')

# UD-IQ2_M (general.file_type 29) per role: layers 0-7 of 40 -> tiny layer 0, layers 8-39 -> 1-3, the MTP block 40 -> 4
UD_MIX=(
    --token-embedding-type iq4_nl --output-tensor-type q5_k
    --tensor-type 'blk\.4\.=q4_k'
    --tensor-type 'blk\.0\.ffn_(gate|up)_exps=iq2_s' --tensor-type 'blk\.0\.ffn_down_exps=iq3_xxs'
    --tensor-type 'ffn_(gate|up)_exps=iq3_xxs' --tensor-type 'ffn_down_exps=iq3_s'
    --tensor-type 'ffn_(gate|up|down)_shexp=q5_k'
    --tensor-type 'attn_(q|k|v|output)\.weight=q8_0' --tensor-type 'attn_qkv_gate=q4_k'
    --tensor-type 'hc_(attn|ffn)_down_inject=q8_0' --tensor-type 'hc_(attn|ffn)_up=q6_k'
    --tensor-type 'output_hc_(down|up)=q8_0' --tensor-type 'ple_conv1d=f32' --tensor-type 'ple_(key|value)=bf16'
    --tensor-type 'ssm_beta_alpha=q8_0' --tensor-type 'ssm_out=q6_k' --tensor-type 'per_layer_token_embd=iq4_nl'
)

quantize() {  # name, type, args...
    local name=$1 type=$2
    shift 2
    "$QUANTIZE" --imatrix q4tiny-wide.imatrix.gguf "$@" q4tiny-wide.gguf "q4tiny-wide-$name.gguf.part" "$type" \
        "$THREADS" >"q4tiny-wide-$name.log" 2>&1 || die "llama-quantize $name failed (see $OUT_DIR/q4tiny-wide-$name.log)"
    mv "q4tiny-wide-$name.gguf.part" "q4tiny-wide-$name.gguf"
    say "q4tiny-wide-$name.gguf"
}
for t in $IQ_TYPES; do
    quantize "$t" "$(ftype_of "$t")" "${COMMON[@]}"
done
quantize UD-mix IQ2_M "${UD_MIX[@]}"

# 4. llama.cpp runs each file (a few tokens)
if [ -x "$SIMPLE" ]; then
    for t in $IQ_TYPES UD-mix; do
        "$SIMPLE" -m "q4tiny-wide-$t.gguf" -n 4 "The quick brown fox" >/dev/null 2>"q4tiny-wide-$t.simple.log" ||
            die "llama-simple failed on q4tiny-wide-$t.gguf (see $OUT_DIR/q4tiny-wide-$t.simple.log)"
    done
    say "llama-simple generated 4 tokens with every file"
fi

# 5. the manifest
OUTPUTS=(q4tiny-wide-imatrix.txt q4tiny-wide.imatrix.gguf)
for t in $IQ_TYPES UD-mix; do OUTPUTS+=("q4tiny-wide-$t.gguf"); done
python3 -I -B - "$HERE" "$COMMIT" "$SOURCE_SHA256" "${MANIFEST:--}" "${CHECK:--}" "${OUTPUTS[@]}" <<'EOF'
import hashlib, json, os, sys

tools, commit, source_sha, manifest, check = sys.argv[1:6]
files = sys.argv[6:]
sys.path.insert(0, tools)
import q4gguf as G  # noqa: E402


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


recipes = {"UD-mix": "IQ2_M base; the per-role types of UD-IQ2_M (see tools/qwen4/make_iquant_fixtures.sh)"}
out = {"about": "Project Maya - qwen4moe: the importance-matrix quantizations of the tiny test model q4tiny-wide "
                "(tests/maya-core/tiny_manifest.json); tools/qwen4/make_iquant_fixtures.sh writes them and this file, "
                "and its --check compares the sha256 values",
       "specification": "llama.cpp PR #33626 (commit c1ba741d)",
       "generator": "tools/qwen4/make_iquant_fixtures.sh", "llama_cpp_commit": commit,
       "source": {"file": "q4tiny-wide.gguf", "sha256": source_sha}, "files": []}
for f in files:
    e = {"file": f, "sha256": sha256(f), "size": os.path.getsize(f)}
    if f.endswith(".gguf") and f.startswith("q4tiny-wide-"):
        name = f[len("q4tiny-wide-"):-len(".gguf")]
        e["quantize_type"] = "IQ2_M" if name in ("UD-mix", "IQ2_S") else name
        if name in recipes:
            e["recipe"] = recipes[name]
        with G.GGUFReader(f) as r:
            counts = {}
            for t in r.tensors:
                counts[t.type_name] = counts.get(t.type_name, 0) + 1
            e["tensor_types"] = dict(sorted(counts.items()))
            e["file_type"] = r.get("general.file_type")
    out["files"].append(e)
    print(f"  {e['sha256'][:16]}  {e['size']:9d}  {f}  {json.dumps(e.get('tensor_types', ''))}")

if manifest != "-":
    with open(manifest, "w", encoding="utf-8") as fo:
        json.dump(out, fo, indent=2)
        fo.write("\n")
    print(f"wrote {manifest}")
if check != "-":
    with open(check, encoding="utf-8") as fi:
        ref = json.load(fi)
    want = {e["file"]: e["sha256"] for e in ref.get("files", [])}
    got = {e["file"]: e["sha256"] for e in out["files"]}
    bad = sorted(f for f in set(want) | set(got) if want.get(f) != got.get(f))
    for f in bad:
        print(f"DIFFERENT {f}: manifest {want.get(f)}, now {got.get(f)}", file=sys.stderr)
    if bad:
        sys.exit(4)
    print(f"every output matches {check}")
EOF

# 6. with --compare: the engine against llama.cpp on the same files
if [ -n "$ORACLE" ]; then
    CMP=$OUT_DIR/q4tiny-wide-compare
    mkdir -p "$CMP"
    oracle_batch() {  # model, name
        mkdir -p "$CMP/$2"
        "$ORACLE" --model "$1" --out "$CMP/$2" --runs batch >"$CMP/$2.log" 2>&1 ||
            die "q4_oracle failed on $1 (see $CMP/$2.log)"
    }
    oracle_batch q4tiny-wide.gguf F32
    for t in $IQ_TYPES UD-mix; do
        oracle_batch "q4tiny-wide-$t.gguf" "$t"
        # ggml's to_float of every weight: llama.cpp then computes FP32 products, as the engine does
        "$QUANTIZE" --allow-requantize "q4tiny-wide-$t.gguf" "$CMP/$t-f32.gguf" F32 "$THREADS" >"$CMP/$t-f32.log" 2>&1 ||
            die "llama-quantize could not dequantize q4tiny-wide-$t.gguf (see $CMP/$t-f32.log)"
        oracle_batch "$CMP/$t-f32.gguf" "$t-f32"
        rm -f "$CMP/$t-f32.gguf"
    done
    say "q4_oracle: the batch run on every file and on its F32 dequantization"
    { cmake -S "$REPO/tests/maya-core" -B "$CMP/build" -DCMAKE_BUILD_TYPE=Release &&
        cmake --build "$CMP/build" --target q4_core -j "$JOBS"; } >"$CMP/build.log" 2>&1 ||
        die "building the engine failed (see $CMP/build.log)"
    "$CXX" -std=c++17 -O2 -ffp-contract=off -Wall -Wextra -I"$REPO/maya-core" -I"$REPO/tests/maya-core" \
        "$REPO/tests/maya-core/quant/iquant_compare.cpp" "$CMP/build/libq4_core.a" -pthread -o "$CMP/iquant_compare" ||
        die "building tests/maya-core/quant/iquant_compare.cpp failed"
    # shellcheck disable=SC2086
    "$CMP/iquant_compare" . "$CMP" F32 $IQ_TYPES UD-mix || die "the engine's logits are outside a bar (above)"
fi
