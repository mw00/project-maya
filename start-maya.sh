#!/bin/bash
# start-maya.sh - Maya/GLM serve with the gfx906 / MI50 defaults that were measured at the pillar.
#
#   ./start-maya.sh              start (the defaults below are the measured optimum, not a guess)
#   ./start-maya.sh --print      only show the generated config and the command
#   ./start-maya.sh --check-only run the pre-flight checks only
#   ./start-maya.sh --stop       stop the engine
#
# Every value below carries the number it was measured with and the work item that measured it.
# "AR" = autoregressive anchor (no drafter, 200 tokens, temperature 0, four runs discarded, six
# measured); "production" = the same request with the DFlash2 drafter. Gains are in ms/token unless
# stated otherwise. The full table, including everything that was measured and REJECTED, is in
# docs/GFX906-SETTINGS.md.
#
# MTP / drafter: the drafter is on by default (19.72 ms/token = 50.7 tok/s instead of 32.2 ms/token
# on the AR path). The AR anchor - the reproducible reference, 0.08 % run-to-run - is reached by
# starting with an EMPTY DFLASH:   DFLASH= ./start-maya.sh
#
# Guards (a leftover process once held 32 GB of VRAM, the engine started with 9,363 instead of
# 12,288 slots and ran 1.79x slower, without an error message):
#   1 flock  2 no foreign engine on the port  3 VRAM free  4 check the slot count after start
set -u

# ==================== PATHS - the only three lines a new machine needs ====================
ENGINE_DIR="${ENGINE_DIR:-/path/to/maya-engine}"                                    # contains serve/ and the build tree
MODEL_PACK="${MODEL_PACK:-/path/to/models/Maya-M-pack}"                             # the pack: index.txt + tokenizer/
DFLASH_MODEL="${DFLASH_MODEL:-/path/to/models/GLM-5.3-Flash-DFlash2-Q4_K_M.gguf}"   # the model's own draft block
RUN_DIR="${RUN_DIR:-/path/to/run}"                                                  # slots, prompt cache, generated config
RAMDISK_PACK="${RAMDISK_PACK:-/mnt/ram/Maya-M-pack}"                                # the same pack on a RAM disk, if present
# A107: a route profile built from your own traffic is worth -0.64 % AR (31.749 -> 31.547 ms) at the
# same VRAM hit; the file is machine-specific, so nothing is shipped here. Build it with
# `tools/make_profile.py --glm --reorder` over real requests. Empty = off.
EXPERT_PROFILE="${EXPERT_PROFILE-}"
# =========================================================================================

# --- RAM disk (A115, 02.12.): pack from the RAM disk when it is there; load 85.8 -> 33.4 s, AR unchanged ---
RAMDISK=0
if [ -f "$RAMDISK_PACK/index.txt" ] && [ "${MAYA_RAMDISK:-1}" != "0" ]; then RAMDISK=1; fi
for a in "$@"; do case "$a" in --ramdisk) RAMDISK=1 ;; esac; done
[ "${RAMDISK:-0}" = "1" ] || RAMDISK="${MAYA_RAMDISK:-0}"
export MAYA_RAMDISK="$RAMDISK"      # export it: the engine and the gate read the process environment

# ============================ CONFIG - everything measurable is here ============================
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8080}"

PACK="$MODEL_PACK"
if [ "$RAMDISK" = "1" ] && [ -f "$RAMDISK_PACK/index.txt" ]; then
  PACK="$RAMDISK_PACK"
  echo "[start] RAM-disk pack: $PACK" >&2
fi
TOKENIZER="$PACK/tokenizer"        # mandatory - the server refuses to start without it
MODEL_NAME="${MODEL_NAME:-GLM-5.3-Flash Maya-M IQ2_S}"
GPU="${GPU:-[0, 1, 2]}"                                   # A435: three cards, 15/15/15 is the best of five placements
BACKEND=hip
CTX="${CTX:-262144}"                      # KV/state capacity
KV="${KV:-int8}"
KV_RESIDENT="${KV_RESIDENT:-}"            # cells per QSA layer in VRAM, empty = off (int8/fp16 only)
# A108 (03.12.): 2048 instead of 4096: n = ceil(nn/T) chunks of equal length fill the three-stage
# pipeline better - prefill 8.2k tokens 31.05 -> 29.46 s (-5.1 %), 32.8k 108.29 -> 97.69 s (-9.8 %),
# AR decode unchanged (32.562 -> 32.374 ms).
PREFILL="${PREFILL:-2048}"
# Three stages, 15 layers each. An asymmetric split loses: every shift away from 15/15/15 costs
# AR +0.09..+3.5 % because it lowers the VRAM slot count and raises the fetches/token (A114, A435).
SPLIT="${SPLIT:-15,30}"
EXPERT_CACHE="${EXPERT_CACHE:-auto}"
PROMPT_CACHE="${PROMPT_CACHE:-6}"                   # conversation checkpoints between requests

# Content-addressed prompt cache across sessions: states are stored as pc-<hash>.bin/.meta and the
# LONGEST COMMON PREFIX is restored. It switches the conversation slots off, so set it per use case.
export MAYA_GLM_PROMPT_CACHE_DIR="${MAYA_GLM_PROMPT_CACHE_DIR:-$RUN_DIR/pcache}"
export MAYA_GLM_PROMPT_CACHE_MIN="${MAYA_GLM_PROMPT_CACHE_MIN:-512}"
export MAYA_GLM_PROMPT_CACHE_MAX="${MAYA_GLM_PROMPT_CACHE_MAX:-24}"

# A063: pin the host-RAM tier. Deterministic over 3/3 starts and full slot coverage (13,265 slots);
# without it the tier wanders by a factor of 1.7 and the engine starts reading from disk.
export MAYA_GLM_RAM_GB="${MAYA_GLM_RAM_GB:-25}"

# A060 (01.12.): two kernel switches measured at the pillar, both bit-exact, together -3.73 % AR
#   HEADWISE_P2  32.660 against 33.433 ms = -2.31 %   (A/A noise 0.26 %)
#   KDA_PREP_A   33.036 ms = -1.19 %   -   both together 32.184 ms = -3.73 %
export MAYA_GLM_HEADWISE_P2="${MAYA_GLM_HEADWISE_P2:-1}"
export MAYA_GLM_KDA_PREP_A="${MAYA_GLM_KDA_PREP_A:-1}"

# A386 (10.12.): the draft window. --spec 4 = window of four tokens; together with spec-min-p 0.5 and
# DFLASH_MIN=1 that is 19.73 against 20.18 ms/token (-2.24 %, 6/6 interleaved rounds, same text hash).
# A226 measured 0.75 WITHOUT a window cap: there the drafter drafted the whole block (7) and the cut
# threw it away, so 23-28 % of the rounds paid 13.3 ms of draft for one token.
SPEC="${SPEC-4}"
SPEC_MIN_P="${SPEC_MIN_P-0.5}"
MTP_MAX_T="${MTP_MAX_T-}"            # window cap for MTP, empty = off
# A386: the cut only trims the TAIL, never the head. With a window of 4 p_min/p_cum are off, so the
# whole block is paid; n_min=1 keeps at least one draft -> no round pays a draft and keeps nothing.
MAYA_GLM_DFLASH_MIN="${MAYA_GLM_DFLASH_MIN:-1}"
# A359: the fixed-window switch (MAYA_GLM_DFLASH_T) stays EMPTY - the cap comes from SPEC=4, which is
# per request. Setting it owns the window and makes SPEC_MIN_P ineffective. T=2 is worse than the cut
# (23.1 against 21.7 ms); never pin below 3.
MAYA_GLM_DFLASH_T="${MAYA_GLM_DFLASH_T-}"

RAM_SLACK="${RAM_SLACK-}"            # extra RAM-tier slots per MoE layer, empty = engine default 16
VRAM_RESERVE_MIB="${VRAM_RESERVE_MIB-}"   # reserve per card, empty = engine default
# DFLASH= (empty, on purpose) means "no drafter" - that is the AR anchor. Hence no ":-" here: an empty
# value must stay empty instead of falling back to the model.
DFLASH="${DFLASH-$DFLASH_MODEL}"     # the model's own draft block (d231), on by default

# CPU lane (d177/d183/d187, A229)
# d177: one shared pool with 16 threads instead of 10 per split part - 0.511 -> 0.287 ms/expert,
#      49.06 -> 36.57 ms/token (-25.5 %). 14 threads +30.0 %, 18 +1.7 %, 20 +3.3 % (d187).
# d183: DEFER_CPU=2 runs the CPU lane in the shadow of the attention - 35.21/34.89 -> 33.54 ms (-4.7 %),
#       KL 0.000299 against a 0.000205 floor.
# A229: re-measured at 6 rounds x 6 arms - 8/32 threads +0.35/+0.17 %, CPU_CONCURRENT=0 -0.02 %,
#      DEFER_CPU 0 +1.05 % and 1 +2.03 % (both worse, 6/6 rounds). 16 / 2 / 1 stay.
CPU_SHARED="${MAYA_GLM_CPU_SHARED:-1}"
CPU_LANE="${MAYA_GLM_CPU_LANE:-16}"
DEFER_CPU="${MAYA_GLM_DEFER_CPU:-2}"
CPU_CONCURRENT="${MAYA_GLM_CPU_CONCURRENT:-1}"
export CPU_SHARED CPU_LANE DEFER_CPU CPU_CONCURRENT

# Kernel and window switches that sit in the same engine block. They are EXPORTED (the engine reads
# its process environment) and additionally handed to the generated config - one of the two routes
# once failed silently and the switch never reached the engine (A229, A236, A297).
# A322 (09.12.): moe_gate_up without the dead ei==k branch: -0.83 ms/token (-3.0 %), bit-exact, 10/10.
export MAYA_GLM_GU_SPLIT="${MAYA_GLM_GU_SPLIT:-1}"
# A340 (08.12.): the output head (Q6_K, 520 MB) across the cards: 835.0 -> 353.9 us per token
# (-57.6 %), only active on the tensor-parallel path.
export MAYA_GLM_TP_HEAD="${MAYA_GLM_TP_HEAD:-1}"
# A565 (10.12.): two rows per warp in the four-column draft GEMV (<T,4,2>): draft 7.317 -> 6.443 ms
# per round (-11.9 %), token -1.13 ms (-1.5 %), text 18/18 byte-identical. =2 is the measured loser.
export MAYA_GLM_MV_ROWS_FORM="${MAYA_GLM_MV_ROWS_FORM:-1}"
# A386 (10.12.): at least one draft per round is kept, so no round pays a draft and keeps nothing.
export MAYA_GLM_DFLASH_MIN="${MAYA_GLM_DFLASH_MIN:-1}"
# A359 (08.12.): empty - the window comes from SPEC. Setting it owns the window and kills SPEC_MIN_P.
export MAYA_GLM_DFLASH_T="${MAYA_GLM_DFLASH_T-}"
# A055: measured and REJECTED (KL 3.8e-2). Explicitly 0 so nobody wonders whether it is on.
export MAYA_GLM_MLA_DOT2="${MAYA_GLM_MLA_DOT2:-0}"
# A455 (09.12.): both 1.1.93 window ports measured at -0.16 % (inside a 7.5 % order effect) - off.
export MAYA_GLM_WIN_DSA_PREP_BATCH="${MAYA_GLM_WIN_DSA_PREP_BATCH:-0}"
export MAYA_GLM_WIN_DSA_SELALL_WIN="${MAYA_GLM_WIN_DSA_SELALL_WIN:-0}"

# Prefill kernels (d186/d189: -18 % attention each against the f32 path)
PF_ATTN=fdot2                   # f32 | fdot2
PF_PV=fdot2                     # f32 | fdot2
# Q6_K GEMV variant C with the activation in LDS (d208/d212, bit-exact). Missing from this start
# chain once cost +11.9 % decode (d223).
MV_LDS_ACT=1

# Prefill buffers
PREFILL_MB="${PREFILL_MB:-2048}"      # cap for borrowed buffers; 4608 allows real 16384-token chunks
PREFILL_SUB=1024
WARM_PROMPT=1
SLOT_KEEP=0
VRAM_EVICT=least
SLOT_DIR="$RUN_DIR/slots"
# ==============================================================================================

E="$ENGINE_DIR"
NLOG="$E/maya-current.log"
SLOG="$E/host-serve.log"
# DPM high, pinned at every start (A198): without it the cards drop to "auto" after a reboot and every
# measurement silently moves.
for _f in /sys/class/drm/card*/device/power_dpm_force_performance_level; do
  [ -e "$_f" ] || continue; echo high > "$_f" 2>/dev/null
done

LOCK=/run/maya-serve.lock
EXPECT_SLOTS="${MAYA_EXPECT_SLOTS:-12288}"
MAX_VRAM_MIB="${MAYA_MAX_VRAM_USED_MIB:-2500}"
GEN="$RUN_DIR"
CFG="$GEN/cfg-generated.json"

MODE=start
case "${1:-}" in
  --check-only) MODE=check ;;
  --stop)       MODE=stop ;;
  --print)      MODE=print ;;
esac

log()  { echo "[maya] $*"; }
fail() { echo "[maya] ABORT: $*" >&2; exit 2; }
maya_pids()   { pgrep -af "[b]uild-gfx906/maya --serve|[s]erve/server.py --engine maya" || true; }
other_pids()  { [ -n "${OTHER_ENGINE_PATTERN:-}" ] && pgrep -af "$OTHER_ENGINE_PATTERN" || true; }

# ---------- generate the config ---------------------------------------------------------------
build_cfg() {
  mkdir -p "$GEN" "$SLOT_DIR"
  MAYA_EXE="${MAYA_EXE:-$E/build-gfx906/maya}"
  python3 - "$CFG" <<PY
import json, sys
out = sys.argv[1]
args = ["--glm-pack", "$PACK", "--max-context", "$CTX", "--kv", "$KV",
        "--prefill", "$PREFILL", "--expert-cache", "$EXPERT_CACHE",
        "--prompt-cache", "$PROMPT_CACHE"]
opt = {
  "--layer-split": "$SPLIT", "--spec": "$SPEC", "--mtp-max-t": "$MTP_MAX_T",
  "--spec-min-p": "$SPEC_MIN_P",
  "--dflash": "$DFLASH", "--glm-ram-slack": "$RAM_SLACK",
  "--vram-reserve-mib": "$VRAM_RESERVE_MIB", "--kv-resident": "$KV_RESIDENT",
  "--expert-profile": "$EXPERT_PROFILE",
}
for k, v in opt.items():
    if v.strip():
        args += [k, v.strip()]
env = {
  "MAYA_GLM_CPU_SHARED": "$CPU_SHARED",
  "MAYA_GLM_CPU_LANE": "$CPU_LANE",
  "MAYA_GLM_CPU_CONCURRENT": "$CPU_CONCURRENT",
  "MAYA_GLM_DEFER_CPU": "$DEFER_CPU",
  "MAYA_GLMD_PF_ATTN": "$PF_ATTN",
  "MAYA_GLMD_PF_PV": "$PF_PV",
  "MAYA_GLD_MV_LDS_ACT": "$MV_LDS_ACT",
  "MAYA_GLM_PREFILL_MB": "$PREFILL_MB",
  "MAYA_GLM_PREFILL_SUB": "$PREFILL_SUB",
  "MAYA_GLM_WARM_PROMPT": "$WARM_PROMPT",
  "MAYA_GLM_SLOT_KEEP": "$SLOT_KEEP",
  "MAYA_GLM_VRAM_EVICT": "$VRAM_EVICT",
  "MAYA_GLM_SLOT_DIR": "$SLOT_DIR",
  # A324 (09.12.): prefill chunk floor 4 x 1024 - between 3k and 6k prompt tokens the planner splits
  # into 4 x 1088 instead of 3 x 1408: 4k 18.03 -> 17.63 s (-2.3 %), 3k -4.7 %, 5k -3.3 %, mean KL
  # 3.4e-3 against the 2e-2 gate. Outside 3072-6144 tokens it is a no-op.
  "MAYA_GLM_PREFILL_MIN_CHUNKS": "${MAYA_GLM_PREFILL_MIN_CHUNKS-4,1024}",
  # A565 (10.12.): two rows per warp in the four-column draft GEMV (<T,4,2> instead of <T,4,4>):
  # draft 7.317 -> 6.443 ms per round (-11.9 %), token -1.13 ms (-1.5 %), text 18/18 byte-identical.
  # =2 is the measured loser (form table at runtime), =1 (the flat form) is the default.
  "MAYA_GLM_MV_ROWS_FORM": "${MAYA_GLM_MV_ROWS_FORM:-1}",
  # A322 (09.12.): moe_gate_up without the dead ei==k branch, 128 VGPR / 13 spills -> 61 / 0, two
  # blocks per CU: -0.83 ms/token (-3.0 %), bit-exact, 10/10.
  "MAYA_GLM_GU_SPLIT": "${MAYA_GLM_GU_SPLIT:-1}",
  # A340 (08.12.): the output head (520 MB Q6_K) runs across the three cards: 835.0 -> 353.9 us per
  # token (-57.6 %) in the engine. Only active on the tensor-parallel path.
  "MAYA_GLM_TP_HEAD": "${MAYA_GLM_TP_HEAD:-1}",
  # A386 (10.12.): the draft window's minimum.
  "MAYA_GLM_DFLASH_MIN": "${MAYA_GLM_DFLASH_MIN:-1}",
  # A359 (08.12.): empty = the window comes from SPEC.
  "MAYA_GLM_DFLASH_T": "${MAYA_GLM_DFLASH_T-}",
  # A055: measured and REJECTED (KL 3.8e-2), left explicitly off so nobody wonders.
  "MAYA_GLM_MLA_DOT2": "0",
  # A455 (09.12.): the two 1.1.93 window ports are in the binary but measured without an effect
  # (-0.16 %, inside the order effect of 7.5 %), so they stay off.
  "MAYA_GLM_WIN_DSA_PREP_BATCH": "0",
  "MAYA_GLM_WIN_DSA_SELALL_WIN": "0",
}
env = {k: v for k, v in env.items() if str(v).strip() not in ("", "0") or k in
       ("MAYA_GLM_SLOT_KEEP", "MAYA_GLM_DEFER_CPU", "MAYA_GLM_CPU_LANE", "MAYA_GLM_CPU_CONCURRENT")}
json.dump({"exe": "$MAYA_EXE",
           "args": args, "env": env, "cwd": "$E",
           "tokenizer": "$TOKENIZER", "model_name": "$MODEL_NAME",
           "gpu": json.loads('$GPU'), "backend": "$BACKEND",
           "lib_dirs": [d for d in "${MAYA_LIB_DIRS:-}".split(":") if d],
           "port": int("$PORT"), "log": "$NLOG"}, open(out, "w"), indent=1)
print(out)
PY
}

if [ "$MODE" = print ]; then
  c=$(build_cfg) || fail "could not generate the config"
  echo "== config: $c"
  cat "$c"
  echo "== command:"
  echo "setsid /usr/bin/python3 serve/server.py --engine maya --config $c --port $PORT --host $HOST"
  exit 0
fi

# ---------- --stop ----------------------------------------------------------------------------
if [ "$MODE" = stop ]; then
  p=$(maya_pids); [ -z "$p" ] && { log "no Maya processes"; exit 0; }
  echo "$p" | awk '{print $1}' | xargs -r kill
  for i in $(seq 1 30); do [ -z "$(maya_pids)" ] && break; sleep 1; done
  [ -n "$(maya_pids)" ] && { echo "$(maya_pids)" | awk '{print $1}' | xargs -r kill -9; log "killed with -9"; }
  log "Maya stopped"; exit 0
fi

# ---------- 1 flock ---------------------------------------------------------------------------
exec 9>"$LOCK" || fail "cannot open $LOCK"
flock -n 9 || fail "another start-maya.sh is running"

# ---------- 2 no foreign engine ---------------------------------------------------------------
m=$(maya_pids); s=$(other_pids)
[ -n "$m" ] && { log "Maya is already running:"; echo "$m" | sed 's/^/  /'; fail "run ./start-maya.sh --stop first"; }
if [ -n "$s" ]; then
  if [ "${MAYA_KEEP_OTHER_ENGINE:-0}" = 1 ] || [ "$MODE" = check ]; then
    log "another engine holds the port:"; echo "$s" | sed 's/^/  /'
    [ "$MODE" = check ] || fail "stop the other engine first"
  else
    log "another engine found -> stopping it (VRAM for Maya)"
    echo "$s" | awk '{print $1}' | xargs -r kill
    for i in $(seq 1 60); do [ -z "$(other_pids)" ] && break; sleep 1; done
    [ -n "$(other_pids)" ] && fail "the other engine did not stop"
    sleep 5
  fi
fi

# ---------- 3 VRAM ------------------------------------------------------------------------------
for c in /sys/class/drm/card*/device/mem_info_vram_used; do
  [ -r "$c" ] || continue
  mib=$(( $(cat "$c") / 1048576 ))
  card=$(echo "$c" | sed 's|/sys/class/drm/card\([0-9]*\)/.*|\1|')
  [ "$mib" -gt "$MAX_VRAM_MIB" ] && fail "card $card holds ${mib} MiB VRAM (limit ${MAX_VRAM_MIB})"
  log "card $card: ${mib} MiB VRAM used (ok)"
done

if [ "$MODE" = check ]; then log "check-only: pre-flight checks passed"; exit 0; fi

# ---------- start -------------------------------------------------------------------------------
c=$(build_cfg) || fail "could not generate the config"
log "config: $c"
fuser -k ${PORT}/tcp 2>/dev/null
# A130 (03.12.): wait for the state we actually need - a free listening port - instead of a fixed
# `sleep 2`. Costs 0.1-0.2 s instead of 2.0 s in the normal case, keeps the 3 s cap in the error case.
for _i in $(seq 1 30); do ss -ltn 2>/dev/null | grep -q ":${PORT} " || break; sleep 0.1; done
[ -f "$NLOG" ] && OFF=$(stat -c %s "$NLOG") || OFF=0
cd "$E" || exit 1
# A107: no inherited file descriptors - a daemonised child would otherwise keep the flock of the
# caller open and every later measurement would wait 300 s for a lock that nobody holds (measured).
setsid nohup /usr/bin/python3 serve/server.py --engine maya --config "$c" \
  --port "$PORT" --host "$HOST" > "$SLOG" 2>&1 < /dev/null 3>&- 4>&- 5>&- 6>&- 7>&- 8>&- 9>&- 10>&- &
log "starting on ${HOST}:${PORT} - loading takes 6-11 min, log: $SLOG"

ready=0
for i in $(seq 1 240); do
  curl -sf -o /dev/null --max-time 3 "http://127.0.0.1:${PORT}/v1/models" && { ready=1; break; }
  sleep 5
done
[ "$ready" = 1 ] || fail "not ready after 20 min - see $SLOG"

# ---------- 4 slots and the real config from the log ---------------------------------------------
log "ready: http://${HOST}:${PORT}/v1"
grep -h "glm split:" "$NLOG" 2>/dev/null | tail -1 | sed 's/^/  /'
grep -h "expert pool" "$NLOG" 2>/dev/null | tail -2 | cut -c1-100 | sed 's/^/  /'
tot=$(grep -ho "([0-9]*) total)" "$NLOG" 2>/dev/null | tail -1 | tr -dc '0-9')
if [ -n "$tot" ] && [ "$tot" -lt $((EXPECT_SLOTS * 2)) ] && [ "${MAYA_ALLOW_SLOTS_DROP:-0}" != 1 ]; then
  log "WARNING: ${tot} slots in total, expected ~$((EXPECT_SLOTS * 2)) (contamination?)"
fi
log "stop: ./start-maya.sh --stop"
