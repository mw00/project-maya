#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Pre-scripted 5-minute cold Linux installer smoke test for MayaEngine releases.
#
# Steps:
#   1. Verify signed .sh installer and --help version alignment
#   2. Verify 1-byte tamper is rejected by Ed25519 BEFORE payload unpack
#   3. Cold per-user install using pure-Python Ed25519 (NEVER passes --cpu to the outer .sh wrapper)
#   4. Verify installed maya-core --version and --module-check (all 6 modules)
#   5. Verify offline Textual TUI dependency import (no network)
#   6. Optional 1-turn live chat when --model-path is supplied
#   7. Verify model-preserving uninstall keeps user model files untouched
#   8. Clean up scratch directory and any child processes

set -euo pipefail

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_REPO_ROOT="$(CDPATH= cd -- "$SCRIPT_DIR/../.." && pwd)"

INSTALLER=""
REPO_ROOT="$DEFAULT_REPO_ROOT"
EXPECTED_VERSION=""
MODEL_PATH=""
SCRATCH_DIR=""
KEEP_SCRATCH=0
NO_PROBE=0
STAGED_DIR=""
PUBKEY_HEX=""
CORE_BIN_CHECK=""
TIMEOUT_CHAT="${MAYA_SMOKE_CHAT_TIMEOUT:-120}"

usage() {
  cat <<'EOF'
Usage:
  smoke_linux_installer.sh --installer <maya-engine-X.Y.Z-linux-x86_64.sh> [options]

Options:
  --installer <file.sh>     Path to signed single-file Linux installer (required)
  --expected-version <ver>  Expected MayaEngine version (default: <repo-root>/VERSION)
  --repo-root <dir>         Repository root (default: auto-detected)
  --staged-dir <dir>        Optional staged release dir for check_version_consistency --linux-installer
  --pubkey <hex>            Optional Ed25519 pubkey hex (for --staged-dir verification)
  --core-bin <path>         Optional native maya-core binary (for --staged-dir verification)
  --model-path <path>       Optional local GGUF model for 1-turn live chat smoke
  --scratch-dir <dir>       Scratch working directory (default: mktemp under /tmp)
  --no-probe                Pass --no-probe to the installer (skip GPU probe during install)
  --keep-scratch            Keep scratch directory after completion (debugging only)
  -h, --help                Show this help text
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --installer) INSTALLER="$2"; shift 2 ;;
    --expected-version) EXPECTED_VERSION="$2"; shift 2 ;;
    --repo-root) REPO_ROOT="$2"; shift 2 ;;
    --staged-dir) STAGED_DIR="$2"; shift 2 ;;
    --pubkey) PUBKEY_HEX="$2"; shift 2 ;;
    --core-bin) CORE_BIN_CHECK="$2"; shift 2 ;;
    --model-path) MODEL_PATH="$2"; shift 2 ;;
    --scratch-dir) SCRATCH_DIR="$2"; shift 2 ;;
    --no-probe) NO_PROBE=1; shift 1 ;;
    --keep-scratch) KEEP_SCRATCH=1; shift 1 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "ERROR: unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [ -z "$INSTALLER" ]; then
  echo "ERROR: --installer <file.sh> is required." >&2
  usage >&2
  exit 2
fi
if [ -L "$INSTALLER" ] || [ ! -f "$INSTALLER" ]; then
  echo "ERROR: installer must be a regular non-symlink file: $INSTALLER" >&2
  exit 1
fi
INSTALLER="$(CDPATH= cd -- "$(dirname -- "$INSTALLER")" && pwd)/$(basename -- "$INSTALLER")"
REPO_ROOT="$(CDPATH= cd -- "$REPO_ROOT" && pwd)"

if [ -z "$EXPECTED_VERSION" ]; then
  if [ -f "$REPO_ROOT/VERSION" ]; then
    EXPECTED_VERSION="$(tr -d ' \t\r\n' < "$REPO_ROOT/VERSION")"
  else
    echo "ERROR: --expected-version is required when VERSION file is absent." >&2
    exit 2
  fi
fi

if [ -z "$SCRATCH_DIR" ]; then
  SCRATCH_DIR="$(mktemp -d "${TMPDIR:-/tmp}/maya-smoke-linux.XXXXXX")"
else
  mkdir -p "$SCRATCH_DIR"
fi

CHILD_PIDS=()
cleanup() {
  local rc=$?
  for pid in "${CHILD_PIDS[@]:-}"; do
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
      kill "$pid" 2>/dev/null || true
      wait "$pid" 2>/dev/null || true
    fi
  done
  if [ "$KEEP_SCRATCH" -eq 0 ] && [ -n "$SCRATCH_DIR" ] && [ -d "$SCRATCH_DIR" ]; then
    rm -rf "$SCRATCH_DIR"
  fi
  exit "$rc"
}
trap cleanup EXIT INT TERM

START_TS="$(date +%s)"
echo "[smoke-linux] Installer:        $INSTALLER"
echo "[smoke-linux] Expected version: $EXPECTED_VERSION"
echo "[smoke-linux] Scratch dir:      $SCRATCH_DIR"

# 1. Verify signed .sh container and --help version alignment.
echo "[smoke-linux] [1/7] Verifying installer signature and --help version"
if [ -n "$STAGED_DIR" ] && [ -f "$REPO_ROOT/tools/check_version_consistency.py" ]; then
  VC_ARGS=(
    "--root" "$REPO_ROOT"
    "--staged-release-dir" "$STAGED_DIR"
    "--linux-installer" "$INSTALLER"
    "--release-gate"
    "--require-distribution-approval"
  )
  if [ -n "$PUBKEY_HEX" ]; then
    VC_ARGS+=("--public-key" "$PUBKEY_HEX")
  fi
  if [ -n "$CORE_BIN_CHECK" ]; then
    VC_ARGS+=("--core-bin" "$CORE_BIN_CHECK")
  fi
  nice -n 19 python3 "$REPO_ROOT/tools/check_version_consistency.py" "${VC_ARGS[@]}"
fi

HELP_OUT="$(sh "$INSTALLER" --help 2>&1)"
if ! printf '%s\n' "$HELP_OUT" | grep -Fq "$EXPECTED_VERSION"; then
  echo "ERROR: installer --help output did not contain expected version $EXPECTED_VERSION" >&2
  printf '%s\n' "$HELP_OUT" >&2
  exit 1
fi
echo "[smoke-linux] --help version check PASS ($EXPECTED_VERSION)"

# 2. Verify 1-byte tamper is rejected by Ed25519 BEFORE unpack.
echo "[smoke-linux] [2/7] Verifying 1-byte tamper rejection before unpack"
TAMPER_SH="$SCRATCH_DIR/tampered-installer.sh"
TAMPER_PREFIX="$SCRATCH_DIR/tamper-prefix"
python3 - "$INSTALLER" "$TAMPER_SH" <<'TAMPER_PY'
import sys
from pathlib import Path
src = Path(sys.argv[1]).read_bytes()
buf = bytearray(src)
# Flip 1 byte in the embedded payload ahead of the Ed25519 signature trailer.
pos = max(0, len(buf) - 128)
buf[pos] ^= 0x01
Path(sys.argv[2]).write_bytes(bytes(buf))
TAMPER_PY
chmod 0755 "$TAMPER_SH"

set +e
TAMPER_OUT="$(MAYA_ED25519_FORCE_PURE=1 sh "$TAMPER_SH" --headless \
  --prefix "$TAMPER_PREFIX" \
  --bin-dir "$TAMPER_PREFIX/bin" \
  --desktop-dir "$TAMPER_PREFIX/desktop" \
  --data-dir "$TAMPER_PREFIX/data" \
  --no-probe 2>&1)"
TAMPER_RC=$?
set -e

if [ "$TAMPER_RC" -eq 0 ]; then
  echo "ERROR: 1-byte tampered installer unexpectedly succeeded!" >&2
  exit 1
fi
if [ -e "$TAMPER_PREFIX" ]; then
  echo "ERROR: tampered installer created prefix directory before failing!" >&2
  exit 1
fi
if ! printf '%s\n' "$TAMPER_OUT" | grep -qi "Ed25519"; then
  echo "ERROR: tampered installer error did not report Ed25519 signature rejection:" >&2
  printf '%s\n' "$TAMPER_OUT" >&2
  exit 1
fi
echo "[smoke-linux] 1-byte tamper rejection PASS (rc=$TAMPER_RC, prefix untouched)"

# 3. Cold per-user install with pure-Python Ed25519 verification.
# IMPORTANT: NEVER pass --cpu to the outer .sh wrapper; pass only supported installer flags.
echo "[smoke-linux] [3/7] Running cold install (pure-Python Ed25519)"
PREFIX="$SCRATCH_DIR/prefix"
BIN_DIR="$SCRATCH_DIR/bin"
DESKTOP_DIR="$SCRATCH_DIR/desktop"
DATA_DIR="$SCRATCH_DIR/data"
INSTALL_ARGS=(
  "--headless"
  "--force-pure-ed25519"
  "--prefix" "$PREFIX"
  "--bin-dir" "$BIN_DIR"
  "--desktop-dir" "$DESKTOP_DIR"
  "--data-dir" "$DATA_DIR"
)
if [ "$NO_PROBE" -eq 1 ]; then
  INSTALL_ARGS+=("--no-probe")
fi

MAYA_ED25519_FORCE_PURE=1 nice -n 19 sh "$INSTALLER" "${INSTALL_ARGS[@]}"

if [ ! -f "$PREFIX/install_manifest.json" ]; then
  echo "ERROR: install_manifest.json missing after cold install: $PREFIX/install_manifest.json" >&2
  exit 1
fi
if [ ! -f "$DATA_DIR/active_release.json" ]; then
  echo "ERROR: active_release.json missing after cold install: $DATA_DIR/active_release.json" >&2
  exit 1
fi
echo "[smoke-linux] Cold install PASS"

# 4. Verify installed maya-core --version and --module-check.
echo "[smoke-linux] [4/7] Verifying maya-core --version and --module-check"
eval "$(python3 - "$DATA_DIR" "$DATA_DIR/active_release.json" <<'PARSE_ACTIVE_PY'
import json, shlex, sys
from pathlib import Path
data_dir = Path(sys.argv[1])
doc = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
rel_dir_raw = doc.get("release_dir") or ""
if not rel_dir_raw:
    rel_key = doc.get("payload_key") or doc.get("release_key") or ""
    if rel_key:
        rel_dir_raw = str(data_dir / "releases" / rel_key)
rel_dir = Path(rel_dir_raw) if rel_dir_raw else None
core = doc.get("core_binary") or doc.get("core_bin") or ""
if not core and rel_dir is not None:
    core = str(rel_dir / "maya-core")
mods = doc.get("modules_dir") or doc.get("active_modules_dir") or ""
if not mods and rel_dir is not None:
    cand = rel_dir / "modules"
    if cand.is_dir():
        mods = str(cand)
packs = str(rel_dir / "packs") if (rel_dir is not None and (rel_dir / "packs").is_dir()) else ""
print(f"CORE_BIN={shlex.quote(core)}")
print(f"MODULES_DIR={shlex.quote(mods)}")
print(f"PACKS_DIR={shlex.quote(packs)}")
PARSE_ACTIVE_PY
)"

if [ -z "$CORE_BIN" ] || [ ! -x "$CORE_BIN" ]; then
  echo "ERROR: installed maya-core binary not found or not executable: $CORE_BIN" >&2
  exit 1
fi

CORE_VER_OUT="$("$CORE_BIN" --version 2>&1)"
if ! printf '%s\n' "$CORE_VER_OUT" | grep -Fq "$EXPECTED_VERSION"; then
  echo "ERROR: installed maya-core --version mismatch: got '$CORE_VER_OUT', expected '$EXPECTED_VERSION'" >&2
  exit 1
fi
if [ -n "$MODULES_DIR" ] && [ -d "$MODULES_DIR" ]; then
  nice -n 19 "$CORE_BIN" --module-check "$MODULES_DIR"
else
  nice -n 19 "$CORE_BIN" --module-check
fi
echo "[smoke-linux] --version and --module-check PASS ($CORE_VER_OUT)"

# 5. Offline Textual TUI import check (no network, isolated Python).
echo "[smoke-linux] [5/7] Checking offline Textual TUI import"
if [ -x "$PREFIX/runtime/python/bin/python3" ]; then
  INSTALLED_PY="$PREFIX/runtime/python/bin/python3"
  TUI_DEPS="$PREFIX/runtime/python/site-packages/_tui_deps"
else
  INSTALLED_PY="python3"
  if [ -d "$PREFIX/app/_tui_deps" ]; then
    TUI_DEPS="$PREFIX/app/_tui_deps"
  else
    TUI_DEPS="$PREFIX/_tui_deps"
  fi
fi
"$INSTALLED_PY" -B -I -X utf8 - "$PREFIX/app" "$TUI_DEPS" <<'TUI_CHECK_PY'
import sys
app_dir, tui_deps = sys.argv[1], sys.argv[2]
sys.path.insert(0, app_dir)
sys.path.insert(1, tui_deps)
import textual
import maya_app.tui
print(f"offline textual import OK: textual={getattr(textual, '__version__', 'unknown')}")
TUI_CHECK_PY

# 6. Optional 1-turn live chat check when --model-path is supplied.
if [ -n "$MODEL_PATH" ]; then
  echo "[smoke-linux] [6/7] Running optional 1-turn live chat against $MODEL_PATH"
  if [ ! -e "$MODEL_PATH" ]; then
    echo "ERROR: --model-path does not exist: $MODEL_PATH" >&2
    exit 1
  fi
  "$INSTALLED_PY" -B -I -X utf8 - "$PREFIX/app" "$DATA_DIR" "$CORE_BIN" "$MODEL_PATH" "$TIMEOUT_CHAT" <<'LIVE_CHAT_PY'
import json
import os
import sys
import urllib.request
from pathlib import Path

app_dir, data_dir, core_bin, model_path, timeout_s = (
    sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
)
sys.path.insert(0, app_dir)
os.environ["MAYA_DATA_DIR"] = data_dir
from maya_app import paths as maya_paths
from maya_app.cli import create_unified_runtime_server

srv, eng, _mcp, _spec = create_unified_runtime_server(
    core_path=Path(core_bin),
    opts={"model_path": str(Path(model_path)), "ctx_max": 32768},
    paths=maya_paths.resolve_paths(data_dir=data_dir),
    host="127.0.0.1",
    port=0,
    ready_timeout=float(timeout_s),
    auto_restart=False,
    enable_web_ui=False,
    production=True,
    require_existing_companions=False,
)
try:
    _, port = srv.start_background()
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=timeout_s) as mresp:
        assert mresp.status == 200, f"/v1/models HTTP {mresp.status}"
        models_payload = json.loads(mresp.read().decode("utf-8"))
    model_entries = models_payload.get("data") or []
    assert model_entries and model_entries[0].get("id"), f"Missing model_id in /v1/models: {models_payload}"
    model_id = str(model_entries[0]["id"])
    req_body = json.dumps({
        "model": model_id,
        "messages": [{"role": "user", "content": "Reply with one word: READY"}],
        "max_tokens": 16,
        "temperature": 0.0,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=req_body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        assert resp.status == 200, f"HTTP {resp.status}"
        payload = json.loads(resp.read().decode("utf-8"))
    content = (payload["choices"][0]["message"].get("content") or "").strip()
    assert content, f"Empty chat completion: {payload}"
    print(f"[smoke-linux] 1-turn live chat HTTP 200 (model={model_id}): {content!r}")
finally:
    try:
        srv.stop()
    finally:
        eng.close()
LIVE_CHAT_PY
  echo "[smoke-linux] 1-turn live chat PASS"
else
  echo "[smoke-linux] [6/7] Skipping optional 1-turn live chat (no --model-path supplied)"
fi

# 7. Model-preserving uninstall check.
echo "[smoke-linux] [7/7] Verifying model-preserving uninstall"
mkdir -p "$DATA_DIR/models"
SENTINEL_MODEL="$DATA_DIR/models/user-sentinel.gguf"
printf 'MAYA-MODEL-SENTINEL-%s\n' "$EXPECTED_VERSION" > "$SENTINEL_MODEL"
SENTINEL_SHA="$(sha256sum "$SENTINEL_MODEL" | awk '{print $1}')"

if [ ! -f "$PREFIX/uninstall.py" ]; then
  echo "ERROR: installed uninstaller missing: $PREFIX/uninstall.py" >&2
  exit 1
fi
nice -n 19 python3 "$PREFIX/uninstall.py" \
  --prefix "$PREFIX" \
  --bin-dir "$BIN_DIR" \
  --desktop-dir "$DESKTOP_DIR" \
  --data-dir "$DATA_DIR"

if [ -f "$PREFIX/install_manifest.json" ] || [ -f "$BIN_DIR/maya" ]; then
  echo "ERROR: uninstall left installed files behind under $PREFIX or $BIN_DIR" >&2
  exit 1
fi
if [ ! -f "$SENTINEL_MODEL" ]; then
  echo "ERROR: uninstall deleted user model file $SENTINEL_MODEL!" >&2
  exit 1
fi
AFTER_SHA="$(sha256sum "$SENTINEL_MODEL" | awk '{print $1}')"
if [ "$AFTER_SHA" != "$SENTINEL_SHA" ]; then
  echo "ERROR: uninstall modified user model file $SENTINEL_MODEL!" >&2
  exit 1
fi

END_TS="$(date +%s)"
echo "[smoke-linux] PASS (all steps verified, user model preserved, elapsed=$((END_TS - START_TS))s)"
