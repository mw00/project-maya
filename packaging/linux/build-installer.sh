#!/bin/sh
# SPDX-License-Identifier: MIT
# Builds a single-file per-user Linux installer for MayaEngine (P0-D2 / P1-S4 / R3-03).
set -eu

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
REPO_ROOT="$(CDPATH= cd -- "$SCRIPT_DIR/../.." && pwd)"
OUT_FILE=""
ENGINE_BIN=""
PACK_DIR=""
SIGNED_BUNDLE=""
SIGNING_KEY_FILE=""
RUNTIME_DIR=""
ALLOW_DEV_UNSIGNED=0
REQUIRE_RUNTIME=0
TEST_PUBKEY_HEX=""
VERSION="2.0.4"

while [ $# -gt 0 ]; do
  case "$1" in
    --out) OUT_FILE="$2"; shift 2 ;;
    --engine-bin) ENGINE_BIN="$2"; shift 2 ;;
    --pack-dir) PACK_DIR="$2"; shift 2 ;;
    --signed-bundle) SIGNED_BUNDLE="$2"; shift 2 ;;
    --signing-key-file) SIGNING_KEY_FILE="$2"; shift 2 ;;
    --runtime-dir) RUNTIME_DIR="$2"; shift 2 ;;
    --require-runtime) REQUIRE_RUNTIME=1; shift 1 ;;
    --allow-dev-unsigned) ALLOW_DEV_UNSIGNED=1; shift 1 ;;
    --test-pubkey-hex) TEST_PUBKEY_HEX="$2"; shift 2 ;;
    --version) VERSION="$2"; shift 2 ;;
    -h|--help)
      echo "usage: $0 --out <installer.sh> --signed-bundle <bundle.zip> --signing-key-file <seed> [--runtime-dir <dir>] [--require-runtime] [--version 2.0.4]"
      exit 0
      ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [ -n "$ENGINE_BIN" ] && [ "$ALLOW_DEV_UNSIGNED" -ne 1 ]; then
  echo "ERROR: refusing unsigned --engine-bin in production build; supply --signed-bundle or --allow-dev-unsigned." >&2
  exit 1
fi
if [ -z "$SIGNED_BUNDLE" ] && [ "$ALLOW_DEV_UNSIGNED" -ne 1 ]; then
  echo "ERROR: production Linux installer requires a complete desktop payload with --signed-bundle <bundle.zip> (or --allow-dev-unsigned for development only)." >&2
  exit 1
fi
if [ -n "$SIGNED_BUNDLE" ] && [ ! -f "$SIGNED_BUNDLE" ]; then
  echo "ERROR: --signed-bundle file not found: $SIGNED_BUNDLE" >&2
  exit 1
fi
if [ -n "$TEST_PUBKEY_HEX" ] && [ "$ALLOW_DEV_UNSIGNED" -ne 1 ]; then
  echo "ERROR: --test-pubkey-hex is strictly forbidden in production builds without --allow-dev-unsigned." >&2
  exit 1
fi
if [ "$ALLOW_DEV_UNSIGNED" -eq 0 ]; then
  if [ ! -f "$SIGNING_KEY_FILE" ] || [ -L "$SIGNING_KEY_FILE" ]; then
    echo "ERROR: production Linux installer requires --signing-key-file with the pinned bundle signing key." >&2
    exit 1
  fi
elif [ -n "$SIGNING_KEY_FILE" ]; then
  echo "ERROR: refusing to sign a development installer." >&2
  exit 1
fi
if [ "$REQUIRE_RUNTIME" -eq 1 ] && { [ -z "$RUNTIME_DIR" ] || [ ! -x "$RUNTIME_DIR/python/bin/python3" ]; }; then
  echo "ERROR: --require-runtime requires a valid bundled runtime with python/bin/python3 under --runtime-dir." >&2
  exit 1
fi
if [ -n "$RUNTIME_DIR" ] && [ ! -x "$RUNTIME_DIR/python/bin/python3" ]; then
  echo "ERROR: --runtime-dir is missing executable python/bin/python3: $RUNTIME_DIR" >&2
  exit 1
fi

if [ -f "$REPO_ROOT/VERSION" ]; then
  CANONICAL_VERSION="$(tr -d ' \t\r\n' < "$REPO_ROOT/VERSION")"
  if [ "$VERSION" != "$CANONICAL_VERSION" ] && [ "$ALLOW_DEV_UNSIGNED" -ne 1 ]; then
    echo "ERROR: --version '$VERSION' disagrees with canonical VERSION '$CANONICAL_VERSION' (use --allow-dev-unsigned for dev overrides)." >&2
    exit 1
  fi
fi

if [ -z "$OUT_FILE" ]; then
  ARCH="$(uname -m)"
  OUT_FILE="$SCRIPT_DIR/dist/maya-engine-${VERSION}-linux-${ARCH}.sh"
fi

export PYTHONDONTWRITEBYTECODE=1

if [ -n "$SIGNING_KEY_FILE" ]; then
  # Never copy the private signing input into a shipped directory or overwrite it with an output.
  python3 -B -I -X utf8 - "$SIGNING_KEY_FILE" "$OUT_FILE" "$REPO_ROOT/maya_app" "$RUNTIME_DIR" <<'CHECK_KEY_PATH_PY'
import sys
from pathlib import Path

key = Path(sys.argv[1]).resolve(strict=True)
if any(folder and key.is_relative_to(Path(folder).resolve()) for folder in sys.argv[3:]):
    raise SystemExit("ERROR: signing key must be outside the packaged application and runtime")
if any(key == Path(sys.argv[2] + suffix).resolve() for suffix in ("", ".sig", ".sha256")):
    raise SystemExit("ERROR: signing key conflicts with installer output")
CHECK_KEY_PATH_PY
fi

mkdir -p "$(dirname "$OUT_FILE")"
WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/maya-linux-pkg.XXXXXX")"
trap 'rm -rf "$WORK_DIR"' EXIT INT TERM
FINAL_FILE="$OUT_FILE"
OUT_FILE="$WORK_DIR/installer.sh"

PAYLOAD="$WORK_DIR/payload"
mkdir -p "$PAYLOAD/app"
cp -R "$REPO_ROOT/maya_app" "$PAYLOAD/app/maya_app"
find "$PAYLOAD/app/maya_app" -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
find "$PAYLOAD/app/maya_app" -type f \( -name "*.pyc" -o -name "*.pyo" -o -name "*.spec" \) -delete 2>/dev/null || true

# Verify packaged installed resources (model manifests, web UI, fonts, icons, notices) before archiving (P1-D3)
python3 -B -I -X utf8 -c "import sys; sys.path.insert(0, sys.argv[1]); from maya_app.resources import verify_installed_resources; ok, missing = verify_installed_resources(); assert ok, f'missing resources: {missing}'" "$PAYLOAD/app"

# Resolve pinned Ed25519 public keys at build time so the distributed installer verifies container
# signatures BEFORE extracting or importing any payload code (R3-03).
PINNED_PUBKEYS_CSV="$(python3 -B -I -X utf8 - "$PAYLOAD/app" "$TEST_PUBKEY_HEX" "$ALLOW_DEV_UNSIGNED" <<'PIN_KEYS_PY'
import sys
sys.path.insert(0, sys.argv[1])
from maya_app.install.crypto import normalize_ed25519_public_key
from maya_app.install.repo_identity import PINNED_RELEASE_PUBLIC_KEYS

test_hex = sys.argv[2].strip()
allow_dev = sys.argv[3] == "1"
if test_hex and allow_dev:
    raw = normalize_ed25519_public_key(test_hex)
    print(raw.hex())
else:
    vals = [normalize_ed25519_public_key(v).hex() for v in PINNED_RELEASE_PUBLIC_KEYS.values()]
    if not vals:
        raise SystemExit("ERROR: PINNED_RELEASE_PUBLIC_KEYS is empty")
    print(",".join(vals))
PIN_KEYS_PY
)"

cp "$SCRIPT_DIR/install.py" "$PAYLOAD/install.py"
cp "$SCRIPT_DIR/MayaEngine.desktop" "$PAYLOAD/MayaEngine.desktop"
for lic_pair in \
  "LICENSE:LICENSE" \
  "LICENSES.md:LICENSES.md" \
  "NOTICE:NOTICE" \
  "TRADEMARKS.md:TRADEMARKS.md" \
  "maya-core/LICENSE:LICENSE.maya-core"; do
  lic_src="${lic_pair%%:*}"
  lic_dst="${lic_pair#*:}"
  if [ -L "$REPO_ROOT/$lic_src" ] || [ ! -f "$REPO_ROOT/$lic_src" ] || [ ! -s "$REPO_ROOT/$lic_src" ]; then
    echo "ERROR: required licence/notice file missing, empty, or symlink: $REPO_ROOT/$lic_src" >&2
    exit 1
  fi
  cp "$REPO_ROOT/$lic_src" "$PAYLOAD/$lic_dst"
done
if [ -f "$REPO_ROOT/maya_app/web/icon-512.png" ]; then
  cp "$REPO_ROOT/maya_app/web/icon-512.png" "$PAYLOAD/maya-engine.png"
elif [ -f "$REPO_ROOT/maya_app/web/icon-192.png" ]; then
  cp "$REPO_ROOT/maya_app/web/icon-192.png" "$PAYLOAD/maya-engine.png"
else
  echo "ERROR: packaged icon missing under maya_app/web/icon-512.png" >&2
  exit 1
fi

if [ -n "$RUNTIME_DIR" ] && [ -d "$RUNTIME_DIR" ]; then
  cp -R "$RUNTIME_DIR" "$PAYLOAD/runtime"
  # The signed runtime inventory covers these dependencies separately from the app wheel.
  TUI_LIB="$PAYLOAD/runtime/python/site-packages"
  mkdir -p "$TUI_LIB"
else
  TUI_LIB="$PAYLOAD"
fi
python3 -B -I -X utf8 "$REPO_ROOT/maya_app/tui/__init__.py" --vendor "$TUI_LIB/_tui_deps"

if [ -n "$SIGNED_BUNDLE" ] && [ -f "$SIGNED_BUNDLE" ]; then
  # Run the full production signed bundle verifier targeting this Linux platform BEFORE packaging (P0-D2 / P0-05)
  cp "$SIGNED_BUNDLE" "$PAYLOAD/release-bundle.zip"
  BUNDLE_PUBKEY="$(python3 -B -I -X utf8 - "$PAYLOAD/app" "$PAYLOAD/release-bundle.zip" "$TEST_PUBKEY_HEX" "$ALLOW_DEV_UNSIGNED" <<'VERIFY_BUNDLE_PY'
import sys, tempfile
from pathlib import Path

sys.path.insert(0, sys.argv[1])
from maya_app.install.manager import InstallManager
from maya_app.install.release_index import current_platform_id
from maya_app.install.repo_identity import get_trusted_public_keys

bundle_path = Path(sys.argv[2])
test_key_hex = sys.argv[3].strip()
allow_dev = sys.argv[4] == "1"
keys = [bytes.fromhex(test_key_hex)] if (test_key_hex and allow_dev) else get_trusted_public_keys()
with tempfile.TemporaryDirectory() as td:
    mgr = InstallManager(
        Path(td),
        public_key=keys,
        production=True,
        expected_platform=current_platform_id(),
    )
    plan = mgr.inspect_bundle_release_plan(
        bundle_path, public_key=keys, verify_member_digests=True, verify_all_archived=True,
    )
    if not allow_dev:
        print(keys[plan["index"]["key_id"]])
VERIFY_BUNDLE_PY
)"
fi

if [ -n "$ENGINE_BIN" ] && [ "$ALLOW_DEV_UNSIGNED" -eq 1 ] && [ -f "$ENGINE_BIN" ]; then
  mkdir -p "$PAYLOAD/dev-release"
  cp "$ENGINE_BIN" "$PAYLOAD/dev-release/maya-core"
  chmod +x "$PAYLOAD/dev-release/maya-core"
  if [ -n "$PACK_DIR" ] && [ -d "$PACK_DIR" ]; then
    PACK_NAME="$(basename "$PACK_DIR")"
    mkdir -p "$PAYLOAD/dev-release/packs/$PACK_NAME"
    cp -R "$PACK_DIR/." "$PAYLOAD/dev-release/packs/$PACK_NAME/"
  fi
fi

TAR_PATH="$WORK_DIR/payload.tar.gz"
tar -C "$PAYLOAD" -czf "$TAR_PATH" .
PAYLOAD_SHA256="$(sha256sum "$TAR_PATH" | awk '{print $1}')"
DEFAULT_REQUIRE_AUTH=1
if [ "$ALLOW_DEV_UNSIGNED" -eq 1 ]; then
  DEFAULT_REQUIRE_AUTH=0
fi

cat > "$OUT_FILE" <<HEADER_EOF
#!/bin/sh
# MayaEngine v${VERSION} single-file per-user Linux installer (zero root/git/compiler required).
set -eu
export PYTHONUTF8=1
export PYTHONIOENCODING=utf-8
export PYTHONDONTWRITEBYTECODE=1
INSTALLER_VERSION="${VERSION}"
EXPECTED_PAYLOAD_SHA256="${PAYLOAD_SHA256}"
PINNED_ED25519_PUBKEYS="${PINNED_PUBKEYS_CSV}"
DEFAULT_REQUIRE_AUTH="${DEFAULT_REQUIRE_AUTH}"
BUILD_ALLOW_DEV="${ALLOW_DEV_UNSIGNED}"
HEADER_EOF

cat >> "$OUT_FILE" <<'HEADER_BODY_EOF'
export MAYA_INSTALLER_VERSION="$INSTALLER_VERSION"
WORK_TMP="$(mktemp -d "${TMPDIR:-/tmp}/maya-install.XXXXXX")"
chmod 700 "$WORK_TMP"
cleanup() { rm -rf "$WORK_TMP"; }
trap cleanup EXIT INT TERM

# A05: Copy $0 ONCE into a single private 0700 temp file (chmod 400) used for digest,
# signature verification, AND payload extraction (eliminating TOCTOU between verify and extract!).
SELF_COPY="$WORK_TMP/installer.self"
if [ -L "$0" ] || [ ! -f "$0" ]; then
  echo "ERROR: installer container path must be a regular non-symlink file." >&2
  exit 1
fi
cp -- "$0" "$SELF_COPY"
chmod 400 "$SELF_COPY"

if command -v sha256sum >/dev/null 2>&1; then
  SELF_SHA="$(sha256sum "$SELF_COPY" | awk '{print $1}')"
elif command -v shasum >/dev/null 2>&1; then
  SELF_SHA="$(shasum -a 256 "$SELF_COPY" | awk '{print $1}')"
else
  echo "MayaEngine installer requires sha256sum or shasum to verify container integrity before extraction." >&2
  exit 1
fi

PY_HOST=""
for cand in python3 python; do
  if command -v "$cand" >/dev/null 2>&1; then
    if "$cand" -I -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) and sys.maxsize > 2**32 else 1)' 2>/dev/null; then
      PY_HOST="$cand"
      break
    fi
  fi
done
if [ -z "$PY_HOST" ]; then
  echo "MayaEngine installer requires 64-bit Python 3.10 or newer for signature verification and archive preflight." >&2
  exit 1
fi

# 1. Fail closed on symlinked sidecar files BEFORE extracting or executing any payload code (R3-03).
if [ -L "$0.sig" ]; then
  echo "ERROR: refusing symlinked signature sidecar: $0.sig" >&2
  exit 1
fi
if [ -L "$0.sha256" ]; then
  echo "ERROR: refusing symlinked checksum sidecar: $0.sha256" >&2
  exit 1
fi

# Optional corruption check against sibling .sha256 (NEVER counts as independent authentication, R3-03).
if [ -f "$0.sha256" ]; then
  SIDE_SHA="$(awk 'NR==1 {print $1}' "$0.sha256")"
  if [ -z "$SIDE_SHA" ] || [ "$SELF_SHA" != "$SIDE_SHA" ]; then
    echo "ERROR: installer container digest disagrees with sibling $0.sha256." >&2
    exit 1
  fi
fi

# 2. Authenticate the container against the pinned keys before extracting payload code.
case "$BUILD_ALLOW_DEV:$DEFAULT_REQUIRE_AUTH" in
  0:1|1:0) ;;
  *) echo "ERROR: invalid installer authentication mode." >&2; exit 1 ;;
esac
CONTAINER_AUTH_VERIFIED=0
ED25519_SIG_VERIFIED=0
TRAILER_BYTES=0

if [ -n "${MAYA_INSTALLER_SHA256:-}" ]; then
  case "$MAYA_INSTALLER_SHA256" in
    *[!0-9a-fA-F]*|"")
      echo "ERROR: malformed MAYA_INSTALLER_SHA256 value." >&2
      exit 1
      ;;
  esac
  EXP_LOW="$(printf '%s' "$MAYA_INSTALLER_SHA256" | tr 'A-F' 'a-f')"
  if [ "${#EXP_LOW}" -ne 64 ] || [ "$SELF_SHA" != "$EXP_LOW" ]; then
    echo "ERROR: installer container digest mismatch (expected $MAYA_INSTALLER_SHA256, got $SELF_SHA)." >&2
    exit 1
  fi
  if [ "$BUILD_ALLOW_DEV" = "1" ]; then
    CONTAINER_AUTH_VERIFIED=1
  fi
fi

if [ "$BUILD_ALLOW_DEV" = "0" ] || [ -e "$0.sig" ]; then
  AUTH_RESULT="$("$PY_HOST" -I -X utf8 - "$SELF_COPY" "$0.sig" "$PINNED_ED25519_PUBKEYS" "$BUILD_ALLOW_DEV" "${MAYA_ED25519_FORCE_PURE:-0}" <<'VERIFY_CONTAINER_SIG_PY'
import base64, hashlib, mmap, os, stat, sys
from pathlib import Path

container_path = Path(sys.argv[1])
sig_path = Path(sys.argv[2])
pinned_csv = sys.argv[3].strip()
allow_dev = sys.argv[4] == "1"
force_pure = sys.argv[5].strip().lower() in ("1", "true", "yes")

def read_detached():
    try:
        fd = os.open(sig_path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return None
    with os.fdopen(fd, "rb") as fh:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > 4096:
            raise SystemExit("ERROR: invalid detached Ed25519 signature file")
        raw_sig = fh.read(4097)
    # Preserve exact 64-byte raw binary Ed25519 signatures without stripping whitespace bytes (R3-03).
    if len(raw_sig) == 64:
        sig_bytes = raw_sig
    else:
        try:
            sig_text = raw_sig.decode("ascii").strip()
        except UnicodeDecodeError:
            raise SystemExit("ERROR: invalid detached Ed25519 signature length/encoding")
        if sig_text.startswith("hex:"):
            sig_text = sig_text[4:].strip()
        elif sig_text.startswith(("base64:", "b64:")):
            sig_text = sig_text.split(":", 1)[1].strip()
        if len(sig_text) == 128 and all(c in "0123456789abcdefABCDEF" for c in sig_text):
            sig_bytes = bytes.fromhex(sig_text)
        else:
            padded = sig_text + ("=" * ((4 - len(sig_text) % 4) % 4))
            try:
                sig_bytes = base64.b64decode(padded, validate=True)
            except Exception:
                raise SystemExit("ERROR: malformed detached Ed25519 signature")
        if len(sig_bytes) != 64:
            raise SystemExit(f"ERROR: expected 64-byte Ed25519 signature, got {len(sig_bytes)} bytes")
    return sig_bytes

pub_hex_list = [p.strip() for p in pinned_csv.split(",") if p.strip()]
if allow_dev:
    env_pk = os.environ.get("MAYA_INSTALLER_PUBKEY", "").strip()
    if env_pk:
        pub_hex_list = [env_pk]
if not pub_hex_list:
    raise SystemExit("ERROR: no pinned Ed25519 public keys available")

pub_keys = []
for hx in pub_hex_list:
    if len(hx) != 64 or not all(c in "0123456789abcdefABCDEF" for c in hx):
        raise SystemExit("ERROR: invalid pinned Ed25519 public key")
    pub_keys.append(bytes.fromhex(hx))

# Independent Ed25519 verifier (host cryptography if present, else self-contained RFC 8032 pure Python; ZERO payload imports).
def _verify_pure(pub: bytes, msg: bytes, sig: bytes) -> bool:
    P = (1 << 255) - 19
    L = (1 << 252) + 27742317777372353535851937790883648493
    D = (-121665 * pow(121666, P - 2, P)) % P
    I = pow(2, (P - 1) // 4, P)

    def recover_x(y: int, sign: int) -> int:
        if y >= P:
            raise ValueError("y>=P")
        u = (y * y - 1) % P
        v = (D * y * y + 1) % P
        v3 = (v * v * v) % P
        v7 = (v3 * v3 * v) % P
        x = (u * v3 * pow((u * v7) % P, (P - 5) // 8, P)) % P
        vx2 = (v * x * x) % P
        if (vx2 - u) % P != 0:
            if (vx2 + u) % P != 0:
                raise ValueError("not on curve")
            x = (x * I) % P
        if x == 0 and sign == 1:
            raise ValueError("neg zero")
        if (x & 1) != sign:
            x = P - x
        return x

    def decode_pt(raw: bytes):
        sign = (raw[31] >> 7) & 1
        y = int.from_bytes(raw, "little") & ((1 << 255) - 1)
        x = recover_x(y, sign)
        return (x, y, 1, (x * y) % P)

    def pt_add(p, q):
        x1, y1, z1, t1 = p
        x2, y2, z2, t2 = q
        a = ((y1 - x1) * (y2 - x2)) % P
        b = ((y1 + x1) * (y2 + x2)) % P
        c = (2 * D * t1 * t2) % P
        d = (2 * z1 * z2) % P
        e, f, g, h = (b - a) % P, (d - c) % P, (d + c) % P, (b + a) % P
        return ((e * f) % P, (g * h) % P, (f * g) % P, (e * h) % P)

    def scalar_mult(k: int, pt):
        acc = (0, 1, 1, 0)
        addend = pt
        while k > 0:
            if k & 1:
                acc = pt_add(acc, addend)
            addend = pt_add(addend, addend)
            k >>= 1
        return acc

    by = (4 * pow(5, P - 2, P)) % P
    bx = recover_x(by, 0)
    B = (bx, by, 1, (bx * by) % P)
    try:
        pt_a = decode_pt(pub)
        r_bytes = sig[:32]
        pt_r = decode_pt(r_bytes)
    except ValueError:
        return False
    s = int.from_bytes(sig[32:], "little")
    if s >= L:
        return False
    digest = hashlib.sha512(r_bytes + pub)
    digest.update(msg)
    k = int.from_bytes(digest.digest(), "little") % L
    lhs = scalar_mult(s, B)
    rhs = pt_add(pt_r, scalar_mult(k, pt_a))
    return ((lhs[0] * rhs[2] - rhs[0] * lhs[2]) % P == 0) and ((lhs[1] * rhs[2] - rhs[1] * lhs[2]) % P == 0)

def _verify_one(pub: bytes, msg: bytes, sig: bytes):
    if not force_pure:
        try:
            from cryptography.exceptions import InvalidSignature
            from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
            Ed25519PublicKey.from_public_bytes(pub).verify(sig, msg)
            return (True, "cryptography")
        except (ImportError, TypeError):
            # Older cryptography releases require bytes instead of memoryview/mmap.
            pass
        except (InvalidSignature, ValueError):
            return (False, "cryptography")
    try:
        return (_verify_pure(pub, msg, sig), "pure")
    except Exception:
        return (False, "pure")

# A fixed end marker followed by exactly 64 raw bytes. A detached signature, if
# supplied, authenticates the complete download including this trailer.
magic = b"\nMAYA-ED25519-V1:"
trailer_size = len(magic) + 64
detached = read_detached()
with container_path.open("rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as container:
    embedded = container[-64:] if container[-trailer_size:-64] == magic else None
    if embedded is None and detached is None:
        raise SystemExit("ERROR: installer container is missing its Ed25519 signature")
    with memoryview(container)[:len(container) - (trailer_size if embedded else 0)] as prefix:
        for pk in pub_keys:
            if embedded is not None:
                ok, backend = _verify_one(pk, prefix, embedded)
                if not ok:
                    continue
            if detached is not None:
                ok, backend = _verify_one(pk, container, detached)
                if not ok:
                    continue
            print(backend, trailer_size if embedded else 0)
            break
        else:
            raise SystemExit("ERROR: installer container Ed25519 signature verification failed")
VERIFY_CONTAINER_SIG_PY
)"
  OUTER_ED25519_BACKEND="${AUTH_RESULT%% *}"
  TRAILER_BYTES="${AUTH_RESULT#* }"
  ED25519_SIG_VERIFIED=1
  CONTAINER_AUTH_VERIFIED=1
  export MAYA_OUTER_ED25519_BACKEND="$OUTER_ED25519_BACKEND"
  if [ "$TRAILER_BYTES" -gt 0 ]; then
    echo "Verified embedded Ed25519 signature (outer_ed25519_backend=$OUTER_ED25519_BACKEND)."
  fi
  if [ -f "$0.sig" ]; then
    echo "Verified detached Ed25519 signature (outer_ed25519_backend=$OUTER_ED25519_BACKEND)."
  fi
fi

if [ "$BUILD_ALLOW_DEV" = "0" ]; then
  REQ_AUTH=1
else
  REQ_AUTH="${MAYA_INSTALLER_REQUIRE_AUTH:-$DEFAULT_REQUIRE_AUTH}"
fi
_FIRST_PASS=1
for _arg in "$@"; do
  if [ "$_FIRST_PASS" -eq 1 ]; then
    set --
    _FIRST_PASS=0
  fi
  if [ "$_arg" = "--require-auth" ]; then
    REQ_AUTH=1
  else
    set -- "$@" "$_arg"
  fi
done
if [ "$BUILD_ALLOW_DEV" = "0" ] && [ "$ED25519_SIG_VERIFIED" -ne 1 ]; then
  echo "ERROR: production installer requires a valid Ed25519 signature." >&2
  exit 1
fi
if [ "$REQ_AUTH" = "1" ] && [ "$CONTAINER_AUTH_VERIFIED" -ne 1 ]; then
  echo "ERROR: independent installer container authentication required (provide valid detached $0.sig or MAYA_INSTALLER_SHA256)." >&2
  exit 1
fi

# 3. Extract and verify payload digest ONLY from the single verified immutable SELF_COPY!
ARCHIVE_LINE="$(awk '/^__MAYA_PAYLOAD_BELOW__$/ {print NR + 1; exit 0;}' "$SELF_COPY")"
ARCHIVE_FILE="$WORK_TMP/payload.tar.gz"
tail -n +"$ARCHIVE_LINE" "$SELF_COPY" > "$ARCHIVE_FILE"
if [ "$TRAILER_BYTES" -gt 0 ]; then
  truncate -s "-$TRAILER_BYTES" "$ARCHIVE_FILE"
fi

if command -v sha256sum >/dev/null 2>&1; then
  ACTUAL_SHA256="$(sha256sum "$ARCHIVE_FILE" | awk '{print $1}')"
else
  ACTUAL_SHA256="$(shasum -a 256 "$ARCHIVE_FILE" | awk '{print $1}')"
fi

if [ "$ACTUAL_SHA256" != "$EXPECTED_PAYLOAD_SHA256" ]; then
  echo "ERROR: installer payload SHA-256 verification failed (expected $EXPECTED_PAYLOAD_SHA256, got $ACTUAL_SHA256)." >&2
  exit 1
fi

# 4. Bounded lazy-streaming archive preflight and safe extraction BEFORE allocating full member lists (P0-D2 / P1-S4).
mkdir -p "$WORK_TMP/extracted"
"$PY_HOST" -I -X utf8 - "$ARCHIVE_FILE" "$WORK_TMP/extracted" <<'PREFLIGHT_PY'
import os, posixpath, stat, sys, tarfile
from pathlib import Path

archive_path = Path(sys.argv[1])
dest_root = Path(sys.argv[2]).resolve()
max_entries = 20000
max_bytes = 2 * 1024 * 1024 * 1024
seen_lower = set()
total_bytes = 0
count = 0

def _ensure_no_symlink_components(root: Path, rel_parts) -> Path:
    cur = root
    for part in rel_parts:
        if part in ("", ".", ".."):
            raise SystemExit(f"ERROR: unsafe path component {part!r} in installer archive")
        cur = cur / part
        if cur.is_symlink():
            raise SystemExit(f"ERROR: symlink encountered during extraction: {cur}")
    return cur

with tarfile.open(archive_path, "r:gz") as tf:
    while True:
        m = tf.next()
        if m is None:
            break
        count += 1
        if count > max_entries:
            raise SystemExit("ERROR: installer archive exceeds entry count limit")
        raw = m.name.replace("\\", "/")
        norm = posixpath.normpath(raw)
        if norm in ("", "."):
            continue
        if norm.startswith("/") or norm.startswith("../") or "/../" in norm or norm == ".." or "\x00" in norm:
            raise SystemExit(f"ERROR: unsafe path in installer archive: {m.name!r}")
        if m.issym() or m.islnk() or m.ischr() or m.isblk() or m.isfifo():
            raise SystemExit(f"ERROR: disallowed special member in installer archive: {m.name!r}")
        if not (m.isdir() or m.isreg()):
            raise SystemExit(f"ERROR: unsupported member type in installer archive: {m.name!r}")
        key = norm.lower()
        if key in seen_lower:
            raise SystemExit(f"ERROR: duplicate or case-equivalent entry in installer archive: {m.name!r}")
        seen_lower.add(key)
        parts = [p for p in norm.split("/") if p]
        target = _ensure_no_symlink_components(dest_root, parts)
        if m.isdir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        if m.size < 0:
            raise SystemExit(f"ERROR: negative file size in archive: {m.name!r}")
        total_bytes += m.size
        if total_bytes > max_bytes:
            raise SystemExit("ERROR: installer archive exceeds expanded byte limit")
        target.parent.mkdir(parents=True, exist_ok=True)
        src = tf.extractfile(m)
        if src is None:
            raise SystemExit(f"ERROR: unreadable archive entry: {m.name!r}")
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        fd = os.open(str(target), flags, 0o600)
        written = 0
        try:
            with os.fdopen(fd, "wb") as out:
                while True:
                    chunk = src.read(65536)
                    if not chunk:
                        break
                    written += len(chunk)
                    if written > m.size:
                        raise SystemExit(f"ERROR: archive entry expanded past declared size: {m.name!r}")
                    out.write(chunk)
        except BaseException:
            try:
                target.unlink()
            except OSError:
                pass
            raise
        if written != m.size:
            raise SystemExit(f"ERROR: truncated archive entry: {m.name!r}")
        os.chmod(target, 0o755 if (m.mode & 0o111) else 0o644)
PREFLIGHT_PY

PY_BIN="$PY_HOST"
if [ -x "$WORK_TMP/extracted/runtime/python/bin/python3" ]; then
  PY_BIN="$WORK_TMP/extracted/runtime/python/bin/python3"
fi
set +e
EXTRA_PURE_FLAG=""
case "${MAYA_ED25519_FORCE_PURE:-0}" in
  1|true|TRUE|yes|YES) EXTRA_PURE_FLAG="--force-pure-ed25519" ;;
esac
if [ "$BUILD_ALLOW_DEV" = "1" ] && [ -n "$PINNED_ED25519_PUBKEYS" ]; then
  "$PY_BIN" -B -I -X utf8 "$WORK_TMP/extracted/install.py" --payload-dir "$WORK_TMP/extracted" --dev-public-key "$PINNED_ED25519_PUBKEYS" ${EXTRA_PURE_FLAG:+"$EXTRA_PURE_FLAG"} "$@"
else
  "$PY_BIN" -B -I -X utf8 "$WORK_TMP/extracted/install.py" --payload-dir "$WORK_TMP/extracted" ${EXTRA_PURE_FLAG:+"$EXTRA_PURE_FLAG"} "$@"
fi
RC=$?
exit "$RC"
__MAYA_PAYLOAD_BELOW__
HEADER_BODY_EOF

cat "$TAR_PATH" >> "$OUT_FILE"
if [ "$ALLOW_DEV_UNSIGNED" -eq 0 ]; then
  python3 -B -I -X utf8 - "$PAYLOAD/app" "$SIGNING_KEY_FILE" "$BUNDLE_PUBKEY" "$OUT_FILE" <<'SIGN_CONTAINER_PY'
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from maya_app.install.crypto import (
    ed25519_public_key_from_private, normalize_ed25519_private_key,
    normalize_ed25519_public_key, sign_ed25519, verify_ed25519,
)

with Path(sys.argv[2]).open("rb") as key_file:
    raw_key = key_file.read(4097)
if len(raw_key) > 4096:
    raise SystemExit("ERROR: oversized Ed25519 signing key file")
seed = normalize_ed25519_private_key(raw_key if len(raw_key) == 32 else raw_key.decode("ascii"))
pub = normalize_ed25519_public_key(sys.argv[3])
if ed25519_public_key_from_private(seed) != pub:
    raise SystemExit("ERROR: installer signing key does not match the pinned bundle signer")
path = Path(sys.argv[4])
prefix = path.read_bytes()
signature = sign_ed25519(seed, prefix)
verify_ed25519(pub, prefix, signature)
with path.open("ab") as fh:
    fh.write(b"\nMAYA-ED25519-V1:" + signature)
del prefix
complete = path.read_bytes()
detached = sign_ed25519(seed, complete)
verify_ed25519(pub, complete, detached)
Path(str(path) + ".sig").write_text(detached.hex() + "\n", encoding="ascii")
SIGN_CONTAINER_PY
  mv -f -- "$OUT_FILE.sig" "$FINAL_FILE.sig"
fi
chmod +x "$OUT_FILE"
mv -f -- "$OUT_FILE" "$FINAL_FILE"
OUT_FILE="$FINAL_FILE"
(cd "$(dirname "$OUT_FILE")" && sha256sum "$(basename "$OUT_FILE")" > "$(basename "$OUT_FILE").sha256")
echo "Built single-file Linux installer: $OUT_FILE"
