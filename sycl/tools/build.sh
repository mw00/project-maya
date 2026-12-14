#!/usr/bin/env bash
# sycl/tools/build.sh - a compile check of the port's files: their objects, with the flags and the include order of the
# sycl build, and the compiler's errors listed once per file.
#
#   sycl/tools/build.sh [-B <build dir>] [-j <jobs>] [-n <errors per file>] <file>... | all
#       a file under sycl/ (sycl/src/kernels/cuda/s_gemv.dp.cpp), its name alone (s_gemv, s2_gemv.cu), or all
#
# The build directory (default: build-sycl, configured as sycl/README.md says) is regenerated when sycl/CMakeLists.txt
# changed. Ninja builds every requested object in one run and keeps going past failures (-k 0), with at most <jobs>
# compiles at a time (default 10: a large twin takes the compiler several GB of memory). The whole compiler
# output stays in <build dir>/last-build.log; the terminal gets each failed file's error count and its first errors
# (default 12: -n). `all` asks for everything the project builds.
# Exit status: 1 when a compile failed, ninja's own status otherwise.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
build=$repo/build-sycl
per_file=12
jobs=10
while getopts "B:j:n:" o; do
  case $o in
    B) build=$OPTARG ;;
    j) jobs=$OPTARG ;;
    n) per_file=$OPTARG ;;
    *) sed -n '2,/^set -e/p' "$0" | sed '$d;s/^# \{0,1\}//' >&2; exit 2 ;;
  esac
done
shift $((OPTIND - 1))
[ $# -gt 0 ] || { sed -n '2,/^set -e/p' "$0" | sed '$d;s/^# \{0,1\}//' >&2; exit 2; }
if ! command -v icpx >/dev/null 2>&1; then
  set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; set -u   # setvars.sh does not survive set -u
fi
command -v icpx >/dev/null 2>&1 || { echo "build.sh: icpx is not on the PATH (source /opt/intel/oneapi/setvars.sh)" >&2; exit 2; }
[ -f "$build/build.ninja" ] || { echo "build.sh: $build is not a configured sycl build directory (sycl/README.md)" >&2; exit 2; }

objects=""
if [ "${1:-}" = all ] && [ $# -eq 1 ]; then
  requested=-1
else
  for f in "$@"; do
    base=${f##*/}
    case $base in
      *.cu) tail="/${base%.cu}.dp.cpp" ;;
      *)    tail="/$base" ;;
    esac
    hits=$(grep -E "^build [^:]+: [^ ]+ [^ ]*${tail//./\\.}( [|]|$)" "$build/build.ninja" | cut -d: -f1 | sed 's/^build //' || true)   # a miss is answered below, not an exit
    if [ -z "$hits" ]; then
      echo "build.sh: $f is not compiled in $build. Compiled files named alike:" >&2
      grep -oE "/[^ ]*/${base%.*}\.[a-z.]+(cpp|h|hpp)" "$build/build.ninja" | sort -u | sed 's/^/    /' >&2
      exit 2
    fi
    objects="$objects $hits"
  done
  requested=$(echo $objects | wc -w)
fi

log=$build/last-build.log
set +e
ninja -C "$build" -k 0 -j "$jobs" $objects > "$log" 2>&1   # unquoted on purpose: one object path per word
rc=$?
set -e
set +e
python3 - "$log" "$per_file" "$requested" <<'PY'
import collections, re, sys

log, per_file, requested = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
blocks, current = [], None
for line in open(log, encoding="utf-8", errors="replace"):
    if re.match(r"^(?:\[\d+/\d+\] )?FAILED: (?:\[code=\d+\] )?", line):
        current = [re.sub(r"^(?:\[\d+/\d+\] )?FAILED: (?:\[code=\d+\] )?", "", line).strip(), []]
        blocks.append(current)
    elif current is not None:
        current[1].append(line.rstrip("\n"))
for obj, lines in blocks:
    name = re.sub(r"^CMakeFiles/[^/]+\.dir/", "", obj)
    name = re.sub(r"^(\.\./)+", "", name)[:-2]
    short = name.rsplit("/", 1)[-1]
    own, others, errors = collections.OrderedDict(), collections.Counter(), 0
    for line in lines:
        m = re.match(r"^([^: ]+):(\d+):(\d+): (?:fatal )?error: (.*)$", line)
        if not m:
            continue
        errors += 1
        if m.group(1).rsplit("/", 1)[-1] == short:
            own.setdefault(m.group(4), m.group(2))
        else:
            others[m.group(1).rsplit("/", 1)[-1]] += 1
    print(f"## {name}: {errors} error(s)")
    for message, where in list(own.items())[:per_file]:
        print(f"   {where}: {message[:230]}")
    if len(own) > per_file:
        print(f"   ... {len(own) - per_file} more distinct errors (full output: {log})")
    for header, n in others.most_common(5):
        print(f"   (in {header}: {n})")
scope = "requested object(s)" if requested >= 0 else "object(s) of the whole project"
print(f"\n{len(blocks)} of {requested if requested >= 0 else 'all'} {scope} failed to compile; full output: {log}")
sys.exit(1 if blocks else 0)
PY
digest=$?
set -e
if [ "$rc" -ne 0 ] && [ "$digest" -eq 0 ]; then
  echo "build.sh: ninja exited $rc and no compile failed; its message:" >&2
  grep -E '^ninja: |CMake Error' "$log" >&2 || true
  exit "$rc"
fi
[ "$digest" -eq 0 ] || exit 1
exit "$rc"
