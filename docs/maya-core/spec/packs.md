<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Spec: docs/maya-core/spec/packs.md -->
# Device packs

A CPU installation can run on its own. For GPU execution the installer places
one native library per selected vendor in the active engine directory, under
`packs/<id>/maya-backend-<id>.so` (Windows uses `.dll`). A single engine may
use more than one vendor. The installer must verify the package and protect
that directory before starting the engine. Loading native code grants it the
same privileges as the host.

## Build

Use the engine-only CMake configuration and choose the compiler for one pack
per build tree. The target name matches the library stem. Copy the entire
pack directory when combining outputs. The host and its packs must come from
the same engine sources. The build identifier must also work in an exported
source tree with no version control metadata. Derive it from the engine inputs
and allow the release builder to supply a common unique build identifier.

* `cuda12` and `cuda13` use the corresponding toolkit. CUDA 12 supports
  Pascal and Volta. Keep the specialised Pascal kernels in a separate target.
  CUDA 13 starts at compute capability 7.5. Include forward-compatible PTX
  for the highest release architecture. Both use a private static runtime.
  The Windows static runtime may add its own Optimus GPU selection hint
  to the DLL exports. The application chooses its own devices. In a newly
  linked, unsigned x64 DLL, retain just the backend entry in the export
  directory. Refuse unexpected exports. Do this before signing, without
  changing any executable instructions or toolkit files.
  Install CUDA 12 if any selected card needs it. Only one CUDA pack may load.
* `hip-rocm<N>` uses the Linux HIP runtime major N. Windows uses `hip-win`.
  Both use the same device sources as CUDA and disable contraction.
* `sycl` uses the precise floating-point settings and supports portable SPIR-V
  and ahead-of-time Arc images. Windows runtime dependencies live with the
  corresponding pack. The Intel compiler also links its CPU math runtime
  to the Windows host. Keep a copy of those compiler DLLs beside that
  executable so it starts with no packs. The MSVC host needs neither DLL.
* The host includes CPU dispatch and has no direct dependency on a device
  runtime. `MAYA_MONOLITH=ON` links the chosen backends and model modules into
  the host instead. The same backend operations drive both configurations.

## Discovery and execution

Resolve the installation from the running executable. Never search a model
folder, the working directory, PATH or an environment variable for packs.
Accept only supported directory names and regular libraries. Reject links,
ambiguous variants and invalid packages individually. On Windows use the
library directory and System32 for dependencies. On Linux resolve references
immediately and keep symbols local.

The only exported symbol is `maya_backend_entry_v2`. It returns immutable static
metadata (`maya_pack_v2`, pack ABI 1.1) with the pack format major and minor
versions, exact byte count, flags, identity, canonical vendor, build identifier
and a pointer to the internal backend operations. Legacy `maya_backend_entry`
(`maya_pack_v1`, pack ABI 1.0) is accepted only when compatibility fallback is
explicitly requested by policy. Validate the header and symbol ownership before
reading any following field. Require an exact build, exact pack and vendor
identity, backend ABI major, minimum pack ABI minor (1.1 by default) and exact
table sizes. Reject null entries and missing required operations before probing.
No model object, C++ type or ownership of allocated memory crosses this entry.
Keep each accepted library resident until after its last device is destroyed.

`--backends` keeps its one-line output and only reads tables. `--packs`
additionally probes and reports device indices, names and architecture.
Diagnostics name the affected package and reason. A bad or absent pack must
never remove CPU support. An explicit request for an unavailable backend
fails. Normal CPU inference needs no discovery.

Single-vendor execution uses the selected table with the existing local device
indices. The mixed prototype takes `--backend cuda+sycl --layer-split N`, where
N is the first layer on the SYCL device. Use `--gpus C,S` to select the CUDA
and SYCL indices independently. Each defaults to zero. Only the repeatable
path is used, with eager launches and bounded transfers through host memory.
Each runtime retains its own indices, events and resources. Use device-resident
experts and cache because the shared mapped tier cannot cross runtime contexts.
Peer access and tensor-parallel work across vendors are out of scope.

## Checks

Exercise an empty installation, an isolated fake library, invalid identity,
version, size and build, duplicate CUDA variants, absent entry, broken file
and path substitution. Read real tables without requesting any devices.
Inspect imports and exports in both object formats. On Windows, exercise
the staged HIP and SYCL folders from a copy of the host in a fresh directory.
Give it only the Windows system search path and no toolkit variables. Check
that the primary vendor runtimes travelled with their packs, and that the
host can read the tables without probing devices. Exercise both vendors
together when both folders are available.

Hardware checks must cover individual vendors, two AMD devices and a CUDA plus SYCL split.
