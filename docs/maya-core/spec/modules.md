<!-- SPDX-License-Identifier: Apache-2.0 -->
# Model module interface, revision 1.0

A module is trusted native host code. Only the host opens files and manages
devices. It lends metadata and execution contexts to callbacks for the
duration of each call. A forward call must work for any row count, follow
the shape alone and make no allocations or reads of device values.

## Identity and selection

A package directory contains manifest.json and a matching maya-model-ID
library. ID is a lower-case ASCII letter or digit followed by lower-case
letters, digits, underscores or hyphens. Use a unique ID per installation.
Discovery reads JSON only. A source directory has the same manifest and
places host sources under src. The build stages the manifest with the library.
A separate catalog.json can change independently of the binary.

Schema 1 uses an integer schema, string id and display_name, module_abi
with integer major and minor, and a nonempty formats array. Supply at least
one architecture in gguf_architecture or model type in hf_model_types.
Optional discriminators maps metadata keys to required string values.
Other keys stay available to the host. Probe only matching candidates.
A positive score accepts the header. The largest score wins, with equal
scores reported as ambiguous. A callback failure is distinct from declining.

## Binary contract

Use the C header module_abi.h or include mod.hpp in one C++17 translation
unit and declare MAYA_MODULE with a class and its ID. Provide static version
and build_info strings, static probe, a constructor taking the core and
file pointers, and geometry, bind, state and forward methods. See the
test module for signatures. The optional static noexcept extensions method
can fill optional fields with nonthrowing C callbacks and static data.

The host passes its major to maya_module_entry. A null result declines
that major. The returned table and its strings live until unload.
An incompatible major, an unsupported required minor, a missing required
callback or an incomplete required prefix prevents use. Optional fields
absent from a shorter table are null. New minor revisions may append whole
fields. Reordering or changing a callback requires a new major. The host
keeps the library loaded until all callbacks and their instances are gone.
No memory allocated by one runtime is freed by another. No exception may
cross a callback boundary. The operations header currently negotiates
compatibility only.
