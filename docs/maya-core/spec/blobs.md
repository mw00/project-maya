# Device operations supplied with a model

A module can introduce an operation that the shared kernels cannot express.
Use a shared descriptor for new combinations of existing operations. New
weight formats belong in the engine. Move an operation into the shared
implementation when a second model needs it or within two releases of its
introduction, whichever comes first.

## Entry contract

One trusted image contains one named entry. Compile the same header for
NVCC, HIP and the SPIR-V path (OpenCL C with 64-bit addressing). The CPU
test compiles it as C++20. Use the common C subset inside the body.
`MAYA_BLOB_ENTRY(name, ArgsPod)` supplies `args` by value. Use naturally
aligned fixed-width fields, represent addresses as 64-bit words and verify
size and offsets at compile time. No host pointers to argument fields,
platform-sized integers or compiler bit fields. The host and device are
little endian. The caller supplies the exact argument byte count at lookup
and again at launch. The prototype supports up to 4096 argument bytes,
1024 lanes per group and the device's regular local memory limit.

A launch describes a one-dimensional grid of groups and a lane count per
group. Lane and group numbering starts at zero. Each group has private
scratch storage sized in bytes at launch. Every lane must reach the same
sequence of local barriers. End every body with `MAYA_RETURN()`, including
operations without a barrier, so each emulated lane is a coroutine.
The CPU emulator advances one suspended lane
at a time to the next barrier and checks the edges of scratch storage.

The C entry on CUDA and HIP consumes a single packed record. The launch
reserves shared memory separately. The SPIR-V kernel takes that same record
at index zero and a local allocation at index one. A SYCL kernel bundle
accepts the binary in the existing context. Binding the record as raw bytes
and the storage as a local accessor keeps submission on the queue recorded
by the graph. Even a zero-scratch request binds a minimal unused allocation
on this path.

## Lifetime

During setup, pass a complete, verified image for the target device to
`load_kernel_blob`, then obtain a function with `get_kernel_fn`. Loading
and lookup are serial, outside graph capture. The pack retains its native
objects until the context has drained its queues and released its graphs.
Handles are local to one context. The caller can discard image and name
storage after setup. Only `launch_custom` runs during capture. It copies
the argument record at submission. Referenced device allocations must
remain valid through the last replay. A missing image, missing symbol,
unsupported device or submission error must reach the caller. Never
silently substitute a host implementation.

## Checks

Each operation supplies an independent processor reference, a partition
rule, a cost estimate and explicit repeatability and row independence
claims. Replicated operations require the whole input on one device and
exclude tensor splitting. Check declared behaviour with repeated runs,
rows isolated and batched, and partitioned inputs where allowed. Include
a deliberately false claim to check the verifier itself.

The test operation reverses the valid words of each row using a whole
group and dynamic scratch, then adds a constant modulo 2^32. It partitions
by row. One read and one write cost eight global bytes per word. Include
partial groups, sentinel words and changing inputs between graph replays
so an empty graph cannot pass. No floating-point tolerance applies.
