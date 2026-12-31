# AMD GPUs

On Linux x86-64, install the prebuilt `hip-rocm7` pack from the signed release
index through [setup](SETUP.md). Windows HIP is experimental and requires a
source build. We had no Windows PC with an AMD GPU to test it. Keep the
ROCm runtime and driver appropriate for your GPU. Check `./maya.sh --probe`
and the [hardware table](../README.md#what-you-need) before selecting weights.

## Source builds

With a working ROCm toolchain, use a dedicated build directory. Replace `gfx1100`
with the target reported for the device by `rocminfo`.

```sh
cmake -S . -B build-hip -DCMAKE_BUILD_TYPE=Release -DMAYA_ENABLE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1100
cmake --build build-hip --target maya-core
./build-hip/maya-core --backends
```

## Memory

On integrated GPUs, count shared system memory once and reserve space for the OS.
On Windows, leave the page file enabled and follow the setup memory estimate.
If allocation fails, reduce context or parallelism and review the [memory guide](MEMORY.md).

The [GPU design notes](maya-core/GPU_DESIGN.md) cover engine internals.
