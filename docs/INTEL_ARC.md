# Intel Arc

Use a discrete Arc GPU. Windows x86-64 ships the prebuilt `sycl` pack through the
signed release index. Select `--backend sycl` at [setup](SETUP.md) or use automatic
detection. Verify the device with `START-MAYA.bat --probe`. On Linux and WSL2,
build SYCL from source as shown below and check the device with `./maya.sh --probe`.
See the [hardware notes](../README.md#what-you-need) for tested configurations.

For development, follow the [SYCL toolchain guide](../tools/qwen4/SYCL_TOOLCHAIN.md).
After initializing oneAPI, configure a separate build directory.

```sh
cmake -S . -B build-sycl -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=icpx -DMAYA_ENABLE_SYCL=ON
cmake --build build-sycl --target maya-core
./build-sycl/maya-core --backends
```
