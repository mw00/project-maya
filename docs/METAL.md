# Apple Silicon and Metal

The previous macOS launcher is archived on [v1.2.48](LEGACY_MODELS.md).
Its [setup and compatibility notes](https://github.com/mw00/MayaEngine/blob/v1.2.48/docs/METAL.md)
apply to that release.

Developers can build the experimental Metal backend on macOS. This is a source
build and does not imply availability of a signed macOS installer.

```sh
cmake -S . -B build-metal -DCMAKE_BUILD_TYPE=Release -DMAYA_ENABLE_METAL=ON
cmake --build build-metal --target maya-core
./build-metal/maya-core --backends
```

See the [macOS workflow](../.github/workflows/macos.yml) for the tested build configuration.
