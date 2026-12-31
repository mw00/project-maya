# Maya on Windows

Back to the [README](../README.md).

## MayaEngine v2.0.0 on Windows (Current)

On Windows 10/11 x86-64, **`v2.0.0`** includes a prebuilt CPU engine, NVIDIA CUDA
packs (`cuda12` and `cuda13`) and the Intel Arc SYCL pack (`sycl`). Setup verifies
the signed Windows release index and checks each archive against its recorded hash.
The outer Windows installer has no Authenticode signature. Standard installations
need no Visual Studio or CUDA compiler.

AMD HIP on Windows is experimental and requires a source build. We had no Windows
PC with an AMD GPU to test it. The prebuilt AMD `hip-rocm7` pack is for Linux
x86-64, which also ships `cuda12` and `cuda13`. Intel Arc on Linux or WSL2 requires
a [SYCL source build](INTEL_ARC.md).

Both the per-user installer and setup from a source checkout remain supported.
Use `START-MAYA.bat setup` on Windows or `./maya.sh setup` on Linux.

1. **Standalone per-user installer (recommended):** download `MayaEngine-Setup-2.0.0-win-x64.exe` from
   [GitHub Releases](https://github.com/mw00/MayaEngine/releases), run it, and follow the setup wizard. It installs
   per-user with its bundled private Python runtime and opens MayaEngine when ready.
2. **Clean start from a source checkout:** install 64-bit Python 3.10+, download your chosen model weights from Hugging
   Face to a local folder (`$MODEL_DIR`), then run:

   ```powershell
   # Offline release bundle with a signed index
   .\START-MAYA.bat setup --from "$BUNDLE" --model glm53 --quant Maya-S --model-dir "$MODEL_DIR"
   # Or online interactive wizard (or pass --index <signed-release-index-url>):
   .\START-MAYA.bat setup
   # Launch the server and Web UI (separate step):
   .\START-MAYA.bat launch
   ```

   Then open `http://127.0.0.1:8080`. Updates and rollback are CLI-only in `v2.0.0`:
   `.\START-MAYA.bat update --index <signed-index-url-or-path>` and `.\START-MAYA.bat update --rollback`.
   See [LEGACY_MODELS.md](LEGACY_MODELS.md) for packaged recovery or returning to `v1.2.48` for retired models.

## Legacy `v1.2.48`

For retired models or the old setup workflow, use the [archived instructions](https://github.com/mw00/MayaEngine/blob/v1.2.48/docs/WINDOWS.md)
in a separate checkout. See [migration and recovery](LEGACY_MODELS.md) for existing files.
