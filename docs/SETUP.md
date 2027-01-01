# Setting up Maya

Back to the [README](../README.md).

## MayaEngine v2.0.0 Quickstart (Current)

In **`v2.0.0`**, setup verifies the signed platform index and checks the hashes of the prebuilt
`maya-core` and GPU archives. Both x86-64 installers include NVIDIA `cuda12` and `cuda13`.
Linux adds AMD `hip-rocm7`, and Windows adds Intel Arc `sycl`. Build [Intel Arc SYCL](INTEL_ARC.md)
from source on Linux or WSL2. [AMD HIP on Windows](AMD_MAYA.md) requires an experimental source build.

Setup from a source checkout remains supported with `./maya.sh setup` or `START-MAYA.bat setup`.
Using prebuilt packs requires no local compiler. Setup and launch are separate steps.
The six model families are `glm53`, `ds4`, `hy4`, `ik2`, `qwen4moe` and `nemochonk`.

1. **Standalone per-user installer (recommended):** download `maya-engine-2.0.0-linux-x86_64.sh` (Linux) or
   `MayaEngine-Setup-2.0.0-win-x64.exe` (Windows) from [GitHub Releases](https://github.com/mw00/MayaEngine/releases)
   and run it. The installer stages its own bundle and opens the setup wizard directly.
2. **Clean start from a source checkout:** download your chosen model weights from Hugging Face into a local folder
   (`$MODEL_DIR`), then run one of the clean-start setup forms:
   - Offline release bundle with a signed index
     ```sh
     ./setup.sh --from "$BUNDLE" --model glm53 --quant Maya-S --model-dir "$MODEL_DIR"
     ```
   - Online signed setup (interactive wizard or verified official signed index URL):
     ```sh
     ./setup.sh
     # or non-interactive:
     ./setup.sh --index <signed-release-index-url> --model glm53 --quant Maya-S --model-dir "$MODEL_DIR"
     ```
   - Once a signed runtime is installed, `./setup.sh --model <family> --quant <quant> --model-dir "$MODEL_DIR"` links
     additional local model folders directly without re-downloading weights.
3. **Launch (separate step):** run `./maya.sh launch` (Windows: `START-MAYA.bat launch`) and open
   `http://127.0.0.1:8080`.
4. **Signed CLI updates and rollback:** online updates are CLI-only in `v2.0.0` (the browser update button is
   disabled):
   - Update: `./maya.sh update --index <signed-index-url-or-path>`
   - Roll back atomically: `./maya.sh update --rollback`
   - Need a retired `v1.2.48` model (`GLM-5.3 744B`, `MiniMax-M3.1-Flash`, `Ling-3.2-Air`, `Inkling 2 Small`,
     `Qwen-3.8-Flash-Next`) or legacy macOS Metal? See [LEGACY_MODELS.md](LEGACY_MODELS.md).

## Web pages on another address

For a local port override, use `./maya.sh launch --port 8081`. Keep the default loopback
address unless you have configured access controls and authentication.

## Web authentication

The web UI can be deployed with any combination of the following methods. Machine clients can
continue to use the static `server.api_key` / `server.control_api_key` bearer keys; browsers use
`POST /api/session` and a signed HttpOnly remembered-session cookie.

- **Static API key** — set `server.api_key` (inference) and optionally `server.control_api_key`
  (control/UI). The Connect dialog accepts the key for a browser session.
- **OIDC / SSO** — configure an Authorization Code + PKCE provider under `server.auth.oidc`:
  ```json
  "server": {
    "auth": {
      "trusted_networks": [],
      "oidc": {
        "issuer": "https://idp.example.com",
        "client_id": "mayaengine",
        "client_secret": "",
        "provider_name": "Company SSO",
        "scopes": ["openid", "profile", "email"],
        "control_claim": "groups",
        "control_values": ["maya-admins"],
        "token_endpoint_auth_method": "none"
      }
    }
  }
  ```
  Public clients use PKCE (`none`); confidential clients may set `client_secret` with
  `client_secret_post` or `client_secret_basic`. The callback path is `/auth/oidc/callback` on the
  bound authority (override with `oidc.redirect_uri` when a reverse proxy/public URL differs).
  `control_values` matching the claim (string or list, case-insensitive) grant control scope; other
  authenticated users receive inference scope. If `control_claim`/`control_values` are omitted, any
  authenticated IdP user receives control scope.
- **Trusted source networks** — list CIDRs in `server.auth.trusted_networks` (for example
  `["192.168.1.0/24"]`) to admit clients from those addresses without a key or sign-in, equivalent to
  the loopback auto-session. Only enable this on networks you control.

Equivalent environment overrides are available as `MAYA_OIDC_ISSUER`, `MAYA_OIDC_CLIENT_ID`,
`MAYA_OIDC_CLIENT_SECRET`, `MAYA_OIDC_PROVIDER_NAME`, `MAYA_OIDC_SCOPES`,
`MAYA_OIDC_CONTROL_CLAIM`, `MAYA_OIDC_CONTROL_VALUES`, `MAYA_OIDC_REDIRECT_URI`,
`MAYA_OIDC_TOKEN_AUTH_METHOD`, and `MAYA_TRUSTED_NETWORKS` (space/comma-separated CIDRs).

## If the build fails

For a source build, check that CMake 3.24 or newer and a C++20 compiler are available.
Use a separate build directory for each toolchain. A CPU build needs no GPU toolkit.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target maya-core
./build/maya-core --version
```

## Legacy `v1.2.48`

For retired models or the old setup workflow, use the [archived instructions](https://github.com/mw00/MayaEngine/blob/v1.2.48/docs/SETUP.md)
in a separate checkout. See [migration and recovery](LEGACY_MODELS.md) for existing files.
