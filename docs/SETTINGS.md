# Runtime settings

Use `./maya.sh paths` to locate managed state and `./maya.sh --probe` to inspect the
runtime before changing the configuration. The first [setup](SETUP.md) links local
weights and the selected runtime. Launch that configuration with `./maya.sh launch`.

## Configuration and paths

- `MAYA_DATA_DIR` selects the managed data directory. The packaged launchers set this for you.
- `--model` selects the model family. `--quant` selects a tier within the family.
- `--model-dir` names the local directory containing the weights and companions.
- `--backend` selects a backend for setup. Use `--cpu` for explicit CPU execution.
- `--port` changes the HTTP port. Keep the service on loopback unless access controls are in place.

## Web authentication

Browser sign-in and remote access are configured under `server.auth` in the model config (or
equivalent environment variables). Defaults remain loopback-only with no authentication configured.

- `server.api_key` / `server.control_api_key` set static inference and control keys for machine
  clients and the Connect dialog.
- `server.auth.oidc` configures a standard OIDC Authorization Code + PKCE provider: `issuer`,
  `client_id`, optional `client_secret`, `provider_name`, `scopes`, `control_claim`, `control_values`,
  `redirect_uri`, and `token_endpoint_auth_method`. Environment equivalents are `MAYA_OIDC_*`.
- `server.auth.trusted_networks` lists source CIDRs admitted without a key or sign-in (or
  `MAYA_TRUSTED_NETWORKS`). Only enable this on networks you control.

See [SETUP.md](SETUP.md#web-authentication) for configuration details and security notes.

## The expert pool's size

Allow for model weights, context, parallel requests, the display and other applications.
Compare the reported free VRAM with [memory requirements](MEMORY.md) for your model.
A smaller context or fewer parallel requests can leave more memory for experts.
When measuring a change, keep the model files, request, seed and backend fixed.

## Hy4-Flash

Use family `hy4`. The catalogue includes `Maya-XS-8GB`, `Maya-S` and `Maya-M`.
Keep the n-gram table associated with the selected weights. Avoid mixing companion
files from different model releases. Check the [catalogue](../models/production-catalogue.json)
for current identifiers.

## Engine options

For the direct engine, `--max-context` controls the context limit and `--parallel`
controls concurrent slots. Use `--kv-capabilities` to check cache support before selecting
a format. Backend and module capabilities vary. See the [interface inventory](maya-core/PARITY.md)
and [commands](FLAGS.md).

For existing installs, see [migration and recovery](LEGACY_MODELS.md). The
[v1.2.48 settings reference](https://github.com/mw00/MayaEngine/blob/v1.2.48/docs/SETTINGS.md)
documents the old engine-specific variables.
