<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Spec: docs/maya-core/spec/contract-gates.md -->
# MayaEngine 2.0.0 source retirement

The `full-1a` source tree builds one executable, `maya-core`. The `maya.py` entrypoint
routes the v1.2.48 UI restart through the migration handler. Other commands use
`maya_app.cli`. No previous engine is built from this tree.

## Removed paths

The previous source tree, including `src/hy4/`, `src/ds4/`, `src/ik2/`, `src/nemochonk/`
and `src/core/glm_model.cu`, is archived in the v1.2.48 tag. The matching headers,
server, build modules, packers and fixtures are retired with it.

## Rollback

Keep user files intact during migration. The five retired variants are `mm3`, `ling`,
`qwen38`, `GLM-5.3-744B` and `Inkling-2-Small`. Use a separate tagged checkout
for those models. See [recovery and rollback](../LEGACY_MODELS.md). A signed runtime
rollback applies to a managed release and does not restore deleted source files.

## Source verification

```sh
python3 tools/check_legacy_retirement.py --check-retired all --retired-mode full-1a --check-project-maya-urls --url-scope core
python3 tools/qwen4/parity_inventory.py --check
python3 tools/maya_core_pr_hygiene.py
python3 -m unittest discover -s tests/maya-core -p test_v2_phase6_ui_upgrade_e2e.py
```

## Release evidence

Source verification alone cannot approve a package. Run the release checks against
the staged bundle, installed application and the binary from the same release.

```sh
python3 tools/check_legacy_retirement.py --release-mode --check-hygiene \
  --check-retired all --retired-mode full-1a --check-project-maya-urls --url-scope core \
  --staged-release-dir "$STAGE" --core-bin "$CORE" \
  --built-package "$PACKAGE" --installed-tree "$INSTALL" --json
```

Keep the `retirement_gate_results` and positive `files_scanned` counts for
`check_hygiene`, `check_retired`, `check_project_maya_urls` and `inspect_installed_tree`.
Preserve the separate [hardware and model parity records](CUTOVER_PARITY_RECORDS.md).
