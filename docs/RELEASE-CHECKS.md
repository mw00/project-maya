# Release checks

Run the [CPU and application workflow](../.github/workflows/tests.yml) on a checkout with
the `v1.2.48` tag available for the update test. Keep model weights outside the checkout.
The [retirement checklist](maya-core/LEGACY_RETIREMENT_CHECKLIST.md) distinguishes
source checks from signed package verification.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DQ4_VERSION=2.0.0
cmake --build build --target maya-core
./build/maya-core --version
python3 tools/check_version_consistency.py --binary-version 2.0.0
python3 tools/maya_core_pr_hygiene.py
python3 tools/test_hf_badges.py
python3 tools/check_legacy_retirement.py --check-retired all --retired-mode full-1a --check-project-maya-urls --url-scope core
```

The production source-comparison check requires the pinned corpus outside the repository.
Set `MAYA_CLEAN_CORPUS` to its path and run `python3 tools/ci/check_clean.py`.
Without that input, `python3 tools/ci/check_clean.py --structural-only` runs the
[local checks](maya-core/spec/clean-checks.md). Production comparison remains pending.
`python3 tools/ci/check_clean.py --self-test` checks the guard with synthetic trees only.
