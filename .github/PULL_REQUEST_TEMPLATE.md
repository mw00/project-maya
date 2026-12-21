Thanks for contributing! You do **not** need to own every GPU brand to open a PR — just tick what you built and tested, and mark any backends you cannot test as **Needs maintainer coverage** so we can follow up or gate them cleanly.

## What this changes

<!-- One or two sentences. Link the issue it fixes, if any. -->

## How it was tested

<!-- GPUs (model, VRAM), CPU, RAM, OS, Maya version or commit, model and quant.
     If this is a speed change, include `--bench` decode and prefill tokens/s before and after on the same machine (attach `maya-report.txt` if you can). -->

## Backend coverage

| Backend | Implemented & tested | Needs maintainer coverage (no hardware) | N/A |
| --- | :---: | :---: | :---: |
| NVIDIA CUDA | [ ] | [ ] | [ ] |
| AMD ROCm / HIP | [ ] | [ ] | [ ] |
| Intel Arc SYCL | [ ] | [ ] | [ ] |
| CPU | [ ] | [ ] | [ ] |
| Apple Metal | [ ] | [ ] | [ ] |

## Checklist

- [ ] **Clean-room & licence:** This code is original work for MayaEngine (not ported from another engine carrying a third-party licence or copyright notice).
- [ ] **Default parity:** Existing defaults and answers are unchanged, **or** behaviour/answer changes are behind an opt-in flag (off by default — setting: `...`).
- [ ] **Settings & docs:** Any new setting has a row in `docs/SETTINGS.md` (and `docs/FLAGS.md` if CLI flags changed), or N/A.
- [ ] **Scope:** This PR does not add support for a new model (new model support requires an approved issue / maintainer go-ahead first).
- [ ] **Checks:** Builds and passes tests on the platform I tested (CI also runs cross-backend lints automatically; see `CONTRIBUTING.md` to run them locally).

## Qwen4 and Mistral 5 Nano engine contributions

Opening or updating a pull request that changes either engine’s [licensed paths](https://github.com/mw00/project-maya/blob/main/LICENSES.md) means you agree to the engine contribution terms in [CONTRIBUTING.md](https://github.com/mw00/project-maya/blob/main/CONTRIBUTING.md#qwen4-engine-contributions).
