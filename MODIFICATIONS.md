# Strata-Stronger modifications

Strata-Stronger is an **unofficial modified build** of [Strata](https://github.com/Niko1221/Strata), based on upstream commit `715c2c3b1` (Strata 0.2.40 / Control 0.1.92). It is not an official Strata branch, fork or pull request.

Strata is licensed under the MIT License; see [LICENSE](LICENSE). This repository keeps the upstream copyright notice and license. The modifications below are provided under the same MIT License unless a file says otherwise.

## Changes in this build

- **Recursive Flint / Flint v1.1 (`strata-flint`)**: cleanroom engine under `engine/src/flint/` with a CPU reference lane and CUDA, AMD ROCm/HIP, Intel oneAPI SYCL, Vulkan and Apple Metal lanes (CUDA validated on RTX 3080; HIP runtime-validated on Radeon 780M gfx1100 / ROCm 7.17 Linux; Vulkan engine unit tests passed on Linux RADV Radeon 780M and llvmpipe, a preview needing `shaderFloat64` and not in the signed feed yet; SYCL and Metal implemented but not hardware-tested), GGUF-direct loading, full quant decode tables/vectors, `strata-flint --serve` line protocol, Terminal/serve integration, launcher/MCP/catalog support, host/app Models and settings screens, and packaging under `tools/packaging/flint/`.
- **Flint model catalog**: official Unsloth UD / Q8_0 / BF16 builds plus the third-party APEX catalog metadata in `terminal/strata_control/flint_family.py` (`mudler` and `Myric` APEX groups; third-party, non-official).
- **Flint fit and docs**: `terminal/strata_control/flint_fit.py`, `docs/FLINT.md`, README / language README model blocks, capability and release data, `notices/FLINT-APACHE-2.0.txt`.
- **Flint as the launch default**: `terminal/tools/strata_mcp.py`'s recommendation (`strata launch` / MCP) prefers the Recursive Flint v1.1 series on a PC it can serve (shipped backend, RAM floor, feasible fit, and a Flint shape engine for this platform/backend in the cached signed feed when one is present). Machines Flint cannot serve keep the upstream Qwen3.8-Flash-Next / Swift / Gyro / Inkling recommendation rules.
- **Own update feed**: the release signs its `strata-feed.json` and `strata-flint` packages with a Strata-Stronger feed key (public half in `terminal/strata_control/update_keys.json`), and the Terminal/installers default to the `catodm/Strata-Stronger` release feed.
- **Hardened installers**: `tools/packaging/install.sh` and `install.ps1` now validate manifest fields, exact file size and SHA-256, keep the previous install until the new `strata --version` self-check passes, roll back on failure, support local/offline release folders (`STRATA_FEED`) and local source checkouts (`STRATA_SOURCE_DIR`).

## Limits

Flint in this build is text-only, one request at a time, 4K-64K context, with drafting off. CUDA is hardware-validated (RTX 3080). AMD ROCm/HIP passed the engine unit/parity test suite on a Radeon 780M (gfx1100, ROCm 7.17, Linux); other AMD cards and the full Flint model on AMD are untested. The Vulkan lane passed the engine test suite on Linux RADV (Radeon 780M) and llvmpipe, needs `shaderFloat64`, and is a preview that is built locally with `setup --family flint --backend vulkan --build` (no signed feed package); Windows Vulkan and other devices are untested. Intel oneAPI SYCL (Windows/Linux) and Apple Metal (macOS arm64) lanes are implemented but untested on real hardware. NVFP4, vision, parallel requests and third-party DFlash2 drafting are not included.

Upstream Strata documentation and release notes remain the reference for unchanged Strata behavior. Upstream project: <https://github.com/Niko1221/Strata>.
