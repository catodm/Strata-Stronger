# Recursive Flint / Flint v1.1 (`strata-flint`)

Recursive Flint and Flint v1.1 are the same 39.8 B-parameter Mixture-of-Experts architecture (about 2.5 B active parameters per token, 262,144-token native context, Apache-2.0) from Recursive Superintelligence. Strata runs both with one cleanroom engine, `strata-flint`, directly from GGUF files.

## What works in this release

- **Five GPU lanes:** NVIDIA CUDA (Windows/Linux x86_64 and Linux aarch64), AMD ROCm/HIP (Windows/Linux x86_64), Intel Arc oneAPI SYCL (Windows/Linux x86_64), Vulkan (Windows/Linux x86_64) and Apple Metal (macOS arm64).
  - **CUDA** is the validated lane (`sm_86`, RTX 3080).
  - **AMD ROCm/HIP** is a preview validated by the engine test suite on a Radeon 780M (`gfx1100`, ROCm 7.17, Linux); other AMD cards are untested.
  - **Vulkan** is a preview validated by the engine test suite on Linux with RADV (Radeon 780M) and llvmpipe (software Vulkan). Other Vulkan devices, including Windows, are untested, and a device without 64-bit float shader support (`shaderFloat64`) is refused with a clear error. There is no Vulkan package in the signed feed yet: build it from a source checkout with `setup --family flint --backend vulkan --build` and select it with `--backend vulkan`.
  - **Intel SYCL and Apple Metal are implemented but not hardware-tested in this build.** They are shipped as untested previews: the code paths exist, packages can be built for them, and the desktop app/Terminal offer them on those cards once the release feed carries the packages.
- **Text only.** Flint has no vision encoder.
- **One request at a time.** `--parallel 1` only, one card per run (`--gpus 1`).
- **No draft layer.** Drafting is off; there is no MTP or DFlash2 sidecar for Flint in this release.
- **Context 4K to 64K** (4,096 / 8,192 / 16,384 / 32,768 / 65,536 tokens). The conversation cache is kept in 64-token pages and stored as float32 (200,704 bytes per token) or IEEE half (100,352 bytes per token, half the memory). `--kv auto` (default) keeps float32 when the whole cache fits the card, otherwise uses IEEE half; when even the half cache does not fit, resident pages stay on the card and the rest swap to RAM. `--kv fp16` always stores IEEE half. `--kv-mem N` caps the device-side cache pool at N MiB.
- **GGUF direct.** Weights stream from the GGUF file; the card holds the conversation cache and working buffers. A card that cannot hold the whole cache pages the overflow to RAM (`hybrid_kv` in the planner), and a very small card or long context may run slower. Apple Silicon's unified memory lane keeps the cache resident with no RAM paging.
- **Prefix reuse.** A request whose prompt starts with tokens still resident in the cache continues from the longest common prefix. The line protocol reports `RESUME n` and the reused token count in the last `DONE` field; prefill progress `PP` counts the reused prefix as already read.

### Backend notes

| Backend | Build switch | Implementation | Validation |
| --- | --- | --- | --- |
| NVIDIA CUDA | `-DSTRATA_ENABLE_CUDA=ON` | kernels in `flint_cuda_kernels.cuh`; weights dequantized in-kernel | RTX 3080 (`sm_86`), CUDA 13.0 |
| AMD ROCm/HIP | `-DSTRATA_ENABLE_HIP=ON` | same kernels compiled as HIP; HIP runtime buffers | Radeon 780M (`gfx1100`), ROCm 7.17 Linux: engine unit/parity tests pass; other AMD cards untested |
| Intel Arc SYCL | `-DSTRATA_ENABLE_SYCL=ON` | same kernels dispatched through SYCL USM; float accumulation for FP64-less devices | implemented, not hardware-tested |
| Vulkan | `-DSTRATA_ENABLE_VULKAN=ON` | `flint_vulkan_engine.cpp` + `vulkan/flint_kernels.comp`; 13 GLSL compute kernels compiled by `glslc` into the engine; rows dequantized on the host; needs `shaderFloat64` | RADV (Radeon 780M) and llvmpipe on Linux: engine unit tests pass; Windows and other Vulkan devices untested |
| Apple Metal | `-DSTRATA_ENABLE_METAL=ON` | `flint_metal_engine.mm` + `metal/flint_kernels.metal`; rows dequantized on the host and multiplied by float32 Metal kernels | implemented, not hardware-tested |

The HIP lane was built with ROCm 7.17 (HIP 7.17, Clang 24) on Linux and its test binary ran on the Radeon 780M through the `gfx1100` target. The HIP and SYCL lanes use the same quant decoder as the CUDA lane. The Metal lane decodes rows on the host with the shared scalar decoder and copies float32 staging rows to a shared Metal buffer; this covers every GGUF type without a second codebook in MSL, at the cost of extra memory traffic. It is a correctness-first implementation, not a tuned one. The Vulkan lane also decodes rows on the host with the shared scalar decoder, then runs GLSL compute kernels over device-visible buffers; its matrix-vector products, RMS scaling, head norm, attention scores and softmax use double-precision shader arithmetic like the reference lane, which is why it requires a Vulkan 1.1 device with `shaderFloat64`. It uses the same 64-token paged KV cache and LRU host swap as the CUDA and HIP lanes. It is a correctness-first implementation, not a tuned one.

## Models

Ten official Unsloth GGUF builds are listed:

| Build | Size | Notes |
| --- | ---: | --- |
| UD-IQ1_M | 11.40 GB | smallest dynamic build |
| UD-IQ2_XXS | 11.90 GB | |
| UD-Q2_K_XL | 13.61 GB | |
| UD-IQ3_XXS | 14.58 GB | |
| UD-Q3_K_XL | 18.54 GB | |
| UD-Q4_K_XL | 25.11 GB | default recommendation |
| UD-Q5_K_XL | 29.97 GB | |
| UD-Q6_K_XL | 36.37 GB | |
| Q8_0 | 42.35 GB | Unsloth Q8_0 |
| BF16 | 79.62 GB | three shards, full bfloat16 weights |

All are from `unsloth/flint-v1.1-GGUF` at one pinned revision, Apache-2.0. Release sizes come from the Hugging Face file list; the UD digests are the repository's LFS etags, not locally verified checksums.

Third-party APEX quantizations (LocalAI / mudler and Myric, including an abliterated variant) are documented in `terminal/strata_control/flint_family.py` with their own repositories, revisions, checksums and notes. They are not official Flint builds and are not downloaded by the installer in this release.

## Quick start

```sh
strata launch --plan --family flint
strata launch --family flint --yes --no-tui
```

Choose a build explicitly when needed:

```sh
strata launch --family flint --model UD-IQ1_M --context 8192 --yes --no-tui
```

Use files you already have with `--model-path /path/to/file.gguf`, or pick the model in the app's Models page. The app offers only the context lengths and K/V choices above. On NVIDIA it uses the validated CUDA engine; on AMD it offers the HIP preview (validated on Radeon 780M, other cards untested), and on Intel Arc and Apple Silicon the corresponding untested-preview lane, each with an explicit preview notice. Vulkan is explicit-only and is not downloaded from the feed: build it from a source checkout with `./setup.sh --family flint --backend vulkan --build` (or `START-HERE.bat` on Windows), then select it with `strata launch --backend vulkan --family flint` or `STRATA_ENGINE_BACKEND=vulkan`.

## How it fits

`terminal/strata_control/flint_fit.py` plans the build, context, placement and mode (`streamed`, `hybrid_kv`, `unified`). The conversation cache is charged at 200,704 bytes per token as float32 (49 layers × 4 KV heads × 128 head dimension × 4 bytes × 2) or 100,352 bytes per token as IEEE half, plus 1 GiB reserved for working buffers. `--kv auto` keeps float32 while the whole cache fits, otherwise uses IEEE half; when the half cache still does not fit the card budget, the overflow pages are kept in RAM and the model is marked **may run slower** (the weights still stream from the GGUF; only the cache is paged). Float32 is never paged. The engine does not refuse the start for that reason, and the planner marks it infeasible only when the overflow does not fit the PC's RAM. On Apple Silicon the unified memory pool is treated as the card's memory, and the Metal lane keeps the cache resident (no paging).

The engine decodes every GGUF tensor type present in the official and APEX builds itself, including Q4_0, Q8_0, K-quants, IQ-quants, Q4_1, BF16, F16 and FP32, with Strata's own quant decoder.

## Measured

**Measured on:** Windows server, NVIDIA RTX 3080 (20 GB, `sm_86`), CUDA 13.0, `strata-flint` 0.1.92, 2026-12-25.

- CUDA lane against the CPU reference on `UD-IQ1_M`: largest logit difference about `1.5e-5`, same argmax token.
- CUDA lane against the CPU reference on `Flint-v1.1-APEX-Compact.gguf`: largest logit difference about `2e-5` to `4e-5`, same argmax token.
- A real `strata launch --family flint` start and HTTP chat completion through `strata serve` on the same machine loaded the CUDA engine and returned a reasoning reply (`reasoning_content`; the reasoning model spends part of the token budget before its visible answer).

**Measured on:** Linux workstation, AMD Radeon 780M (`gfx1100` reported under `HSA_OVERRIDE_GFX_VERSION=11.0.0`), ROCm 7.17, `strata-flint` 0.1.92, 2026-12-26.

- HIP lane `flint_unit_tests` (reference parity, sliding window, sinks, NoPE, expert routing, quantization parity over the supported GGUF types): all checks passed.
- HIP lane `--parity` on the generated F32 fixture, 3 tokens: largest logit difference `5.96e-7`, same argmax token.

**Measured on:** the same Linux workstation, AMD Radeon 780M, ROCm 7.17, `strata-flint` 0.1.92, 2026-12-28.

- HIP lane `flint_unit_tests` (the suite above plus the KV tests: fp16 storage, paged cache with a small device budget, rewinding, and serve prefix reuse): all checks passed.
- Host-emulation `flint_unit_tests`: all checks passed (same suite, including the KV tests).
- CLI `--serve` smoke tests on host emulation and the 780M HIP lane, tiny generated 2-layer fixture: `INFO kv=...`, `RESUME`, prefix reuse in `PP`/`DONE` with equal greedy tokens across a resumed request, error paths leaving the engine alive, `STOP` cancellation, paged fp16 with `--kv-mem 0.002`, and `auto` falling back to fp16 paged cache all passed.

**Measured on:** the same Linux workstation, AMD Radeon 780M (RADV, integrated) and llvmpipe (software Vulkan), `strata-flint` 0.1.92, 2027-01-02.

- Vulkan lane `flint_unit_tests` (reference parity, sliding window, sinks, NoPE, expert routing, quantization parity, fp16 storage, paged cache with a small device budget, rewinding, and serve prefix reuse): all checks passed on RADV (Radeon 780M) and on llvmpipe. The engine was compiled on Linux with `glslc` (shaderc 2026.1-1) and the Vulkan 1.1 headers.

**Build-only check on:** Linux workstation, 2026-12-28. The updated engine and unit tests compiled and linked on CUDA (CUDA 13.0.88, `sm_86`, host g++ 15.2; `strata-flint --version` passed) with no warnings beyond nvcc's line-directive style warnings, and on SYCL (oneAPI DPC++ 2026.3.0, SPIR-V JIT) with no warnings. The runtime KV tests were not run on an NVIDIA or Intel GPU (no such GPU on this workstation), and the Metal lane was not compiled (no macOS/Xcode host); the Windows Vulkan lane was also not compiled (no Windows host).

No speed numbers are published for Flint yet. **No full-size Flint model run or speed measurement exists on AMD, Intel Arc, Apple Silicon or any Vulkan device:** the HIP and Vulkan validations above are the engine test suite, and the SYCL and Metal lanes are untested previews in this build.

## Files and checks

```sh
strata launch --family flint --model UD-Q4_K_XL --model-path <folder-or-file> --plan
```

The installer keeps official files under `<data>/models/flint` (BF16 shards under `BF16/`), exports the tokenizer from the GGUF to `<data>/packs/flint-<build>/tokenizer`, and writes a run config with `arch: "flint"`, `drafting: "off"` and sampling defaults temperature 1.0, top_p 0.95, top_k 20.

Source builds compile `engine/src/flint` with the backend switch (`-DSTRATA_ENABLE_CUDA=ON`, `-DSTRATA_ENABLE_HIP=ON`, `-DSTRATA_ENABLE_SYCL=ON`, `-DSTRATA_ENABLE_VULKAN=ON` or `-DSTRATA_ENABLE_METAL=ON`). Packaging uses `tools/packaging/flint/build.py`:

```sh
python tools/packaging/flint/build.py --backend cuda --variant cuda13
python tools/packaging/flint/build.py --backend hip --variant rx9070 --platform linux-x86_64
python tools/packaging/flint/build.py --backend sycl --platform linux-x86_64
python tools/packaging/flint/build.py --backend vulkan --platform linux-x86_64
python tools/packaging/flint/build.py --backend metal --platform macos-arm64
```

The HIP, SYCL, Vulkan and Metal packages need the matching toolkit on the build host (ROCm, oneAPI DPC++, the Vulkan SDK's headers and `glslc`, or Xcode Command Line Tools). AMD Linux HIP had an engine-test-suite qualification on `gfx1100`; Vulkan had an engine-test-suite qualification on RADV and llvmpipe on Linux; no Vulkan package is in the signed feed yet. Other AMD cards, other Vulkan devices (including Windows), SYCL and Metal still need a full-hardware qualification run before they are marked supported in the capability table.

## Not in this release

NVFP4; speculative drafting with DFlash2 or MTP; vision; parallel requests or multi-GPU; third-party APEX downloads in the installer menu; a Vulkan package in the signed feed; full-size hardware validation for the AMD HIP, Intel SYCL, Apple Metal and Vulkan lanes.
