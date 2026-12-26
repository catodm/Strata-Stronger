# Recursive Flint / Flint v1.1 (`strata-flint`)

Recursive Flint and Flint v1.1 are the same 39.8 B-parameter Mixture-of-Experts architecture (about 2.5 B active parameters per token, 262,144-token native context, Apache-2.0) from Recursive Superintelligence. Strata runs both with one cleanroom engine, `strata-flint`, directly from GGUF files.

## What works in this release

- **CUDA only.** The engine runs on NVIDIA cards on Windows and Linux (`sm_86` is the validated card). HIP, Metal and SYCL engines are not included.
- **Text only.** Flint has no vision encoder.
- **One request at a time.** `--parallel 1` only.
- **No draft layer.** Drafting is off; there is no MTP or DFlash2 sidecar for Flint in this release.
- **Context 4K to 64K** (4,096 / 8,192 / 16,384 / 32,768 / 65,536 tokens), as large as the card's conversation cache holds. `--kv auto` or `--kv fp16`.
- **GGUF direct.** Weights stream from the GGUF file; the card holds the conversation cache and working buffers. A small card keeps the cache in RAM (`hybrid_kv`), and a very small card or long context may run slower.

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

Use files you already have with `--model-path /path/to/file.gguf`, or pick the model in the app's Models page. The app offers only the context lengths and K/V choices above, and reports when a card has no CUDA engine.

## How it fits

`terminal/strata_control/flint_fit.py` plans the build, context, placement and mode (`streamed`, `hybrid_kv`, `unified`). The conversation cache is charged at 200,704 bytes per token (49 layers × 4 KV heads × 128 head dimension × 4 bytes × 2) plus 1 GiB reserved for working buffers. A card that cannot hold the cache at the chosen context keeps part of it in RAM and the model is marked **may run slower**; the engine does not refuse the start for that reason.

The engine decodes every GGUF tensor type present in the official and APEX builds itself, including Q4_0, Q8_0, K-quants, IQ-quants, Q4_1, BF16, F16 and FP32, with Strata's own quant decoder.

## Measured

**Measured on:** Windows server, NVIDIA RTX 3080 (20 GB, `sm_86`), CUDA 13.0, `strata-flint` 0.1.92, 2026-12-25.

- CUDA lane against the CPU reference on `UD-IQ1_M`: largest logit difference about `1.5e-5`, same argmax token.
- CUDA lane against the CPU reference on `Flint-v1.1-APEX-Compact.gguf`: largest logit difference about `2e-5` to `4e-5`, same argmax token.
- A real `strata launch --family flint` start and HTTP chat completion through `strata serve` on the same machine loaded the CUDA engine and returned a reasoning reply (`reasoning_content`; the reasoning model spends part of the token budget before its visible answer).

No speed numbers are published for Flint yet.

## Files and checks

```sh
strata launch --family flint --model UD-Q4_K_XL --model-path <folder-or-file> --plan
```

The installer keeps official files under `<data>/models/flint` (BF16 shards under `BF16/`), exports the tokenizer from the GGUF to `<data>/packs/flint-<build>/tokenizer`, and writes a run config with `arch: "flint"`, `drafting: "off"` and sampling defaults temperature 1.0, top_p 0.95, top_k 20. Source builds compile `engine/src/flint` with `-DSTRATA_ENABLE_CUDA=ON`; packaging is `tools/packaging/flint/build.py --backend cuda --variant cuda13` (or `cuda12`).

## Not in this release

HIP, Metal and SYCL engines; NVFP4; speculative drafting with DFlash2; vision; parallel requests; and third-party APEX downloads in the installer menu.
