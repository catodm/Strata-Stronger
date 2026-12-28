/**
 * Recursive Flint / Flint v1.1 (`strata-flint`, shape `flint`, arch `flint`):
 * Unsloth UD / Q8_0 / BF16 GGUF packs streamed from the GGUF by the selected GPU lane
 * (CUDA validated; AMD HIP preview validated on Radeon 780M; Intel SYCL and Apple Metal
 * untested previews), one KV cache of the chosen context (fp32/fp16, paged to RAM when
 * needed), text only, one request at a time.
 */
export const FLINT_ARCH = 'flint';
export const FLINT_FAMILY = 'flint';
export const FLINT_COMPONENT = 'strata-flint';
export const FLINT_TITLE = 'Recursive Flint v1.1';
export const FLINT_REPO = 'unsloth/flint-v1.1-GGUF';
export const FLINT_REVISION = '3a53d35c54c9cc25c24d535df4d262e10ab04b33';
export const FLINT_DEFAULT_BUILD = 'UD-Q4_K_XL';
export const FLINT_CONTEXTS = Object.freeze([4096, 8192, 16384, 32768, 65536]);
export const FLINT_SAMPLING = Object.freeze({ temperature: 1.0, top_p: 0.95, top_k: 20 });

export const isFlint = config =>
  String(config?.arch ?? '').toLowerCase() === FLINT_ARCH ||
  /(^|[\\/:])strata-flint(\.exe)?$/i.test(String(config?.exe ?? '')) ||
  config?.exe === `component:${FLINT_COMPONENT}`;

export const isFlintFamily = family => family === FLINT_FAMILY;
