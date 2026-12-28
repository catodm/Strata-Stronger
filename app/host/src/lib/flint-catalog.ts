/**
 * Recursive Flint / Flint v1.1 (`strata-flint`) catalog, ordering and fit helpers for WebUI.
 *
 * `FLINT_ROW_KEYS` mirrors `terminal/strata_control/flint_fit.py`'s `fit_row()` keys.
 */
export const FLINT_FAMILY_ID = 'flint';

export const FLINT_ROW_KEYS = [
  'build', 'recommended', 'recommended_build', 'mode', 'words', 'placement', 'unified',
  'context', 'contexts', 'parallel', 'parallel_choices', 'parallel_max',
  'kv', 'kv_format', 'kv_paged', 'kv_choices', 'feasible', 'backend', 'shipped', 'backend_words', 'cards', 'weight_gb',
] as const;

export const FLINT_ORDER = [
  'UD-IQ1_M', 'UD-IQ2_XXS', 'UD-Q2_K_XL', 'UD-IQ3_XXS', 'UD-Q3_K_XL',
  'UD-Q4_K_XL', 'UD-Q5_K_XL', 'UD-Q6_K_XL', 'Q8_0', 'BF16',
] as const;

/** The context choices of flint_family.CONTEXTS (the KV cache is kept in 64-token pages as fp32 or fp16, with RAM overflow). */
export const FLINT_CONTEXTS: readonly number[] = Object.freeze([4096, 8192, 16384, 32768, 65536]);

export function flintRank(model: string, offered?: boolean): number {
  if (offered === false) return 30;
  const i = FLINT_ORDER.indexOf(String(model).toUpperCase() as typeof FLINT_ORDER[number]);
  return i >= 0 ? i : 20;
}

export function orderFlintSizes<T extends { model: string; offered?: boolean; installed?: boolean; custom?: boolean }>(sizes: T[]): T[] {
  const rank = (s: T) => (s.custom ? 40 : flintRank(s.model, s.offered));
  return sizes.map((s, i) => ({ s, i })).sort((a, b) => rank(a.s) - rank(b.s) || a.i - b.i).map(x => x.s);
}

export interface FlintSizeLike {
  offered?: boolean;
  offered_note?: string | null;
  installed?: boolean;
  flint?: { shipped?: boolean; backend_words?: string | null; preview_words?: string | null } | null;
}

export const flintNotOffered = (size: FlintSizeLike | null | undefined): boolean =>
  !!size && (size.offered === false || size.flint?.shipped === false);

export const flintNotOfferedNote = (size: FlintSizeLike | null | undefined): string | null =>
  flintNotOffered(size)
    ? (size?.offered_note || size?.flint?.backend_words || 'Recursive Flint v1.1 has no engine for this computer in this release yet.')
    : null;

export const flintPreviewNote = (size: FlintSizeLike | null | undefined): string | null =>
  flintNotOffered(size) ? null : (size?.flint?.preview_words || null);

export function withoutUnofferedFlint<G extends { family: string; sizes: FlintSizeLike[] }>(groups: G[]): G[] {
  return groups.flatMap(g => {
    if (g.family !== FLINT_FAMILY_ID) return [g];
    const sizes = g.sizes.filter(s => !flintNotOffered(s) || s.installed === true);
    return sizes.length ? [{ ...g, sizes }] : [];
  });
}
