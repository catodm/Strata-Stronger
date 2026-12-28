import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';

import {
  FLINT_ARCH,
  FLINT_FAMILY,
  FLINT_COMPONENT,
  FLINT_TITLE,
  FLINT_REPO,
  FLINT_REVISION,
  FLINT_DEFAULT_BUILD,
  FLINT_CONTEXTS,
  FLINT_SAMPLING,
  isFlint,
  isFlintFamily,
} from '../server/flint.mjs';
import { isNativeStrata, isNativeStrataFamily, nativeStrataVisionShard, withoutNativeStrataVision } from '../server/native-strata.mjs';
import { checkRunConfig } from '../server/run-config-check.mjs';
import { engineRefusal } from '../server/engine-version.mjs';
import { speedSwitchApplies } from '../server/native-settings.mjs';
import { looksLikeStrataModelId, sameModelName } from '../server/model-ids.mjs';

const hostRoot = dirname(dirname(fileURLToPath(import.meta.url)));
const repoRoot = dirname(dirname(hostRoot));
const read = (...p) => readFileSync(join(repoRoot, ...p), 'utf8');
async function lib(file) {
  const built = await build({ entryPoints: [join(hostRoot, file)], bundle: true, write: false, format: 'esm', platform: 'node', loader: { '.json': 'json' }, logLevel: 'silent' });
  return import(`data:text/javascript;base64,${Buffer.from(built.outputFiles[0].text).toString('base64')}`);
}
const flintCat = await lib('src/lib/flint-catalog.ts');
const fit = await lib('src/lib/native-fit.ts');

test('Flint server constants match Python flint_family.py and flint_fit.py', () => {
  const pyFam = read('terminal', 'strata_control', 'flint_family.py');
  const pyFit = read('terminal', 'strata_control', 'flint_fit.py');
  const tsCat = read('app', 'host', 'src', 'lib', 'flint-catalog.ts');
  const pyConst = name => new RegExp(`^${name} = "([^"]+)"`, 'm').exec(pyFam)?.[1];

  assert.equal(FLINT_ARCH, 'flint');
  assert.equal(FLINT_FAMILY, 'flint');
  assert.equal(FLINT_COMPONENT, 'strata-flint');
  assert.equal(FLINT_TITLE, 'Recursive Flint v1.1');
  assert.equal(FLINT_REPO, 'unsloth/flint-v1.1-GGUF');
  assert.equal(FLINT_REVISION, '3a53d35c54c9cc25c24d535df4d262e10ab04b33');
  assert.equal(FLINT_DEFAULT_BUILD, 'UD-Q4_K_XL');
  assert.deepEqual([...FLINT_CONTEXTS], [4096, 8192, 16384, 32768, 65536]);
  assert.deepEqual(FLINT_SAMPLING, { temperature: 1.0, top_p: 0.95, top_k: 20 });
  assert.equal(pyConst('ARCH'), FLINT_ARCH);
  assert.equal(pyConst('FAMILY'), FLINT_FAMILY);
  assert.equal(pyConst('COMPONENT'), FLINT_COMPONENT);
  assert.equal(pyConst('TITLE'), FLINT_TITLE);
  assert.equal(pyConst('UNSLOTH_REPO'), FLINT_REPO);
  assert.equal(pyConst('UNSLOTH_REVISION'), FLINT_REVISION);
  assert.equal(pyConst('DEFAULT_BUILD'), FLINT_DEFAULT_BUILD);
  assert.ok(pyFam.includes('CONTEXTS = (4096, 8192, 16384, 32768, 65536)'));
  assert.ok(pyFam.includes('KV_FORMATS = ("auto", "fp16")'));
  assert.ok(pyFam.includes('DEFAULT_KV = "auto"'));
  assert.ok(pyFit.includes('"fp32": fam.LAYERS * fam.KV_HEADS * fam.HEAD_DIM * 4 * 2'));
  assert.ok(pyFit.includes('"fp16": fam.LAYERS * fam.KV_HEADS * fam.HEAD_DIM * 2 * 2'));
  assert.ok(pyFam.includes('"windows-x86_64": {"cuda": True, "hip": True, "sycl": True, "metal": False}'));
  assert.ok(pyFam.includes('"linux-x86_64": {"cuda": True, "hip": True, "sycl": True, "metal": False}'));
  assert.ok(pyFam.includes('"macos-arm64": {"cuda": False, "hip": False, "sycl": False, "metal": True}'));

  const order = flintCat.FLINT_ORDER;
  assert.deepEqual([...order], ['UD-IQ1_M', 'UD-IQ2_XXS', 'UD-Q2_K_XL', 'UD-IQ3_XXS', 'UD-Q3_K_XL', 'UD-Q4_K_XL', 'UD-Q5_K_XL', 'UD-Q6_K_XL', 'Q8_0', 'BF16']);
  for (const b of order) assert.ok(pyFam.includes(`"${b}"`), `flint_family.py missing build ${b}`);
  for (const b of order.slice(0, -2)) assert.ok(pyFam.includes(`"${b}",`), `UD_BUILDS order/source missing ${b}`);

  const m = /export const FLINT_ROW_KEYS = \[([\s\S]*?)\] as const;/.exec(tsCat);
  assert.ok(m, 'FLINT_ROW_KEYS found in flint-catalog.ts');
  const keys = [...m[1].matchAll(/'([^']+)'/g)].map(x => x[1]);
  assert.equal(keys.length, 22);
  for (const k of keys) assert.ok(pyFit.includes(`"${k}":`), `flint_fit.py fit_row missing key ${k}`);
});

test('Flint native-strata helpers, run-config validation, model IDs and refusals', () => {
  const cfg = {
    exe: 'component:strata-flint',
    arch: 'flint',
    args: ['--model', '/m/flint-v1.1-UD-Q4_K_XL.gguf', '--ctx', '4096', '--parallel', '1', '--kv', 'auto'],
    drafting: 'off',
    sampling: { temperature: 1.0, top_p: 0.95, top_k: 20 },
    port: 8080,
  };
  assert.equal(isFlint(cfg), true);
  assert.equal(isFlint({ exe: 'C:\\Strata\\strata-flint.exe' }), true);
  assert.equal(isFlint({ arch: 'strata-flint' }), false);
  assert.equal(isFlintFamily('flint'), true);
  assert.equal(isNativeStrata(cfg), true);
  assert.equal(isNativeStrataFamily('flint'), true);
  assert.equal(nativeStrataVisionShard(cfg), null);
  assert.deepEqual(withoutNativeStrataVision(cfg, cfg.args), cfg.args);

  const checked = checkRunConfig(JSON.stringify(cfg));
  assert.equal(checked.ok, true, JSON.stringify(checked.issues));
  assert.equal(checked.issues.filter(i => i.level === 'warning').length, 0, JSON.stringify(checked.issues));

  assert.ok(looksLikeStrataModelId('flint'));
  assert.ok(looksLikeStrataModelId('flint-ud-q4_k_xl'));
  assert.ok(sameModelName('flint-ud-q4_k_xl', 'flint-v1.1-ud-q4_k_xl'));

  assert.equal(speedSwitchApplies('faster_long_prompts', { arch: 'flint', backend: 'cuda' }), false);
  assert.equal(speedSwitchApplies('faster_12gb_nvidia', { arch: 'flint', backend: 'cuda' }), false);

  const refused = engineRefusal(
    { families: [{ family: 'flint', sizes: [{ id: 'flint-ud-q4_k_xl', model: 'UD-Q4_K_XL', offered: false, offered_note: 'No engine for this computer.', flint: { shipped: false } }] }] },
    'flint-ud-q4_k_xl',
    null,
  );
  assert.equal(refused, 'No engine for this computer.');
  assert.equal(flintCat.flintNotOffered({ flint: { shipped: false, backend_words: 'CUDA only.' } }), true);
  assert.equal(flintCat.flintNotOfferedNote({ flint: { shipped: false, backend_words: 'CUDA only.' } }), 'CUDA only.');
  assert.equal(flintCat.flintNotOfferedNote({ flint: { shipped: false, backend_words: null } }), 'Recursive Flint v1.1 has no engine for this computer in this release yet.');
  assert.equal(flintCat.flintPreviewNote({ flint: { shipped: true, preview_words: 'AMD HIP is an untested preview.' } }), 'AMD HIP is an untested preview.');
  assert.equal(flintCat.flintPreviewNote({ flint: { shipped: false, backend_words: 'No engine.', preview_words: 'ignored' } }), null);
  assert.deepEqual(flintCat.withoutUnofferedFlint([{ family: 'flint', sizes: [{ model: 'UD-Q4_K_XL', flint: { shipped: true } }, { model: 'Q8_0', offered: false }, { model: 'BF16', offered: false, installed: true }] }])[0].sizes.map(s => s.model), ['UD-Q4_K_XL', 'BF16']);
  assert.deepEqual(flintCat.orderFlintSizes([{ model: 'UD-Q4_K_XL' }, { model: 'Q8_0' }, { model: 'UD-IQ1_M' }]).map(s => s.model), ['UD-IQ1_M', 'UD-Q4_K_XL', 'Q8_0']);
});

test('Flint fit uses the KV cache figure and streams the weights', () => {
  const ctx = { bytes_per_token: 200704, fixed_gb: 1.0 };
  const row = {
    memory_gb: 17.2, fit_gb: 17.2, context_fit: ctx,
    flint: { mode: 'streamed', feasible: true, weight_gb: 17.2, unified: false, placement: { vram_gb: 1.3, ram_gb: 0, ssd_gb: 17.2 } },
  };
  const f = fit.fitOn(row, { ram_gb: 32, vram_gb: 20 }, true, { context: 4096, kv: 'auto' });
  assert.equal(f.known, true);
  assert.equal(f.vramUseGb, 1.3);
  assert.equal(f.ramUseGb, 0);
  assert.equal(f.spillGb, 17.2);
  assert.equal(fit.versionFit(row, { ram_gb: 32, vram_gb: 20 }, { context: 4096, kv: 'auto' }), 'fits');

  const hybrid = { ...row, flint: { ...row.flint, mode: 'hybrid_kv', feasible: true } };
  assert.equal(fit.versionFit(hybrid, { ram_gb: 32, vram_gb: 20 }, { context: 4096, kv: 'auto' }), 'ssd');
  const tooSmall = { ...row, flint: { ...row.flint, mode: 'hybrid_kv', feasible: false } };
  assert.equal(fit.versionFit(tooSmall, { ram_gb: 32, vram_gb: 20 }, { context: 4096, kv: 'auto' }), 'ssd');

  const spilled = fit.fitOn(row, { ram_gb: 32, vram_gb: 4 }, true, { context: 32768, kv: 'auto' });
  assert.equal(spilled.vramUseGb, 4);
  assert.equal(spilled.ramUseGb, 2.6);
  assert.equal(spilled.spillGb, 17.2);
});

test('no private staging URLs or third-party fork names in Flint App modules', () => {
  const combined = (
    read('app', 'host', 'server', 'flint.mjs') +
    read('app', 'host', 'src', 'lib', 'flint-catalog.ts')
  ).toLowerCase();
  for (const banned of ['ca92cfea', 'tmp-dec-26', 'basalt']) {
    assert.ok(!combined.includes(banned), `${banned} must not appear`);
  }
});


test('Flint UI uses its own KV menu and hides the generic options', () => {
  const models = read('app', 'host', 'src', 'components', 'NativeModels.tsx');
  const settings = read('app', 'host', 'src', 'components', 'NativeSettings.tsx');
  assert.match(models, /const KV_FLINT_CHOICES = \[/);
  assert.match(models, /isFlintSelected \? <div className="native-field-grid" data-single><label className="input-field"><span>\{tr\("Context memory"\)/);
  assert.match(models, /value=\{flintKv\} options=\{KV_FLINT_CHOICES/);
  assert.match(models, /\.\.\.\(isFlintSelected \? \{ kv: flintKv \} : \{\}\)/);
  assert.match(settings, /const FLINT_HIDDEN_FIELDS = new Set\(\[\.\.\.DSV41_HIDDEN_FIELDS, 'parallel'\]\)/);
  assert.match(settings, /!isFlint \|\| !FLINT_HIDDEN_FIELDS\.has\(f\.id\)/);
});
