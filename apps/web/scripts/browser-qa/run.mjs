// Local QA only: fresh Chrome profile, loopback server, no remote requests or model upload.
import { chromium } from 'playwright-core';
import { createServer, transformWithEsbuild } from 'vite';
import { runIntegrationChecks } from './integration-checks.mjs';
import { cpus, platform, arch } from 'node:os';
import { readFileSync, mkdirSync, writeFileSync, existsSync } from 'node:fs';
import { resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { spawnSync } from 'node:child_process';
import assert from 'node:assert/strict';

const here = dirname(fileURLToPath(import.meta.url));
const web = resolve(here, '../..'), root = resolve(web, '../..');
const real = process.argv.includes('--real');
const venv = resolve(root, process.platform === 'win32' ? '.venv/Scripts/python.exe' : '.venv/bin/python');
const python = process.env.PYTHON ?? (existsSync(venv) ? venv : 'python3');
for (const args of [[], ...(real ? [['--real']] : [])]) {
  const generated = spawnSync(python, [resolve(here, '../deform-parity/make_fixture.py'), ...args], { cwd: root, stdio: 'inherit' });
  if (generated.status !== 0) process.exit(generated.status ?? 1);
}
const fixtures = JSON.parse(readFileSync(resolve(here, '../deform-parity/fixture.json')));
const near = fixtures.geometries.find((g) => g.name === 'SYNTHETIC_near_centerline_float32');
const rotation = fixtures.geometries.find((g) => g.name === 'SYNTHETIC_rotation_anchor_float32');
const bCode = spawnSync('git', ['show', 'd9076a819b309fc0b9111a80c8b7300c3973d426:apps/web/src/three/deform.ts'], { cwd: root, encoding: 'utf8' });
if (bCode.status !== 0) throw new Error('Cannot read exact B benchmark reference');
const bJs = (await transformWithEsbuild(bCode.stdout, 'b-engine.ts', { loader: 'ts', target: 'es2022' })).code;
const server = await createServer({ root: web, define: { 'import.meta.env.VITE_API_MODE': JSON.stringify('api'), 'import.meta.env.VITE_API_BASE': JSON.stringify('') }, server: { host: '127.0.0.1', port: 0 }, logLevel: 'error' });
let browser;
const report = { synthetic: true, browser: null, exports: [], rejections: null, ui: {}, hook: {}, real: null, reconstruction_requests: 0 };
try {
  await server.listen();
  const base = server.resolvedUrls.local[0];
  browser = await chromium.launch({ channel: process.env.CHROME_CHANNEL ?? 'chrome', headless: true });
  report.browser = browser.version();
  const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
  page.setDefaultTimeout(15000);
  const pageErrors = [];
  page.on('pageerror', (e) => pageErrors.push(e.message));
  await page.route('**/*', async (route) => {
    const url = new URL(route.request().url());
    if (url.pathname.includes('/reconstruct') && !report.integration) report.reconstruction_requests++;
    if (url.pathname === '/qa-data/b-engine.js') return route.fulfill({ body: bJs, contentType: 'application/javascript' });
    if (url.origin !== new URL(base).origin) return route.abort();
    if (/^\/qa-data\/model[AB]\.glb$/.test(url.pathname)) {
      if (url.pathname.endsWith('modelB.glb')) await new Promise((done) => setTimeout(done, 350));
      return route.fulfill({ body: Buffer.from(await page.evaluate(() => window.qa.syntheticAsset().bytes)), contentType: 'model/gltf-binary' });
    }
    const match = url.pathname.match(/^\/qa-data\/hook([AB])\/(regions.json|masks.npz)$/);
    if (match) {
      const g = match[1] === 'A' ? near : rotation;
      if (match[1] === 'B') await new Promise((done) => setTimeout(done, 350));
      if (match[2] === 'masks.npz') return route.fulfill({ body: Buffer.from(g.nose_regions_npz_b64, 'base64'), contentType: 'application/octet-stream' });
      return route.fulfill({ json: { coordinate_system: 'RH_Y_UP_Z_FORWARD', vertex_order_hash: g.vertex_order_hash, topology_id: g.topology_id, pivot: g.pivot, centerline_x: g.centerline_x, width_pairs: g.width_pairs } });
    }
    if (real && url.pathname === '/qa-data/real-fixture.json') return route.fulfill({ body: readFileSync(resolve(root, 'outputs/frontend-parity-real-qa/fixture.json')), contentType: 'application/json' });
    if (real && url.pathname === '/qa-data/real-original.glb') return route.fulfill({ body: readFileSync(resolve(root, 'outputs/manual-qa/original.glb')), contentType: 'model/gltf-binary' });
    return route.continue();
  });
  await page.goto(base + 'scripts/browser-qa/index.html');
  await page.waitForFunction(() => window.qa?.inspect().params);
  for (const c of near.cases.filter((c) => c.name.startsWith('width_') && c.expected)) {
    report.exports.push(await page.evaluate((name) => window.qa.exportCase(name), c.name));
  }
  for (const c of rotation.cases.filter((c) => c.expected)) report.exports.push(await page.evaluate((name) => window.qa.exportCase(name, true), c.name));
  report.rejections = await page.evaluate(() => window.qa.rejectExports());
  assert(Object.values(report.rejections).every(Boolean), JSON.stringify(report.rejections));
  const mm = ['dorsal_hump_mm', 'tip_projection_mm', 'tip_width_mm', 'alar_width_mm', 'bridge_width_mm'];
  for (const key of mm) assert(await page.locator('#tool-' + key).isDisabled(), key + ' must be disabled');
  assert(await page.locator('#tool-tip_rotation_deg').isEnabled());
  await page.locator('#programmatic-blocked-mm').click();
  assert.equal((await page.evaluate(() => window.qa.inspect())).params.tip_width_mm, 0);
  report.ui.null_scale = true;
  await page.locator('#calibrated').click();
  for (const key of mm) assert(await page.locator('#tool-' + key).isEnabled());
  await page.locator('#tool-tip_width_mm').press('Home');
  await page.waitForFunction(() => window.qa.inspect().report?.attenuated);
  assert(await page.getByTestId('attenuation-report').isVisible());
  assert((await page.getByTestId('attenuation-report').innerText()).includes('gerçekleşmiş mm ölçüsü değildir'));
  await page.getByRole('button', { name: 'Geri Al (Undo)', exact: true }).click();
  await page.waitForFunction(() => window.qa.inspect().params.tip_width_mm === 0);
  report.ui.undo = true;
  await page.locator('#tool-tip_width_mm').press('Home');
  await page.getByRole('button', { name: 'Sıfırla (Reset)', exact: true }).click();
  await page.waitForFunction(() => Object.values(window.qa.inspect().params).every((v) => v === 0));
  report.ui.reset = true;
  await page.locator('#tool-tip_width_mm').press('Home');
  await page.locator('#uncalibrated').click();
  await page.waitForFunction(() => window.qa.inspect().coefficient === null);
  const switched = await page.evaluate(() => window.qa.inspect());
  assert(Object.values(switched.params).every((v) => v === 0)); assert.equal(switched.canUndo, false);
  for (const key of mm) assert(await page.locator('#tool-' + key).isDisabled());
  report.ui.model_switch_clears_history_and_mm = true;
  await page.locator('#tool-tip_rotation_deg').press('ArrowRight');
  await page.waitForFunction(() => window.qa.inspect().params.tip_rotation_deg !== 0);
  assert.equal((await page.evaluate(() => window.qa.inspect())).error, null);
  report.ui.rotation_available = true; report.ui.attenuation_explained = true;
  await page.evaluate(() => window.qa.hook('A'));
  await page.getByTestId('hook-state').filter({ hasText: 'A:ready' }).waitFor();
  await page.evaluate(() => window.qa.hook('B'));
  await page.getByTestId('hook-state').filter({ hasText: 'B:pending' }).waitFor();
  const pending = await page.evaluate(() => window.qa.hookInspect());
  assert.equal(pending.available, false); assert(pending.rotationBlock);
  await page.getByTestId('hook-state').filter({ hasText: 'B:ready' }).waitFor();
  const ready = await page.evaluate(() => window.qa.hookInspect());
  assert.equal(ready.error, null); assert.equal(ready.rotationBlock, null);
  report.hook = { stale_masks_blocked: true, new_pivot_used: true };
  await page.evaluate(() => window.qa.modelProbe('A'));
  await page.getByTestId('model-state').filter({ hasText: 'A:ready' }).waitFor();
  await page.evaluate(() => window.qa.modelProbe('B'));
  await page.getByTestId('model-state').filter({ hasText: 'B:loading' }).waitFor();
  assert.equal((await page.evaluate(() => window.qa.modelInspect())).status, 'loading');
  await page.getByTestId('model-state').filter({ hasText: 'B:ready' }).waitFor();
  report.hook.stale_model_source_blocked = true;
  if (real) {
    report.real = await page.evaluate(() => window.qa.runReal());
    assert.equal(report.real.accepted, 3); assert.equal(report.real.exported, 3);
    assert.equal(report.real.expected_scale_errors, 36); assert(report.real.maximum_position_error <= 1e-6);
  }
  assert.equal(report.reconstruction_requests, 0);
  assert.deepEqual(pageErrors, []);
  const asset = await page.evaluate(() => window.qa.syntheticAsset());
  report.benchmark = { hardware: cpus()[0]?.model, platform: platform(), arch: arch(), chrome: report.browser, ...(await page.evaluate(() => window.qa.benchmark())) };
  report.integration = {};
  report.integration = await runIntegrationChecks(page, base, asset, near);
  assert.deepEqual(pageErrors, []);
  const output = resolve(root, 'outputs/frontend-parity-browser-qa'); mkdirSync(output, { recursive: true });
  writeFileSync(resolve(output, 'report.json'), JSON.stringify(report, null, 2));
  console.log(JSON.stringify({ exports: report.exports.length, rejections: report.rejections, ui: report.ui, hook: report.hook, real: report.real, browser: report.browser, integration: report.integration, benchmark: report.benchmark, reconstruction_requests: report.reconstruction_requests }, null, 2));
} finally {
  await browser?.close(); await server.close();
}
