// Real private GLB through the product parser/viewer/exporter. No simulated API readiness.
import assert from 'node:assert/strict';
import { readFile, writeFile, mkdir, realpath, access } from 'node:fs/promises';
import { dirname, join, resolve, parse } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createHash } from 'node:crypto';
import { execFileSync } from 'node:child_process';
import { createServer } from 'vite';
import { chromium } from 'playwright-core';

const [input, destination, referenceKind] = process.argv.slice(2);
assert(input && destination && ['london_2d_fit_unverified', 'official_template_unverified'].includes(referenceKind),
  'Usage: node check-glb.mjs /private/model.glb /private/new-output london_2d_fit_unverified|official_template_unverified');
const web = resolve(dirname(fileURLToPath(import.meta.url)), '../..');
const root = resolve(web, '../..');
// Resolve the nearest existing ancestor before creating anything: reject symlinked Git destinations.
let cursor = resolve(destination);
while (true) {
  try { cursor = await realpath(cursor); break; } catch (e) {
    if (e.code !== 'ENOENT') throw e;
    assert(cursor !== parse(cursor).root); cursor = dirname(cursor);
  }
}
for (let p = cursor; ; p = dirname(p)) {
  try { await access(join(p, '.git')); throw new Error('QA output must remain outside Git'); }
  catch (e) { if (e.code !== 'ENOENT') throw e; }
  if (p === dirname(p)) break;
}
await mkdir(destination); // immutable run directory: never overwrite a previous report
const out = await realpath(destination);
const bytes = await readFile(input);
const digest = createHash('sha256').update(bytes).digest('hex');
const server = await createServer({ root: web, server: { host: '127.0.0.1', port: 0, strictPort: false }, logLevel: 'error' });
let browser;
const errors = [], remote = [], apiRequests = [];
try {
  await server.listen();
  const base = server.resolvedUrls.local[0];
  browser = await chromium.launch({ channel: process.env.CHROME_CHANNEL ?? 'chrome', headless: true });
  const page = await browser.newPage({ viewport: { width: 1200, height: 1000 } });
  page.on('pageerror', error => errors.push(error.message));
  await page.route('**/*', route => {
    const url = new URL(route.request().url());
    if (url.origin !== new URL(base).origin) { remote.push(url.origin); return route.abort(); }
    if (url.pathname === '/private-qa/asset.glb') return route.fulfill({ body: bytes, contentType: 'model/gltf-binary' });
    if (url.pathname.startsWith('/api/')) { apiRequests.push(url.pathname); return route.abort(); }
    return route.continue();
  });
  await page.goto(base + 'scripts/flame-qa/glb-review.html');
  await page.waitForFunction(() => window.flameReview && document.querySelector('canvas'));
  const info = await page.evaluate(() => window.flameReview.inspect());
  assert.equal(info.sha256, digest);
  assert.equal(info.vertices, info.uv_count);
  assert.equal(info.vertices, info.normal_count);
  assert(info.texture && info.texture.width > 0 && info.texture.height > 0);
  for (const shading of ['texture', 'clay']) {
    await page.selectOption('[aria-label="Shading"]', shading);
    for (const view of ['front', 'right45', 'left45', 'rightProfile', 'leftProfile', 'bottom']) {
      await page.getByRole('button', { name: view, exact: true }).click();
      await page.waitForTimeout(500); // product camera transition is 300 ms
      await page.locator('#root').screenshot({ path: join(out, `${shading}_${view}.png`) });
    }
  }
  await page.evaluate(() => { window.flameReview.camera('front'); window.flameReview.shading('clay'); });
  await page.waitForTimeout(500);
  const untouched = await page.locator('#viewer').screenshot();
  await page.evaluate(() => window.flameReview.zeroBuffer(true));
  await page.waitForTimeout(100);
  const zeroEdit = await page.locator('#viewer').screenshot();
  assert.deepEqual(zeroEdit, untouched, 'Zero edit changed viewer pixels');
  await page.evaluate(() => window.flameReview.zeroBuffer(false));
  await page.waitForTimeout(100);
  assert.deepEqual(await page.locator('#viewer').screenshot(), untouched, 'Reset changed viewer pixels');
  for (const layout of ['split', 'curtain']) {
    await page.selectOption('[aria-label="Comparison"]', layout);
    await page.waitForTimeout(100);
    await page.locator('#root').screenshot({ path: join(out, `baseline_${layout}.png`) });
  }
  const exported = await page.evaluate(() => window.flameReview.exportBaseline());
  const exportedBytes = Buffer.from(exported.bytes);
  assert.equal(createHash('sha256').update(exportedBytes).digest('hex'), exported.sha256);
  await writeFile(join(out, 'baseline_browser_roundtrip_UNVERIFIED.glb'), exportedBytes);
  assert.deepEqual(errors, []);
  assert.deepEqual(remote, []);
  assert.deepEqual(apiRequests, []);
  assert.equal(createHash('sha256').update(bytes).digest('hex'), digest);
  const code = { commit: execFileSync('git', ['rev-parse', 'HEAD'], { cwd: root, encoding: 'utf8' }).trim(),
    working_tree_dirty: !!execFileSync('git', ['status', '--porcelain'], { cwd: root, encoding: 'utf8' }).trim(),
    harness_sha256: createHash('sha256').update(await readFile(fileURLToPath(import.meta.url))).update(await readFile(join(dirname(fileURLToPath(import.meta.url)), 'glb-review.tsx'))).digest('hex') };
  const report = { reference_kind: referenceKind, ...info, code, browser: browser.version(), source_bytes_unchanged: true,
    zero_edit_viewer_pixels_identical: true, reset_viewer_pixels_identical: true, unchanged_normals_preserved: exported.unchanged_normals_preserved, baseline_export_sha256: exported.sha256, screenshot_count: 14, errors, remote_requests: remote, api_requests: apiRequests,
    limits: ['No anatomical approval', 'No calibrated edits', 'Comparison uses unchanged baseline', 'No likeness acceptance or upload-to-editable timing'] };
  await writeFile(join(out, 'report.json'), JSON.stringify(report, null, 2));
  await writeFile(join(out, 'index.html'), '<meta charset="utf-8"><h1>UNVERIFIED private FLAME browser QA</h1><p>No anatomy, likeness or scale approval. Comparison uses unchanged baseline.</p>' +
    ['texture', 'clay'].map(s => '<h2>' + s + '</h2>' + ['front', 'right45', 'left45', 'rightProfile', 'leftProfile', 'bottom'].map(v => `<a href="${s}_${v}.png"><img width="32%" src="${s}_${v}.png"></a>`).join('')).join('') +
    '<h2>Unchanged-baseline comparison only</h2>' + ['split', 'curtain'].map(v => `<a href="baseline_${v}.png"><img width="49%" src="baseline_${v}.png"></a>`).join(''));
  console.log(JSON.stringify(report, null, 2));
} finally {
  if (browser) await browser.close();
  await server.close();
}
