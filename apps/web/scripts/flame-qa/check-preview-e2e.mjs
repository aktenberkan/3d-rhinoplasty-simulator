// Real-photo local FLAME experimental preview E2E verification through the product UI.
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { createServer as createNetServer } from 'node:net';
import { existsSync } from 'node:fs';
import { access, mkdir, readdir, readFile, realpath, writeFile } from 'node:fs/promises';
import { homedir } from 'node:os';
import { dirname, join, parse, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createServer as createViteServer } from 'vite';
import { chromium } from 'playwright-core';

function parseArgs(argv) {
  const out = {};
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (!arg.startsWith('--')) continue;
    const key = arg.slice(2);
    const val = argv[i + 1];
    assert(val && !val.startsWith('--'), `Missing value for --${key}`);
    out[key] = val;
    i++;
  }
  assert(
    out.front && out.right45 && out.left45 && out.output,
    'Usage: node check-preview-e2e.mjs --front <path> --right45 <path> --left45 <path> [--right-profile <path>] [--left-profile <path>] --output <private-dir>',
  );
  return out;
}

async function assertOutsideGit(destination) {
  let cursor = resolve(destination);
  for (;;) {
    try {
      cursor = await realpath(cursor);
      break;
    } catch (e) {
      if (e.code !== 'ENOENT') throw e;
      assert(cursor !== parse(cursor).root);
      cursor = dirname(cursor);
    }
  }
  for (let p = cursor; ; p = dirname(p)) {
    try {
      await access(join(p, '.git'));
      throw new Error('QA output must remain outside Git');
    } catch (e) {
      if (e.code !== 'ENOENT') throw e;
    }
    if (p === dirname(p)) break;
  }
}

function getFreePort() {
  return new Promise((resolvePort, reject) => {
    const srv = createNetServer();
    srv.unref();
    srv.on('error', reject);
    srv.listen(0, '127.0.0.1', () => {
      const addr = srv.address();
      srv.close(() => resolvePort(addr.port));
    });
  });
}

async function waitForHealth(url) {
  for (let i = 0; i < 60; i++) {
    try {
      const res = await fetch(url);
      if (res.ok) return await res.json();
    } catch {
      // keep polling until uvicorn binds
    }
    await new Promise((r) => setTimeout(r, 200));
  }
  throw new Error(`Preview API did not respond at ${url}`);
}

const args = parseArgs(process.argv.slice(2));
const web = resolve(dirname(fileURLToPath(import.meta.url)), '../..');
const root = resolve(web, '../..');

await assertOutsideGit(args.output);
await mkdir(args.output);
const out = await realpath(args.output);
const runtimeRoot = join(out, 'runtime', 'inputs');
const outputsRoot = join(out, 'runtime', 'outputs');
await mkdir(runtimeRoot, { recursive: true, mode: 0o700 });
await mkdir(outputsRoot, { recursive: true, mode: 0o700 });

const python = process.env.FLAME_PYTHON ?? '/tmp/rhino-flame-native/bin/python';
const modelPath = process.env.FLAME_MODEL_PATH ?? join(homedir(), 'Models/FLAME2023/flame2023_Open.pkl');
const taskPath = process.env.FACE_LANDMARKER_PATH ?? '/tmp/face_landmarker.task';
const denseMapping = '/tmp/flame2023-private/nose-review/mapping.preview_dense.unverified.v1.json';
const mappingPath =
  process.env.FLAME_PREVIEW_LANDMARK_MAPPING ??
  (existsSync(denseMapping) ? denseMapping : '/tmp/flame2023-private/nose-review/mapping.unverified.v1.json');
const segmenterPath =
  process.env.FLAME_PREVIEW_SEGMENTER_MODEL ?? '/tmp/flame2023-private/models/selfie_multiclass_256x256.tflite';
const textureMode =
  process.env.FLAME_PREVIEW_TEXTURE_MODE ?? (existsSync(segmenterPath) ? 'hybrid_fullhead' : 'face_only');

const apiPort = await getFreePort();
const webPort = await getFreePort();
const apiOrigin = `http://127.0.0.1:${apiPort}`;
const webOrigin = `http://127.0.0.1:${webPort}`;

const apiLogs = [];
const apiProc = spawn(
  python,
  ['-m', 'uvicorn', 'services.api.compose_flame_preview:app', '--host', '127.0.0.1', '--port', String(apiPort), '--workers', '1'],
  {
    cwd: root,
    env: {
      ...process.env,
      FLAME_ENABLE_LOCAL_UNVERIFIED_PREVIEW: '1',
      FLAME_MODEL_PATH: modelPath,
      FACE_LANDMARKER_PATH: taskPath,
      FLAME_PREVIEW_LANDMARK_MAPPING: mappingPath,
      FLAME_PREVIEW_TEXTURE_MODE: textureMode,
      FLAME_PREVIEW_SEGMENTER_MODEL: segmenterPath,
      FLAME_PREVIEW_CAMERA_MODEL: process.env.FLAME_PREVIEW_CAMERA_MODEL ?? 'weak_perspective',
      FLAME_DEVICE: process.env.FLAME_DEVICE ?? 'cpu',
      NOSE_PREVIEW_RUNTIME_ROOT: runtimeRoot,
      NOSE_PREVIEW_OUTPUTS_ROOT: outputsRoot,
      NOSE_PREVIEW_ALLOWED_ORIGINS: webOrigin,
    },
    stdio: ['ignore', 'pipe', 'pipe'],
  },
);
apiProc.stdout.on('data', (d) => apiLogs.push(d.toString()));
apiProc.stderr.on('data', (d) => apiLogs.push(d.toString()));

let viteServer;
let browser;
const pageErrors = [];
const consoleErrors = [];
const remoteRequests = [];
const glbDownloads = [];
const browserLifecycle = [];
const deformationChecks = [];
const exportChecks = [];

function glbArrays(bytes) {
  const jsonLength = bytes.readUInt32LE(12);
  const tree = JSON.parse(bytes.subarray(20, 20 + jsonLength).toString('utf8'));
  const binary = 28 + jsonLength;
  const primitive = tree.meshes[0].primitives[0];
  const read = (id) => {
    const a = tree.accessors[id], view = tree.bufferViews[a.bufferView];
    const width = { SCALAR: 1, VEC2: 2, VEC3: 3 }[a.type];
    const count = a.count * width;
    const offset = binary + (view.byteOffset ?? 0) + (a.byteOffset ?? 0);
    const stride = view.byteStride ?? width * ({ 5126: 4, 5125: 4, 5123: 2 }[a.componentType]);
    return Array.from({ length: count }, (_, i) => {
      const p = offset + Math.floor(i / width) * stride + (i % width) * (a.componentType === 5123 ? 2 : 4);
      return a.componentType === 5126 ? bytes.readFloatLE(p) : a.componentType === 5123 ? bytes.readUInt16LE(p) : bytes.readUInt32LE(p);
    });
  };
  const positions = read(primitive.attributes.POSITION), indices = read(primitive.indices);
  const image = tree.images[0];
  assert(!image.uri, 'texture must be embedded');
  const bv = tree.bufferViews[image.bufferView];
  const imageOffset = binary + (bv.byteOffset ?? 0);
  return { tree, positions, indices, dimensions: [bytes.readUInt32BE(imageOffset + 16), bytes.readUInt32BE(imageOffset + 20)] };
}

function checkEditedMesh(before, after) {
  assert.deepEqual(after.indices, before.indices);
  assert.equal(after.positions.length, before.positions.length);
  const normal = (p, a, b, c) => {
    const u = [0, 1, 2].map(k => p[3 * b + k] - p[3 * a + k]);
    const v = [0, 1, 2].map(k => p[3 * c + k] - p[3 * a + k]);
    return [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
  };
  let changed = 0;
  const seams = new Map();
  for (let i = 0; i < before.positions.length; i += 3) {
    const a = before.positions.slice(i, i + 3), b = after.positions.slice(i, i + 3);
    assert(b.every(Number.isFinite));
    if (a.some((v, k) => v !== b[k])) changed++;
    const key = a.join(',');
    if (seams.has(key)) assert.deepEqual(b, seams.get(key), 'UV seams must move together');
    else seams.set(key, b);
  }
  for (let i = 0; i < before.indices.length; i += 3) {
    const tri = before.indices.slice(i, i + 3);
    const p = normal(before.positions, ...tri), q = normal(after.positions, ...tri);
    assert(p.reduce((s, v, k) => s + v * q[k], 0) > 0, 'no flipped/collapsed triangle');
  }
  assert(changed > 0 && changed < before.positions.length / 9, 'edit must be real and localized');
  return changed;
}

try {
  const health = await waitForHealth(`${apiOrigin}/health`);
  assert.equal(health.experimental_preview, true);
  assert.equal(health.production_allowed, false);
  assert.equal(health.review_status, 'unverified');

  viteServer = await createViteServer({
    root: web,
    define: {
      'import.meta.env.VITE_API_MODE': JSON.stringify('api'),
      'import.meta.env.VITE_API_BASE': JSON.stringify(apiOrigin),
      'import.meta.env.VITE_FLAME_PREVIEW': JSON.stringify('1'),
    },
    server: { host: '127.0.0.1', port: webPort, strictPort: true },
    logLevel: 'error',
  });
  await viteServer.listen();

  browser = await chromium.launch({
    channel: process.env.CHROME_CHANNEL ?? 'chrome',
    headless: process.env.FLAME_QA_HEADED !== '1',
    args: ['--disable-features=CDPScreenshotNewSurface',
      ...(process.env.FLAME_QA_SOFTWARE_GL === '1' ? ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'] : [])],
    dumpio: process.env.FLAME_QA_BROWSER_LOG === '1',
  });
  browser.on('disconnected', () => browserLifecycle.push({ event: 'browser_disconnected', at: Date.now() }));
  const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
  page.on('crash', () => browserLifecycle.push({ event: 'page_crash', at: Date.now() }));
  page.on('close', () => browserLifecycle.push({ event: 'page_closed', at: Date.now() }));
  page.setDefaultTimeout(30000);
  page.on('pageerror', (err) => pageErrors.push(err.message));
  page.on('console', (msg) => {
    if (msg.type() === 'error') consoleErrors.push(msg.text());
  });
  page.on('response', (response) => {
    if (new URL(response.url()).pathname.endsWith('.glb')) {
      glbDownloads.push(response.body().then((bytes) => createHash('sha256').update(bytes).digest('hex')));
    }
  });
  await page.route('**/*', (route) => {
    const origin = new URL(route.request().url()).origin;
    if (origin !== webOrigin && origin !== apiOrigin) {
      remoteRequests.push(origin);
      return route.abort();
    }
    return route.continue();
  });

  await page.goto(webOrigin);
  await page.getByTestId('experimental-preview-banner').waitFor();
  await page.getByText('FLAME Deneysel Önizleme • Onaysız Eşleme (Yerel)', { exact: true }).waitFor();

  assert(!(await page.locator('body').textContent()).includes('+5 Bonus Puan'), 'preview must not advertise unused video');
  assert(!(await page.locator('input[type=file]').getAttribute('accept')).includes('video'), 'preview picker must accept photos only');

  const pickIntoRequiredRow = async (index, filePath) => {
    const chooser = page.waitForEvent('filechooser');
    await page.locator('.att-row.slot').nth(index).getByRole('button', { name: 'Seç', exact: true }).click();
    await (await chooser).setFiles(resolve(filePath));
  };
  if (args['negative-duplicate']) {
    await pickIntoRequiredRow(0, args.front);
    await pickIntoRequiredRow(1, args.front);
    await pickIntoRequiredRow(2, args.front);
    await page.locator('.counter-badge.ready').waitFor();
    await page.locator('input[type=checkbox]').check();
    await page.getByRole('button', { name: '3D Kafa Modelini Oluştur', exact: true }).click();
    const rejection = page.getByTestId('rejected-view-evidence');
    await rejection.waitFor({ timeout: 30000 });
    assert((await rejection.textContent()).includes('Reddedildi'));
    assert((await rejection.textContent()).includes('Yüklenmedi'));
    assert((await rejection.textContent()).includes('Henüz değerlendirilmedi'));
    await page.screenshot({ path: join(out, 'rejected_view_evidence.png') });
    await page.reload();
    await page.getByTestId('experimental-preview-banner').waitFor();
  }
  await pickIntoRequiredRow(0, args.front);
  await pickIntoRequiredRow(1, args.right45);
  await pickIntoRequiredRow(2, args.left45);

  if (args['right-profile']) {
    const chooser = page.waitForEvent('filechooser');
    await page.getByRole('button', { name: /Sağ \+70–80°/ }).click();
    await (await chooser).setFiles(resolve(args['right-profile']));
  }
  if (args['left-profile']) {
    const chooser = page.waitForEvent('filechooser');
    await page.getByRole('button', { name: /Sol -70–80°/ }).click();
    await (await chooser).setFiles(resolve(args['left-profile']));
  }

  await page.locator('.counter-badge.ready').waitFor();
  await page.locator('input[type=checkbox]').check();

  const startedAt = performance.now();
  await page.getByRole('button', { name: '3D Kafa Modelini Oluştur', exact: true }).click();
  await page.getByTestId('experimental-result-note').waitFor({ timeout: 180000 });
  const uploadToReadyMs = Math.round(performance.now() - startedAt);
  await page.screenshot({ path: join(out, 'upload_ready.png') });

  await page.getByRole('button', { name: '3D Burun Stüdyosuna Geç', exact: true }).click();
  await page.locator('canvas').waitFor();
  await page.getByTestId('studio-experimental-badge').waitFor();
  await page.getByTestId('experimental-metadata-card').waitFor();
  await page.waitForFunction(() => {
    const card = document.querySelector('[data-testid="experimental-metadata-card"]');
    return card && card.textContent && card.textContent.includes('mm_to_world=null') && !card.textContent.includes('Yükleniyor');
  });
  const cardText = await page.getByTestId('experimental-metadata-card').textContent();
  assert(cardText && cardText.includes('Gözlenen doku'), 'metadata card must display observed texture');
  assert(cardText && cardText.includes('Yüz kontur uyumu'), 'metadata card must display contour refinement status');
  assert(cardText && cardText.includes('2048×2048'), 'metadata card must report 2048x2048 atlas dimensions');
  const uploadToViewerMs = Math.round(performance.now() - startedAt);

  const evidenceDetails = page.getByTestId('view-evidence-details');
  await evidenceDetails.locator('summary').click();
  await page.screenshot({ path: join(out, 'view_evidence.png') });
  await evidenceDetails.locator('summary').click();
  const evidenceText = await evidenceDetails.textContent();

  await page.getByTestId('texture-provenance-legend').waitFor();
  assert.deepEqual(await page.locator('.provenance-legend .prov-dot').evaluateAll(nodes =>
    nodes.map(node => getComputedStyle(node).backgroundColor)),
  ['rgb(34, 197, 94)', 'rgb(56, 189, 248)', 'rgb(249, 115, 22)', 'rgb(168, 85, 247)']);
  // Wait for normalized experimental nasal landmarks to bind and unlock the 6 core controls.
  await page.locator('#tool-dorsal_hump_mm').waitFor();
  await page.waitForFunction(() => {
    const el = document.querySelector('#tool-dorsal_hump_mm');
    return el && !el.disabled;
  });
  for (const key of ['dorsal_hump_mm', 'tip_projection_mm', 'tip_rotation_deg', 'tip_width_mm', 'alar_width_mm', 'bridge_width_mm']) {
    assert(await page.locator('#tool-' + key).isEnabled(), `${key} must be enabled in normalized experimental preview`);
  }
  await page.getByRole('button', { name: '6 Ek Araç (Bonus)', exact: true }).click();
  for (const bKey of ['radix_height_mm', 'nose_length_mm', 'columella_show_mm', 'nostril_flare_mm', 'deviation_fix_pct', 'supratip_break_mm']) {
    assert(await page.locator('#tool-' + bKey).isDisabled(), `${bKey} must remain disabled in experimental preview`);
  }
  await page.getByRole('button', { name: '6 Temel Araç (Zorunlu)', exact: true }).click();

  const cameraButtons = [
    ['front', 'Ön (0°)'],
    ['right45', 'Sağ +45°'],
    ['rightProfile', 'Sağ Profil +90°'],
    ['left45', 'Sol -45°'],
    ['leftProfile', 'Sol Profil -90°'],
    ['bottom', 'Alt'],
  ];
  for (const [shadingKey, shadingLabel] of [['texture', 'Doku'], ['clay', 'Kil']]) {
    await page.locator('.hud-seg').getByRole('button', { name: shadingLabel, exact: true }).click();
    for (const [camKey, camLabel] of cameraButtons) {
      await page.locator('.camera-group').getByRole('button', { name: camLabel, exact: true }).click();
      await page.waitForTimeout(350);
      await page.screenshot({ path: join(out, `${shadingKey}_${camKey}.png`) });
    }
  }
  const completedCards = [];
  if (await page.getByTestId('texture-mode-toggle').count()) {
    assert(cardText && cardText.includes('Sentetik tamamlanan alan'), 'metadata card must report synthetic coverage');
    await page.locator('.hud-seg').getByRole('button', { name: 'Doku', exact: true }).click();
    await page.getByTestId('texture-mode-completed').click();
    await page.getByText(/Sentetik tamamlanan alanlar görsel yaklaşımdır/).waitFor();
    await page.waitForTimeout(450);
    for (const [camKey, camLabel] of cameraButtons.filter(([k]) => k !== 'bottom')) {
      await page.locator('.camera-group').getByRole('button', { name: camLabel, exact: true }).click();
      await page.waitForTimeout(350);
      const fname = `completed_${camKey}.png`;
      await page.screenshot({ path: join(out, fname) });
      completedCards.push(fname);
    }
  }

  // Test interactive normalized nose simulation, Undo, Reset, and Compare sync.
  const setSlider = async (id, val) => {
    const loc = page.locator('#' + id);
    await loc.dispatchEvent('pointerdown');
    await loc.fill(String(val));
  };
  const exportsDir = join(out, 'exports');
  await mkdir(exportsDir);
  const jobForTools = join(outputsRoot, (await readdir(outputsRoot))[0]);
  const immutableBaseline = glbArrays(await readFile(join(jobForTools, 'flame_experimental_UNVERIFIED.glb')));
  const saveDownload = async (locator, name) => {
    const event = page.waitForEvent('download');
    await locator.click();
    const download = await event;
    const path = join(exportsDir, name);
    await download.saveAs(path);
    return path;
  };
  // Export every individual tool through the actual UI; a changing number alone
  // cannot satisfy this gate. Reopened arrays must change and preserve UV seams.
  for (const key of ['dorsal_hump_mm', 'tip_projection_mm', 'tip_rotation_deg', 'tip_width_mm', 'alar_width_mm', 'bridge_width_mm']) {
    assert.equal(await page.locator('#tool-' + key).inputValue(), '0', 'all tools must start at zero');
  }
  for (const [key, value] of [['dorsal_hump_mm', 1.2], ['tip_projection_mm', 1.2], ['tip_rotation_deg', 4],
    ['tip_width_mm', 1], ['alar_width_mm', 1], ['bridge_width_mm', 1]]) {
    await setSlider('tool-' + key, value);
    await page.getByRole('button', { name: 'Dışa Aktar', exact: true }).click();
    const path = await saveDownload(page.locator('.export-modal .export-row').nth(1).getByRole('button', { name: 'GLB', exact: true }), `${key}.glb`);
    const reopened = glbArrays(await readFile(path));
    assert.deepEqual(reopened.dimensions, [2048, 2048]);
    deformationChecks.push({ key, value, changed_vertices: checkEditedMesh(immutableBaseline, reopened), path });
    await page.getByRole('button', { name: 'Kapat', exact: true }).click();
    if (key === 'dorsal_hump_mm') {
      await page.locator('.slider-reset').click();
      assert.equal(await page.locator('#tool-' + key).inputValue(), '0');
      await page.getByRole('button', { name: /Geri Al \(Undo\)/ }).click();
      assert.equal(await page.locator('#tool-' + key).inputValue(), String(value));
    }
    await page.getByRole('button', { name: /Sıfırla \(Reset\)/ }).click();
  }
  await page.getByRole('button', { name: 'Dışa Aktar', exact: true }).click();
  const zeroPath = await saveDownload(page.locator('.export-modal .export-row').nth(1).getByRole('button', { name: 'GLB', exact: true }), 'zero_reset.glb');
  assert.deepEqual(glbArrays(await readFile(zeroPath)).positions, immutableBaseline.positions, 'zero/reset must restore the exact photographed nose baseline');
  await page.getByRole('button', { name: 'Kapat', exact: true }).click();
  await setSlider('tool-dorsal_hump_mm', -2.0);
  await setSlider('tool-tip_projection_mm', 1.8);
  await setSlider('tool-tip_rotation_deg', 5);
  assert.equal((await page.getByTestId('active-mod-count').textContent())?.trim(), '3 Değişiklik');
  await page.locator('.camera-group').getByRole('button', { name: 'Sağ Profil +90°', exact: true }).click();
  await page.waitForTimeout(350);
  await page.screenshot({ path: join(out, 'studio_nose_edited.png') });

  await page.getByRole('button', { name: /Geri Al \(Undo\)/ }).click();
  assert.equal((await page.getByTestId('active-mod-count').textContent())?.trim(), '2 Değişiklik');
  await page.getByRole('button', { name: /Sıfırla \(Reset\)/ }).click();
  assert.equal((await page.getByTestId('active-mod-count').textContent())?.trim(), '0 Değişiklik');

  // Re-apply controlled demo edits for Before/After comparison screenshots.
  await setSlider('tool-tip_projection_mm', 1.0);
  await setSlider('tool-tip_rotation_deg', 3);
  assert.equal((await page.getByTestId('active-mod-count').textContent())?.trim(), '2 Değişiklik');

  await page.getByTestId('texture-mode-observed').click();
  await page.waitForTimeout(200);
  await page.locator('.camera-group').getByRole('button', { name: 'Ön (0°)', exact: true }).click();
  await page.locator('.hud-seg').getByRole('button', { name: 'Tel Kafes', exact: true }).click();
  await page.waitForTimeout(400);
  await page.screenshot({ path: join(out, 'wire_front.png') });
  if (await page.getByTestId('texture-mode-completed').count()) {
    await page.getByTestId('texture-mode-completed').click();
  }

  await page.getByRole('button', { name: 'Karşılaştırmaya Geç', exact: true }).click();
  await page.locator('.compare-card canvas').waitFor();
  await page.getByRole('button', { name: 'Sağ +45°', exact: true }).click();
  await page.waitForTimeout(450);
  await page.screenshot({ path: join(out, 'compare_split.png') });
  await page.getByRole('tab', { name: 'Perde (Slider)', exact: true }).click();
  await page.waitForTimeout(350);
  await page.screenshot({ path: join(out, 'compare_curtain.png') });

  await page.getByRole('button', { name: 'Dışa Aktar (GLB · JSON)', exact: true }).click();
  await page.locator('.export-modal').waitFor();
  const exportRows = page.locator('.export-modal .export-row');
  assert(await exportRows.nth(0).getByRole('button', { name: 'GLB', exact: true }).isEnabled());
  assert(await exportRows.nth(1).getByRole('button', { name: 'GLB', exact: true }).isEnabled());
  await page.getByRole('link', { name: 'JSON İndir' }).waitFor();
  await page.screenshot({ path: join(out, 'export_modal.png') });
  for (const [label, locator, name] of [
    ['observed', exportRows.nth(0).getByRole('button', { name: 'GLB', exact: true }), 'observed.glb'],
    ['completed', page.getByRole('button', { name: 'Tamamlanmış GLB', exact: true }), 'completed.glb'],
    ['edited_completed', exportRows.nth(1).getByRole('button', { name: 'GLB', exact: true }), 'edited_completed.glb'],
  ]) {
    const path = await saveDownload(locator, name);
    const parsed = glbArrays(await readFile(path));
    assert.deepEqual(parsed.dimensions, [2048, 2048]);
    exportChecks.push({ label, path, dimensions: parsed.dimensions });
  }
  const modificationPath = await saveDownload(page.getByRole('button', { name: 'JSON İndir', exact: true }).first(), 'modifications.json');
  const modifications = JSON.parse(await readFile(modificationPath, 'utf8'));
  assert.equal(modifications.unit_mode, 'normalized_preview_units');
  assert.equal(modifications.scale.mm_to_world, null);
  assert.equal(modifications.modifications.dorsal_hump_mm, 0);
  await page.getByRole('button', { name: 'Kapat', exact: true }).click();
  const layoutChecks = [];
  for (const [width, height] of [[1440, 1000], [1024, 900], [560, 900], [390, 844]]) {
    await page.setViewportSize({ width, height });
    await page.waitForTimeout(150);
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth);
    await page.screenshot({ path: join(out, `compare_layout_${width}.png`) });
    assert(overflow <= 1, `compare horizontal overflow at ${width}: ${overflow}`);
    layoutChecks.push({ width, overflow });
  }

  const jobDirs = await readdir(outputsRoot);
  assert.equal(jobDirs.length, 1);
  const jobDir = join(outputsRoot, jobDirs[0]);
  const glbPath = join(jobDir, 'flame_experimental_UNVERIFIED.glb');
  const metadataPath = join(jobDir, 'reconstruction_metadata.json');
  const metadata = JSON.parse(await readFile(metadataPath, 'utf8'));
  const readPngSize = async (filePath) => {
    const buf = await readFile(filePath);
    assert.equal(buf.subarray(0, 8).toString('hex'), '89504e470d0a1a0a');
    return [buf.readUInt32BE(16), buf.readUInt32BE(20)];
  };
  const glbBuf = await readFile(glbPath);
  const glbJsonLen = glbBuf.readUInt32LE(12);
  const glbTree = JSON.parse(glbBuf.subarray(20, 20 + glbJsonLen).toString('utf8'));
  const glbBinStart = 28 + glbJsonLen;
  const imgBv = glbTree.bufferViews[glbTree.images[0].bufferView];
  const imgOff = glbBinStart + (imgBv.byteOffset ?? 0);
  const glbEmbeddedSize = [glbBuf.readUInt32BE(imgOff + 16), glbBuf.readUInt32BE(imgOff + 20)];
  const verified2k = {
    glb_embedded_texture: glbEmbeddedSize,
    albedo_observed: await readPngSize(join(jobDir, 'albedo_UNVERIFIED.png')),
    albedo_completed: await readPngSize(join(jobDir, 'albedo_completed_UNVERIFIED.png')),
    texture_provenance: await readPngSize(join(jobDir, 'texture_provenance_UNVERIFIED.png')),
    texture_coverage: await readPngSize(join(jobDir, 'texture_coverage_UNVERIFIED.png')),
  };
  for (const [label, dims] of Object.entries(verified2k)) {
    assert.deepEqual(dims, [2048, 2048], `${label} must be 2048x2048`);
  }
  const expectedGlbHash = createHash('sha256').update(glbBuf).digest('hex');
  const downloadedGlbHashes = await Promise.all(glbDownloads);
  assert(downloadedGlbHashes.includes(expectedGlbHash), 'viewer must download the matching reconstructed GLB');
  for (const [role, validation] of Object.entries(metadata.view_validations)) {
    assert(evidenceText.includes(role), 'view evidence must identify provided roles');
    if (typeof validation.yaw_deg === 'number') {
      assert(evidenceText.includes(validation.yaw_deg.toFixed(1) + '°'), 'view evidence must show measured yaw');
    }
  }
  assert.equal(metadata.production_allowed, false);
  assert.equal(metadata.scale.mm_to_world, null);
  for (const role of ['front', 'right_45', 'left_45', 'right_profile', 'left_profile']) {
    assert(metadata.view_states[role], 'every source role must have an explicit evidence state');
  }
  if (!args['right-profile'] && !args['left-profile']) {
    assert.equal(metadata.quality_tier, 'quick_preview');
    assert.deepEqual(metadata.not_provided_views, ['right_profile', 'left_profile']);
    assert.equal(metadata.view_states.right_profile.state, 'not_provided');
  }
  const leftoverInputs = await readdir(runtimeRoot);
  assert.equal(leftoverInputs.length, 0, 'uploaded inputs must be deleted after job completion');
  assert.deepEqual(pageErrors, []);
  assert.deepEqual(consoleErrors, []);
  assert.deepEqual(remoteRequests, []);

  const report = {
    experimental_preview: true,
    deformation_checks: deformationChecks,
    export_checks: exportChecks,
    layout_checks: layoutChecks,
    negative_duplicate_rejection_checked: Boolean(args['negative-duplicate']),
    review_status: 'unverified',
    production_allowed: false,
    browser: browser.version(),
    upload_to_ready_ms: uploadToReadyMs,
    upload_to_viewer_ms: uploadToViewerMs,
    glb_path: glbPath,
    matching_glb_sha256: expectedGlbHash,
    downloaded_glb_hashes: downloadedGlbHashes,
    quality_tier: metadata.quality_tier,
    view_states: metadata.view_states,
    metadata_path: metadataPath,
    source_views: metadata.source_views,
    skipped_views: metadata.skipped_views,
    device: metadata.device,
    weights_sha256: metadata.weights_sha256,
    shape_norm: metadata.shape_norm,
    timings: metadata.timings,
    texture_coverage: metadata.texture,
    contour_refinement: metadata.contour_refinement,
    texture_completion: metadata.texture_completion,
    verified_2k_dimensions: verified2k,
    mesh_integrity: metadata.mesh_integrity,
    scale: metadata.scale,
    leftover_inputs: leftoverInputs,
    page_errors: pageErrors,
    console_errors: consoleErrors,
    remote_requests: remoteRequests,
  };
  await writeFile(join(out, 'report.json'), JSON.stringify(report, null, 2));
  const cards = [
    'upload_ready.png',
    'view_evidence.png',
    'studio_nose_edited.png',
    'wire_front.png',
    'compare_split.png',
    'compare_curtain.png',
    'export_modal.png',
    ...['texture', 'clay'].flatMap((s) => cameraButtons.map(([k]) => `${s}_${k}.png`)),
    ...completedCards,
  ];
  await writeFile(
    join(out, 'index.html'),
    `<meta charset="utf-8"><h1>EXPERIMENTAL — UNVERIFIED FLAME Local Preview E2E</h1>
     <p>Upload→Ready: ${uploadToReadyMs} ms • Upload→Viewer: ${uploadToViewerMs} ms • Views: ${metadata.source_views.join(', ')} • Coverage: ${(metadata.texture.photo_fraction * 100).toFixed(2)}% • mm_to_world: null</p>
     <div style="display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px">` +
      cards.map((img) => `<figure style="margin:0"><img width="100%" src="${img}"><figcaption>${img}</figcaption></figure>`).join('') +
      '</div>',
  );
  console.log(JSON.stringify(report, null, 2));
} finally {
  await writeFile(join(out, 'browser_lifecycle.json'), JSON.stringify(browserLifecycle, null, 2));
  await writeFile(join(out, 'api.log'), apiLogs.join(''));
  if (browser) await browser.close();
  if (viteServer) await viteServer.close();
  apiProc.kill('SIGTERM');
  if (apiLogs.length && (pageErrors.length || consoleErrors.length)) {
    console.error(apiLogs.join(''));
  }
}
