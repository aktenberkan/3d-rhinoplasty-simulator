// Real-photo local FLAME experimental preview E2E verification through the product UI.
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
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

  browser = await chromium.launch({ channel: process.env.CHROME_CHANNEL ?? 'chrome', headless: true });
  const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
  page.setDefaultTimeout(30000);
  page.on('pageerror', (err) => pageErrors.push(err.message));
  page.on('console', (msg) => {
    if (msg.type() === 'error') consoleErrors.push(msg.text());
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

  const pickIntoRequiredRow = async (index, filePath) => {
    const chooser = page.waitForEvent('filechooser');
    await page.locator('.att-row.slot').nth(index).getByRole('button', { name: 'Seç', exact: true }).click();
    await (await chooser).setFiles(resolve(filePath));
  };
  await pickIntoRequiredRow(0, args.front);
  await pickIntoRequiredRow(1, args.right45);
  await pickIntoRequiredRow(2, args.left45);

  if (args['right-profile']) {
    const chooser = page.waitForEvent('filechooser');
    await page.getByRole('button', { name: /Sağ \+90°/ }).click();
    await (await chooser).setFiles(resolve(args['right-profile']));
  }
  if (args['left-profile']) {
    const chooser = page.waitForEvent('filechooser');
    await page.getByRole('button', { name: /Sol -90°/ }).click();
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
  const uploadToViewerMs = Math.round(performance.now() - startedAt);

  for (const key of ['dorsal_hump_mm', 'tip_projection_mm', 'tip_rotation_deg', 'tip_width_mm', 'alar_width_mm', 'bridge_width_mm']) {
    assert(await page.locator('#tool-' + key).isDisabled(), `${key} must be disabled in experimental preview`);
  }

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
      await page.waitForTimeout(450);
      await page.screenshot({ path: join(out, `${shadingKey}_${camKey}.png`) });
    }
  }
  await page.locator('.camera-group').getByRole('button', { name: 'Ön (0°)', exact: true }).click();
  await page.locator('.hud-seg').getByRole('button', { name: 'Tel Kafes', exact: true }).click();
  await page.waitForTimeout(450);
  await page.screenshot({ path: join(out, 'wire_front.png') });

  await page.getByRole('button', { name: 'Karşılaştırmaya Geç', exact: true }).click();
  await page.locator('.compare-card canvas').waitFor();
  await page.waitForTimeout(450);
  await page.screenshot({ path: join(out, 'compare_split.png') });
  await page.getByRole('tab', { name: 'Perde (Slider)', exact: true }).click();
  await page.waitForTimeout(300);
  await page.screenshot({ path: join(out, 'compare_curtain.png') });

  await page.getByRole('button', { name: 'Dışa Aktar (GLB · JSON)', exact: true }).click();
  await page.locator('.export-modal').waitFor();
  const exportRows = page.locator('.export-modal .export-row');
  assert(await exportRows.nth(0).getByRole('button', { name: 'GLB' }).isEnabled());
  assert(await exportRows.nth(1).getByRole('button', { name: 'GLB' }).isDisabled());
  await page.getByRole('link', { name: 'JSON İndir' }).waitFor();
  await page.screenshot({ path: join(out, 'export_modal.png') });

  const jobDirs = await readdir(outputsRoot);
  assert.equal(jobDirs.length, 1);
  const jobDir = join(outputsRoot, jobDirs[0]);
  const glbPath = join(jobDir, 'flame_experimental_UNVERIFIED.glb');
  const metadataPath = join(jobDir, 'reconstruction_metadata.json');
  const metadata = JSON.parse(await readFile(metadataPath, 'utf8'));
  const leftoverInputs = await readdir(runtimeRoot);
  assert.equal(leftoverInputs.length, 0, 'uploaded inputs must be deleted after job completion');
  assert.deepEqual(pageErrors, []);
  assert.deepEqual(consoleErrors, []);
  assert.deepEqual(remoteRequests, []);

  const report = {
    experimental_preview: true,
    review_status: 'unverified',
    production_allowed: false,
    browser: browser.version(),
    upload_to_ready_ms: uploadToReadyMs,
    upload_to_viewer_ms: uploadToViewerMs,
    glb_path: glbPath,
    metadata_path: metadataPath,
    source_views: metadata.source_views,
    skipped_views: metadata.skipped_views,
    device: metadata.device,
    weights_sha256: metadata.weights_sha256,
    shape_norm: metadata.shape_norm,
    timings: metadata.timings,
    texture_coverage: metadata.texture,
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
    'wire_front.png',
    'compare_split.png',
    'compare_curtain.png',
    'export_modal.png',
    ...['texture', 'clay'].flatMap((s) => cameraButtons.map(([k]) => `${s}_${k}.png`)),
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
  if (browser) await browser.close();
  if (viteServer) await viteServer.close();
  apiProc.kill('SIGTERM');
  if (apiLogs.length && (pageErrors.length || consoleErrors.length)) {
    console.error(apiLogs.join(''));
  }
}
