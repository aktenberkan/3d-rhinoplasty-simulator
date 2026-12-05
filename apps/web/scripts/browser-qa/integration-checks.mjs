// Synthetic browser integration scenarios; no AI process, face input or external API.
import assert from 'node:assert/strict';

export async function runIntegrationChecks(page, base, asset, fixture) {
  let scenario = 'success', posts = 0, polls = 0, results = 0, active = 0, maximumActive = 0;
  const findings = { synthetic_api: true, scenarios: [], viewports: [] };
  await page.route('**/api/v1/**', async (route) => {
    const path = new URL(route.request().url()).pathname;
    if (path.endsWith('/reconstruct')) {
      posts++;
      return scenario === 'post_failure'
        ? route.fulfill({ status: 503, json: { error: { code: 'adapter_unavailable', stage: 'reconstructing', message: 'SYNTHETIC API FAILURE' } } })
        : route.fulfill({ json: { job_id: 'SYNTHETIC_COMBINATION', status: 'queued' } });
    }
    active++; maximumActive = Math.max(active, maximumActive);
    // An actual response delay exposes overlapping polling if present.
    await new Promise((done) => setTimeout(done, 35));
    try {
      if (path.endsWith('/result')) {
        results++;
        if (scenario === 'success' && results === 1) return await route.fulfill({ status: 503, json: { error: { code: 'temporarily_unavailable', stage: 'texturing', message: 'SYNTHETIC RETRY' } } });
        const result = structuredClone(asset.result);
        result.job_id = 'SYNTHETIC_COMBINATION'; result.artifacts = { baseline_glb: '/qa-data/synthetic.glb', nose_regions: '/qa-data/synthetic-regions.json', masks: '/qa-data/synthetic-masks.npz' };
        return await route.fulfill({ json: result });
      }
      polls++;
      if (scenario === 'persistent_failure') return await route.fulfill({ status: 503, json: { error: { code: 'temporarily_unavailable', stage: 'queued', message: 'SYNTHETIC FOUR ATTEMPTS' } } });
      if (scenario === 'success' && polls === 1) return await route.abort('connectionfailed');
      if (scenario === 'success' && polls < 4) return await route.fulfill({ status: polls === 2 ? 409 : 500, json: { error: { code: 'temporarily_unavailable', stage: 'queued', message: 'SYNTHETIC RETRY' } } });
      return await route.fulfill({ json: { job_id: 'SYNTHETIC_COMBINATION', status: 'ready', history: ['validating', 'ready'], elapsed_ms: 1 } });
    } finally { active--; }
  });
  await page.route('**/qa-data/synthetic*', async (route) => {
    const path = new URL(route.request().url()).pathname;
    if (path.endsWith('.glb')) return scenario === 'bad_glb'
      ? route.fulfill({ status: 404, body: 'SYNTHETIC MISSING MODEL' })
      : route.fulfill({ body: Buffer.from(asset.bytes), contentType: 'model/gltf-binary' });
    if (path.endsWith('.npz')) return route.fulfill({ body: Buffer.from(fixture.nose_regions_npz_b64, 'base64'), contentType: 'application/octet-stream' });
    return route.fulfill({ json: { coordinate_system: 'RH_Y_UP_Z_FORWARD', vertex_order_hash: fixture.vertex_order_hash, topology_id: fixture.topology_id, pivot: fixture.pivot, centerline_x: fixture.centerline_x, width_pairs: fixture.width_pairs } });
  });
  const rectsOverlap = (a, b) => a && b && Math.min(a.right, b.right) - Math.max(a.left, b.left) > 2 && Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top) > 2;
  async function responsive(screen) {
    for (const width of [1440, 1080, 606]) {
      await page.setViewportSize({ width, height: 1000 });
      const dimensions = await page.evaluate(() => {
        const rect = (selector) => {
          const el = document.querySelector(selector); if (!el || !el.getClientRects().length) return null;
          const r = el.getBoundingClientRect(); return { left: r.left, right: r.right, top: r.top, bottom: r.bottom };
        };
        return { width: innerWidth, scroll: document.documentElement.scrollWidth, topbar: rect('.topbar'), heading: rect('.page-heading'), hud: rect('.hud-top-right'), leftHud: rect('.hud-top-left'), sidebar: rect('.sidebar'), main: rect('.main'), editor: rect('.editor-card') };
      });
      assert(dimensions.scroll <= width + 1, `${screen} ${width}: horizontal overflow ${JSON.stringify(dimensions)}`);
      assert(!rectsOverlap(dimensions.topbar, dimensions.heading), `${screen} ${width}: topbar overlaps heading`);
      assert(!rectsOverlap(dimensions.hud, dimensions.editor), `${screen} ${width}: HUD overlaps editor`);
      assert(!rectsOverlap(dimensions.hud, dimensions.leftHud), `${screen} ${width}: HUD controls overlap`);
      assert(!rectsOverlap(dimensions.sidebar, dimensions.main), `${screen} ${width}: sidebar overlaps main`);
      findings.viewports.push({ screen, width, horizontal_overflow: false, measured_overlap: false });
    }
    await page.setViewportSize({ width: 1440, height: 1000 });
  }
  const image = await page.evaluate(() => { const c = document.createElement('canvas'); c.width = c.height = 128; c.getContext('2d').fillRect(0, 0, 128, 128); return c.toDataURL('image/png').split(',')[1]; });
  const png = Buffer.from(image, 'base64');
  const file = (name) => ({ name, mimeType: 'image/png', buffer: png });
  async function populate(interactionCheck = false) {
    await page.goto(base);
    await page.getByRole('heading', { name: 'Hasta Görsellerini Yükleyin' }).waitFor();
    assert.equal(await page.getByRole('button', { name: 'Tümünü Doldur' }).count(), 0, 'API mode must not expose mock helpers');
    if (interactionCheck) {
      await page.locator('input[type=file]').setInputFiles(file('SYNTHETIC_nohint.png'));
      await page.locator('.validation-banner.warn').waitFor();
      const chooser = page.waitForEvent('filechooser');
      await page.locator('.att-row.slot').nth(1).getByRole('button', { name: 'Seç', exact: true }).click();
      await (await chooser).setFiles(file('SYNTHETIC_row_pick.png'));
      const transfer = await page.evaluateHandle((data) => { const dt = new DataTransfer(); dt.items.add(new File([Uint8Array.from(atob(data), (c) => c.charCodeAt(0))], 'SYNTHETIC_row_drop.png', { type: 'image/png' })); return dt; }, image);
      await page.locator('.att-row.slot').nth(2).dispatchEvent('drop', { dataTransfer: transfer });
      await page.locator('.counter-badge.ready').waitFor();
      await page.locator('.att-row.slot select').nth(0).selectOption('right_45');
      assert((await page.locator('.att-row.slot').nth(0).innerText()).includes('SYNTHETIC_row_pick.png'));
      assert((await page.locator('.att-row.slot').nth(1).innerText()).includes('SYNTHETIC_nohint.png'));
      const optionalPicker = page.waitForEvent('filechooser');
      await page.getByRole('button', { name: 'Dosya Seç (Çoklu Seçim)', exact: true }).click();
      await (await optionalPicker).setFiles([file('right_profile.png'), { name: 'SYNTHETIC_video.mp4', mimeType: 'video/mp4', buffer: Buffer.from('SYNTHETIC TEST ONLY') }]);
      await page.getByText('1 / 2 eklendi', { exact: true }).waitFor();
      await page.getByText('Eklendi ✓', { exact: true }).waitFor();
      findings.upload_pick_drop_swap_hint_and_optional_labels = true;
      await responsive('upload');
    } else {
      await page.locator('input[type=file]').setInputFiles([file('front.png'), file('right_45.png'), file('left_45.png')]);
    }
    await page.locator('input[type=checkbox]').check();
    await page.getByRole('button', { name: '3D Kafa Modelini Oluştur', exact: true }).click();
  }
  await populate(true);
  await page.getByRole('button', { name: '3D Burun Stüdyosuna Geç' }).waitFor();
  assert.equal(posts, 1); assert.equal(polls, 4); assert.equal(results, 2); assert.equal(maximumActive, 1);
  findings.scenarios.push({ name: 'network_409_500_retry_and_503_result', posts, polls, results, maximumActive });
  await page.getByRole('button', { name: '3D Burun Stüdyosuna Geç' }).click();
  await page.waitForFunction(() => document.querySelector('#tool-tip_rotation_deg')?.disabled === false);
  for (const k of ['dorsal_hump_mm', 'tip_projection_mm', 'tip_width_mm', 'alar_width_mm', 'bridge_width_mm']) assert(await page.locator('#tool-' + k).isDisabled());
  await responsive('studio');
  await page.getByRole('button', { name: 'Öncesi / Sonrası Karşılaştır', exact: true }).click();
  await page.locator('.compare-card').waitFor(); await responsive('compare');
  for (const value of ['post_failure', 'persistent_failure', 'bad_glb']) {
    scenario = value; posts = polls = results = active = maximumActive = 0;
    await populate();
    if (value === 'bad_glb') {
      await page.getByRole('button', { name: '3D Burun Stüdyosuna Geç' }).click();
      await page.getByText('GLB indirilemedi (HTTP 404).', { exact: false }).waitFor();
      assert.equal(await page.locator('canvas').count(), 0, 'API model failure must not produce a demo viewer');
    } else {
      await page.getByText('Model oluşturulamadı', { exact: true }).waitFor();
      assert.equal(await page.getByRole('button', { name: '3D Burun Stüdyosuna Geç' }).count(), 0);
      assert.equal(await page.locator('canvas').count(), 0);
    }
    assert.equal(posts, 1);
    assert.equal(polls, value === 'persistent_failure' ? 4 : value === 'post_failure' ? 0 : 1);
    findings.scenarios.push({ name: value, posts, polls, results, maximumActive, no_demo_fallback: true });
  }
  return findings;
}
