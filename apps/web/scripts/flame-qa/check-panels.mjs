// Private local QA. This test never exports an approved anatomical annotation.
import assert from 'node:assert/strict';
import { mkdtemp, readFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { chromium } from 'playwright-core';

const manualPanel = process.argv[2];
if (!manualPanel) throw new Error('Usage: node check-panels.mjs /private/manual-v2.html');
const output = await mkdtemp(join(tmpdir(), 'flame-panel-ui-test-'));
const browser = await chromium.launch({ channel: process.env.CHROME_CHANNEL ?? 'chrome', headless: true });
try {
  const page = await browser.newPage({ viewport: { width: 1300, height: 950 } });
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.route(/^https?:\/\//, route => route.abort());
  await page.goto(pathToFileURL(resolve(manualPanel)).href);
  await page.getByRole('button', { name: 'right_profile', exact: true }).click();
  await page.waitForFunction(() => image.complete && image.naturalWidth > 0);
  assert.equal(await page.locator('#point option').count(), 23);
  assert.equal(await page.locator('#visible').isChecked(), false);
  for (const [name, x, y] of [['eye_outer_right', 300, 230], ['chin', 330, 420], ['pronasale', 370, 310]]) {
    await page.locator('#point').selectOption({ label: name });
    await page.locator('#canvas').click({ position: { x, y } });
  }
  // Deliberately invalidate a test checkbox before any export. This is not reviewer approval.
  await page.locator('#approve').check();
  await page.locator('#canvas').click({ position: { x: 371, y: 311 } });
  assert.equal(await page.locator('#approve').isChecked(), false);
  const pending = page.waitForEvent('download');
  await page.getByRole('button', { name: 'Save versioned annotation' }).click();
  const download = await pending;
  const filename = join(output, 'UI_TEST_NOT_ANATOMY.json');
  await download.saveAs(filename);
  const document = JSON.parse(await readFile(filename, 'utf8'));
  assert.equal(document.review_status, 'unverified');
  assert.equal(document.protocol_version, 'london-nose-face-2d-v2');
  assert.deepEqual(Object.keys(document.views), ['right_profile']);
  const view = document.views.right_profile;
  assert.match(view.image_sha256, /^[a-f0-9]{64}$/);
  assert.equal(view.width, 1350);
  assert.equal(view.points.eye_outer_left.visible, false);
  // Browser click coordinates are quantized at fractional CSS layout origins.
  assert.ok(Math.abs(view.points.pronasale.xy[0] - 742) < 1);
  assert.ok(Math.abs(view.points.pronasale.xy[1] - 622) < 1);
  assert.deepEqual(errors, []);
  console.log(JSON.stringify({ reference_kind: 'UI_TEST_NOT_ANATOMICAL_ANNOTATION', points: 23,
    hash_bound: true, edit_invalidates_approval: true, review_status: 'unverified', errors }));
} finally {
  await browser.close();
}
