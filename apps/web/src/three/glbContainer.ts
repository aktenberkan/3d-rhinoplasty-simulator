/** Same self-contained GLB boundary as geometry/export.py. No external image/buffer fetches. */
export function assertSelfContainedGlb(bytes: ArrayBuffer): void {
  if (bytes.byteLength < 20) throw new Error('Geçersiz GLB başlığı.');
  const view = new DataView(bytes);
  if (view.getUint32(0, true) !== 0x46546c67 || view.getUint32(4, true) !== 2 ||
      view.getUint32(8, true) !== bytes.byteLength || view.getUint32(16, true) !== 0x4e4f534a) throw new Error('Geçersiz GLB container.');
  const length = view.getUint32(12, true);
  if (20 + length > bytes.byteLength) throw new Error('Geçersiz GLB JSON uzunluğu.');
  const data = JSON.parse(new TextDecoder().decode(new Uint8Array(bytes, 20, length)));
  for (const key of ['buffers', 'images']) {
    if ((data[key] ?? []).some((item: object) => Object.hasOwn(item, 'uri'))) throw new Error('GLB dış kaynak içeriyor; gömülü buffer/texture gerekli.');
  }
}
