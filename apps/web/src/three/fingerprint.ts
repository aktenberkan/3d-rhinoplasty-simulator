// Port of geometry/nose_regions.py mesh_identity(): the masks are only valid for the exact
// baseline buffers they were bound to. Python hashes sha256(str(shape) + little-endian bytes)
// with positions as <f8 and faces as <i8, e.g. "(1234, 3)" + data.
//
// No runtime imports on purpose: the parity check runs this file directly with Node.

async function sha256Hex(parts: Uint8Array[]): Promise<string> {
  const total = parts.reduce((s, p) => s + p.length, 0);
  const joined = new Uint8Array(total);
  let o = 0;
  for (const p of parts) {
    joined.set(p, o);
    o += p.length;
  }
  const digest = await crypto.subtle.digest('SHA-256', joined);
  return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, '0')).join('');
}

const shapeBytes = (rows: number) => new TextEncoder().encode(`(${rows}, 3)`);

/** Returns [vertex_order_hash, topology_id] for flat xyz positions and flat triangle indices. */
export async function meshIdentity(positions: ArrayLike<number>, index: ArrayLike<number>): Promise<[string, string]> {
  const n = positions.length / 3;
  const pos = new DataView(new ArrayBuffer(positions.length * 8));
  for (let i = 0; i < positions.length; i++) pos.setFloat64(i * 8, positions[i], true);
  const m = index.length / 3;
  const faces = new DataView(new ArrayBuffer(index.length * 8));
  for (let i = 0; i < index.length; i++) faces.setBigInt64(i * 8, BigInt(index[i]), true);
  return Promise.all([
    sha256Hex([shapeBytes(n), new Uint8Array(pos.buffer)]),
    sha256Hex([shapeBytes(m), new Uint8Array(faces.buffer)]),
  ]);
}
