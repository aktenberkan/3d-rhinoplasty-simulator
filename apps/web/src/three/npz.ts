// Minimal reader for numpy .npz files (the `masks` artifact, nose_regions.npz).
// An .npz is a zip of .npy files; numpy's np.savez writes entries uncompressed (and with zip64
// local headers), np.savez_compressed uses deflate. Only 1-D float arrays are needed here.
// Built on DataView + DecompressionStream so no extra library is added.
//
// No runtime imports on purpose: the parity check runs this file directly with Node.

const u16 = (d: DataView, o: number) => d.getUint16(o, true);
const u32 = (d: DataView, o: number) => d.getUint32(o, true);
const u64 = (d: DataView, o: number) => Number(d.getBigUint64(o, true));

async function inflateRaw(bytes: Uint8Array): Promise<Uint8Array> {
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('deflate-raw'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

function parseNpy(bytes: Uint8Array, name: string): Float64Array {
  const d = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (bytes[0] !== 0x93 || String.fromCharCode(...bytes.subarray(1, 6)) !== 'NUMPY') {
    throw new Error(`${name}: not a .npy array`);
  }
  const major = bytes[6];
  const headerLen = major === 1 ? u16(d, 8) : u32(d, 8);
  const start = major === 1 ? 10 : 12;
  const header = new TextDecoder('latin1').decode(bytes.subarray(start, start + headerLen));
  const descr = /'descr':\s*'([^']+)'/.exec(header)?.[1];
  const fortran = /'fortran_order':\s*True/.test(header);
  const shape = /'shape':\s*\(([^)]*)\)/.exec(header)?.[1];
  const dims = (shape ?? '').split(',').map((s) => s.trim()).filter(Boolean).map(Number);
  if (fortran || dims.length !== 1) throw new Error(`${name}: expected a 1-D array, got shape (${shape})`);
  const count = dims[0];
  const off = start + headerLen;
  const out = new Float64Array(count);
  if (descr === '<f8') for (let i = 0; i < count; i++) out[i] = d.getFloat64(off + i * 8, true);
  else if (descr === '<f4') for (let i = 0; i < count; i++) out[i] = d.getFloat32(off + i * 4, true);
  else throw new Error(`${name}: unsupported dtype ${descr}`);
  return out;
}

/** Returns every array in the archive by name (".npy" stripped). */
export async function readNpz(buffer: ArrayBuffer): Promise<Record<string, Float64Array>> {
  const bytes = new Uint8Array(buffer);
  const d = new DataView(buffer);
  // End of central directory record: last occurrence of PK\x05\x06.
  let eocd = -1;
  for (let i = bytes.length - 22; i >= Math.max(0, bytes.length - 65557); i--) {
    if (u32(d, i) === 0x06054b50) {
      eocd = i;
      break;
    }
  }
  if (eocd < 0) throw new Error('not a zip/npz file');
  let entries = u16(d, eocd + 10);
  let cd = u32(d, eocd + 16);
  // Zip64 end of central directory (locator sits right before the EOCD).
  if ((cd === 0xffffffff || entries === 0xffff) && eocd >= 20 && u32(d, eocd - 20) === 0x07064b50) {
    const z = u64(d, eocd - 12);
    entries = u64(d, z + 32);
    cd = u64(d, z + 48);
  }

  const out: Record<string, Float64Array> = {};
  for (let e = 0, p = cd; e < entries; e++) {
    if (u32(d, p) !== 0x02014b50) throw new Error('corrupt npz central directory');
    const method = u16(d, p + 10);
    let compSize = u32(d, p + 20);
    let size = u32(d, p + 24);
    const nameLen = u16(d, p + 28);
    const extraLen = u16(d, p + 30);
    const commentLen = u16(d, p + 32);
    let local = u32(d, p + 42);
    const name = new TextDecoder().decode(bytes.subarray(p + 46, p + 46 + nameLen));
    // Zip64 extended information extra field (id 0x0001) holds the values that are 0xFFFFFFFF.
    for (let x = p + 46 + nameLen; x < p + 46 + nameLen + extraLen; ) {
      const id = u16(d, x);
      const len = u16(d, x + 2);
      if (id === 0x0001) {
        let q = x + 4;
        if (size === 0xffffffff) (size = u64(d, q)), (q += 8);
        if (compSize === 0xffffffff) (compSize = u64(d, q)), (q += 8);
        if (local === 0xffffffff) local = u64(d, q);
      }
      x += 4 + len;
    }
    p += 46 + nameLen + extraLen + commentLen;

    if (u32(d, local) !== 0x04034b50) throw new Error('corrupt npz entry');
    const dataStart = local + 30 + u16(d, local + 26) + u16(d, local + 28);
    const raw = bytes.subarray(dataStart, dataStart + compSize);
    let data: Uint8Array;
    if (method === 0) data = raw;
    else if (method === 8) data = await inflateRaw(raw);
    else throw new Error(`${name}: unsupported zip method ${method}`);
    if (data.length !== size) throw new Error(`${name}: size mismatch`);
    // Copy so the float views are aligned.
    out[name.replace(/\.npy$/, '')] = parseNpy(data.slice(), name);
  }
  return out;
}
