/**
 * Zero-dependency Streaming `.npz` / `.npy` Reader & Writer (`web/npz.mjs`).
 *
 * - Reads both uncompressed (`method=0`) and deflate-compressed (`method=8`) `.npz` ZIP64/ZIP32
 *   archives from `Blob` / `File` / `ArrayBuffer` / `Uint8Array` by slicing only the Central
 *   Directory and streaming one `.npy` member at a time — supporting 23M..382M+ (1.5+ GB)
 *   checkpoints in browser RAM without hitting single-ArrayBuffer limits!
 * - Unpacks IEEE-754 `<f4` (float32), `<f2` (float16 -> float32), and `<f8` (float64 -> float32),
 *   stripping `p::` parameter prefixes automatically while skipping `m::`/`v::` optimizer buffers.
 * - Exports updated / sleep-consolidated checkpoints back to a downloadable `.npz` `Blob`.
 */

const SIG_EOCD = 0x06054b50;
const SIG_ZIP64_LOC = 0x07064b50;
const SIG_ZIP64_EOCD = 0x06064b50;
const SIG_CEN = 0x02014b50;
const SIG_LOC = 0x04034b50;

export const FP16_TO_F32_LUT = (() => {
  const lut = new Float32Array(65536);
  const f32 = new Float32Array(1);
  const i32 = new Uint32Array(f32.buffer);
  for (let h = 0; h < 65536; h++) {
    const sign = (h & 0x8000) << 16;
    const exp = (h >> 10) & 0x1f;
    const mant = h & 0x03ff;
    if (exp === 0) {
      if (mant === 0) {
        i32[0] = sign;
      } else {
        let m = mant;
        let e = -14;
        while ((m & 0x0400) === 0) {
          m <<= 1;
          e -= 1;
        }
        m &= 0x03ff;
        i32[0] = sign | ((e + 127) << 23) | (m << 13);
      }
    } else if (exp === 31) {
      i32[0] = sign | 0x7f800000 | (mant << 13);
    } else {
      i32[0] = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    lut[h] = f32[0];
  }
  return lut;
})();

export function float16ToFloat32Array(u16) {
  const n = u16.length;
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = FP16_TO_F32_LUT[u16[i]];
  return out;
}

export function float32ToFloat16Uint16Array(f32Arr) {
  const n = f32Arr.length;
  const out = new Uint16Array(n);
  const f32 = new Float32Array(1);
  const u32 = new Uint32Array(f32.buffer);
  for (let i = 0; i < n; i++) {
    f32[0] = f32Arr[i];
    const x = u32[0];
    const sign = (x >>> 16) & 0x8000;
    let exp = ((x >>> 23) & 0xff) - 127 + 15;
    let mant = (x >>> 13) & 0x03ff;
    if (exp <= 0) {
      if (exp < -10) {
        out[i] = sign;
      } else {
        mant = (mant | 0x0400) >>> (1 - exp);
        out[i] = sign | mant;
      }
    } else if (exp >= 31) {
      out[i] = sign | 0x7c00;
    } else {
      out[i] = sign | (exp << 10) | mant;
    }
  }
  return out;
}

export function parseNpyBytes(u8, { ownBuffer = false, keepFp16 = false } = {}) {
  if (u8.length < 10 || u8[0] !== 0x93 || u8[1] !== 0x4e || u8[2] !== 0x55 || u8[3] !== 0x4d || u8[4] !== 0x50 || u8[5] !== 0x59) {
    throw new Error("Invalid .npy magic header");
  }
  const major = u8[6];
  const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  let hdrLen = 0;
  let hdrStart = 0;
  if (major === 1) {
    hdrLen = dv.getUint16(8, true);
    hdrStart = 10;
  } else {
    hdrLen = dv.getUint32(8, true);
    hdrStart = 12;
  }
  const hdrText = new TextDecoder("latin1").decode(u8.subarray(hdrStart, hdrStart + hdrLen));
  const descrM = /'descr'\s*:\s*'([^']+)'/.exec(hdrText);
  const shapeM = /'shape'\s*:\s*\(([^)]*)\)/.exec(hdrText);
  if (!descrM || !shapeM) {
    throw new Error(`Unsupported .npy header: ${hdrText.slice(0, 120)}`);
  }
  const descr = descrM[1];
  const shape = shapeM[1]
    .split(",")
    .map((s) => s.trim())
    .filter((s) => s.length > 0)
    .map((s) => Number(s));
  const count = shape.length === 0 ? 1 : shape.reduce((a, b) => a * b, 1);
  const dataOff = hdrStart + hdrLen;
  const rawBytes = u8.subarray(dataOff);

  let data;
  if (descr === "<f4" || descr === "|f4") {
    const byteLen = count * 4;
    if ((rawBytes.byteOffset & 3) === 0) {
      // Zero-copy view when `u8` owns a dedicated sliced/inflated ArrayBuffer (saves 1.53 GB RAM on 382M!)
      data = ownBuffer
        ? new Float32Array(rawBytes.buffer, rawBytes.byteOffset, count)
        : new Float32Array(rawBytes.buffer, rawBytes.byteOffset, count).slice();
    } else {
      const aligned = new Uint8Array(byteLen);
      aligned.set(rawBytes.subarray(0, byteLen));
      data = new Float32Array(aligned.buffer);
    }
  } else if (descr === "<f2" || descr === "|f2") {
    const byteLen = count * 2;
    let u16;
    if ((rawBytes.byteOffset & 1) === 0) {
      u16 = ownBuffer
        ? new Uint16Array(rawBytes.buffer, rawBytes.byteOffset, count)
        : new Uint16Array(rawBytes.buffer, rawBytes.byteOffset, count).slice();
    } else {
      const aligned = new Uint8Array(byteLen);
      aligned.set(rawBytes.subarray(0, byteLen));
      u16 = new Uint16Array(aligned.buffer);
    }
    data = keepFp16 ? u16 : float16ToFloat32Array(u16);
  } else if (descr === "|V2" || descr === "<V2" || descr === "<u2") {
    // IEEE bfloat16 (`_bf16.npz` Colab checkpoints): upper 16 bits of float32!
    const aligned = new Uint8Array(count * 2);
    aligned.set(rawBytes.subarray(0, count * 2));
    const bf16 = new Uint16Array(aligned.buffer);
    const f32 = new Float32Array(count);
    const u32 = new Uint32Array(f32.buffer);
    for (let i = 0; i < count; i++) u32[i] = (bf16[i] << 16) >>> 0;
    data = keepFp16 ? float32ToFloat16Uint16Array(f32) : f32;
  } else if (descr === "<f8") {
    const aligned = new Uint8Array(count * 8);
    aligned.set(rawBytes.subarray(0, count * 8));
    const f64 = new Float64Array(aligned.buffer);
    data = new Float32Array(count);
    for (let i = 0; i < count; i++) data[i] = f64[i];
  } else {
    throw new Error(`Unsupported .npy dtype ${descr}`);
  }
  return { shape, descr, data };
}

export function encodeNpyFloat32(data, shape) {
  const shStr = shape.length === 1 ? `${shape[0]},` : shape.join(", ");
  let hdr = `{'descr': '<f4', 'fortran_order': False, 'shape': (${shStr}), }`;
  const baseLen = 10 + hdr.length + 1;
  const pad = (64 - (baseLen % 64)) % 64;
  hdr = hdr + " ".repeat(pad) + "\n";
  const hdrBytes = new TextEncoder().encode(hdr);
  const total = 10 + hdrBytes.length + data.byteLength;
  const out = new Uint8Array(total);
  out.set([0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59, 1, 0], 0);
  const dv = new DataView(out.buffer);
  dv.setUint16(8, hdrBytes.length, true);
  out.set(hdrBytes, 10);
  out.set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength), 10 + hdrBytes.length);
  return out;
}

async function inflateRawBytes(compBytes) {
  if (typeof DecompressionStream !== "undefined") {
    const ds = new DecompressionStream("deflate-raw");
    const writer = ds.writable.getWriter();
    void writer.write(compBytes);
    void writer.close();
    const ab = await new Response(ds.readable).arrayBuffer();
    return new Uint8Array(ab);
  }
  const zlib = await import("node:zlib");
  return new Uint8Array(zlib.inflateRawSync(compBytes));
}

async function sliceBytes(source, start, end) {
  if (source instanceof Uint8Array) {
    return source.subarray(start, end);
  }
  if (source instanceof ArrayBuffer) {
    return new Uint8Array(source, start, end - start);
  }
  // Blob or File
  const ab = await source.slice(start, end).arrayBuffer();
  return new Uint8Array(ab);
}

function sourceByteLength(source) {
  if (source instanceof Uint8Array) return source.byteLength;
  if (source instanceof ArrayBuffer) return source.byteLength;
  return Number(source.size || 0);
}

/**
 * Stream-load pure Selection Calculus model tensors from a `.npz` `File`, `Blob`, `ArrayBuffer`, or `Uint8Array`.
 */
export async function loadNpzTensors(source, onProgress = null, { keepFp16LargeMatrices = false } = {}) {
  const totalSize = sourceByteLength(source);
  const autoKeepFp16 = Boolean(keepFp16LargeMatrices || totalSize >= 900 * 1024 * 1024);
  if (totalSize < 22) throw new Error("NPZ archive is too small");

  const tailLen = Math.min(totalSize, 65557 + 128);
  const tailStart = totalSize - tailLen;
  const tail = await sliceBytes(source, tailStart, totalSize);
  const tailDv = new DataView(tail.buffer, tail.byteOffset, tail.byteLength);

  let eocdPos = -1;
  for (let i = tail.length - 22; i >= 0; i--) {
    if (tailDv.getUint32(i, true) === SIG_EOCD) {
      eocdPos = i;
      break;
    }
  }
  if (eocdPos < 0) throw new Error("Could not find ZIP End-of-Central-Directory in .npz");

  let cdEntries = tailDv.getUint16(eocdPos + 10, true);
  let cdSize = tailDv.getUint32(eocdPos + 12, true);
  let cdOffset = tailDv.getUint32(eocdPos + 16, true);

  // Check ZIP64 EOCD locator immediately preceding EOCD (for >4 GB or >65535 entry .npz archives)
  if (eocdPos >= 20 && tailDv.getUint32(eocdPos - 20, true) === SIG_ZIP64_LOC) {
    const z64Off = Number(tailDv.getBigUint64(eocdPos - 12, true));
    const z64Bytes = await sliceBytes(source, z64Off, Math.min(totalSize, z64Off + 56));
    const z64Dv = new DataView(z64Bytes.buffer, z64Bytes.byteOffset, z64Bytes.byteLength);
    if (z64Dv.getUint32(0, true) === SIG_ZIP64_EOCD) {
      cdEntries = Number(z64Dv.getBigUint64(32, true));
      cdSize = Number(z64Dv.getBigUint64(40, true));
      cdOffset = Number(z64Dv.getBigUint64(48, true));
    }
  }

  const cdBytes = await sliceBytes(source, cdOffset, cdOffset + cdSize);
  const cdDv = new DataView(cdBytes.buffer, cdBytes.byteOffset, cdBytes.byteLength);
  const dec = new TextDecoder("utf-8");

  const entries = [];
  let ptr = 0;
  while (ptr + 46 <= cdBytes.length && entries.length < Math.max(cdEntries, 4096)) {
    if (cdDv.getUint32(ptr, true) !== SIG_CEN) break;
    const method = cdDv.getUint16(ptr + 10, true);
    let compSize = cdDv.getUint32(ptr + 20, true);
    let uncompSize = cdDv.getUint32(ptr + 24, true);
    const nameLen = cdDv.getUint16(ptr + 28, true);
    const extraLen = cdDv.getUint16(ptr + 30, true);
    const commentLen = cdDv.getUint16(ptr + 32, true);
    let locOffset = cdDv.getUint32(ptr + 42, true);
    const name = dec.decode(cdBytes.subarray(ptr + 46, ptr + 46 + nameLen));

    if (compSize === 0xffffffff || uncompSize === 0xffffffff || locOffset === 0xffffffff) {
      let ep = ptr + 46 + nameLen;
      const eEnd = ep + extraLen;
      while (ep + 4 <= eEnd) {
        const hid = cdDv.getUint16(ep, true);
        const hsz = cdDv.getUint16(ep + 2, true);
        if (hid === 0x0001) {
          let zp = ep + 4;
          if (uncompSize === 0xffffffff && zp + 8 <= ep + 4 + hsz) {
            uncompSize = Number(cdDv.getBigUint64(zp, true));
            zp += 8;
          }
          if (compSize === 0xffffffff && zp + 8 <= ep + 4 + hsz) {
            compSize = Number(cdDv.getBigUint64(zp, true));
            zp += 8;
          }
          if (locOffset === 0xffffffff && zp + 8 <= ep + 4 + hsz) {
            locOffset = Number(cdDv.getBigUint64(zp, true));
          }
          break;
        }
        ep += 4 + hsz;
      }
    }
    entries.push({ name, method, compSize, uncompSize, locOffset });
    ptr += 46 + nameLen + extraLen + commentLen;
  }

  const wanted = entries.filter((e) => {
    if (!e.name.endsWith(".npy")) return false;
    const rawKey = e.name.slice(0, -4);
    if (rawKey.startsWith("m::") || rawKey.startsWith("v::") || rawKey.startsWith("v_outer::") || rawKey.startsWith("opt")) {
      return false;
    }
    const clean = rawKey.startsWith("p::") ? rawKey.slice(3) : rawKey;
    return clean === "embed0.Em" || clean === "posenc0.P" || clean === "out0.Wo" || clean.startsWith("attn") || clean.startsWith("ffn") || clean.startsWith("vision") || clean.startsWith("proprio") || clean.startsWith("motor");
  });
  let maxFfnIdx = -1;
  for (const e of wanted) {
    const ck = e.name.slice(0, -4).replace(/^p::/, "");
    const m = /^ffn(\d+)\.W2$/.exec(ck);
    if (m) maxFfnIdx = Math.max(maxFfnIdx, Number(m[1]));
  }

  const tensors = {};
  const shapes = {};
  for (let idx = 0; idx < wanted.length; idx++) {
    const ent = wanted[idx];
    const locHdr = await sliceBytes(source, ent.locOffset, Math.min(totalSize, ent.locOffset + 30));
    const locDv = new DataView(locHdr.buffer, locHdr.byteOffset, locHdr.byteLength);
    if (locDv.getUint32(0, true) !== SIG_LOC) {
      throw new Error(`Corrupt ZIP local header for ${ent.name}`);
    }
    const lNameLen = locDv.getUint16(26, true);
    const lExtraLen = locDv.getUint16(28, true);
    const dataStart = ent.locOffset + 30 + lNameLen + lExtraLen;
    const rawComp = await sliceBytes(source, dataStart, dataStart + ent.compSize);
    const ownsSliceBuffer = !(source instanceof Uint8Array) && !(source instanceof ArrayBuffer);
    let npyBytes;
    let ownsNpyBuffer = ownsSliceBuffer;
    if (ent.method === 0) {
      npyBytes = rawComp;
    } else if (ent.method === 8) {
      npyBytes = await inflateRawBytes(rawComp);
      ownsNpyBuffer = true;
    } else {
      throw new Error(`Unsupported ZIP compression method ${ent.method} for ${ent.name}`);
    }
    const rawKey = ent.name.slice(0, -4);
    const cleanKey = rawKey.startsWith("p::") ? rawKey.slice(3) : rawKey;
    const isFrozenTrunkMatrix = autoKeepFp16 && (
      /^attn\d+\.(Wq|Wk|Wv|Wo)$/.test(cleanKey) ||
      /^ffn\d+\.W1$/.test(cleanKey) ||
      (/^ffn\d+\.W2$/.test(cleanKey) && cleanKey !== `ffn${maxFfnIdx}.W2`)
    );
    const parsed = parseNpyBytes(npyBytes, { ownBuffer: ownsNpyBuffer, keepFp16: isFrozenTrunkMatrix });
    tensors[cleanKey] = parsed.data;
    shapes[cleanKey] = parsed.shape;
    if (typeof onProgress === "function") {
      onProgress({ loaded: idx + 1, total: wanted.length, name: cleanKey });
    }
    // Yield macrotask to browser UI event loop so window dragging, animations, and HUD repaints stay 60 FPS!
    if (typeof window !== "undefined" && (idx & 1) === 1) {
      await new Promise((r) => setTimeout(r, 0));
    }
  }
  return { tensors, shapes };
}

/**
 * Offload multi-hundred-MB / 1.5+ GB `.npz` ZIP parsing & inflate decompression to a dedicated
 * background Web Worker, streaming each unpacked Float32Array back via zero-copy transferable ArrayBuffers
 * so the main browser UI thread never stutters or locks up!
 */
export async function loadNpzTensorsOffThread(source, onProgress = null, { keepFp16LargeMatrices = false } = {}) {
  const srcBytes = sourceByteLength(source);
  const autoKeepFp16 = Boolean(keepFp16LargeMatrices || srcBytes >= 900 * 1024 * 1024);
  const canUseWorker =
    typeof window !== "undefined" &&
    typeof Worker !== "undefined" &&
    typeof Blob !== "undefined" &&
    typeof URL !== "undefined" &&
    typeof URL.createObjectURL === "function" &&
    source instanceof Blob;

  if (!canUseWorker) {
    return loadNpzTensors(source, onProgress, { keepFp16LargeMatrices: autoKeepFp16 });
  }

  const workerSrc = `
    const SIG_EOCD = 0x06054b50, SIG_ZIP64_LOC = 0x07064b50, SIG_ZIP64_EOCD = 0x06064b50, SIG_CEN = 0x02014b50, SIG_LOC = 0x04034b50;
    const FP16_TO_F32_LUT = (() => {
      const lut = new Float32Array(65536);
      const f32 = new Float32Array(1);
      const i32 = new Uint32Array(f32.buffer);
      for (let h = 0; h < 65536; h++) {
        const sign = (h & 0x8000) << 16, exp = (h >> 10) & 0x1f, mant = h & 0x03ff;
        if (exp === 0) {
          if (mant === 0) i32[0] = sign;
          else { let m = mant, e = -14; while ((m & 0x0400) === 0) { m <<= 1; e -= 1; } i32[0] = sign | ((e + 127) << 23) | ((m & 0x03ff) << 13); }
        } else if (exp === 31) i32[0] = sign | 0x7f800000 | (mant << 13);
        else i32[0] = sign | ((exp - 15 + 127) << 23) | (mant << 13);
        lut[h] = f32[0];
      }
      return lut;
    })();
    ${float16ToFloat32Array.toString()}
    ${float32ToFloat16Uint16Array.toString()}
    ${parseNpyBytes.toString()}
    async function inflateRawBytes(compBytes) {
      const ds = new DecompressionStream("deflate-raw");
      const writer = ds.writable.getWriter();
      void writer.write(compBytes);
      void writer.close();
      return new Uint8Array(await new Response(ds.readable).arrayBuffer());
    }
    async function sliceBytes(blob, s, e) {
      return new Uint8Array(await blob.slice(s, e).arrayBuffer());
    }
    self.onmessage = async (ev) => {
      try {
        const blob = ev.data.blob;
        const totalSize = Number(blob.size || 0);
        if (totalSize < 22) throw new Error("NPZ archive is too small");
        const tailLen = Math.min(totalSize, 65557 + 128);
        const tail = await sliceBytes(blob, totalSize - tailLen, totalSize);
        const tailDv = new DataView(tail.buffer, tail.byteOffset, tail.byteLength);
        let eocdPos = -1;
        for (let i = tail.length - 22; i >= 0; i--) {
          if (tailDv.getUint32(i, true) === SIG_EOCD) { eocdPos = i; break; }
        }
        if (eocdPos < 0) throw new Error("Could not find ZIP EOCD in .npz");
        let cdEntries = tailDv.getUint16(eocdPos + 10, true);
        let cdSize = tailDv.getUint32(eocdPos + 12, true);
        let cdOffset = tailDv.getUint32(eocdPos + 16, true);
        if (eocdPos >= 20 && tailDv.getUint32(eocdPos - 20, true) === SIG_ZIP64_LOC) {
          const z64Off = Number(tailDv.getBigUint64(eocdPos - 12, true));
          const z64Bytes = await sliceBytes(blob, z64Off, Math.min(totalSize, z64Off + 56));
          const z64Dv = new DataView(z64Bytes.buffer, z64Bytes.byteOffset, z64Bytes.byteLength);
          if (z64Dv.getUint32(0, true) === SIG_ZIP64_EOCD) {
            cdEntries = Number(z64Dv.getBigUint64(32, true));
            cdSize = Number(z64Dv.getBigUint64(40, true));
            cdOffset = Number(z64Dv.getBigUint64(48, true));
          }
        }
        const cdBytes = await sliceBytes(blob, cdOffset, cdOffset + cdSize);
        const cdDv = new DataView(cdBytes.buffer, cdBytes.byteOffset, cdBytes.byteLength);
        const dec = new TextDecoder("utf-8");
        const entries = [];
        let ptr = 0;
        while (ptr + 46 <= cdBytes.length && entries.length < Math.max(cdEntries, 4096)) {
          if (cdDv.getUint32(ptr, true) !== SIG_CEN) break;
          const method = cdDv.getUint16(ptr + 10, true);
          let compSize = cdDv.getUint32(ptr + 20, true);
          let uncompSize = cdDv.getUint32(ptr + 24, true);
          const nameLen = cdDv.getUint16(ptr + 28, true);
          const extraLen = cdDv.getUint16(ptr + 30, true);
          const commentLen = cdDv.getUint16(ptr + 32, true);
          let locOffset = cdDv.getUint32(ptr + 42, true);
          const name = dec.decode(cdBytes.subarray(ptr + 46, ptr + 46 + nameLen));
          if (compSize === 0xffffffff || uncompSize === 0xffffffff || locOffset === 0xffffffff) {
            let ep = ptr + 46 + nameLen, eEnd = ep + extraLen;
            while (ep + 4 <= eEnd) {
              const hid = cdDv.getUint16(ep, true), hsz = cdDv.getUint16(ep + 2, true);
              if (hid === 0x0001) {
                let zp = ep + 4;
                if (uncompSize === 0xffffffff && zp + 8 <= ep + 4 + hsz) { uncompSize = Number(cdDv.getBigUint64(zp, true)); zp += 8; }
                if (compSize === 0xffffffff && zp + 8 <= ep + 4 + hsz) { compSize = Number(cdDv.getBigUint64(zp, true)); zp += 8; }
                if (locOffset === 0xffffffff && zp + 8 <= ep + 4 + hsz) { locOffset = Number(cdDv.getBigUint64(zp, true)); }
                break;
              }
              ep += 4 + hsz;
            }
          }
          entries.push({ name, method, compSize, uncompSize, locOffset });
          ptr += 46 + nameLen + extraLen + commentLen;
        }
        const wanted = entries.filter((e) => {
          if (!e.name.endsWith(".npy")) return false;
          const rawKey = e.name.slice(0, -4);
          if (rawKey.startsWith("m::") || rawKey.startsWith("v::") || rawKey.startsWith("v_outer::") || rawKey.startsWith("opt")) return false;
          const clean = rawKey.startsWith("p::") ? rawKey.slice(3) : rawKey;
          return clean === "embed0.Em" || clean === "posenc0.P" || clean === "out0.Wo" || clean.startsWith("attn") || clean.startsWith("ffn") || clean.startsWith("vision") || clean.startsWith("proprio") || clean.startsWith("motor");
        });
        const keepFp16Large = Boolean(ev.data.keepFp16Large);
        let maxFfnIdx = -1;
        for (const e of wanted) {
          const ck = e.name.slice(0, -4).replace(/^p::/, "");
          const m = /^ffn(\\d+)\\.W2$/.exec(ck);
          if (m) maxFfnIdx = Math.max(maxFfnIdx, Number(m[1]));
        }
        for (let idx = 0; idx < wanted.length; idx++) {
          const ent = wanted[idx];
          const locHdr = await sliceBytes(blob, ent.locOffset, Math.min(totalSize, ent.locOffset + 30));
          const locDv = new DataView(locHdr.buffer, locHdr.byteOffset, locHdr.byteLength);
          if (locDv.getUint32(0, true) !== SIG_LOC) throw new Error("Corrupt ZIP local header for " + ent.name);
          const lNameLen = locDv.getUint16(26, true), lExtraLen = locDv.getUint16(28, true);
          const dataStart = ent.locOffset + 30 + lNameLen + lExtraLen;
          const rawComp = await sliceBytes(blob, dataStart, dataStart + ent.compSize);
          const npyBytes = ent.method === 0 ? rawComp : await inflateRawBytes(rawComp);
          const rawKey = ent.name.slice(0, -4);
          const cleanKey = rawKey.startsWith("p::") ? rawKey.slice(3) : rawKey;
          const isFrozenTrunk = keepFp16Large && (
            /^attn\\d+\\.(Wq|Wk|Wv|Wo)$/.test(cleanKey) ||
            /^ffn\\d+\\.W1$/.test(cleanKey) ||
            (/^ffn\\d+\\.W2$/.test(cleanKey) && cleanKey !== ("ffn" + maxFfnIdx + ".W2"))
          );
          const parsed = parseNpyBytes(npyBytes, { ownBuffer: true, keepFp16: isFrozenTrunk });
          self.postMessage({
            type: "tensor",
            key: cleanKey,
            shape: parsed.shape,
            isFp16: parsed.data instanceof Uint16Array,
            buf: parsed.data.buffer,
            byteOffset: parsed.data.byteOffset,
            length: parsed.data.length,
            loaded: idx + 1,
            total: wanted.length,
          }, [parsed.data.buffer]);
        }
        self.postMessage({ type: "done" });
      } catch (err) {
        self.postMessage({ type: "error", message: String(err && err.message ? err.message : err) });
      }
    };
  `;

  try {
    const url = URL.createObjectURL(new Blob([workerSrc], { type: "text/javascript" }));
    return await new Promise((resolve, reject) => {
      const worker = new Worker(url);
      const tensors = {};
      const shapes = {};
      const cleanup = () => {
        try { worker.terminate(); } catch {}
        try { URL.revokeObjectURL(url); } catch {}
      };
      worker.onmessage = (ev) => {
        const msg = ev.data || {};
        if (msg.type === "tensor") {
          tensors[msg.key] = msg.isFp16
            ? new Uint16Array(msg.buf, msg.byteOffset, msg.length)
            : new Float32Array(msg.buf, msg.byteOffset, msg.length);
          shapes[msg.key] = msg.shape;
          if (typeof onProgress === "function") {
            onProgress({ loaded: msg.loaded, total: msg.total, name: msg.key });
          }
        } else if (msg.type === "done") {
          cleanup();
          resolve({ tensors, shapes });
        } else if (msg.type === "error") {
          cleanup();
          reject(new Error(msg.message || "Worker NPZ parse error"));
        }
      };
      worker.onerror = (err) => {
        cleanup();
        reject(err);
      };
      worker.postMessage({ blob: source, keepFp16Large: autoKeepFp16 });
    });
  } catch {
    return loadNpzTensors(source, onProgress, { keepFp16LargeMatrices: autoKeepFp16 });
  }
}

const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
    t[n] = c >>> 0;
  }
  return t;
})();

function crc32(u8) {
  let c = 0xffffffff;
  for (let i = 0; i < u8.length; i++) {
    c = CRC_TABLE[(c ^ u8[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

/**
 * Serialize `{ tensors, shapes }` back into an uncompressed `.npz` (`p::<name>.npy`) `Uint8Array` / `Blob`
 * compatible with `kindera_server.py`, `sel2metal`, and `bigbabytalk` DiLoCo!
 */
export function exportNpzBytes(tensors, shapes, { prefixP = true } = {}) {
  const keys = Object.keys(tensors).sort();
  const enc = new TextEncoder();
  const localParts = [];
  const centralParts = [];
  let offset = 0;

  for (const k of keys) {
    const fname = `${prefixP ? "p::" : ""}${k}.npy`;
    const fnameBytes = enc.encode(fname);
    const rawTensor = tensors[k] instanceof Uint16Array ? float16ToFloat32Array(tensors[k]) : tensors[k];
    const npy = encodeNpyFloat32(rawTensor, shapes[k]);
    const crc = crc32(npy);

    const loc = new Uint8Array(30 + fnameBytes.length);
    const ldv = new DataView(loc.buffer);
    ldv.setUint32(0, SIG_LOC, true);
    ldv.setUint16(4, 20, true);
    ldv.setUint16(8, 0, true); // method 0 = store
    ldv.setUint32(14, crc, true);
    ldv.setUint32(18, npy.byteLength, true);
    ldv.setUint32(22, npy.byteLength, true);
    ldv.setUint16(26, fnameBytes.length, true);
    loc.set(fnameBytes, 30);

    const cen = new Uint8Array(46 + fnameBytes.length);
    const cdv = new DataView(cen.buffer);
    cdv.setUint32(0, SIG_CEN, true);
    cdv.setUint16(4, 20, true);
    cdv.setUint16(6, 20, true);
    cdv.setUint16(10, 0, true);
    cdv.setUint32(16, crc, true);
    cdv.setUint32(20, npy.byteLength, true);
    cdv.setUint32(24, npy.byteLength, true);
    cdv.setUint16(28, fnameBytes.length, true);
    cdv.setUint32(42, offset, true);
    cen.set(fnameBytes, 46);

    localParts.push(loc, npy);
    centralParts.push(cen);
    offset += loc.byteLength + npy.byteLength;
  }

  const cdSize = centralParts.reduce((s, p) => s + p.byteLength, 0);
  const eocd = new Uint8Array(22);
  const edv = new DataView(eocd.buffer);
  edv.setUint32(0, SIG_EOCD, true);
  edv.setUint16(8, keys.length, true);
  edv.setUint16(10, keys.length, true);
  edv.setUint32(12, cdSize, true);
  edv.setUint32(16, offset, true);

  const total = offset + cdSize + 22;
  const out = new Uint8Array(total);
  let pos = 0;
  for (const p of localParts) { out.set(p, pos); pos += p.byteLength; }
  for (const p of centralParts) { out.set(p, pos); pos += p.byteLength; }
  out.set(eocd, pos);
  return out;
}
