/**
 * Pure-JS Byte-Level BPE Tokenizer (`web/bpe.mjs`) — 100% bit-exact with `bigbabytalk/bpe.py`.
 *
 * - Complete 256-byte base alphabet (`0..255`) + learned `merges` (`[left, right, new_id]`).
 * - GPT-2-style `PRETOKEN_RE` partition so merges never cross word/punctuation boundaries.
 * - Surrogate-safe UTF-8 normalization (`toWellFormed()`) so lone UTF-16 surrogates never throw.
 */

const PRETOKEN_RE = /'(?:s|t|re|ve|m|ll|d)| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+/g;

const FOLD_MAP = [
  ["\u201c", '"'], ["\u201d", '"'], ["\x93", '"'], ["\x94", '"'],
  ["\u2018", "'"], ["\u2019", "'"], ["\x92", "'"], ["`", "'"],
  ["\u2013", "-"], ["\u2014", "-"], ["\u2026", "..."],
  ["\u00e9", "e"], ["\u00f1", "n"],
];

export function sanitizeText(raw) {
  let s = String(raw ?? "");
  if (typeof s.toWellFormed === "function") s = s.toWellFormed();
  for (const [a, b] of FOLD_MAP) {
    if (s.includes(a)) s = s.split(a).join(b);
  }
  return s.replace(/\r\n/g, "\n");
}

export function pretokenize(text) {
  if (!text) return [];
  return text.match(PRETOKEN_RE) || [];
}

function mergePairInSeq(seq, a, b, newId) {
  const out = [];
  const n = seq.length;
  let i = 0;
  while (i < n) {
    if (i + 1 < n && seq[i] === a && seq[i + 1] === b) {
      out.push(newId);
      i += 2;
    } else {
      out.push(seq[i]);
      i += 1;
    }
  }
  return out;
}

export class BPETokenizer {
  constructor(spec) {
    const merges = Array.isArray(spec?.merges) ? spec.merges : [];
    this.merges = merges;
    this.tokenBytes = new Array(256 + merges.length);
    for (let b = 0; b < 256; b++) {
      this.tokenBytes[b] = new Uint8Array([b]);
    }
    // Pack pair key `(a << 16) | b` -> `{ rank, id }` for O(1) lookup
    this._mergeRanks = new Map();
    for (let rank = 0; rank < merges.length; rank++) {
      const [a, b, nid] = merges[rank];
      const expectedId = 256 + rank;
      const id = typeof nid === "number" ? nid : expectedId;
      const la = this.tokenBytes[a];
      const rb = this.tokenBytes[b];
      const joined = new Uint8Array(la.length + rb.length);
      joined.set(la, 0);
      joined.set(rb, la.length);
      this.tokenBytes[id] = joined;
      this._mergeRanks.set((a << 16) | b, { rank, id });
    }
    this.vocabSize = this.tokenBytes.length;
    this._wordCache = new Map();
    this._utf8Enc = new TextEncoder();
    this._utf8Dec = new TextDecoder("utf-8", { fatal: false });
  }

  _encodePiece(piece) {
    const hit = this._wordCache.get(piece);
    if (hit !== undefined) return hit;
    let ids = Array.from(this._utf8Enc.encode(piece));
    const ranks = this._mergeRanks;
    while (ids.length >= 2) {
      let bestRank = 1e9;
      let bestA = -1;
      let bestB = -1;
      let bestId = -1;
      for (let k = 0; k < ids.length - 1; k++) {
        const key = (ids[k] << 16) | ids[k + 1];
        const info = ranks.get(key);
        if (info !== undefined && info.rank < bestRank) {
          bestRank = info.rank;
          bestA = ids[k];
          bestB = ids[k + 1];
          bestId = info.id;
        }
      }
      if (bestId < 0) break;
      ids = mergePairInSeq(ids, bestA, bestB, bestId);
    }
    const frozen = Int32Array.from(ids);
    if (this._wordCache.size < 100_000) {
      this._wordCache.set(piece, frozen);
    }
    return frozen;
  }

  encode(text) {
    const clean = sanitizeText(text);
    if (!clean) return [];
    const pieces = pretokenize(clean);
    const out = [];
    for (const p of pieces) {
      const sub = this._encodePiece(p);
      for (let i = 0; i < sub.length; i++) out.push(sub[i]);
    }
    return out;
  }

  decode(ids) {
    if (!ids || !ids.length) return "";
    let totalBytes = 0;
    const chunks = [];
    for (let i = 0; i < ids.length; i++) {
      const tid = ids[i] | 0;
      const tb = tid >= 0 && tid < this.tokenBytes.length ? this.tokenBytes[tid] : null;
      if (tb) {
        chunks.push(tb);
        totalBytes += tb.length;
      }
    }
    const buf = new Uint8Array(totalBytes);
    let off = 0;
    for (const c of chunks) {
      buf.set(c, off);
      off += c.length;
    }
    return this._utf8Dec.decode(buf);
  }
}
