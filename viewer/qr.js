// Minimal ISO/IEC 18004 QR Code encoder (Byte mode, ECC Level M, Versions 1–10).
// Supports UTF-8 payloads up to 213 bytes with zero external dependencies.

// [totalCodewords, ecPerBlock, g1Blocks, g1Data, g2Blocks, g2Data, alignmentCenters]
const VERSIONS = [
  null,
  [26, 10, 1, 16, 0, 0, []],
  [44, 16, 1, 28, 0, 0, [6, 18]],
  [70, 26, 1, 44, 0, 0, [6, 22]],
  [100, 18, 2, 32, 0, 0, [6, 26]],
  [134, 24, 2, 43, 0, 0, [6, 30]],
  [172, 16, 4, 27, 0, 0, [6, 34]],
  [196, 18, 4, 31, 0, 0, [6, 22, 38]],
  [242, 22, 2, 38, 2, 39, [6, 24, 42]],
  [292, 22, 3, 36, 2, 37, [6, 26, 46]],
  [346, 26, 4, 43, 1, 44, [6, 28, 50]],
];

// GF(256) with primitive polynomial x^8 + x^4 + x^3 + x^2 + 1 (0x11d).
const GF_EXP = new Uint8Array(512);
const GF_LOG = new Uint8Array(256);
for (let i = 0, x = 1; i < 255; i++) {
  GF_EXP[i] = x;
  GF_EXP[i + 255] = x;
  GF_LOG[x] = i;
  x = x & 0x80 ? (x << 1) ^ 0x11d : x << 1;
}

function gfMul(a, b) {
  return a === 0 || b === 0 ? 0 : GF_EXP[GF_LOG[a] + GF_LOG[b]];
}

function rsGenerator(degree) {
  let poly = new Uint8Array([1]);
  for (let i = 0; i < degree; i++) {
    const next = new Uint8Array(poly.length + 1);
    const root = GF_EXP[i];
    for (let j = 0; j < poly.length; j++) {
      next[j] ^= poly[j];
      next[j + 1] ^= gfMul(poly[j], root);
    }
    poly = next;
  }
  return poly;
}

function rsEncode(data, ecCount) {
  const gen = rsGenerator(ecCount);
  const rem = new Uint8Array(ecCount);
  for (const byte of data) {
    const factor = byte ^ rem[0];
    rem.copyWithin(0, 1);
    rem[ecCount - 1] = 0;
    if (factor !== 0) {
      for (let j = 0; j < ecCount; j++) rem[j] ^= gfMul(gen[j + 1], factor);
    }
  }
  return rem;
}

function pickVersion(byteLen) {
  for (let v = 1; v < VERSIONS.length; v++) {
    const [, , g1b, g1d, g2b, g2d] = VERSIONS[v];
    const dataBytes = g1b * g1d + g2b * g2d;
    const headerBits = 4 + (v < 10 ? 8 : 16);
    const cap = Math.floor((dataBytes * 8 - headerBits) / 8);
    if (byteLen <= cap) return v;
  }
  throw new Error("URL 太长，超出二维码容量");
}

function buildCodewords(bytes, ver) {
  const [, ecPerBlock, g1b, g1d, g2b, g2d] = VERSIONS[ver];
  const totalData = g1b * g1d + g2b * g2d;
  const bits = [];
  const push = (val, len) => {
    for (let i = len - 1; i >= 0; i--) bits.push((val >>> i) & 1);
  };
  push(0b0100, 4); // Byte mode
  push(bytes.length, ver < 10 ? 8 : 16);
  for (const b of bytes) push(b, 8);
  const maxBits = totalData * 8;
  push(0, Math.min(4, maxBits - bits.length));
  while (bits.length % 8 !== 0) bits.push(0);

  const data = new Uint8Array(totalData);
  let di = 0;
  for (let i = 0; i < bits.length; i += 8) {
    let v = 0;
    for (let j = 0; j < 8; j++) v = (v << 1) | bits[i + j];
    data[di++] = v;
  }
  for (let p = 0; di < totalData; p++) data[di++] = p % 2 === 0 ? 0xec : 0x11;

  // Split into RS blocks, compute EC, then interleave data + EC.
  const dataBlocks = [];
  const ecBlocks = [];
  let off = 0;
  for (let i = 0; i < g1b; i++, off += g1d) {
    const blk = data.subarray(off, off + g1d);
    dataBlocks.push(blk);
    ecBlocks.push(rsEncode(blk, ecPerBlock));
  }
  for (let i = 0; i < g2b; i++, off += g2d) {
    const blk = data.subarray(off, off + g2d);
    dataBlocks.push(blk);
    ecBlocks.push(rsEncode(blk, ecPerBlock));
  }

  const out = [];
  const maxDataLen = Math.max(g1d, g2d);
  for (let i = 0; i < maxDataLen; i++) {
    for (const blk of dataBlocks) if (i < blk.length) out.push(blk[i]);
  }
  for (let i = 0; i < ecPerBlock; i++) {
    for (const blk of ecBlocks) out.push(blk[i]);
  }
  return out;
}

function makeMatrix(ver) {
  const size = ver * 4 + 17;
  const mod = new Uint8Array(size * size);
  const fn = new Uint8Array(size * size);
  const setFn = (x, y, dark) => {
    if (x < 0 || y < 0 || x >= size || y >= size) return;
    mod[y * size + x] = dark ? 1 : 0;
    fn[y * size + x] = 1;
  };

  // Finder patterns + separators.
  const finder = (cx, cy) => {
    for (let dy = -4; dy <= 4; dy++) {
      for (let dx = -4; dx <= 4; dx++) {
        const d = Math.max(Math.abs(dx), Math.abs(dy));
        setFn(cx + dx, cy + dy, d !== 2 && d !== 4);
      }
    }
  };
  finder(3, 3);
  finder(size - 4, 3);
  finder(3, size - 4);

  // Timing patterns.
  for (let i = 8; i < size - 8; i++) {
    setFn(i, 6, i % 2 === 0);
    setFn(6, i, i % 2 === 0);
  }

  // Alignment patterns (skip only the 3 corners occupied by finder patterns).
  const aligns = VERSIONS[ver][6];
  const lastA = aligns.length - 1;
  for (let iy = 0; iy < aligns.length; iy++) {
    for (let ix = 0; ix < aligns.length; ix++) {
      if ((ix === 0 && iy === 0) || (ix === 0 && iy === lastA) || (ix === lastA && iy === 0)) continue;
      const cx = aligns[ix];
      const cy = aligns[iy];
      for (let dy = -2; dy <= 2; dy++) {
        for (let dx = -2; dx <= 2; dx++) {
          const d = Math.max(Math.abs(dx), Math.abs(dy));
          setFn(cx + dx, cy + dy, d !== 1);
        }
      }
    }
  }

  // Reserve format info + dark module.
  for (let i = 0; i <= 8; i++) {
    if (i !== 6) {
      setFn(8, i, false);
      setFn(i, 8, false);
    }
  }
  for (let i = 0; i < 8; i++) {
    setFn(size - 1 - i, 8, false);
    if (i < 7) setFn(8, size - 1 - i, false);
  }
  setFn(8, size - 8, true);

  // Version info for v >= 7.
  if (ver >= 7) {
    let rem = ver;
    for (let i = 0; i < 12; i++) rem = (rem << 1) ^ ((rem >>> 11) * 0x1f25);
    const bits = (ver << 12) | rem;
    for (let i = 0; i < 18; i++) {
      const dark = ((bits >>> i) & 1) === 1;
      const a = size - 11 + (i % 3);
      const b = Math.floor(i / 3);
      setFn(a, b, dark);
      setFn(b, a, dark);
    }
  }

  return { size, mod, fn };
}

function writeFormat(size, mod, mask) {
  // ECC Level M = 0b00.
  const data = (0b00 << 3) | mask;
  let rem = data;
  for (let i = 0; i < 10; i++) rem = (rem << 1) ^ ((rem >>> 9) * 0x537);
  const bits = ((data << 10) | rem) ^ 0x5412;
  const bit = (i) => ((bits >>> i) & 1);

  for (let i = 0; i <= 5; i++) mod[i * size + 8] = bit(i);
  mod[7 * size + 8] = bit(6);
  mod[8 * size + 8] = bit(7);
  mod[8 * size + 7] = bit(8);
  for (let i = 9; i < 15; i++) mod[8 * size + (14 - i)] = bit(i);

  for (let i = 0; i < 8; i++) mod[8 * size + (size - 1 - i)] = bit(i);
  for (let i = 8; i < 15; i++) mod[(size - 15 + i) * size + 8] = bit(i);
  mod[(size - 8) * size + 8] = 1;
}

const MASKS = [
  (x, y) => (x + y) % 2 === 0,
  (x, y) => y % 2 === 0,
  (x, y) => x % 3 === 0,
  (x, y) => (x + y) % 3 === 0,
  (x, y) => (Math.floor(y / 2) + Math.floor(x / 3)) % 2 === 0,
  (x, y) => ((x * y) % 2) + ((x * y) % 3) === 0,
  (x, y) => (((x * y) % 2) + ((x * y) % 3)) % 2 === 0,
  (x, y) => (((x + y) % 2) + ((x * y) % 3)) % 2 === 0,
];

function penalty(size, mod) {
  let score = 0;
  // Rule 1: adjacent modules in row/col of same color.
  for (let y = 0; y < size; y++) {
    let run = 1;
    for (let x = 1; x < size; x++) {
      if (mod[y * size + x] === mod[y * size + x - 1]) {
        if (++run === 5) score += 3;
        else if (run > 5) score += 1;
      } else run = 1;
    }
  }
  for (let x = 0; x < size; x++) {
    let run = 1;
    for (let y = 1; y < size; y++) {
      if (mod[y * size + x] === mod[(y - 1) * size + x]) {
        if (++run === 5) score += 3;
        else if (run > 5) score += 1;
      } else run = 1;
    }
  }
  // Rule 2: 2x2 blocks.
  for (let y = 0; y < size - 1; y++) {
    for (let x = 0; x < size - 1; x++) {
      const c = mod[y * size + x];
      if (c === mod[y * size + x + 1] && c === mod[(y + 1) * size + x] && c === mod[(y + 1) * size + x + 1]) {
        score += 3;
      }
    }
  }
  // Rule 3: finder-like 1:1:3:1:1 patterns (10111010000 or 00001011101).
  const matchP3 = (get, i) => {
    const a = get(i) && !get(i + 1) && get(i + 2) && get(i + 3) && get(i + 4) && !get(i + 5) && get(i + 6);
    if (!a) return false;
    const rightQuiet = i + 10 < size && !get(i + 7) && !get(i + 8) && !get(i + 9) && !get(i + 10);
    const leftQuiet = i >= 4 && !get(i - 1) && !get(i - 2) && !get(i - 3) && !get(i - 4);
    return rightQuiet || leftQuiet;
  };
  for (let y = 0; y < size; y++) {
    const row = (x) => mod[y * size + x];
    for (let x = 0; x <= size - 7; x++) if (matchP3(row, x)) score += 40;
  }
  for (let x = 0; x < size; x++) {
    const col = (y) => mod[y * size + x];
    for (let y = 0; y <= size - 7; y++) if (matchP3(col, y)) score += 40;
  }
  // Rule 4: dark ratio balance.
  let dark = 0;
  for (let i = 0; i < mod.length; i++) dark += mod[i];
  const k = Math.floor(Math.abs((dark * 100) / mod.length - 50) / 5);
  return score + k * 10;
}

export function encodeQR(text) {
  const bytes = new TextEncoder().encode(text);
  const ver = pickVersion(bytes.length);
  const codewords = buildCodewords(bytes, ver);
  const { size, mod: base, fn } = makeMatrix(ver);

  // Place data bits in upward/downward 2-column zig-zag.
  let bitIdx = 0;
  const totalBits = codewords.length * 8;
  for (let right = size - 1; right >= 1; right -= 2) {
    if (right === 6) right = 5;
    const upward = ((right + 1) & 2) === 0;
    for (let vert = 0; vert < size; vert++) {
      const y = upward ? size - 1 - vert : vert;
      for (let j = 0; j < 2; j++) {
        const x = right - j;
        if (fn[y * size + x]) continue;
        let dark = 0;
        if (bitIdx < totalBits) {
          dark = (codewords[bitIdx >>> 3] >>> (7 - (bitIdx & 7))) & 1;
          bitIdx++;
        }
        base[y * size + x] = dark;
      }
    }
  }

  let bestMod = null;
  let bestScore = Infinity;
  for (let m = 0; m < 8; m++) {
    const candidate = base.slice();
    const maskFn = MASKS[m];
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        if (!fn[y * size + x] && maskFn(x, y)) candidate[y * size + x] ^= 1;
      }
    }
    writeFormat(size, candidate, m);
    const s = penalty(size, candidate);
    if (s < bestScore) {
      bestScore = s;
      bestMod = candidate;
    }
  }
  return { size, modules: bestMod };
}

export function drawQR(ctx, text, x, y, pxSize, fg = "#111111", bg = "#ffffff") {
  const { size, modules } = encodeQR(text);
  const quiet = 4;
  const total = size + quiet * 2;
  const cell = Math.max(1, Math.floor(pxSize / total));
  const drawn = cell * size;
  const ox = Math.floor(x + (pxSize - drawn) / 2);
  const oy = Math.floor(y + (pxSize - drawn) / 2);
  ctx.fillStyle = bg;
  ctx.fillRect(x, y, pxSize, pxSize);
  ctx.fillStyle = fg;
  for (let r = 0; r < size; r++) {
    for (let c = 0; c < size; c++) {
      if (modules[r * size + c]) {
        ctx.fillRect(ox + c * cell, oy + r * cell, cell, cell);
      }
    }
  }
}
