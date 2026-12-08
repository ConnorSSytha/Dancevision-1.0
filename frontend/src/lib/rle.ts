/**
 * Decode SAM 2 mask run-length encoding (see backend/app/schemas/segmentation.py):
 * row-major, runs alternate starting with zeros (first run may be 0).
 */
export function decodeRle(counts: readonly number[], width: number, height: number): Uint8Array {
  const out = new Uint8Array(width * height);
  let pos = 0;
  let val = 0;
  for (const run of counts) {
    if (val === 1) out.fill(1, pos, Math.min(pos + run, out.length));
    pos += run;
    val ^= 1;
  }
  return out;
}

/** Encode a binary mask (row-major) with the same convention (used in tests). */
export function encodeRle(mask: ArrayLike<number>): number[] {
  const counts: number[] = [];
  let val = 0;
  let run = 0;
  for (let i = 0; i < mask.length; i++) {
    const v = mask[i] ? 1 : 0;
    if (v === val) run++;
    else {
      counts.push(run);
      run = 1;
      val = v;
    }
  }
  counts.push(run);
  return counts;
}

/** RGBA ImageData-compatible buffer tinting mask pixels with a color. */
export function maskToRgba(mask: Uint8Array, rgb: [number, number, number], alpha = 110): Uint8ClampedArray {
  const out = new Uint8ClampedArray(mask.length * 4);
  for (let i = 0; i < mask.length; i++) {
    if (!mask[i]) continue;
    const o = i * 4;
    out[o] = rgb[0];
    out[o + 1] = rgb[1];
    out[o + 2] = rgb[2];
    out[o + 3] = alpha;
  }
  return out;
}
