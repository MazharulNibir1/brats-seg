// The browser protocol, as src/brats_seg/engine/inference.py runs it in PyTorch: normalise each
// scan over the whole volume, crop to the brain box, run 128³ windows with constant blending,
// then sigmoid and threshold. Volumes are flat arrays with the first axis fastest (NIfTI order);
// windows are [channel, x, y, z] with the last axis fastest, as the ONNX model reads them.

/** In place, as MONAI's NormalizeIntensity(nonzero=True): non-zero voxels to zero mean and unit
 * (population) standard deviation; zeros stay zero. */
export function normalise(data) {
  let count = 0, sum = 0, squares = 0;
  for (const value of data) {
    if (value !== 0) { count++; sum += value; squares += value * value; }
  }
  if (count === 0) return;
  const mean = sum / count;
  const std = Math.sqrt(Math.max(squares / count - mean * mean, 0)) || 1;
  for (let i = 0; i < data.length; i++) if (data[i] !== 0) data[i] = (data[i] - mean) / std;
}

/** Smallest box around every non-zero voxel of any scan, widened evenly to `minimum` per axis,
 * as brain_box in src/brats_seg/data/transforms.py. Returns [[start, length] per axis]. */
export function brainBox(scans, dims, minimum) {
  const [X, Y] = dims;
  if (Math.min(...dims) < minimum) throw new Error(`the volume is smaller than ${minimum} voxels`);
  const low = [...dims], high = [-1, -1, -1];
  for (let i = 0; i < scans[0].length; i++) {
    if (!scans.some((scan) => scan[i] !== 0)) continue;
    const at = [i % X, Math.floor(i / X) % Y, Math.floor(i / (X * Y))];
    for (let axis = 0; axis < 3; axis++) {
      low[axis] = Math.min(low[axis], at[axis]);
      high[axis] = Math.max(high[axis], at[axis]);
    }
  }
  if (high[0] < 0) throw new Error("every scan is empty");
  return dims.map((size, axis) => {
    const used = high[axis] - low[axis] + 1;
    const length = Math.max(used, minimum);
    const start = Math.min(Math.max(low[axis] - Math.floor((length - used) / 2), 0), size - length);
    return [start, length];
  });
}

/** Window starts along one axis, as MONAI's sliding_window_inference places them. */
export function windowStarts(length, roi, overlap) {
  if (roi === length) return [0];
  const interval = Math.floor(roi * (1 - overlap)) || 1;
  const starts = [];
  for (let index = 0; ; index++) {
    const start = index * interval;
    starts.push(start - Math.max(start + roi - length, 0));
    if (start + roi >= length) return starts;
  }
}

/** Copy the roi³ window of four scans whose first voxel is `start` ([x, y, z]) into `window`,
 * [channel, x, y, z] with the last axis fastest. */
export function readWindow(scans, dims, start, roi, window = new Float32Array(4 * roi ** 3)) {
  const [X, Y] = dims;
  const [x0, y0, z0] = start;
  const size = roi ** 3;
  scans.forEach((scan, c) => {
    for (let i = 0; i < roi; i++) for (let j = 0; j < roi; j++) {
      const from = x0 + i + X * (y0 + j + Y * z0);
      const to = c * size + (i * roi + j) * roi;
      for (let k = 0; k < roi; k++) window[to + k] = scan[from + k * X * Y];
    }
  });
  return window;
}

/** Segment four normalised scans. `run(window)` takes a Float32Array [4, roi, roi, roi] and
 * resolves to logits [3, roi, roi, roi]. Returns one byte per voxel, NIfTI order, with bit r set
 * for region r (TC, WT, ET), and the number of windows. */
export async function segment(scans, dims, run, { roi, overlap, threshold, onWindow }) {
  const [X, Y] = dims;
  const box = brainBox(scans, dims, roi);
  const [[bx, BX], [by, BY], [bz, BZ]] = box;
  const boxVoxels = BX * BY * BZ;
  const sums = new Float32Array(3 * boxVoxels);
  const counts = new Uint8Array(boxVoxels);
  const starts = box.map(([, length]) => windowStarts(length, roi, overlap));
  const total = starts[0].length * starts[1].length * starts[2].length;
  const size = roi ** 3;
  const window = new Float32Array(4 * size);
  let done = 0;
  for (const x0 of starts[0]) for (const y0 of starts[1]) for (const z0 of starts[2]) {
    const logits = await run(readWindow(scans, dims, [bx + x0, by + y0, bz + z0], roi, window));
    for (let i = 0; i < roi; i++) for (let j = 0; j < roi; j++) {
      const from = (i * roi + j) * roi;
      const to = x0 + i + BX * (y0 + j + BY * z0);
      for (let k = 0; k < roi; k++) {
        const voxel = to + k * BX * BY;
        counts[voxel]++;
        for (let r = 0; r < 3; r++) sums[r * boxVoxels + voxel] += logits[r * size + from + k];
      }
    }
    onWindow?.(++done, total);
  }
  const mask = new Uint8Array(scans[0].length);
  for (let z = 0; z < BZ; z++) for (let y = 0; y < BY; y++) for (let x = 0; x < BX; x++) {
    const voxel = x + BX * (y + BY * z);
    let bits = 0;
    for (let r = 0; r < 3; r++) {
      const mean = sums[r * boxVoxels + voxel] / counts[voxel];
      if (1 / (1 + Math.exp(-mean)) >= threshold) bits |= 1 << r;
    }
    mask[bx + x + X * (by + y + Y * (bz + z))] = bits;
  }
  return { mask, windows: total };
}

const WT_BIT = 0b010;

/** Start of the roi³ window centred on the box around the predicted whole tumour, kept inside
 * the volume; the same rule as tumour_window in src/brats_seg/xai/explain.py. */
export function tumourWindow(mask, dims, roi) {
  const [X, Y] = dims;
  const low = [...dims], high = [-1, -1, -1];
  for (let i = 0; i < mask.length; i++) {
    if (!(mask[i] & WT_BIT)) continue;
    const at = [i % X, Math.floor(i / X) % Y, Math.floor(i / (X * Y))];
    for (let axis = 0; axis < 3; axis++) {
      low[axis] = Math.min(low[axis], at[axis]);
      high[axis] = Math.max(high[axis], at[axis]);
    }
  }
  if (high[0] < 0) throw new Error("no tumour was predicted, so there is nothing to occlude");
  return dims.map((size, axis) =>
    Math.min(Math.max(Math.floor((low[axis] + high[axis] + 1) / 2) - roi / 2, 0), size - roi));
}

/** Modality occlusion (reports/design.md, section 5) on the window `tumourWindow` places: the
 * mean probability of each region over its predicted voxels there, with all four scans and with
 * each scan in turn set to zero, its brain mean after normalisation. 1 + 4 window passes.
 * Returns {start, base: [region], drop: [scan][region]}, null where a region has no voxels. */
export async function occlusion(scans, dims, mask, run, roi, onWindow) {
  const [X, Y] = dims;
  const start = tumourWindow(mask, dims, roi);
  const size = roi ** 3;
  const inside = new Uint8Array(size); // mask bits in the window, last axis fastest
  for (let i = 0; i < roi; i++) for (let j = 0; j < roi; j++) for (let k = 0; k < roi; k++) {
    inside[(i * roi + j) * roi + k] =
      mask[start[0] + i + X * (start[1] + j + Y * (start[2] + k))];
  }
  const window = readWindow(scans, dims, start, roi);
  const meanProbability = async (input) => {
    const logits = await run(input);
    return [0, 1, 2].map((r) => {
      let sum = 0, count = 0;
      for (let v = 0; v < size; v++) {
        if (inside[v] & (1 << r)) { sum += 1 / (1 + Math.exp(-logits[r * size + v])); count++; }
      }
      return count ? sum / count : null;
    });
  };
  const base = await meanProbability(window);
  onWindow?.(1, 5);
  const drop = [];
  for (let c = 0; c < 4; c++) {
    const occluded = window.slice();
    occluded.fill(0, c * size, (c + 1) * size);
    const probability = await meanProbability(occluded);
    drop.push(base.map((p, r) => (p === null ? null : p - probability[r])));
    onWindow?.(c + 2, 5);
  }
  return { start, base, drop };
}
