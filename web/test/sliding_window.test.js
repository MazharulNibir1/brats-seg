import assert from "node:assert/strict";
import { test } from "node:test";
import { brainBox, normalise, occlusion, segment, tumourWindow, windowStarts } from "../src/sliding_window.js";

test("places windows as MONAI does", () => {
  assert.deepEqual(windowStarts(128, 128, 0.5), [0]);
  assert.deepEqual(windowStarts(155, 128, 0.5), [0, 27]);
  assert.deepEqual(windowStarts(192, 128, 0.5), [0, 64]);
  assert.deepEqual(windowStarts(240, 128, 0.5), [0, 64, 112]);
});

test("normalises non-zero voxels only", () => {
  const data = new Float32Array([0, 1, 3, 0]);
  normalise(data);
  assert.deepEqual([...data], [0, -1, 1, 0]);
});

test("widens the brain box evenly and keeps it inside the volume", () => {
  const dims = [10, 9, 8];
  const scan = new Float32Array(720);
  scan[2 + 10 * (3 + 9 * 7)] = 1; // x 2, y 3, z 7
  scan[3 + 10 * (4 + 9 * 7)] = 1; // x 3, y 4, z 7
  assert.deepEqual(brainBox([scan, new Float32Array(720)], dims, 4), [[1, 4], [2, 4], [4, 4]]);
});

test("feeds windows with the last axis fastest and blends them back", async () => {
  const dims = [10, 9, 8];
  const voxels = 720;
  const scans = Array.from({ length: 4 }, () => new Float32Array(voxels));
  const signs = new Float32Array(voxels);
  for (let z = 1; z < 7; z++) for (let y = 1; y < 8; y++) for (let x = 1; x < 9; x++) {
    const i = x + 10 * (y + 9 * z);
    signs[i] = Math.sin(x + 3 * y + 7 * z) || 1; // differs along every axis
    for (const scan of scans) scan[i] = signs[i];
    scans[1][i] = -signs[i];
  }
  const seen = [];
  const run = async (window) => {
    seen.push(window.length);
    return window.slice(0, 3 * 4 ** 3); // logits: region r is scan r
  };
  const options = { roi: 4, overlap: 0.5, threshold: 0.5 };
  const { mask, windows } = await segment(scans, dims, run, options);
  assert.equal(windows, 3 * 3 * 2);
  assert.deepEqual(new Set(seen), new Set([4 * 4 ** 3]));
  for (let i = 0; i < voxels; i++) {
    const expected = signs[i] > 0 ? 0b101 : signs[i] < 0 ? 0b010 : 0;
    assert.equal(mask[i], expected, `voxel ${i}`);
  }
});

test("centres the occlusion window on the predicted tumour and measures each scan's drop", async () => {
  const dims = [10, 9, 8];
  const mask = new Uint8Array(720);
  mask[6 + 10 * (1 + 9 * 7)] = 0b111; // x 6, y 1, z 7
  mask[8 + 10 * (2 + 9 * 7)] = 0b010; // x 8, y 2, z 7
  assert.deepEqual(tumourWindow(mask, dims, 4), [5, 0, 4]);
  assert.throws(() => tumourWindow(new Uint8Array(720), dims, 4), /no tumour/);

  const scans = Array.from({ length: 4 }, (_, c) => new Float32Array(720).fill(c + 1));
  // Logits of every region: the sum of the four channels at each voxel.
  const run = async (window) => {
    const size = 4 ** 3;
    const logits = new Float32Array(3 * size);
    for (let v = 0; v < size; v++) {
      const sum = window[v] + window[size + v] + window[2 * size + v] + window[3 * size + v];
      logits[v] = logits[size + v] = logits[2 * size + v] = sum;
    }
    return logits;
  };
  const passes = [];
  const result = await occlusion(scans, dims, mask, run, 4, (done) => passes.push(done));
  assert.deepEqual(passes, [1, 2, 3, 4, 5]);
  const sigmoid = (x) => 1 / (1 + Math.exp(-x));
  assert.ok(Math.abs(result.base[0] - sigmoid(10)) < 1e-6);
  for (let c = 0; c < 4; c++) {
    assert.ok(Math.abs(result.drop[c][1] - (sigmoid(10) - sigmoid(10 - c - 1))) < 1e-6);
  }
});
