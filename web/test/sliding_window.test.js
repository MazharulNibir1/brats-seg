import assert from "node:assert/strict";
import { test } from "node:test";
import { brainBox, normalise, segment, windowStarts } from "../src/sliding_window.js";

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
