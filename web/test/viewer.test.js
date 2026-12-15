import assert from "node:assert/strict";
import { test } from "node:test";
import { innermost, oneScaleLayout, regionVolumes, tumourCentre } from "../src/viewer.js";

test("labels each voxel with its innermost region", () => {
  // mask bits: 1 TC, 2 WT, 4 ET
  assert.deepEqual([...innermost(Uint8Array.from([0, 0b010, 0b011, 0b111]))], [0, 1, 2, 3]);
});

test("centres on the mean whole-tumour voxel, first axis fastest", () => {
  const dims = [4, 3, 2];
  const mask = new Uint8Array(24);
  mask[1 + 4 * (2 + 3 * 1)] = 0b010; // voxel (1, 2, 1)
  mask[3 + 4 * (0 + 3 * 1)] = 0b011; // voxel (3, 0, 1)
  mask[0] = 0b001; // tumour core bit alone is not whole tumour
  assert.deepEqual(tumourCentre(mask, dims), [2, 1, 1]);
  assert.equal(tumourCentre(new Uint8Array(24), dims), null);
});

test("measures each region's volume in ml", () => {
  const mask = Uint8Array.from([0b011, 0b111, 0b010, 0]);
  assert.deepEqual(regionVolumes(mask, [1, 1, 2]), { TC: 0.004, WT: 0.006, ET: 0.002 });
});

test("lays the three planes out at one scale on one baseline", () => {
  // BraTS: 240 x 240 x 155 mm; a 3:1 canvas fits the row exactly
  const [axial, coronal, sagittal] = oneScaleLayout(720, 240, [240, 240, 155], true);
  assert.deepEqual(axial, [0, 0, 1 / 3, 1]);
  assert.deepEqual(coronal, [1 / 3, 85 / 240, 1 / 3, 155 / 240]);
  assert.equal(sagittal[1] + sagittal[3], 1);
  // a taller canvas: the same scale, centred, still on one baseline
  const tall = oneScaleLayout(720, 480, [240, 240, 155], true);
  assert.equal(tall[0][1] + tall[0][3], tall[1][1] + tall[1][3]);
  assert.equal(tall[0][2], tall[1][2]);
  // a column: one left edge, heights in proportion
  const column = oneScaleLayout(240, 550, [240, 240, 155], false);
  assert.deepEqual(column.map((tile) => tile[0]), [0, 0, 0]);
  assert.deepEqual(column.map((tile) => tile[3] * 550), [240, 155, 155]);
});
