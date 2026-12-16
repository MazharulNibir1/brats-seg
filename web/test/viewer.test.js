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
  const near = (actual, expected) =>
    actual.forEach((value, i) => assert.ok(Math.abs(value - expected[i]) < 1e-5, `${actual} vs ${expected}`));
  const [axial, coronal, sagittal] = oneScaleLayout(720, 240, [240, 240, 155], true);
  near(axial, [0, 0, 1 / 3, 1]);
  near(coronal, [1 / 3, 85 / 240, 1 / 3, 155 / 240]);
  near([sagittal[1] + sagittal[3]], [1]);
  // a taller canvas: the same scale, centred, still on one baseline
  const tall = oneScaleLayout(720, 480, [240, 240, 155], true);
  near([tall[0][1] + tall[0][3]], [tall[1][1] + tall[1][3]]);
  near([tall[0][2]], [tall[1][2]]);
  // a column: one left edge, heights in proportion
  const column = oneScaleLayout(240, 550, [240, 240, 155], false);
  assert.deepEqual(column.map((tile) => tile[0]), [0, 0, 0]);
  near(column.map((tile) => tile[3]), [240 / 550, 155 / 550, 155 / 550]);
});

test("never gives NiiVue overlapping tiles, at any canvas size", () => {
  // NiiVue's own check (LayoutManager validateCustomLayout); edge-to-edge tiles failed it by
  // rounding on 2,098 of these sizes, including a colleague's laptop.
  for (let width = 200; width <= 4000; width++) {
    for (const height of [150, 200, 240, 367, 401, 550, 733, 1200]) {
      const tiles = oneScaleLayout(width, height, [240, 240, 155], width >= height);
      for (let i = 0; i < 3; i++) {
        for (let j = i + 1; j < 3; j++) {
          const [l1, t1, w1, h1] = tiles[i];
          const [l2, t2, w2, h2] = tiles[j];
          const overlaps = l1 < l2 + w2 && l1 + w1 > l2 && t1 < t2 + h2 && t1 + h1 > t2;
          assert.ok(!overlaps, `${width} x ${height}: tile ${i} overlaps tile ${j}`);
        }
      }
    }
  }
});
