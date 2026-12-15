import assert from "node:assert/strict";
import { test } from "node:test";
import { innermost, tumourCentre } from "../src/viewer.js";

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
