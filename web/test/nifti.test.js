import assert from "node:assert/strict";
import { test } from "node:test";
import { checkGrid, readNifti } from "../src/nifti.js";

// A 3x2x2 int16 volume whose voxel (x, y, z) stores 100x + 10y + z, first axis fastest.
function nifti({ slope = 0, inter = 0, littleEndian = true } = {}) {
  const dims = [3, 2, 2];
  const view = new DataView(new ArrayBuffer(352 + 2 * 12));
  view.setInt32(0, 348, littleEndian);
  [3, ...dims, 1, 1, 1, 1].forEach((size, i) => view.setInt16(40 + 2 * i, size, littleEndian));
  view.setInt16(70, 4, littleEndian);
  [1, 1, 1.5, 2].forEach((mm, i) => view.setFloat32(76 + 4 * i, mm, littleEndian));
  view.setFloat32(108, 352, littleEndian);
  view.setFloat32(112, slope, littleEndian);
  view.setFloat32(116, inter, littleEndian);
  let i = 0;
  for (let z = 0; z < 2; z++) for (let y = 0; y < 2; y++) for (let x = 0; x < 3; x++) {
    view.setInt16(352 + 2 * i++, 100 * x + 10 * y + z, littleEndian);
  }
  return view.buffer;
}

async function gzip(buffer) {
  const stream = new Blob([buffer]).stream().pipeThrough(new CompressionStream("gzip"));
  return new Response(stream).arrayBuffer();
}

test("keeps the first axis fastest", async () => {
  const { dims, spacing, data } = await readNifti(nifti());
  assert.deepEqual(dims, [3, 2, 2]);
  assert.deepEqual(spacing, [1, 1.5, 2]);
  assert.deepEqual([...data.slice(0, 4)], [0, 100, 200, 10]);
  assert.equal(data[2 + 3 * (1 + 2 * 1)], 211);
});

test("reads gzip, big-endian files and the header scaling", async () => {
  const plain = await readNifti(nifti());
  assert.deepEqual((await readNifti(await gzip(nifti()))).data, plain.data);
  assert.deepEqual((await readNifti(nifti({ littleEndian: false }))).data, plain.data);
  const scaled = await readNifti(nifti({ slope: 2, inter: 1 }));
  assert.deepEqual([...scaled.data.slice(0, 2)], [1, 201]);
});

test("rejects other files and grids", async () => {
  await assert.rejects(readNifti(new ArrayBuffer(400)), /not a NIfTI-1/);
  const volume = await readNifti(nifti());
  assert.throws(() => checkGrid([volume]), /expected 240x240x155 voxels/);
  assert.throws(() => checkGrid([volume], [3, 2, 2], [1, 1, 1]), /mm voxels/);
  checkGrid([volume], [3, 2, 2], [1, 1.5, 2]);
});
