import assert from "node:assert/strict";
import { test } from "node:test";
import { matchScans } from "../src/nifti.js";

const CHANNELS = ["t2f", "t1c", "t1n", "t2w"];

test("matches BraTS 2023 and 2021 names by suffix, in channel order", () => {
  const names = ["case-t2w.nii.gz", "case-t1c.nii.gz", "case-t2f.nii.gz", "case-t1n.nii"];
  assert.deepEqual(matchScans(names, CHANNELS), [2, 1, 3, 0]);
  const old = ["x_t1.nii.gz", "x_T1CE.nii.gz", "x_flair.nii.gz", "x_t2.nii.gz"];
  assert.deepEqual(matchScans(old, CHANNELS), [2, 1, 0, 3]);
});

test("leaves unmatched and ambiguous channels to the user", () => {
  const names = ["a-t2f.nii.gz", "b-t2f.nii.gz", "t1c.nii.gz", "scan3.nii.gz"];
  assert.deepEqual(matchScans(names, CHANNELS), [-1, -1, -1, -1]);
});
