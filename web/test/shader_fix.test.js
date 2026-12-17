import assert from "node:assert/strict";
import { test } from "node:test";
import { fixArrayConstructors } from "../src/shader_fix.js";

// The relevant lines of ONNX Runtime Web 1.31.1's Conv3DNaive shader.
const CONV3D = `alias x_indices_t = array<u32, 5>;
alias w_indices_t = array<u32, 5>;
fn getX(d0 : u32, d1 : u32, d2 : u32, d3 : u32, d4 : u32) -> x_value_t {
  let aIndices = x_indices_t(d0, d1, d2, d3, d4);
  return get_x_by_indices(aIndices);
}
fn getW(d0 : u32, d1 : u32, d2 : u32, d3 : u32, d4 : u32) -> x_value_t {
  let aIndices = w_indices_t(d0, d1, d2, d3, d4);
  return get_w_by_indices(aIndices);
}
`;

test("replaces the five-value array constructors that Safari rejects", () => {
  const fixed = fixArrayConstructors(CONV3D);
  for (const type of ["x_indices_t", "w_indices_t"]) {
    assert.doesNotMatch(fixed, new RegExp(`\\b${type}\\(`));
    assert.match(fixed, new RegExp(`let aIndices = make_${type}\\(d0, d1, d2, d3, d4\\);`));
    assert.equal(fixed.split(`fn make_${type}(`).length, 2);
  }
});

test("leaves every other shader as it is", () => {
  const unused = "alias a_indices_t = array<u32, 5>;\nfn perm(i: a_indices_t)->a_indices_t {\n  var a: a_indices_t;\n  return a;\n}\n";
  const vector = "alias x_indices_t = vec3<u32>;\nlet indices = x_indices_t(batch, channel, h);\n";
  for (const code of [unused, vector]) assert.equal(fixArrayConstructors(code), code);
});
