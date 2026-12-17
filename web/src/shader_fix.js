// Safari's WebGPU, which every iPhone and iPad browser uses, rejects the Metal code it makes from
// a WGSL array constructor with five values. ONNX Runtime Web 1.31.1 writes two in its Conv3D
// shader (x_indices_t(d0, d1, d2, d3, d4), and the same for w), so the first run fails there.
// Filling the array one element at a time, as ONNX Runtime's other shaders do, means the same.

/** `code` with every constructor of a named array<u32, 5> type replaced by a function. */
export function fixArrayConstructors(code) {
  let helpers = "";
  for (const [, type] of code.matchAll(/\balias\s+(\w+)\s*=\s*array<u32,\s*5>\s*;/g)) {
    const fixed = code.replace(new RegExp(`\\b${type}\\s*\\((?!\\s*\\))`, "g"), `make_${type}(`);
    if (fixed === code) continue;
    code = fixed;
    helpers += `
fn make_${type}(a : u32, b : u32, c : u32, d : u32, e : u32) -> ${type} {
  var indices : ${type};
  indices[0] = a;
  indices[1] = b;
  indices[2] = c;
  indices[3] = d;
  indices[4] = e;
  return indices;
}
`;
  }
  return code + helpers;
}

/** Apply the fix to every shader made in this thread. Call once, before creating a session. */
export function installShaderFix() {
  const device = globalThis.GPUDevice?.prototype;
  if (!device) return;
  const create = device.createShaderModule;
  device.createShaderModule = function (descriptor) {
    return create.call(this, { ...descriptor, code: fixArrayConstructors(descriptor.code) });
  };
}
