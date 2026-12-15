// Read a NIfTI-1 volume (.nii or .nii.gz) into Float32 voxels with the header scaling applied.
// Voxels keep the file's order: the first axis is fastest, the opposite of a PyTorch tensor
// (reports/design.md, "Parity trap"). Nothing is reoriented.

const READERS = {
  2: [Uint8Array, 1],
  4: [Int16Array, 2],
  8: [Int32Array, 4],
  16: [Float32Array, 4],
  64: [Float64Array, 8],
  256: [Int8Array, 1],
  512: [Uint16Array, 2],
  768: [Uint32Array, 4],
};
const GETTERS = {
  2: "getUint8", 4: "getInt16", 8: "getInt32", 16: "getFloat32",
  64: "getFloat64", 256: "getInt8", 512: "getUint16", 768: "getUint32",
};

async function gunzip(bytes) {
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

/** ArrayBuffer of a .nii or .nii.gz file to {dims: [x, y, z], spacing: [x, y, z] mm, data}. */
export async function readNifti(buffer) {
  let bytes = new Uint8Array(buffer);
  if (bytes[0] === 0x1f && bytes[1] === 0x8b) bytes = await gunzip(bytes);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const little = view.getInt32(0, true) === 348;
  if (!little && view.getInt32(0, false) !== 348) throw new Error("not a NIfTI-1 file");
  const dim = Array.from({ length: 8 }, (_, i) => view.getInt16(40 + 2 * i, little));
  if (dim[0] < 3 || dim.slice(4, dim[0] + 1).some((size) => size > 1)) {
    throw new Error(`expected one 3D volume, got dimensions ${dim.slice(1, dim[0] + 1)}`);
  }
  const type = view.getInt16(70, little);
  if (!(type in READERS)) throw new Error(`unsupported NIfTI data type ${type}`);
  const dims = dim.slice(1, 4);
  const spacing = [1, 2, 3].map((i) => view.getFloat32(76 + 4 * i, little));
  const offset = Math.max(352, Math.round(view.getFloat32(108, little))); // 0 is invalid in .nii
  const slope = view.getFloat32(112, little);
  const inter = view.getFloat32(116, little);
  const count = dims[0] * dims[1] * dims[2];
  const [Kind, size] = READERS[type];
  if (offset + count * size > bytes.byteLength) throw new Error("the file is truncated");

  const data = new Float32Array(count);
  const start = bytes.byteOffset + offset;
  if (little && start % size === 0) {
    data.set(new Kind(bytes.buffer, start, count));
  } else {
    const get = GETTERS[type];
    for (let i = 0; i < count; i++) data[i] = view[get](offset + i * size, little);
  }
  // As nibabel: a zero or missing slope means no scaling.
  if (slope && Number.isFinite(slope) && (slope !== 1 || inter !== 0)) {
    for (let i = 0; i < count; i++) data[i] = data[i] * slope + inter;
  }
  return { dims, spacing, data };
}

export const BRATS_DIMS = [240, 240, 155];
export const BRATS_SPACING = [1, 1, 1];

/** Raise unless every scan has `dims` voxels at `spacing` mm (to 0.01 mm), BraTS's by default. */
export function checkGrid(scans, dims = BRATS_DIMS, spacing = BRATS_SPACING) {
  for (const scan of scans) {
    if (scan.dims.some((size, axis) => size !== dims[axis])) {
      throw new Error(`expected ${dims.join("x")} voxels, got ${scan.dims.join("x")}`);
    }
    if (scan.spacing.some((mm, axis) => Math.abs(mm - spacing[axis]) > 0.01)) {
      throw new Error(`expected ${spacing.join("x")} mm voxels, got ${scan.spacing.join("x")}`);
    }
  }
}

// File-name endings of each scan: BraTS 2023 names, then BraTS 2021 names.
const SUFFIXES = { t2f: ["t2f", "flair"], t1c: ["t1c", "t1ce"], t1n: ["t1n", "t1"], t2w: ["t2w", "t2"] };

/** For each channel, the index of the one file name ending in -suffix or _suffix plus .nii or
 * .nii.gz (any case), or -1 if no file or several files match. */
export function matchScans(names, channels) {
  return channels.map((channel) => {
    const pattern = new RegExp(`[-_](${SUFFIXES[channel].join("|")})\\.nii(\\.gz)?$`, "i");
    const found = names.flatMap((name, index) => (pattern.test(name) ? [index] : []));
    return found.length === 1 ? found[0] : -1;
  });
}
