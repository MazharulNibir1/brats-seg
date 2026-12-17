// Web Worker that segments four scans with the exported student. Start it with
// new Worker(new URL("./inference.js", import.meta.url), { type: "module" }).
//
// Messages in, each answered with {type: "error", message} if it fails:
//   {type: "load", models: student.json, folder, backend?, precision?}
//       backend "webgpu" or "wasm", default WebGPU when available, else WASM. A WebGPU without
//       shader-f16 cannot run an fp16 model, so asking for fp16 there gives WASM.
//       precision "fp16" or "fp32", default fp16 on WebGPU with shader-f16, else fp32.
//       Answer: {type: "ready", backend, precision, ms}
//   {type: "segment", scans: four Float32Array in the order models.channels, dims}
//       Scans are normalised here, in place. Answers: {type: "progress", done, total} per
//       window, then {type: "done", mask, windows, ms}; mask as in sliding_window.js.
//   {type: "occlude", mask} after "segment", on the same scans. Answers: {type: "progress"} per
//       window pass, then {type: "occluded", ms, ...the result of occlusion()}.

// The file the package export "onnxruntime-web/webgpu" points to; workers cannot use import maps.
import * as ort from "../node_modules/onnxruntime-web/dist/ort.webgpu.bundle.min.mjs";
import { installShaderFix } from "./shader_fix.js";
import { normalise, occlusion, segment } from "./sliding_window.js";

installShaderFix();

let session, settings, last; // last: the normalised scans of the last case, for occlusion

async function pickBackend(backend, precision) {
  const adapter = backend === "wasm" ? null : await navigator.gpu?.requestAdapter();
  if (backend === "webgpu" && !adapter) throw new Error("WebGPU is not available");
  const half = adapter?.features.has("shader-f16");
  if (precision === "fp16" && !half && backend !== "webgpu") return ["wasm", precision];
  return [adapter ? "webgpu" : "wasm", precision ?? (half ? "fp16" : "fp32")];
}

async function load({ models, folder, backend, precision }) {
  const start = performance.now();
  const [chosen, bits] = await pickBackend(backend, precision);
  const url = new URL(models.models[bits].file, folder);
  try {
    session = await ort.InferenceSession.create(url.href, { executionProviders: [chosen] });
  } catch (error) {
    if (chosen === "wasm" || backend === "webgpu") throw error;
    return load({ models, folder, backend: "wasm", precision }); // WebGPU failed: fall back
  }
  settings = models;
  return { type: "ready", backend: chosen, precision: bits, ms: performance.now() - start };
}

async function window(data) {
  const output = await session.run({ image: new ort.Tensor("float32", data, settings.input_shape) });
  return output.logits.data;
}

const onWindow = (done, total) => postMessage({ type: "progress", done, total });

async function run({ scans, dims }) {
  const start = performance.now();
  const { roi, overlap, threshold, blending } = settings;
  if (blending !== "constant") throw new Error(`blending ${blending} is not supported`);
  scans.forEach(normalise);
  last = { scans, dims };
  const { mask, windows } = await segment(scans, dims, window, { roi, overlap, threshold, onWindow });
  return { type: "done", mask, windows, ms: performance.now() - start };
}

async function occlude({ mask }) {
  const start = performance.now();
  const result = await occlusion(last.scans, last.dims, mask, window, settings.roi, onWindow);
  return { type: "occluded", ...result, ms: performance.now() - start };
}

onmessage = async ({ data }) => {
  try {
    const answer = await { load, segment: run, occlude }[data.type](data);
    postMessage(answer, answer.mask ? [answer.mask.buffer] : []);
  } catch (error) {
    postMessage({ type: "error", message: String(error?.message ?? error) });
  }
};
