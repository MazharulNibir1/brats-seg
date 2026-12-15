// Development page: segment the parity cases with the worker and save the masks and timings
// for `python -m brats_seg.cli parity`, which compares them with PyTorch.
import { checkGrid, readNifti } from "./nifti.js";

const params = new URLSearchParams(location.search);
const precision = params.get("precision") ?? "fp16";
const backend = params.get("backend") ?? "webgpu";
const out = `/data/parity/browser/${precision}_${backend}/`;
const log = (line) => {
  console.log(line); // also for a headless browser's log
  document.getElementById("log").textContent += `${line}\n`;
};

const worker = new Worker(new URL("./inference.js", import.meta.url), { type: "module" });
function ask(message, transfer = []) {
  return new Promise((resolve, reject) => {
    worker.onmessage = ({ data }) => {
      if (data.type === "error") reject(new Error(data.message));
      else if (data.type !== "progress") resolve(data);
    };
    worker.postMessage(message, transfer);
  });
}

async function fetchOk(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) throw new Error(`${options?.method ?? "GET"} ${url}: ${response.status}`);
  return response;
}

async function main() {
  const models = await (await fetchOk("models/student.json")).json();
  const { parity } = await (await fetchOk("/configs/parity_cases.json")).json();
  const folder = new URL("models/", location.href).href;
  const ready = await ask({ type: "load", models, folder, backend, precision });
  log(`${ready.precision} model on ${ready.backend}, loaded in ${ready.ms.toFixed(0)} ms`);
  const report = {
    checkpoint_sha256: models.checkpoint_sha256,
    precision: ready.precision,
    backend: ready.backend,
    load_model_ms: ready.ms,
    user_agent: navigator.userAgent,
    cases: {},
  };
  for (const name of parity) {
    const start = performance.now();
    const scans = await Promise.all(models.channels.map(async (channel) => {
      const file = await fetchOk(`/data/parity/${name}/${name}-${channel}.nii.gz`);
      return readNifti(await file.arrayBuffer());
    }));
    checkGrid(scans);
    const loadMs = performance.now() - start;
    const data = scans.map((scan) => scan.data);
    const result = await ask(
      { type: "segment", scans: data, dims: scans[0].dims }, data.map((d) => d.buffer));
    await fetchOk(`${out}${name}.bin`, { method: "PUT", body: result.mask });
    report.cases[name] = { load_ms: loadMs, segment_ms: result.ms, windows: result.windows };
    log(`${name}: ${result.windows} windows, ${(result.ms / 1000).toFixed(1)} s`);
  }
  await fetchOk(`${out}report.json`, { method: "PUT", body: JSON.stringify(report, null, 1) });
  log(`done: ${out}report.json`);
  document.title = "Parity done";
}

main().catch((error) => { log(`FAILED: ${error.message}`); document.title = "Parity failed"; });
