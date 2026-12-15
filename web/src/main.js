// The demo page: segment the sample case or the user's own scans in a Web Worker, show the
// result in NiiVue, and explain it. Files are read here and never sent anywhere.
import { checkGrid, matchScans, readNifti } from "./nifti.js";
import { REGIONS, Viewer } from "./viewer.js";

const SCAN_NAMES = { t2f: "T2-FLAIR", t1c: "T1 with contrast", t1n: "T1", t2w: "T2" };
const SHOWN_SCAN = "t1c"; // the scan under the overlays
// BraTS labels to mask bits (1 TC, 2 WT, 4 ET): 1 necrosis, 2 oedema, 3 enhancing tumour.
const LABEL_BITS = [0, 0b011, 0b010, 0b111];
const EXPLAIN = "samples/explain/";

const $ = (id) => document.getElementById(id);
const show = (id, visible) => { $(id).hidden = !visible; };
const seconds = (ms) => `${(ms / 1000).toFixed(1)} s`;
const signed = (value) => (value === null ? "-" : `${value >= 0 ? "+" : ""}${value.toFixed(3)}`);

async function fetchOk(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`could not load ${url} (${response.status})`);
  return response;
}

const viewer = new Viewer($("canvas"));
const worker = new Worker(new URL("./inference.js", import.meta.url), { type: "module" });
function ask(message, transfer = []) {
  return new Promise((resolve, reject) => {
    worker.onmessage = ({ data }) => {
      if (data.type === "error") reject(new Error(data.message));
      else if (data.type === "progress") setProgress(data.done, data.total);
      else resolve(data);
    };
    worker.postMessage(message, transfer);
  });
}

function setProgress(done, total) {
  $("progress").max = total;
  $("progress").value = done;
}

function status(text, isError = false) {
  $("status").textContent = text;
  $("status").classList.toggle("error", isError);
}

function busy(on) {
  for (const button of document.querySelectorAll("button, input[type=file]")) button.disabled = on;
  $("occlude").disabled = on || !current;
  show("progress", on);
}

let models, backend, explanation, current; // current: {mask, truth} of the case on screen

async function start() {
  models = await (await fetchOk("models/student.json")).json();
  explanation = await (await fetchOk(`${EXPLAIN}explain.json`)).json();
  $("sample-name").textContent = explanation.case;
  setUpExplanations();
  const folder = new URL("models/", location.href).href;
  // Only the fp16 file is published; WebAssembly runs it too (reports/design.md, section 4).
  const ready = await ask({ type: "load", models, folder, precision: "fp16" });
  backend = ready.backend === "webgpu" ? "WebGPU (graphics card)" : "WebAssembly (CPU)";
  const threads = ready.backend === "wasm" && !crossOriginIsolated ? ", one thread" : "";
  $("backend").textContent = `${backend}${threads}`;
  show("wasm-note", ready.backend === "wasm");
  status("Ready. Run the sample case or choose your own four scans.");
  busy(false);
}

/** Segment one case. `buffers`: the four files' bytes in models.channels order. */
async function runCase(buffers, names, truth, isSample) {
  busy(true);
  show("explain", false);
  $("truth").checked = false;
  show("truth-control", Boolean(truth));
  $("occlusion-result").replaceChildren();
  try {
    status("Reading the scans...");
    const begin = performance.now();
    const scans = await Promise.all(buffers.map(readNifti));
    checkGrid(scans);
    const shown = models.channels.indexOf(SHOWN_SCAN);
    await viewer.showScan(buffers[shown], names[shown]);
    status("Segmenting...");
    const data = scans.map((scan) => scan.data);
    const result = await ask(
      { type: "segment", scans: data, dims: scans[0].dims }, data.map((d) => d.buffer));
    viewer.showMask(result.mask);
    current = {
      mask: result.mask,
      truth: truth && (await readNifti(truth)).data.map((label) => LABEL_BITS[label]),
    };
    status(`Segmented in ${seconds(result.ms)} (${result.windows} windows of 128³) on ${backend}; `
      + `${seconds(performance.now() - begin)} including reading the files.`);
    if (isSample) show("explain", true);
  } catch (error) {
    status(`Could not segment these scans: ${error.message}`, true);
  } finally {
    busy(false);
  }
}

async function runSample() {
  const name = explanation.case;
  const files = [...models.channels, "seg"].map((c) => `samples/${name}/${name}-${c}.nii.gz`);
  busy(true);
  status("Downloading the sample case...");
  try {
    const buffers = await Promise.all(files.map(async (f) => (await fetchOk(f)).arrayBuffer()));
    await runCase(buffers.slice(0, 4), files.slice(0, 4), buffers[4], true);
  } catch (error) {
    status(error.message, true);
    busy(false);
  }
}

function chooseFiles() {
  const files = [...$("files").files];
  const names = files.map((file) => file.name);
  const matched = matchScans(names, models.channels);
  $("choices").replaceChildren(...models.channels.map((channel, c) => {
    const select = document.createElement("select");
    select.id = `choice-${channel}`;
    select.append(new Option("choose a file", "-1"), ...names.map((n, i) => new Option(n, i)));
    select.value = String(matched[c]);
    const label = document.createElement("label");
    label.append(`${SCAN_NAMES[channel]} `, select);
    return label;
  }));
  show("choose", files.length > 0);
  $("choose-note").textContent = matched.includes(-1)
    ? "Some names did not end in a scan type (for example -t2f.nii.gz or _flair.nii.gz): "
      + "choose the file for each scan."
    : "Matched by file name; change any that are wrong.";
}

async function runUpload() {
  const files = [...$("files").files];
  const picked = models.channels.map((c) => Number($(`choice-${c}`).value));
  if (picked.includes(-1) || new Set(picked).size !== 4) {
    status("Choose four different files, one for each scan.", true);
    return;
  }
  const chosen = picked.map((i) => files[i]);
  const buffers = await Promise.all(chosen.map((file) => file.arrayBuffer()));
  await runCase(buffers, chosen.map((file) => file.name), null, false);
}

async function runOcclusion() {
  busy(true);
  status("Occluding each scan in turn...");
  try {
    const result = await ask({ type: "occlude", mask: current.mask });
    const header = ["Scan set to zero", ...REGIONS.map((r) => r.name)];
    const rows = models.channels.map((c, s) => [SCAN_NAMES[c], ...[1, 0, 2].map((r) => signed(result.drop[s][r]))]);
    $("occlusion-result").replaceChildren(table(header, rows));
    status(`Occlusion: 5 window passes in ${seconds(result.ms)} on ${backend}, window from voxel `
      + `${result.start.join(", ")}.`);
  } catch (error) {
    status(`Occlusion failed: ${error.message}`, true);
  } finally {
    busy(false);
  }
}

function table(header, rows) {
  const element = document.createElement("table");
  const line = (cells, tag) => {
    const row = element.insertRow();
    for (const cell of cells) row.append(Object.assign(document.createElement(tag), { textContent: cell }));
  };
  line(header, "th");
  rows.forEach((row) => line(row, "td"));
  return element;
}

function setUpExplanations() {
  const select = $("map");
  for (const [region, summary] of Object.entries(explanation.regions)) {
    const group = document.createElement("optgroup");
    group.label = region;
    group.append(...models.channels.map((c) =>
      new Option(`${region}: integrated gradients, ${SCAN_NAMES[c]}`, `ig-${region}-${c}`)));
    group.append(new Option(`${region}: Grad-CAM`, `gradcam-${region}`));
    select.append(group);
    summary.region = region;
  }
  const rows = Object.values(explanation.regions).map((s) => [
    s.region, String(s.predicted_voxels), s.completeness_gap.toFixed(3),
    s.rank_correlation_randomised.integrated_gradients.toFixed(2),
    s.rank_correlation_randomised.grad_cam.toFixed(2),
  ]);
  $("explain-summary").replaceChildren(table(
    ["Region", "Predicted voxels in window", "Completeness gap",
      "Integrated gradients: correlation after randomising", "Grad-CAM: correlation after randomising"],
    rows));
  $("sanity").textContent = explanation.sanity_passed
    ? `Every map changed when the weights were randomised (rank correlation below ${explanation.max_rank_correlation}).`
    : `Not every map changed enough when the weights were randomised (limit: rank correlation below `
      + `${explanation.max_rank_correlation}). Read those maps with extra caution.`;
  $("steps").textContent = explanation.steps;
}

$("sample").onclick = runSample;
$("files").onchange = chooseFiles;
$("segment-files").onclick = runUpload;
$("occlude").onclick = runOcclusion;
$("map").onchange = () => viewer.showMap($("map").value && `${EXPLAIN}${$("map").value}.nii.gz`);
$("truth").onchange = () => viewer.showMask($("truth").checked ? current.truth : current.mask);
for (const input of document.querySelectorAll("input[name=view]")) {
  input.onchange = () => viewer.setView(input.value);
}
for (const { name } of REGIONS) {
  $(`show-${name}`).onchange = (event) => viewer.setRegionVisible(name, event.target.checked);
}

busy(true);
viewer.ready.then(() => viewer.setView("both"));
start().catch((error) => status(`Could not start: ${error.message}`, true));
