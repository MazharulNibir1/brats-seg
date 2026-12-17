// The demo: segment a sample case or the user's own scans in a Web Worker, show the result in
// NiiVue (three slice planes and a separate 3D view), time each stage, and explain the result.
// Files are read here and never sent anywhere.
import { checkGrid, matchScans, readNifti } from "./nifti.js";
import { REGIONS, Viewer, tumourCentre } from "./viewer.js";

const SCAN_NAMES = { t2f: "FLAIR", t1c: "T1 with contrast", t1n: "T1", t2w: "T2" };
const UPLOAD_SCAN = "t1c"; // the background for the user's own scans
// Only the fp16 file is published; WebAssembly runs it too (reports/design.md, section 4).
const PRECISION = "fp16";
const RESTORE_WAIT_MS = 5000; // for the browser to give a lost WebGL context back
// BraTS labels to mask bits (1 TC, 2 WT, 4 ET): 1 necrosis, 2 oedema, 3 enhancing tumour.
const LABEL_BITS = [0, 0b011, 0b010, 0b111];

const $ = (id) => document.getElementById(id);
const show = (id, visible) => { $(id).hidden = !visible; };
const seconds = (ms) => `${(ms / 1000).toFixed(1)} s`;
const signed = (value) => (value === null ? "-" : `${value >= 0 ? "+" : ""}${value.toFixed(3)}`);

async function fetchOk(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`could not load ${url} (${response.status})`);
  return response;
}

const slices = new Viewer($("canvas-slices"), "slices");
const render = new Viewer($("canvas-3d"), "3d");
const viewers = [slices, render];
const newWorker = () => new Worker(new URL("./inference.js", import.meta.url), { type: "module" });
let worker = newWorker();
let ticks = []; // when each window finished, for the stage timings

function ask(message, transfer = []) {
  ticks = [];
  return new Promise((resolve, reject) => {
    worker.onmessage = ({ data }) => {
      if (data.type === "error") reject(new Error(data.message));
      else if (data.type === "progress") {
        ticks.push(performance.now());
        $("progress").max = data.total;
        $("progress").value = data.done;
      } else resolve(data);
    };
    // A worker that dies (for example out of memory on a phone) sends no message: say so.
    worker.onerror = (event) => reject(new Error(event.message || "the model stopped, probably out of memory on this device"));
    worker.postMessage(message, transfer);
  });
}

function status(text, isError = false) {
  $("status").textContent = text;
  $("status").classList.toggle("error", isError);
}

function busy(on) {
  for (const control of document.querySelectorAll("[data-busy]")) control.disabled = on;
  for (const control of document.querySelectorAll("[data-case]")) control.disabled = on || !current;
  show("progress", on);
}

/** ONNX Runtime's messages can hold a whole shader: log all of it, show the start. */
function explain(error) {
  console.error(error);
  return error.message.length > 200 ? `${error.message.slice(0, 200)}...` : error.message;
}

// current: the case on screen {buffers, mask, truth, sample}; sample is null for an upload.
// device: "webgpu" or "wasm"; backend: its name on the page.
let models, device, backend, samples, current;

const selected = () => samples.find((s) => s.case === document.querySelector("[name=sample]:checked").value);

async function start() {
  models = await (await fetchOk("models/student.json")).json();
  ({ samples } = await (await fetchOk("samples/samples.json")).json());
  listSamples();
  await loadModel();
  status("Ready. Pick a case and segment it, or choose your own four scans.");
  busy(false);
}

/** Load the model in the worker, on `wanted` or on WebGPU where the browser has it. */
async function loadModel(wanted) {
  const folder = new URL("models/", location.href).href;
  const ready = await ask({ type: "load", models, folder, backend: wanted, precision: PRECISION });
  device = ready.backend;
  backend = ready.backend === "webgpu" ? "WebGPU (graphics card)" : "WebAssembly (CPU)";
  const threads = ready.backend === "wasm" && !crossOriginIsolated ? ", one thread" : "";
  $("backend").textContent = `${backend}${threads}`;
  show("wasm-note", ready.backend === "wasm");
}

/** Segment in the worker. A browser can offer WebGPU and still fail to run the model on it, which
 * shows only on the first run. Then stay on the CPU: in a new worker, because ONNX Runtime does
 * not recover from a failed WebGPU run, and reading the files again, because the scans went to
 * the old worker. Returns the result and when the scans were sent. */
async function segment(scans, buffers) {
  const send = async (volumes) => {
    const data = volumes.map((scan) => scan.data);
    const sent = performance.now();
    const result = await ask(
      { type: "segment", scans: data, dims: volumes[0].dims }, data.map((d) => d.buffer));
    return { result, sent };
  };
  try {
    return await send(scans);
  } catch (error) {
    if (device === "wasm") throw error;
    console.error(error);
    status("The graphics card could not run the model. Segmenting on the CPU instead, which is slower...");
    worker.terminate();
    worker = newWorker();
    await loadModel("wasm");
    return send(await Promise.all(buffers.map(readNifti)));
  }
}

function listSamples() {
  $("samples").replaceChildren(...samples.map((sample, i) => {
    const item = document.createElement("li");
    item.innerHTML = `<label>
      <input type="radio" name="sample" value="${sample.case}" ${i ? "" : "checked"} data-busy>
      <img src="samples/slices/${sample.case}/${sample.scan}-axial.webp" alt="" width="64" height="64">
      <span class="sample-title">${sample.title}</span>
      <span class="sample-facts">${sample.case} · opens on ${SCAN_NAMES[sample.scan]} · whole tumour ${sample.wt_ml} ml
        · Dice TC ${sample.dice.TC.toFixed(2)}, WT ${sample.dice.WT.toFixed(2)}, ET ${sample.dice.ET.toFixed(2)}</span>
    </label>`;
    return item;
  }));
  for (const input of document.querySelectorAll("[name=sample]")) input.onchange = showPosters;
  showPosters();
}

/** Until a case is segmented, the slice views show the chosen case's own pictures. They are
 * drawn at one scale (render_slices.py), so their sizes go to CSS to keep it: --w per picture,
 * the row's total width and tallest height, the column's widest width and total height. */
function showPosters() {
  const { case: name, scan } = selected();
  const planes = ["axial", "coronal", "sagittal"];
  const pictures = [...$("posters").querySelectorAll("img")];
  pictures.forEach((img, i) => { img.src = `samples/slices/${name}/${scan}-${planes[i]}.webp`; });
  Promise.all(pictures.map((img) => img.decode())).then(() => {
    const widths = pictures.map((img) => img.naturalWidth);
    const heights = pictures.map((img) => img.naturalHeight);
    const sum = (values) => values.reduce((a, b) => a + b);
    pictures.forEach((img, i) => img.style.setProperty("--w", widths[i]));
    Object.entries({ "--wsum": sum(widths), "--hmax": Math.max(...heights), "--wmax": Math.max(...widths), "--hsum": sum(heights) })
      .forEach(([property, value]) => $("posters").style.setProperty(property, value));
  }).catch(() => {}); // another case was chosen before these loaded
}

/** Show `scan` of the current case behind the regions, in both views, and tick its control. */
async function showBackground(scan) {
  const c = models.channels.indexOf(scan);
  document.querySelector(`[name=scan][value=${scan}]`).checked = true;
  await Promise.all(viewers.map((v) => v.showScan(current.buffers[c], `${scan}.nii.gz`)));
}

/** Segment one case. `buffers`: the four files' bytes in models.channels order. */
async function runCase(buffers, truth, sample) {
  busy(true);
  $("truth").checked = false;
  show("truth-control", Boolean(truth));
  $("occlusion-result").replaceChildren();
  $("map").value = "";
  viewers.forEach((v) => v.clear());
  try {
    status("Reading the scans...");
    const begin = performance.now();
    const scans = await Promise.all(buffers.map(readNifti));
    checkGrid(scans);
    const read = performance.now() - begin;
    current = { buffers, sample, mask: null, truth: null };
    await showBackground(sample?.scan ?? UPLOAD_SCAN);
    show("posters", false);
    status("Segmenting...");
    const { result, sent } = await segment(scans, buffers);
    const returned = performance.now();
    current.mask = result.mask;
    viewers.forEach((v) => v.showMask(result.mask));
    show("render-empty", false);
    render.spin();
    const centre = tumourCentre(result.mask, scans[0].dims);
    if (centre) slices.centreOn(centre);
    showStages(read, sent, returned, performance.now(), result.windows);
    current.truth = truth && (await readNifti(truth)).data.map((label) => LABEL_BITS[label]);
    status(`Segmented in ${seconds(result.ms)} (${result.windows} windows of 128³) on ${backend}; `
      + `${seconds(performance.now() - begin)} including reading the files.`);
    // For page modules that print the result (readout.js) or draw around the slices (plate.js).
    document.dispatchEvent(new CustomEvent("segmented", { detail: {
      name: sample?.case ?? "your scans", mask: result.mask, spacing: scans[0].spacing, slices,
    } }));
    await showExplanation(sample);
    setTimeout(reportLostViews, RESTORE_WAIT_MS, current);
  } catch (error) {
    current = null;
    status(`Could not segment these scans: ${explain(error)}`, true);
  } finally {
    busy(false);
  }
}

/** Viewer sets its views up again after the browser takes their WebGL context away. Say so if it
 * has not come back for `shown`, the case that was on screen, rather than leave them black. */
function reportLostViews(shown) {
  if (current !== shown || !viewers.some((v) => v.lost)) return;
  status(`${$("status").textContent} The views could not be drawn, because this browser ran out of graphics `
    + "memory. The region volumes below do not depend on them. Reload the page to try again.");
}

/** The stage timings, from this run: the windows' share from when each finished, the preparation
 * as the wait for the first window less one window's time. */
function showStages(read, sent, returned, drawn, windows) {
  const window = windows > 1 ? (ticks.at(-1) - ticks[0]) / (windows - 1) : ticks[0] - sent;
  const times = {
    read,
    prepare: Math.max(ticks[0] - sent - window, 0),
    network: window * windows,
    finish: drawn - ticks.at(-1),
  };
  for (const [stage, ms] of Object.entries(times)) {
    document.querySelector(`[data-stage=${stage}] .stage-time`).textContent = `${(ms / 1000).toFixed(1)} seconds`;
  }
  $("stage-windows").textContent = windows;
  $("stages-source").textContent = `Measured just now on this device, ${backend}, `
    + `${current.sample ? current.sample.case : "your scans"}.`;
}

async function runSample() {
  const sample = selected();
  const name = sample.case;
  const files = [...models.channels, "seg"].map((c) => `samples/${name}/${name}-${c}.nii.gz`);
  busy(true);
  status(`Downloading ${name}...`);
  try {
    const buffers = await Promise.all(files.map(async (f) => (await fetchOk(f)).arrayBuffer()));
    await runCase(buffers.slice(0, 4), buffers[4], sample);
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
  show("choose-files", files.length > 0);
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
  const buffers = await Promise.all(picked.map((i) => files[i].arrayBuffer()));
  await runCase(buffers, null, null);
}

async function runOcclusion() {
  busy(true);
  status("Occluding each scan in turn...");
  try {
    const result = await ask({ type: "occlude", mask: current.mask });
    const header = ["Scan set to zero", ...REGIONS.map((r) => r.text)];
    const rows = models.channels.map((c, s) => [SCAN_NAMES[c], ...[1, 0, 2].map((r) => signed(result.drop[s][r]))]);
    $("occlusion-result").replaceChildren(table(header, rows));
    status(`Occlusion: 5 window passes in ${seconds(result.ms)} on ${backend}, window from voxel `
      + `${result.start.join(", ")}.`);
  } catch (error) {
    status(`Occlusion failed: ${explain(error)}`, true);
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

/** The precomputed Grad-CAM maps and their sanity check, for a sample case; none for uploads. */
async function showExplanation(sample) {
  const select = $("map");
  select.replaceChildren(new Option("None", ""));
  show("explain-maps", Boolean(sample));
  if (!sample) return;
  const folder = `samples/explain/${sample.case}/`;
  const explanation = await (await fetchOk(`${folder}explain.json`)).json();
  const regions = REGIONS.filter((r) => explanation.regions[r.name]);
  // A Grad-CAM map that is zero everywhere has no correlation (null) and nothing to show.
  const correlation = (name) => explanation.regions[name].rank_correlation_randomised.grad_cam;
  for (const { name, text } of regions) {
    if (correlation(name) !== null) select.append(new Option(`Grad-CAM: ${text.toLowerCase()}`, `${folder}gradcam-${name}.nii.gz`));
  }
  $("explain-case").textContent = sample.case;
  $("explain-window").textContent = explanation.window_start.join(", ");
  $("explain-summary").replaceChildren(table(
    ["Region", "Predicted voxels in the window", "Rank correlation after randomising"],
    regions.map(({ name, text }) => [text, explanation.regions[name].predicted_voxels.toLocaleString("en-GB"),
      correlation(name)?.toFixed(2) ?? "no map: zero everywhere"])));
  const limit = explanation.max_rank_correlation;
  const passed = regions.every((r) => (correlation(r.name) ?? 0) < limit);
  $("sanity").textContent = passed
    ? `Every map changed when the weights were randomised (rank correlation below ${limit}), so they depend on what the model learned.`
    : `Not every map changed enough when the weights were randomised (limit ${limit}). Read those maps with extra caution.`;
}

$("run").onclick = runSample;
$("files").onchange = chooseFiles;
$("segment-files").onclick = runUpload;
$("occlude").onclick = runOcclusion;
$("map").onchange = () => slices.showMap($("map").value);
$("truth").onchange = () => {
  const mask = $("truth").checked ? current.truth : current.mask;
  viewers.forEach((v) => v.showMask(mask));
};
for (const input of document.querySelectorAll("[name=scan]")) {
  input.onchange = async () => {
    busy(true);
    try {
      await showBackground(input.value);
    } catch (error) {
      status(`Could not show that scan: ${error.message}`, true);
    } finally {
      busy(false);
    }
  };
}
for (const { name } of REGIONS) {
  $(`show-${name}`).onchange = (event) => slices.setRegionVisible(name, event.target.checked);
  $(`show3d-${name}`).onchange = (event) => render.setRegionVisible(name, event.target.checked);
}
$("reset-3d").onclick = () => render.resetView();

busy(true);
start().catch((error) => status(`Could not start: ${explain(error)}`, true));
