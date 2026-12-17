// NiiVue 0.69.0 (BSD-2-Clause) views of one case: either the three slice planes side by side (or
// stacked when the canvas is taller than wide), or a 3D volume render of the brain. The tumour
// regions are a label overlay; the slice view can also overlay an explanation map.
import { NVImage, Niivue, SLICE_TYPE } from "../node_modules/@niivue/niivue/dist/index.js";

// The regions are nested, ET inside TC inside WT, so each voxel gets the innermost one.
// Mask bits as in sliding_window.js: 1 TC, 2 WT, 4 ET. Colours match --wt, --tc, --et in index.html.
export const REGIONS = [
  { name: "WT", label: 1, colour: [246, 224, 22], text: "Whole tumour" },
  { name: "TC", label: 2, colour: [255, 106, 61], text: "Tumour core" },
  { name: "ET", label: 3, colour: [47, 180, 240], text: "Enhancing tumour" },
];

/** Mask bits to the label of the innermost region, per voxel. */
export function innermost(mask) {
  return mask.map((bits) => (bits & 4 ? 3 : bits & 1 ? 2 : bits & 2 ? 1 : 0));
}

/** Mean voxel [x, y, z] of the whole tumour in mask bits (first axis fastest), or null. */
export function tumourCentre(mask, dims) {
  const [X, Y] = dims;
  const sum = [0, 0, 0];
  let count = 0;
  for (let i = 0; i < mask.length; i++) {
    if (!(mask[i] & 2)) continue;
    sum[0] += i % X;
    sum[1] += Math.floor(i / X) % Y;
    sum[2] += Math.floor(i / (X * Y));
    count++;
  }
  return count ? sum.map((s) => Math.round(s / count)) : null;
}

/** Region volumes in ml from mask bits and the voxel spacing in mm. */
export function regionVolumes(mask, spacing) {
  const counts = { TC: 0, WT: 0, ET: 0 };
  for (const bits of mask) {
    if (bits & 1) counts.TC++;
    if (bits & 2) counts.WT++;
    if (bits & 4) counts.ET++;
  }
  const ml = spacing.reduce((a, b) => a * b) / 1000;
  return Object.fromEntries(Object.entries(counts).map(([name, n]) => [name, n * ml]));
}

/** Canvas fractions [left, top, width, height] of the axial, coronal and sagittal tiles at one
 * scale: in a row on one baseline, or in a column on one left edge, centred in the canvas.
 * `size`: the volume's [x, y, z] extent in mm. */
const GAP = 1e-6;

export function oneScaleLayout(width, height, [x, y, z], row) {
  const tiles = [[x, y], [x, z], [y, z]];
  const along = row ? 0 : 1; // the axis the tiles follow each other on
  const total = tiles.reduce((sum, tile) => sum + tile[along], 0);
  const across = Math.max(...tiles.map((tile) => tile[1 - along]));
  const canvas = [width, height];
  const scale = Math.min(canvas[along] / total, canvas[1 - along] / across);
  let at = (canvas[along] - total * scale) / 2;
  const edge = (canvas[1 - along] - across * scale) / 2;
  return tiles.map(([w, h]) => {
    const box = row
      ? [at, edge + (across - h) * scale, w * scale, h * scale] // bottoms on the baseline
      : [edge, at, w * scale, h * scale];
    at += (row ? w : h) * scale;
    // NiiVue refuses tiles that overlap at all; edge-to-edge tiles can, by rounding, on some
    // canvas sizes. A gap of a millionth of the canvas cannot be seen.
    return [box[0] / width, box[1] / height, box[2] / width - GAP, box[3] / height - GAP];
  });
}

const MAX_RESTORES = 5; // per case, so a device that keeps taking the context back is left alone

const PLANES = [SLICE_TYPE.AXIAL, SLICE_TYPE.CORONAL, SLICE_TYPE.SAGITTAL];

export class Viewer {
  /** `mode`: "slices" or "3d". */
  constructor(canvas, mode) {
    this.mode = mode;
    this.nv = new Niivue({
      backColor: [0, 0, 0, 1], crosshairColor: [1, 1, 1, 0.5], isOrientationTextVisible: false,
      loadingText: "", show3Dcrosshair: false,
    });
    this.ready = this.nv.attachToCanvas(canvas).then(() => {
      if (mode === "3d") this.nv.setSliceType(SLICE_TYPE.RENDER);
      else new ResizeObserver(() => this.layOut()).observe(canvas);
    });
    // Phones take WebGL contexts back when graphics memory is short, as while the model runs.
    // The canvas then stays black, because NiiVue does not set itself up again: do it here.
    // Without preventDefault the browser never gives the context back.
    this.restores = 0;
    canvas.addEventListener("webglcontextlost", (event) => {
      if (this.restores++ < MAX_RESTORES) event.preventDefault();
    });
    canvas.addEventListener("webglcontextrestored", () => {
      this.ready = this.ready.then(() => this.restore()).catch((error) => console.error(error));
    });
    this.hidden = new Set();
    this.labels = this.map = this.wanted = this.regions = null;
  }

  /** Build NiiVue's shaders and textures again in the context the browser gave back; init() also
   * uploads the volumes, which are still in memory, and draws. */
  async restore() {
    await this.nv.init();
    if (this.mode === "slices") this.layOut();
  }

  /** True while the browser has taken the WebGL context away, so nothing can be drawn. */
  get lost() {
    return this.nv.gl?.isContextLost() ?? false;
  }

  /** The three planes at one scale, in a row on one baseline, or in a column when the canvas is
   * taller than wide (oneScaleLayout); in even thirds until a scan is loaded. */
  layOut() {
    // The CSS size: the backing store can lag a resize, and only the shape matters here.
    const { clientWidth: width, clientHeight: height } = this.nv.canvas;
    if (!width || !height) return; // hidden or not laid out yet; the ResizeObserver calls again
    const row = width >= height;
    const volume = this.nv.volumes[0];
    const positions = volume
      ? oneScaleLayout(width, height, [1, 2, 3].map((i) => volume.dimsRAS[i] * volume.pixDimsRAS[i]), row)
      : PLANES.map((_, i) => (row ? [i / 3, 0, 1 / 3, 1] : [0, i / 3, 1, 1 / 3]));
    try {
      this.nv.setCustomLayout(PLANES.map((sliceType, i) => ({ sliceType, position: positions[i] })));
    } catch (error) { // a layout NiiVue refuses must never stop a segmentation: use its own
      console.warn(error);
      this.nv.clearCustomLayout();
      this.nv.setSliceType(SLICE_TYPE.MULTIPLANAR);
    }
    this.nv.drawScene();
  }

  /** Show a scan (the file's bytes) under the current regions and map. */
  async showScan(buffer, name) {
    await this.ready;
    for (const volume of [...this.nv.volumes].reverse()) this.nv.removeVolume(volume);
    const scan = await NVImage.loadFromUrl({ url: buffer.slice(0), name });
    this.nv.addVolume(scan);
    this.labels = NVImage.zerosLike(scan, "uint8");
    this.labels.setColormapLabel(this.colours());
    if (this.regions) this.labels.img.set(this.regions);
    this.nv.addVolume(this.labels);
    if (this.mode === "slices") this.layOut();
    this.map = null;
    if (this.wanted) await this.showMap(this.wanted);
  }

  /** Show region labels from mask bits, in the scan's voxel order. */
  showMask(mask) {
    this.regions = innermost(mask);
    this.labels.img.set(this.regions);
    this.nv.updateGLVolume();
  }

  /** Forget the last case's regions and map before a new one is shown. */
  clear() {
    this.regions = this.wanted = null;
    this.restores = 0;
  }

  /** Move the crosshair to voxel [x, y, z] of the scan's file grid. */
  centreOn([x, y, z]) {
    const affine = this.nv.volumes[0].hdr.affine;
    const mm = affine.slice(0, 3).map((row) => row[0] * x + row[1] * y + row[2] * z + row[3]);
    this.nv.scene.crosshairPos = this.nv.mm2frac(mm);
    this.nv.drawScene();
  }

  colours() {
    const lut = { R: [0], G: [0], B: [0], A: [0], I: [0], labels: [""] };
    for (const { name, label, colour } of REGIONS) {
      [lut.R[label], lut.G[label], lut.B[label]] = colour;
      lut.A[label] = this.hidden.has(name) ? 0 : 255;
      lut.I[label] = label;
      lut.labels[label] = name;
    }
    return lut;
  }

  setRegionVisible(name, visible) {
    if (visible) this.hidden.delete(name);
    else this.hidden.add(name);
    this.labels?.setColormapLabel(this.colours());
    this.nv.updateGLVolume();
  }

  /** Turn the 3D view slowly until the first touch: the page's one moving picture. */
  spin() {
    if (this.spinning || !matchMedia("(prefers-reduced-motion: no-preference)").matches) return;
    this.spinning = true;
    const stop = () => { this.spinning = false; };
    for (const type of ["pointerdown", "wheel", "keydown"]) this.nv.canvas.addEventListener(type, stop, { once: true });
    let onScreen = true; // no drawing while scrolled away
    new IntersectionObserver(([entry]) => { onScreen = entry.isIntersecting; }).observe(this.nv.canvas);
    const turn = () => {
      if (!this.spinning) return;
      if (onScreen) this.nv.setRenderAzimuthElevation(this.nv.scene.renderAzimuth + 0.2, this.nv.scene.renderElevation);
      requestAnimationFrame(turn);
    };
    requestAnimationFrame(turn);
  }

  /** The 3D view's starting angle and zoom. */
  resetView() {
    this.spinning = false;
    this.nv.setRenderAzimuthElevation(110, 10);
    this.nv.scene.volScaleMultiplier = 1;
    this.nv.drawScene();
  }

  /** Overlay one explanation map (a uint8 NIfTI file on the scan's grid), or none. */
  async showMap(url) {
    this.wanted = url;
    if (this.map) this.nv.removeVolume(this.map);
    this.map = null;
    if (!url) return;
    const map = await NVImage.loadFromUrl({ url, colormap: "green", cal_min: 1, cal_max: 255, opacity: 0.85 });
    if (this.wanted !== url || this.map) return; // another choice came in while this loaded
    this.map = map;
    this.nv.addVolume(map);
  }
}
