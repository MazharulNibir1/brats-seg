// NiiVue 0.69.0 (BSD-2-Clause) view of one case: three slice views and a 3D volume render of the
// brain, with the tumour regions as a label overlay and, for the sample case, an explanation map.
import { MULTIPLANAR_TYPE, NVImage, Niivue, SHOW_RENDER, SLICE_TYPE } from "../node_modules/@niivue/niivue/dist/index.js";

// The regions are nested, ET inside TC inside WT, so each voxel gets the innermost one.
// Mask bits as in sliding_window.js: 1 TC, 2 WT, 4 ET.
export const REGIONS = [
  { name: "WT", label: 1, colour: [255, 220, 0], text: "whole tumour" },
  { name: "TC", label: 2, colour: [230, 40, 40], text: "tumour core" },
  { name: "ET", label: 3, colour: [40, 140, 255], text: "enhancing tumour" },
];

/** Mask bits to the label of the innermost region, per voxel. */
export function innermost(mask) {
  return mask.map((bits) => (bits & 4 ? 3 : bits & 1 ? 2 : bits & 2 ? 1 : 0));
}

const VIEWS = {
  slices: [SLICE_TYPE.MULTIPLANAR, SHOW_RENDER.NEVER],
  "3d": [SLICE_TYPE.RENDER, SHOW_RENDER.NEVER],
  both: [SLICE_TYPE.MULTIPLANAR, SHOW_RENDER.ALWAYS],
};

export class Viewer {
  constructor(canvas) {
    this.nv = new Niivue({
      backColor: [0, 0, 0, 1], multiplanarLayout: MULTIPLANAR_TYPE.GRID, loadingText: "no case yet",
    });
    this.ready = this.nv.attachToCanvas(canvas);
    this.hidden = new Set();
    this.labels = this.map = null;
  }

  /** Show a scan (the file's bytes) and drop everything shown before. */
  async showScan(buffer, name) {
    await this.ready;
    for (const volume of [...this.nv.volumes].reverse()) this.nv.removeVolume(volume);
    const scan = await NVImage.loadFromUrl({ url: buffer, name });
    this.nv.addVolume(scan);
    this.labels = NVImage.zerosLike(scan, "uint8");
    this.labels.setColormapLabel(this.colours());
    this.nv.addVolume(this.labels);
    this.map = this.wanted = null;
  }

  /** Show region labels from mask bits, in the scan's voxel order. */
  showMask(mask) {
    this.labels.img.set(innermost(mask));
    this.nv.updateGLVolume();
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
    this.labels.setColormapLabel(this.colours());
    this.nv.updateGLVolume();
  }

  /** "slices", "3d" or "both". */
  setView(view) {
    const [sliceType, showRender] = VIEWS[view];
    this.nv.opts.multiplanarShowRender = showRender;
    this.nv.setSliceType(sliceType);
  }

  /** Overlay one explanation map (a uint8 NIfTI file on the scan's grid), or none. */
  async showMap(url) {
    this.wanted = url;
    if (this.map) this.nv.removeVolume(this.map);
    this.map = null;
    if (!url) return;
    const map = await NVImage.loadFromUrl({ url, colormap: "warm", cal_min: 1, cal_max: 255 });
    if (this.wanted !== url || this.map) return; // another choice came in while this loaded
    this.map = map;
    this.nv.addVolume(map);
  }
}
