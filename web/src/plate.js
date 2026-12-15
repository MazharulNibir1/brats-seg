// The atlas plate (index.html): millimetre rulers along the outer edges of the three slice views,
// an atlas label for each view and the crosshair in mm. All positions come from NiiVue's own tile
// geometry (screenSlices) and scanner coordinates, so the rulers match the drawn image and never
// sit on it: they are drawn in the frame around the canvas.

const SVG = "http://www.w3.org/2000/svg";
const PLANES = [["Axial", 2], ["Coronal", 1], ["Sagittal", 0]]; // name, the axis it cuts
const TICK = 10, LABEL = 50, SHORT = 4, LONG = 8; // mm, mm, px, px

const frame = document.getElementById("rulers");
const crosshair = document.getElementById("crosshair");
const mm = (value) => `${Math.round(value)}`.replace("-", "−");

function element(tag, attributes, text) {
  const node = document.createElementNS(SVG, tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  if (text !== undefined) node.textContent = text;
  return node;
}

/** One ruler: ticks every 10 mm of [from, to] mm, labelled every 50; `at(mm)` is the pixel along
 * the ruler, `side` the direction ticks grow from the canvas edge ({x, y} unit vector). `taken`:
 * label positions already on this edge, where two tiles meet. */
function ruler(from, to, at, [x0, y0], side, horizontal, taken) {
  const parts = [];
  const [low, high] = [Math.min(from, to), Math.max(from, to)];
  for (let value = Math.ceil(low / TICK) * TICK; value <= high; value += TICK) {
    const labelled = value % LABEL === 0;
    const length = labelled ? LONG : SHORT;
    const [x, y] = horizontal ? [at(value), y0] : [x0, at(value)];
    parts.push(element("line", { x1: x, y1: y, x2: x + side.x * length, y2: y + side.y * length }));
    const along = horizontal ? x : y;
    if (labelled && !taken.some((p) => Math.abs(p - along) < 34)) {
      taken.push(along);
      parts.push(element("text", {
        x: x + side.x * (LONG + 4), y: y + side.y * (LONG + 4),
        "text-anchor": horizontal ? "middle" : side.x < 0 ? "end" : "start",
        "dominant-baseline": horizontal ? (side.y > 0 ? "hanging" : "auto") : "middle",
      }, mm(value)));
    }
  }
  return parts;
}

function draw(nv) {
  const canvas = nv.canvas;
  const tiles = nv.screenSlices.slice(0, 3);
  if (tiles.length < 3) return;
  const dpr = nv.uiData.dpr;
  const box = canvas.getBoundingClientRect(), around = frame.getBoundingClientRect();
  const [left, top] = [box.left - around.left, box.top - around.top];
  const [right, bottom] = [left + box.width, top + box.height];
  // Pixel of `value` mm along a tile's horizontal (0) or vertical (1) axis, in the frame.
  const pixel = ({ leftTopWidthHeight: [l, t, w, h], leftTopMM, fovMM }, axis) => (value) => {
    const f = (value - leftTopMM[axis]) / fovMM[axis];
    return axis === 0 ? left + (l + f * w) / dpr : top + (t + (1 - f) * h) / dpr;
  };
  const span = (tile, axis) => [tile.leftTopMM[axis], tile.leftTopMM[axis] + tile.fovMM[axis]];
  const row = box.width >= box.height;
  const edges = row // [tile, axis, edge position, tick direction]
    ? [[0, 0, [0, bottom], { x: 0, y: 1 }], [1, 0, [0, bottom], { x: 0, y: 1 }], [2, 0, [0, bottom], { x: 0, y: 1 }],
      [0, 1, [left, 0], { x: -1, y: 0 }], [2, 1, [right, 0], { x: 1, y: 0 }]]
    : [[0, 1, [left, 0], { x: -1, y: 0 }], [1, 1, [left, 0], { x: -1, y: 0 }], [2, 1, [left, 0], { x: -1, y: 0 }],
      [0, 0, [0, top], { x: 0, y: -1 }], [2, 0, [0, bottom], { x: 0, y: 1 }]];
  const taken = {};
  const parts = edges.flatMap(([t, axis, origin, side]) =>
    ruler(...span(tiles[t], axis), pixel(tiles[t], axis), origin, side, axis === 0, taken[origin] ??= []));

  const centre = nv.frac2mm(nv.scene.crosshairPos);
  tiles.forEach(({ leftTopWidthHeight: [l, t] }, i) => {
    const [name, cut] = PLANES[i];
    // Above the row, clear of the image and the crosshair; in a column, in each tile's corner.
    const at = row ? { x: left + l / dpr, y: top - 12 } : { x: left + l / dpr + 8, y: top + t / dpr + 8, "dominant-baseline": "hanging" };
    parts.push(element("text", { class: "plane", ...at }, `${name}, ${"xyz"[cut]} = ${mm(centre[cut])} mm`));
  });
  frame.replaceChildren(...parts);
  crosshair.textContent = `x ${mm(centre[0])}, y ${mm(centre[1])}, z ${mm(centre[2])} mm`;
}

let attached = false;
document.addEventListener("segmented", ({ detail: { slices } }) => {
  if (attached) return;
  attached = true;
  const { nv } = slices;
  let queued = false;
  const redraw = nv.drawScene.bind(nv);
  // NiiVue redraws on clicks, resizes and new volumes; the rulers follow each redraw, once a frame.
  nv.drawScene = () => {
    redraw();
    if (queued) return;
    queued = true;
    requestAnimationFrame(() => { queued = false; draw(nv); });
  };
  nv.drawScene();
});
