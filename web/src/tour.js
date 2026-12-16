// Tour cards: a short walk through the page for a first visit. Each step scrolls its target into
// view and spotlights it: the rest of the page is dimmed behind a scrim that also blocks clicks,
// the target stays clickable through a cut-out, and the card sits beside it. Offered until
// finished or skipped once (remembered in localStorage); the header's Tour link opens it again.
// Keys: arrows to move, Escape to close.

const STEPS = [
  ["#choose", "Choose a brain", "Pick one of six real BraTS cases, or load four scans of your own. Nothing is uploaded: the files stay on this device."],
  ["#run-row", "Run the segmentation", "This button runs the network in your browser, window by window. Expect about 5 to 20 seconds."],
  [".plate", "Three slices", "The scan cut three ways, with the tumour's three regions in colour and rulers in mm. Click a slice to move the others there."],
  [".render", "The 3D view", "The same brain as a volume. Drag to turn it, scroll or pinch to zoom, and hide any region."],
  ["#explain", "Why it drew that", "Grad-CAM maps and a live test that blanks one scan at a time show what the model relied on."],
  ["#results", "Results and limits", "How well it does on 251 test cases, how closely the browser matches PyTorch, and what it cannot do."],
];
const DONE = "tour-done";
const PAD = 8, GAP = 16, EDGE = 16, RADIUS = 6; // px

const card = document.getElementById("tour");
const scrim = document.getElementById("tour-scrim");
const [count, title, text] = ["tour-count", "tour-title", "tour-text"].map((id) => document.getElementById(id));
const back = card.querySelector("[data-tour=back]");
const next = card.querySelector("[data-tour=next]");
const smooth = matchMedia("(prefers-reduced-motion: no-preference)").matches ? "smooth" : "auto";
let step = -1, opener = null;

const target = () => document.querySelector(STEPS[step][0]);

/** A rounded rectangle as an SVG path, for the scrim's cut-out. */
function rounded({ left: l, top: t, right: r, bottom: b }) {
  const R = Math.min(RADIUS, (r - l) / 2, (b - t) / 2);
  return `M${l + R} ${t}H${r - R}A${R} ${R} 0 0 1 ${r} ${t + R}V${b - R}A${R} ${R} 0 0 1 ${r - R} ${b}`
    + `H${l + R}A${R} ${R} 0 0 1 ${l} ${b - R}V${t + R}A${R} ${R} 0 0 1 ${l + R} ${t}Z`;
}

/** The card below, right of, left of or above the target, whichever fits first. A target too tall
 * for any of them gets the card at the foot of the screen and is spotlit only above it. */
function place() {
  if (step < 0) return;
  const box = target().getBoundingClientRect();
  const [W, H] = [document.documentElement.clientWidth, innerHeight];
  const [w, h] = [card.offsetWidth, card.offsetHeight];
  const hole = { left: Math.max(box.left - PAD, 0), top: box.top - PAD, right: Math.min(box.right + PAD, W), bottom: box.bottom + PAD };
  const x = (at) => Math.min(Math.max(at, EDGE), W - w - EDGE);
  const y = (at) => Math.min(Math.max(at, EDGE), H - h - EDGE);
  let at;
  if (hole.bottom + GAP + h <= H - EDGE) at = [x(hole.left), hole.bottom + GAP];
  else if (hole.right + GAP + w <= W - EDGE) at = [hole.right + GAP, y(hole.top)];
  else if (hole.left - GAP - w >= EDGE) at = [hole.left - GAP - w, y(hole.top)];
  else if (hole.top - GAP - h >= EDGE) at = [x(hole.left), hole.top - GAP - h];
  else {
    at = [x(hole.left), H - h - EDGE];
    hole.bottom = Math.min(hole.bottom, at[1] - GAP);
  }
  hole.top = Math.max(hole.top, 0);
  hole.bottom = Math.min(hole.bottom, H);
  card.style.transform = `translate(${Math.round(at[0])}px, ${Math.round(at[1])}px)`;
  const cut = hole.bottom - hole.top > 2 * RADIUS ? rounded(hole) : "";
  scrim.style.clipPath = `path(evenodd, "M0 0H99999V99999H0Z${cut}")`;
}

function go(to) {
  step = to;
  const [, heading, words] = STEPS[step];
  count.textContent = `${step + 1} of ${STEPS.length}`;
  title.textContent = heading;
  text.textContent = words;
  back.disabled = step === 0;
  next.textContent = step === STEPS.length - 1 ? "Finish" : "Next";
  card.hidden = scrim.hidden = false;
  scrollTo({ top: scrollY + target().getBoundingClientRect().top - PAD - EDGE, behavior: smooth });
  place();
  title.focus({ preventScroll: true });
}

function close() {
  step = -1;
  card.hidden = scrim.hidden = true;
  try { localStorage.setItem(DONE, "1"); } catch {} // storage can be blocked; the tour still works
  document.getElementById("tour-offer").hidden = true;
  opener?.focus();
}

function start(event) {
  event?.preventDefault();
  opener = document.activeElement;
  go(0);
}

back.onclick = () => go(step - 1);
next.onclick = () => (step === STEPS.length - 1 ? close() : go(step + 1));
card.querySelector("[data-tour=skip]").onclick = close;
addEventListener("keydown", (event) => {
  if (step < 0) return;
  if (event.key === "Escape") close();
  else if (!card.contains(event.target)) return;
  else if (event.key === "ArrowRight" && step < STEPS.length - 1) go(step + 1);
  else if (event.key === "ArrowLeft" && step > 0) go(step - 1);
});
// Keyboard focus stays on the card or the spotlit target, like the pointer.
addEventListener("focusin", (event) => {
  if (step >= 0 && !card.contains(event.target) && !target().contains(event.target)) title.focus({ preventScroll: true });
});
addEventListener("scroll", place, { passive: true });
addEventListener("resize", place);
new ResizeObserver(place).observe(document.body); // the page reflows, for example after a run
for (const link of document.querySelectorAll("[data-tour-open]")) link.onclick = start;
try { document.getElementById("tour-offer").hidden = localStorage.getItem(DONE) === "1"; } catch {}
