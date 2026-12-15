// Tour cards: a short walk through the page for a first visit, each card floating beside the part
// of the page it describes. Offered until finished or skipped once (remembered in localStorage);
// the header's Tour link opens it again. Keys: arrows to move, Escape to close.

const STEPS = [
  ["#choose", "Choose a brain", "Pick one of six real BraTS cases, or load four scans of your own. Nothing is uploaded: the files stay on this device."],
  ["#run-row", "Run the segmentation", "This button runs the network in your browser, window by window. Expect about 5 to 20 seconds."],
  ["#slices", "Three slices", "The scan cut three ways, with the tumour's three regions in colour. Click a slice to move the others there."],
  ["#render", "The 3D view", "The same brain as a volume. Drag to turn it, scroll or pinch to zoom, and hide any region."],
  ["#explain", "Why it drew that", "Grad-CAM maps and a live test that blanks one scan at a time show what the model relied on."],
  ["#results", "Results and limits", "How well it does on 251 test cases, how closely the browser matches PyTorch, and what it cannot do."],
];
const DONE = "tour-done";

const card = document.getElementById("tour");
const [count, title, text] = ["tour-count", "tour-title", "tour-text"].map((id) => document.getElementById(id));
const back = card.querySelector("[data-tour=back]");
const next = card.querySelector("[data-tour=next]");
const smooth = matchMedia("(prefers-reduced-motion: no-preference)").matches ? "smooth" : "auto";
let step = -1, opener = null;

function target() {
  return step < 0 ? null : document.querySelector(STEPS[step][0]);
}

/** Beside the target's top left corner, kept on screen. */
function place() {
  if (step < 0) return;
  const box = target().getBoundingClientRect();
  const margin = 16;
  const left = Math.min(Math.max(box.left, margin), innerWidth - card.offsetWidth - margin);
  const below = box.top + 24;
  const top = Math.min(Math.max(below, margin), innerHeight - card.offsetHeight - margin);
  card.style.transform = `translate(${Math.round(left)}px, ${Math.round(top)}px)`;
}

function go(to) {
  target()?.classList.remove("tour-target");
  step = to;
  const [selector, heading, words] = STEPS[step];
  const element = document.querySelector(selector);
  // A page can name the part a card points at, such as a figure panel (data-tour-ref).
  const ref = element.dataset.tourRef;
  count.textContent = `${step + 1} of ${STEPS.length}${ref ? `, ${ref}` : ""}`;
  title.textContent = heading;
  text.textContent = words;
  back.disabled = step === 0;
  next.textContent = step === STEPS.length - 1 ? "Finish" : "Next";
  element.classList.add("tour-target");
  element.scrollIntoView({ behavior: smooth, block: "start" });
  card.hidden = false;
  place();
  title.focus();
}

function close() {
  target()?.classList.remove("tour-target");
  step = -1;
  card.hidden = true;
  localStorage.setItem(DONE, "1");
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
card.addEventListener("keydown", (event) => {
  if (event.key === "Escape") close();
  else if (event.key === "ArrowRight" && step < STEPS.length - 1) go(step + 1);
  else if (event.key === "ArrowLeft" && step > 0) go(step - 1);
});
addEventListener("scroll", place, { passive: true });
addEventListener("resize", place);
for (const link of document.querySelectorAll("[data-tour-open]")) link.onclick = start;
document.getElementById("tour-offer").hidden = localStorage.getItem(DONE) === "1";
