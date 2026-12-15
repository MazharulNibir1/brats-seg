// Prints each run's facts into any [data-readout] element on the page: the case, the predicted
// volume of each region, the time, backend, precision and model checksum. A [data-print] block
// prints in, top to bottom, unless the visitor asked for less motion.
import { REGIONS, regionVolumes } from "./viewer.js";

document.addEventListener("segmented", ({ detail }) => {
  const volumes = regionVolumes(detail.mask, detail.spacing);
  const values = {
    case: detail.name,
    time: `${(detail.ms / 1000).toFixed(1)} s`,
    backend: detail.backend,
    precision: detail.precision,
    model: `sha256 ${detail.sha256.slice(0, 12)}`,
    ...Object.fromEntries(REGIONS.map(({ name }) => [name, `${volumes[name].toFixed(1)} ml`])),
  };
  for (const element of document.querySelectorAll("[data-readout]")) {
    element.textContent = values[element.dataset.readout];
  }
  document.body.classList.add("has-result");
  if (!matchMedia("(prefers-reduced-motion: no-preference)").matches) return;
  for (const block of document.querySelectorAll("[data-print]")) {
    block.animate([{ clipPath: "inset(0 0 100% 0)" }, { clipPath: "inset(0)" }],
      { duration: 700, easing: "cubic-bezier(0.16, 1, 0.3, 1)" });
  }
});
