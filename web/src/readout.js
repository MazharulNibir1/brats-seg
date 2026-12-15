// Prints each run's case and predicted region volumes into the [data-readout] cells under the
// slices, and marks the page as showing a result.
import { REGIONS, regionVolumes } from "./viewer.js";

document.addEventListener("segmented", ({ detail }) => {
  const volumes = regionVolumes(detail.mask, detail.spacing);
  const values = { case: detail.name, ...Object.fromEntries(REGIONS.map(({ name }) => [name, `${volumes[name].toFixed(1)} ml`])) };
  for (const element of document.querySelectorAll("[data-readout]")) {
    element.textContent = values[element.dataset.readout];
  }
  document.body.classList.add("has-result");
});
