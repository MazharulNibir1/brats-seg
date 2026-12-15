# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users
Primary: hiring panels for UK Research Officer and healthcare-AI roles, skimming for one to two minutes. They need to see the tool work, see honest results, and see who built it. Secondary: ML and medical-imaging researchers who run their own scans and read the method and numbers closely.

## Product Purpose
A research demo: a 4.7 M-parameter 3D network segments glioma (tumour core, whole tumour, enhancing tumour) from four MRI scans inside the browser, with slice and 3D views and explanations. Success: a visitor segments a real case within seconds of arriving and leaves trusting the numbers.

## Positioning
The whole model runs in the visitor's browser tab (ONNX Runtime Web, WebGPU) and matches PyTorch voxel for voxel; nothing is uploaded. Every number on the page comes from a file the repository produces, including a null result (distillation had no measurable effect) and a failure case.

## Operating Context
Visitors arrive from a CV, portfolio or GitHub link, mostly on a laptop in Chrome. Six bundled BraTS 2023 test cases are the normal path; researchers may load their own four skull-stripped, co-registered NIfTI scans. Segmentation takes about 4.5 to 17 s on a MacBook Pro M3 Pro.

## Capabilities and Constraints
- Six sample cases (large tumour on T2, oedema on FLAIR, plain T1, a second scan on T1 with contrast, the smallest tumour, a hard case) plus user upload of four NIfTI files.
- Three slice views side by side; a separate 3D viewer block; selectable background scan; per-region show/hide; expert labels toggle for samples.
- Explanations: precomputed Grad-CAM for the samples; live modality occlusion for any case. Integrated gradients failed a sanity check and are not shown.
- A guided tour of cards (owner request), reopenable from the header.
- Static site on GitHub Pages; sample data fetched from a release at build time; no runtime CDN or font requests. Plain HTML, CSS and ES modules; NiiVue 0.69.0 and onnxruntime-web 1.31.1.
- Research demo only, not for clinical use.

## Brand Commitments
- Creator credit written as on the owner's other project: "by Md. Mazharul Islam Nibir" in the header, linked to https://personalportfoliowebsite-iota.vercel.app/; a "From the creator" section with GitHub, Google Scholar and LinkedIn; footer "© 2026 Md. Mazharul Islam Nibir".
- Visual reference the owner made binding: minimal and technical, taking cues from https://hyperspectral-imaging-tissue-segmen.vercel.app/ without copying it. Light page background; the MRI viewers themselves stay dark.
- Licence notices: code MIT, model weights and BraTS data CC BY-NC 4.0 with the BraTS attribution sentence and citations.

## Evidence on Hand
docs/results/results.md, docs/results/per_case.csv, docs/results/precision.md, docs/browser_speed.md, reports/design.md. No testimonials, users or press exist; none may be invented.

## Product Principles
- The tool first: the demo is the argument.
- Every claim is a measured number with its source.
- Show limits and failures as plainly as successes.
- Nothing the visitor loads leaves their device.
