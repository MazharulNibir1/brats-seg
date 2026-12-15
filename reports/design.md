# Design

Distil MONAI's 62 M-parameter SwinUNETR into a small 3D CNN, test it without leakage, and run it in the browser.

**Labels.** [V] verified: read in source or documentation, or measured. [E] estimate. [U] unknown until a named step. Sources checked 14 December 2026. The pod inspection (M1a) and teacher check (M1b) have run; no training has.

**Main decisions**

- Student: MONAI `SegResNet` with instance norm and trilinear upsampling. Width 16 (4.70 M parameters), fixed by a browser speed test **before** any training ([results](../docs/browser_speed.md)).
- Distillation: one added term, a temperature-scaled binary KL on sigmoid outputs. Everything else is identical in both arms.
- Runtime: `onnxruntime-web` 1.31.1 through the `onnxruntime-web/webgpu` import, with WASM as fallback. It supports Conv3D and ConvTranspose3D, but Conv3D is slow. Speed is the main risk.
- Explanations: Grad-CAM precomputed for the six sample cases; modality occlusion runs live.

## 1. Milestones

"Owner" steps run on the pod or need the owner's decision. Each training run needs the owner's go-ahead.

| # | Work | Who | Done when |
|---|---|---|---|
| **M1a** | Inspect the pod and data (below) | Owner runs | Output reviewed; mapping rule agreed |
| **M1b** | **Reproduce the teacher's fold-0 Dice** | Owner runs | Within tolerance. **Checkpoint** |
| M2 | Browser speed test with untrained weights, laptop only (section 4). Can overlap M1 | Engineer | Student width fixed. **Checkpoint** |
| M3 | Splits, data pipeline, training, tests, CI, Dockerfile | Engineer | `--debug` and CI pass |
| M4a | 500-step pilot of each arm: speed, RAM, loss sizes | Owner runs | Budget in section 7 replaced by measurements. **Checkpoint** |
| M4b | 1 seed x 2 arms | Owner runs | **Checkpoint before each run** |
| M5 | One test-set evaluation, statistics, failure cases | Owner runs | Per-case CSV and results table |
| M6 | ONNX export, precision choice on val, parity | Both | Section 4 checks pass |
| M7 | Demo and explanations | Engineer | Works from a Pages build |
| M8 | README, model card, limitations, role mapping | Both | Every claim traces to a file |

**M1a prints, and changes nothing:**

- Python, NumPy and torch versions, the cgroup memory limit and free disk. `pyproject.toml` needs Python 3.12 or later, and the teacher loader uses `np._core`, which NumPy 1.x lacks.
- Sheet names, column names and five rows of the mapping workbook. Mapping code is written only after this. If no column leads to 2021 IDs, stop and ask.
- For every case: the five files exist, shape, spacing, orientation, label values (must be within {0, 1, 2, 3}), brain-box size, empty regions, and repeated patient IDs.

**M1a result (14 December 2026).** Python 3.12.15, NumPy 2.3.5, torch 2.9.1, 24 GiB limit, 11.9 GiB free disk; MONAI and einops are missing. All 1251 cases are complete and readable, on one geometry (240x240x155, 1 mm, LPS), with labels within {0, 1, 2, 3}. ET is empty in 33 cases and TC in 6.

**Mapping rule:** look up the 2023 folder name in column `BraTS2023` of `Sheet1` and take column `BraTS2021`. All 1251 cases match exactly one fold-file ID, and the fold sizes are 251/250/250/250/250. Never match by number: it differs in 118 cases.

**M1b protocol.** Fold-0 cases (251), fp32. Load in the order t2f, t1c, t1n, t2w; convert labels with ET = 3; apply `NormalizeIntensityd(nonzero=True, channel_wise=True)`. No reorientation, respacing or cropping. ROI 128³, constant blending, sigmoid, threshold 0.5. Overlap **0.5**, the original validation default [V: [main.py](https://github.com/Project-MONAI/research-contributions/blob/main/SwinUNETR/BRATS21/main.py)]; 0.6 is only a diagnostic. Dice skips regions with empty ground truth, then averages the three region means, as the original did [V].

| Mean Dice minus 0.8854 | Action |
|---|---|
| Within ±0.005 | Pass |
| ±0.005 to ±0.010 | Explain the gap before continuing |
| Beyond ±0.010 | Stop. Check, in order: mapping, channel order, label conversion, axis order, overlap, precision |

The tolerance is two-sided because a wrong mapping can *raise* Dice by letting in the teacher's training cases. As a contrast, also score 100 cases from folds 1-4: they should score clearly higher. If not, suspect the mapping.

**M1b result (14 December 2026): pass.** Teacher Dice on fold 0, regions with empty ground truth skipped:

| Cases | TC | WT | ET | Mean |
|---|---|---|---|---|
| All 251 | 0.8907 | 0.9139 | 0.8549 | **0.8865** (published: 0.8854) |
| 44 whose patient is also in the teacher's training folds | 0.8909 | 0.9188 | 0.8333 | 0.8810 |
| Other 207 | 0.8906 | 0.9129 | 0.8595 | 0.8877 |
| Contrast: 100 cases the teacher trained on | 0.9220 | 0.9246 | 0.8969 | 0.9145 |

- **Teacher network:** MONAI 1.5.0 changed the `PatchMerging` layer, and the weights still load without an error. Always load the teacher through `load_teacher`, which restores the original layer.
- **Published score:** the original code's 0.5 threshold had no effect, so 0.8854 appears to be Dice on raw probabilities. On that measure we get 0.8861. Every other result here uses Dice at threshold 0.5.
- **Speed:** 2.4 s per case in fp32 on the L40S, loading included.

**If time is short, cut in this order:** INT8; WASM tuning beyond "it works"; live occlusion (keep the precomputed maps). Do not cut the leakage-free test, the paired test, the explanation layer or the limitations section.

## 2. Student and distillation

### Student

`SegResNet(in=4, out=3, norm=INSTANCE affine, blocks_down=(1,2,2,4), blocks_up=(1,1,1), upsample_mode="nontrainable")`. Input 1x4x128³; output logits TC, WT, ET.

| Width | Params [V] | GMAC per 128³ window [V] | fp16 file [E] | 8 windows at the reported Conv3D rate [E] |
|---|---|---|---|---|
| 16 | 4.70 M | 148 | 9.4 MB | 28 s |
| 12 | 2.65 M | 84 | 5.3 MB | 16 s |
| 8 | 1.18 M | 38 | 2.4 MB | 7 s |

Time = 8 x 2 x GMAC / 84 GFLOP/s, a rate reported on an M3 Max [V: [ORT #34087](https://github.com/microsoft/onnxruntime/issues/34087)]. Ordinary laptops may be several times slower.

Why these operations:

- **Plain convolutions only.** Grouped Conv3D is rejected on WebGPU [V].
- **Instance norm, not MONAI's default group norm.** It exports to one supported operator and works at width 12.
- **Trilinear resize, not ConvTranspose3D.** It is MONAI's default, and ConvTranspose3D only reached WebGPU in 1.31.0.
- **Additive skips.** No full-resolution concatenation. At width 16 the largest fp32 tensor is already 128 MiB, WebGPU's default binding limit.

**Width rule:** the largest width that finishes a case in 20 s or less in M2, leaving 10 s for loading and drawing. Accuracy plays no part, so no data is used. Name the exact MacBook beside every latency figure and do not call it mid-range. Add a lower-spec device if the owner can supply one.

### Loss

- Both arms: `L_seg = soft Dice + BCE` against the labels.
- KD arm: `L = L_seg + α · T² · KL(σ(t/T) ‖ σ(s/T))`, a Bernoulli KL per voxel and region, averaged over the three regions and brain voxels. A softmax KL would be wrong: the regions overlap.
- **T = 2, α = 1**, fixed in advance and not tuned. Tuning only the KD arm would favour it.
- The label loss keeps weight 1 in both arms, so the KL term is the only difference. No feature distillation.
- The pilot checks that the KL term is finite and is neither negligible nor dominant. Any change is logged and made before M4b.

The teacher is frozen, in eval mode under bf16, and sees the same augmented crop as the student. Logits are never written to disk.

### Training, both arms

- 128³ uniform random crops, batch 4, 22,500 steps (90,000 crops, about 100 epochs).
- AdamW, learning rate 1e-3, weight decay 1e-5, 500-step warm-up then cosine, gradient clipping at 1.0, bf16.
- The teacher's own augmentation: three flips (p = 0.5), intensity scale and shift of 0.1. Run on the GPU.
- One seed (0) per arm for now. The seed is a config value and results are stored per seed, so more can be added without code changes. For each seed, both arms share initial weights, crop order and augmentation, derived from (seed, step) so resuming does not change them.
- Validation every 2,250 steps, so the 10th and last falls on the final step. Keep the last and the best checkpoints; best uses the val mean Dice under the empty-region rule of section 3.

**Expected limit:** the teacher was trained on these same cases, so its outputs there may be close to the labels and add little. A null result is reportable.

## 3. Evaluation

### Split

- Test: the 251 fold-0 cases. Remaining folds: 10% val, seeded, the rest train (nominally 900/100).
- **Group by patient.** IDs sharing `BraTS-GLI-XXXXX` are the same patient, and some have several scans [V: [organiser reply](https://www.synapse.org/Synapse:syn64153130/discussion/threadId=11951)]. Val is drawn by patient. Any train/val case that shares a patient with a test case is dropped and counted.
- Measured: 1133 patients, 118 with two scans. 44 patients have one scan in fold 0 and one outside it, so 44 cases are dropped, leaving **956** for train and val. The other 207 test cases have no patient in the teacher's training folds.
- The teacher's own folds cannot be fixed. If it trained on a test patient's other scan, report how many, and repeat the results without those cases.
- Checkpoint, threshold, precision and width choices use val or timing only, never test. Threshold stays 0.5 with no post-processing.

**Two exceptions to state in the README**

1. M1b scores the *teacher* on the test fold before students exist. No student decision uses that score.
2. The teacher's checkpoint was itself selected as the best epoch on fold 0 [V: trainer.py]. It never trained on those cases, but its test score is optimistic, and a trace of that selection could reach the KD student.

### Metrics

Per case and region, at 1 mm spacing. "Absent" means no ground-truth voxels; ET can be absent.

| Case | Dice | HD95 |
|---|---|---|
| Both present | 2·\|A∩B\| / (\|A\|+\|B\|) | Larger of the two directed 95th-percentile surface distances, mm |
| Both empty | 1 | 0 |
| Only one empty | 0 | 373.13 mm, the diagonal of a 240x240x155 volume |

This penalises false alarms and misses. Also report MONAI's convention (skip absent regions) for comparison with 0.8854, the number of absent regions, and medians, since the HD95 penalty dominates means.

Student inference matches the browser: brain-box crop, 128³ windows, overlap 0.5, constant blending. The teacher keeps its original protocol.

### Statistics

- The unit is the case, paired across the two arms. If the test fold holds several scans of one patient, those cases are not independent: report how many, and repeat the primary test on per-patient averages as a check.
- **Primary:** KD minus baseline, mean Dice over the three regions, two-sided Wilcoxon signed-rank, α = 0.05.
- **Secondary:** the six region x metric comparisons, Holm-corrected.
- Report the mean difference with a 95% patient-bootstrap interval (10,000 resamples, fixed seed) before any p-value. The teacher is descriptive only.
- **Fixed before any test result was seen (15 December 2026):** Wilcoxon drops zero differences (SciPy's default). The teacher's test Dice must match M1b within 0.001 mean Dice, or the evaluation stops. Students get inputs rounded to fp16 under bf16 autocast, exactly as in validation; "fp32" for the teacher uses PyTorch's defaults, which allow TF32 convolutions, as in M1b. HD95 uses MONAI's surface definition (face-connected boundary voxels, 1 mm, interpolated percentile), so it is not directly comparable with the BraTS challenge toolkit. A resume on another GPU is allowed, and every GPU used is listed.
- **Test result (15 December 2026, [docs/results/results.md](../docs/results/results.md)):** the teacher matched M1b (0.8865 under MONAI's rule; largest change in one case and region 0.0006). Primary: distilled minus baseline mean Dice +0.0000 [-0.0042, +0.0043], Wilcoxon p 0.496; no secondary comparison is significant after Holm. Distillation showed no effect on this seed. Both students (0.8954 and 0.8955) score above the teacher (0.8786); why is not tested (2023 against 2021 labels, a different recipe).
- **BraTS-GLI-00753-001** scores 0 for both students; the teacher scores 0.63. Checked after the result, which stays unchanged: intensities are ordinary (normalised maximum 8.9), the brain box holds the whole brain, and a separate run gives the same all-negative logits (largest WT logit -2.4), also with inputs clipped to ±5. So the model itself fails on this case; the pipeline is not at fault. The teacher trained on this patient's other scan (00753-000), which the split dropped for the students.
- Test set: 251 cases from 246 patients; 5 patients have two test scans.
- **Limit of one seed (state in the README):** the test covers new cases for *these two* trained models. It cannot show whether KD would win again on retraining, because training variation is not measured. If seeds are added later, average each case over seeds before testing and show every per-seed difference.

## 4. ONNX and browser

### Operator support, `onnxruntime-web` 1.31.1 (npm `latest`)

Two WebGPU backends exist. The default import uses the deprecated JSEP backend; `onnxruntime-web/webgpu` uses the native one [V: [JSEP_Deprecation.md](https://github.com/microsoft/onnxruntime/blob/v1.31.1/docs/JSEP_Deprecation.md)]. **Use the native one.** The published `webgpu-operators.md` describes JSEP only, so it does not settle native support; the source does.

| Operation | WebGPU, native | WASM |
|---|---|---|
| Conv3D | **Yes**, `group=1` only, slow per-element shader [V: [conv.cc](https://github.com/microsoft/onnxruntime/blob/v1.31.1/onnxruntime/core/providers/webgpu/nn/conv.cc), [PR #27917](https://github.com/microsoft/onnxruntime/pull/27917)] | Yes [V: [README](https://github.com/microsoft/onnxruntime/blob/v1.31.1/js/web/README.md) claims all ai.onnx operators] |
| ConvTranspose3D | **Yes, from 1.31.0**; absent in 1.30.1 [V: [PR #32688](https://github.com/microsoft/onnxruntime/pull/32688), tag comparison]. Its author did not rebuild the browser version | Yes [V: [conv_transpose.cc](https://github.com/microsoft/onnxruntime/blob/v1.31.1/onnxruntime/core/providers/cpu/nn/conv_transpose.cc)] |
| 3D resize | Nearest; trilinear when batch and channel scales are 1 [V: [resize_impl.cc](https://github.com/microsoft/onnxruntime/blob/v1.31.1/onnxruntime/core/providers/webgpu/tensor/resize_impl.cc)] | Same rule [V: upsample.cc] |
| Instance norm | Yes, any spatial rank [V: [instance_norm.cc](https://github.com/microsoft/onnxruntime/blob/v1.31.1/onnxruntime/core/providers/webgpu/nn/instance_norm.cc)] | Yes [V] |
| fp16 | Conv3D was correct and 1.55x faster than fp32 on one machine [V: [PR #32357](https://github.com/microsoft/onnxruntime/pull/32357)]. On JSEP, affected versions silently return zeros. Whole student [U] | Conv3D gives correct output [V: same PR]; no speed gain expected [E] |
| INT8 | No `QLinearConv` or `ConvInteger` kernel registered [V: [provider](https://github.com/microsoft/onnxruntime/blob/v1.31.1/onnxruntime/core/providers/webgpu/webgpu_execution_provider.cc)] | `QLinearConv` has an N-D path [V: [qlinearconv.cc](https://github.com/microsoft/onnxruntime/blob/v1.31.1/onnxruntime/core/providers/cpu/quantization/qlinearconv.cc)]; speed [U] |

The 1.31.1 browser binary contains the native 3D code paths [V: searched the shipped file].

**Speed evidence conflicts.** ORT #34087 (open) measures Conv3D at 0.08 TFLOP/s on an M3 Max, slower than ORT's native CPU path. PR #32357 reports a full 3D U-Net in under 0.15 s on an M5 Pro, using the older backend. Neither is this student.

### M2 speed test

Export untrained students at widths 16, 12 and 8, in fp32 and fp16. On the development laptop in Chrome, time 8 windows with WebGPU and with WASM (1 and 4 threads) after one warm-up. Record peak memory, nodes that fall back to CPU, and maximum error against PyTorch. Also confirm that one import serves both backends. The test page is throwaway and is not committed.

If width 8 misses 20 s on WebGPU, go in this order:

1. WASM with threads.
2. Rewrite each Conv3D as MatMul at export; #34087 reports 8.3x on another model. Extra work, so ask first.
3. **Ask the owner about a 2.5D student.** Nothing so far requires it.

### Export and parity

- Fixed 1x4x128³ input, opset 18. ORT Web 1.31 is reported to read ONNX IR 13 at most.
- Ship fp16, with inputs and outputs left as fp32. Ship fp32 for devices without `shader-f16`. Both stay under 20 MB at every width (fp32 at width 16 is 18.8 MB). The ORT runtime adds about 7.1 MB compressed [V: measured].
- INT8 is tried for WASM only, calibrated on train cases, and shipped only if it is faster and loses at most 0.005 val Dice.
- **Parity:** PyTorch against ONNX Runtime on one fixed tensor in CI. Then 10 test cases, drawn by seed before M5, run in the real browser; report the Dice difference. Target: at most 0.002 per region.
- **Cases, drawn after M5 without looking at their scores** (`random.Random(0).sample(sorted(test), 11)`): parity uses the first 10 (01404-000, 00593-000, 01242-000, 01451-000, 00630-000, 00033-000, 00413-000, 01659-000, 00751-000, 00729-000); the 11th, BraTS-GLI-00613-001, is the demo's sample case. The draw was planned before M5 but made after it; it used no results.
- **Shipped model (owner, after M5):** the baseline student, seed 0. `cli export` writes `web/models/student_fp16.onnx` (9.4 MB) and `student_fp32.onnx` (18.9 MB) with `student.json` (channel and region order, protocol, checkpoint SHA-256). Largest logit error against PyTorch on one fixed input, ONNX Runtime CPU, relative to the largest logit: 1.3e-4 fp32, 2.0e-3 fp16 [V]. The `.onnx` files are gitignored until the owner decides how Pages gets them.
- **Precision check on val (M6).** The pod has no ONNX Runtime, so `cli precision` runs the fp16 *proxy* in PyTorch: weights and activations cast to fp16 on the GPU, inputs and logits fp32, as in the exported file; the reference is fp32 with TF32 off. Installing ONNX Runtime would not measure the shipped path either: its CPU provider computes many fp16 nodes in fp32, and the browser's WebGPU kernels differ again. The shipped file itself is checked by the browser parity below. Ship fp16 only if both pass (`configs/export.yaml`). **Result:** val mean Dice is identical to four decimals in every region (TC 0.9143, WT 0.9461, ET 0.8839), so fp16 ships ([docs/results/precision.md](../docs/results/precision.md)).
- **Browser parity (15 December 2026, [V]):** fp16 on WebGPU in headless Chrome 159 on the M3 Pro MacBook of the speed test, against PyTorch fp32 on MPS, same protocol. 1 - mean Dice between the two masks: TC 0.0004, WT 0.0002, ET 0.0001, so it passes. The largest single case is 0.0038 (TC, 00033-000). Browser Dice against the labels minus PyTorch's, mean: +0.0002, -0.0000, -0.0001. Time per case, model loaded: 8.8-17.2 s for 4-8 windows, 4.5 s for 2. `scripts/serve_web.py` serves `web/parity.html`, which writes masks for `cli parity`; neither is part of the Pages site.
- **The WASM fallback (fp32 file, 4 threads) misses the target** on the same cases: 1 - mean agreement TC 0.0047, WT 0.0005, ET 0.0009, almost all from one case (00033-000, TC 0.954 against 0.996 for WebGPU fp16). 9.6-18.9 s per case. The MPS reference equals a CPU reference exactly on that case, so the error is in ONNX Runtime's CPU kernels: on one fixed input, ONNX Runtime CPU in Python differs from PyTorch by 6.2e-3 at a largest logit of 49.5, at every graph optimisation level. Not investigated further. **Owner decision (15 December 2026):** accepted; the README states it. WebGPU fp16 is the main path; the fp16 file (9.4 MB, CC BY-NC 4.0) is committed in `web/models/` for Pages.

### Page

1. Load the bundled sample case, or the user's own upload of four NIfTI files (`.nii` or `.nii.gz`) matched by suffix, with a manual choice if the names do not match. Show the CC BY-NC 4.0 notice, BraTS citation and attribution sentence next to the sample. Reject any other shape or spacing with a clear message. State that input must be skull-stripped and co-registered.
2. Normalise non-zero voxels per channel over the whole volume, then crop to the brain box, at least 128 per axis.
3. Tile at 128³ with overlap 0.5. A box up to 192 per axis needs at most 2x2x2 = 8 windows; the uncropped volume needs 3x3x2 = 18.
4. Average the logits, apply sigmoid and threshold, then show an overlay in NiiVue 0.69.0 (BSD-2-Clause): slices and 3D. Show measured time and backend.
5. **3D view (owner request):** a volume render of the brain with the three regions in distinct colours (WT, TC, ET), rotated by dragging and zoomed by scroll or pinch, beside the three slice views. A control switches between slices, 3D and both, and each region can be hidden. NiiVue provides the render, rotation and zoom; no extra library.

- **Parity trap:** NIfTI stores the first axis fastest and PyTorch the last. Apply the header scaling, and read voxels before any viewer reorientation.
- Inference runs in a Web Worker.
- `coi-serviceworker` 0.1.7 (MIT) supplies the headers WASM threads need. It must be served from our origin and reloads the page once. If blocked, WASM uses one thread.
- `pages.yml` downloads pinned ORT and NiiVue packages into the site at build time: no CDN and no large binaries in the repo. Images never leave the device.

**Built (M7, 15 December 2026)** [V: headless Chrome 159, the M3 Pro MacBook]:

- **One model file.** The page always loads the fp16 file; WASM runs it too, so fp32 is not published. WASM fp16 on the parity cases: 1 - mean agreement TC 0.0048, WT 0.0005, ET 0.0009, the same gap as WASM fp32 and from the same case (00033-000); 4.9-19.4 s per case. The page names the backend it used.
- **Sample case, WebGPU fp16:** 8.7 s for 4 windows, 9.3 s with reading the files. WASM fp16 with the GPU disabled: 9.7 s. The bundled sample, an upload of its own four files matched by name, and the same files renamed and assigned by hand give the identical mask (39,714 voxels). A 240x240x150 file is refused with "expected 240x240x155 voxels". The 3D render shows the regions, rotates and hides each region. The expert labels can replace the prediction for the sample only.
- **Live occlusion:** 5 window passes in 10.1 s, on the same window as the precomputed maps (start 85, 83, 27).
- **Delivery:** the sample's five files and the Grad-CAM maps are raw or derived volumes (18 MB), so they are a release asset (`demo-sample-v1`, `demo-sample.tar.gz`) that `pages.yml` fetches and checks against a pinned SHA-256. Only `web/samples/explain/explain.json` is committed. The site holds only what `index.html` loads; `parity.html` is left out. A build of the site served without COOP/COEP headers became cross-origin isolated through `coi-serviceworker` and gave the same mask.
- **Licence text** on the page is copied from the Synapse terms (read through Synapse's public wiki API on 15 December 2026): the attribution sentence, the BraTS-GLI citations 1-5 and the MedPerf citation required for any BraTS dataset. NiiVue's BSD-2-Clause notice ships as `THIRD_PARTY_NOTICES.txt`.

**Six samples and the page redesign (owner request, 15 December 2026)** [V: headless Chrome, the M3 Pro MacBook]:

- **Samples**, listed in `web/samples/samples.json` (case, opening scan, title, whole-tumour volume, baseline Dice): 01659-000 large, opens on T2; 00593-000 on FLAIR; 01242-000 on T1; 00613-001, the M7 sample, on T1 with contrast; 00729-000, the smallest tumour (BraTS has no healthy brains); 00033-000, the hard case (TC Dice 0.30). All are from the 11 drawn test cases above. The expert labels can be shown for each.
- **Pictures:** `scripts/render_slices.py` cuts axial, coronal and sagittal WebP slices of each scan through the expert whole-tumour centre, cropped to the brain and windowed at the 0.5-99.5 percentiles. They are derived from the data, so they ship in the release, not the repo.
- **Explanations:** `cli explain` writes to `web/samples/explain/<case>/`; only `explain.json` is committed. A map that is zero everywhere (00033-000, ET) has no rank correlation and is written as `null`, and the page says so. Grad-CAM correlations on MPS vary between runs by up to 0.12 but stayed under 0.5 for every case.
- **Delivery:** release `demo-samples-v2`, asset `demo-samples.tar.gz` (81 MB: six cases, Grad-CAM maps, slice pictures), pinned by SHA-256 in `pages.yml`.
- **Viewer:** three slice planes in a row, with a separate 3D block (rotate, zoom, reset, per-region show and hide, a slow spin that stops on touch). The background scan can be chosen, and the crosshair starts at the predicted tumour's centre. Stage times come from the worker's progress messages and are measured, not estimated. A six-card tour is offered on first visit and can be reopened from the header.
- **Look:** direction "The printed annual" (design-taste-frontend, seed 260350698). Imbue and Albert Sans are self-hosted (SIL OFL), and the colour tiles reuse the region colours (WT #f6e016, TC #ff6a3d, ET #2fb4f0). It passes the skill's lint and inspector at 1440, 768 and 390 px.
- **Masks unchanged:** 01659-000, 00593-000, 01242-000 and 00033-000 match the M6 WebGPU parity masks byte for byte. An upload of 00729-000 gives 13,850 voxels, and 00613-001 still gives 39,714. A build served without COOP/COEP gave the same masks.

**Locked design: "Atlas plate" (owner choice, 15 December 2026)** [V: headless Chrome, the M3 Pro MacBook]:

- Three trial pages were built (demo1 "device label", demo2 "journal figure", demo3 "atlas plate"). The owner locked demo3; it is now `web/index.html` with one sheet, `web/page.css`. demo1, demo2, the earlier "printed annual" page (its sheet, `page.js` and masthead mosaic) and the Imbue font are removed.
- **Atlas plate:** millimetre rulers along the slice views, drawn from NiiVue's tile geometry and scanner coordinates in the margin around the canvas so they never sit on the image (`src/plate.js`); each view labelled with its cut in mm; the crosshair in mm and the predicted region volumes in a small table (`src/readout.js`). The three slices are always drawn at one scale.
- **Owner's changes:** the slice views and the 3D view sit on full-width black bands with light rulers and text; body text 17 px, labels 14 px, tables 15 px; a light nude ground (#f1e8de) with surface, hairlines and secondary ink derived from it, all text at 4.5:1 or more; the tumour colours mark tumour data only. Each tour step spotlights its target: the page is dimmed behind a scrim that blocks clicks, the target stays clickable through a cut-out, the card sits beside it (or, for a target taller than the screen, at the foot with the spotlight above it) and follows scrolls and resizes; with reduced motion the page jumps instead of scrolling.
- **Checked:** 00613-001 gives 39,714 voxels; 01659-000 (151,458) and 00033-000 (165,866) match their M6 parity masks' voxel counts. Scan switch, region toggles, expert labels, Grad-CAM, occlusion, rulers, the mm crosshair and all six tour steps work at 1440 and 390 px, and a Pages build served without COOP/COEP headers loads through `coi-serviceworker`.

## 5. Explanations

| Part | When | Shows |
|---|---|---|
| Integrated gradients, per modality and region | Precomputed, sample case | Which voxels of which scan raised the region's score |
| Grad-CAM, deepest decoder level | Precomputed, sample case | Coarse location |
| Modality occlusion | **Live, any case**, on a button | Drop in mean region probability when one scan is set to zero |

- Precomputed because gradients are not available from the exported inference graph.
- Target: the sum of one region's logits over voxels the student predicts as that region. Summing every voxel mostly explains background.
- Integrated gradients uses 32 steps and a zero baseline, which is each scan's brain mean after normalisation. Report the completeness gap.
- Live occlusion uses one 128³ window centred on the predicted tumour: 1 + 4 = 5 window passes.
- Sanity check: maps must change when the student's weights are randomised.

**Result (sample case, 15 December 2026)** [V]: `cli explain` on the Mac (MPS) in 2.7 min, peak memory 5.4 GB, one 128³ pass at a time; no pod run is needed. Window start (85, 83, 27); predicted voxels in it TC 643, WT 39,737, ET 517.

| Region | Completeness gap | IG rank correlation after randomising | Grad-CAM rank correlation |
|---|---|---|---|
| TC | 0.74 | 0.95 | 0.29 |
| WT | 0.47 | 0.95 | 0.29 |
| ET | 0.72 | 0.95 | -0.07 |

- Limits fixed in `configs/explain.yaml` before the first run: a map fails the sanity check at a Spearman correlation of 0.5 or more on absolute values. **Grad-CAM passes; integrated gradients fail**: their maps barely change with random weights, so they mostly reflect the input. The gaps show 32 steps are too few for this network. **Owner decision (15 December 2026):** the page shows Grad-CAM and live occlusion only; integrated gradients are left off the page and out of the release, and their failed check stays recorded here and in the README. Nothing was retuned.
- Grad-CAM maps are written as uint8 NIfTI on the case's grid, scaled to their maximum. Integrated gradients are computed for the sanity check only; no maps are written.

**Limits to print beside the maps:** they describe the model, not the disease; zeroing a scan creates an unrealistic input; the four scans are correlated, so credit can shift between them; Grad-CAM is coarse; six sample cases prove nothing general; no clinician has reviewed them.

## 6. Licences

| Item | Finding | Plan |
|---|---|---|
| BraTS 2023 | "The Data is subject to a CC-BY-NC license"; non-commercial use only, with set citations and an attribution sentence [V: [Synapse terms](https://www.synapse.org/Synapse:syn51156910/wiki/627000), linked to [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)]. No clause in these terms bans sharing a case | One case may be shared non-commercially with attribution, a licence link and a note of changes. Use one real test case, drawn by seed after M5 |
| MONAI checkpoint | Hosted in an [Apache-2.0 repository](https://github.com/Project-MONAI/MONAI-extra-test-data) [V]; its release has no separate model terms [V] | Credit it; do not re-host it |
| Student weights | The terms do not mention trained models [V]. Whether weights inherit NC is a legal question [U] | Release weights under CC BY-NC 4.0; code stays MIT |
| SwinSSM | MIT, © 2026 Imroz Eshan [V] | Keep the notice in `NOTICE` and ported files; credit in README |

BraTS 2021 terms, under which the teacher was trained, were not checked. This is not legal advice.

## 7. Budget

### RAM: the full training set does not fit

| Cached form, fp16 image plus uint8 label | Per case | 900 cases | Under 18 GiB? |
|---|---|---|---|
| Full volume: 8.93 M voxels x (4x2 + 1) bytes | 80.4 MB | 67.3 GiB | No |
| Brain box, mean 3.26 M voxels [V: M1a] | 29.4 MB | 24.6 GiB | **No** (about 658 fit) |

**Plan:** `CacheDataset` with 450 cases (rate 0.5) = 12.3 GiB; the rest load from `.nii.gz` each time. Add about 3 GiB for the process and 2.4 GiB for 8 loader threads: **about 18 GiB of 24** [E]. Each run prints RAM and disk estimates from measured box sizes and refuses to start if the cache would pass 18 GiB.

Normalise before cropping, so cached values match whole-volume inference. Loader threads use no worker processes, so the 64 MB shared memory is not a limit. MONAI's `ThreadDataLoader` ends early without an error when a load fails, so failures must be made to raise. Cache the label map, not three channels.

### Disk, about 12 GB free

| Item | Size [E] |
|---|---|
| Python packages, without torch | 1.5-2.5 GB |
| Teacher zip (231 MB [V]) plus extracted file | 0.5 GB |
| 2 runs x 2 checkpoints x 56 MB (width 16 with AdamW state) | 0.2 GB |
| Logs, CSVs, ONNX files, 10 saved predictions | 0.3 GB |
| **Total** | **2.5-3.5 GB** |

Set `TMPDIR` under `/home/jovyan` so installs do not fill the 2 GB `/tmp`. No test-set predictions are saved beyond the 10 parity cases.

### Time on one L40S

Assumes 8-15 TFLOP/s sustained and 4-8 uncached cases loaded per second [E]. The pilot replaces these figures.

| Stage | Arithmetic | Time [E] |
|---|---|---|
| M1b teacher test | 251 x 18 windows x 1.48 TFLOP = 6.7 PFLOP, at half speed for fp32 | 15-30 min, plus HD95 |
| Baseline run | 45,000 uncached loads at 4-8/s; loading is the limit | 1.6-3.1 h |
| KD run | 90,000 x (1.48 teacher + 0.23-0.89 student) = 154-213 PFLOP | 2.9-7.4 h |
| Validation per run | 11 passes x 100 cases | 0.3-0.5 h |
| **Both runs** | baseline + KD + validation | **5-12 h** |

**M4a pilot (15 December 2026), NVIDIA A100 80GB, batch 4, 500 steps** [V]. The pod's GPU changed from the L40S used for M1b, so these times hold for the A100 only.

| Arm | Steps/s | Waiting for data | Peak RAM | Peak GPU reserved | Projected full run |
|---|---|---|---|---|---|
| Baseline | 1.80 | 4% | 16.3 GiB | 10.9 GB | 3.7 h |
| Distill | 1.24 | 2% | 16.3 GiB | 32.0 GB | 5.2 h |

- The GPU is the limit, not loading. Batch 4 fits, so the batch-2 fallback is not needed.
- Cache fill takes 3 minutes and each validation 40 s. Checkpoints are 113 MB per run.
- The distillation term was 1.5x the segmentation loss over the first 50 steps and 0.6x over the last 50: neither negligible nor dominant, so T and alpha stay as fixed.
- Split: 862 train, 94 val, 251 test, 44 dropped, no patient in two groups (`configs/splits.json`).

Runs resume automatically from the last checkpoint, saved every 500 steps, because the pod may stop idle sessions. GPU memory at batch 4 is unknown until the pilot; use batch 2 and 45,000 steps in *both* arms if it does not fit.

## 8. Modules

All paths are in the existing scaffold unless marked **new**.

| Module | Interface |
|---|---|
| `config.py` | YAML files to one typed config; unknown keys fail |
| `cli.py` | `inspect`, `split`, `train`, `evaluate`, `explain`, `export`, `parity`; every command accepts `--debug` |
| `data/dataset.py` | Mapping file + folds + data root to a case list. **Raises** on any unmapped, duplicate or incomplete case. Builds patient-grouped splits |
| `data/transforms.py` | `deterministic(cfg)` for CPU caching; `random_gpu(batch, seed, step)` |
| `data/loader.py` | Case list to cached `ThreadDataLoader`; RAM estimate |
| `models/student.py`, `registry.py` | Config to student; name to model (student, teacher, tiny stand-in teacher) |
| `losses/segmentation.py`, `distillation.py` | (logits, target) to scalar; (student, teacher, brain mask, T) to scalar |
| `engine/trainer.py` | One Lightning module. `teacher=None` is the baseline; a teacher adds only the KL term |
| `engine/inference.py` | (model, volume, protocol) to logits, for both protocols |
| `engine/checkpoint.py` | Last and best; find and resume |
| `metrics/brats.py` | (prediction, target) to Dice and HD95 per region, under both empty-region rules |
| `xai/saliency.py` | (model, window, region, method) to map, plus completeness gap |
| `export/onnx_export.py`, `parity.py` | Checkpoint to fp32, fp16 and INT8 files; (reference, candidate) to error report |
| `web/src/*.js` | `nifti` load and checks; `sliding_window` crop, tile, blend; `inference` worker; `viewer` NiiVue; `main` page |

Split case IDs are written to `configs/splits.json` (**new**: makes the split public and checkable).

Other new or renamed files:

| File | Why |
|---|---|
| `src/brats_seg/metrics/stats.py` | Paired tests; separate from per-case metrics |
| `src/brats_seg/utils/efficiency.py` | Parameter count and latency for the README |
| `NOTICE` | Required credits |
| `web/coi-serviceworker.js` | Must be its own same-origin file; `pages.yml` copies it from npm `coi-serviceworker` 0.1.7 |
| `src/brats_seg/xai/explain.py`, `configs/explain.yaml` | The `explain` command's case handling, files and sanity check; `saliency.py` keeps the methods |
| `web/THIRD_PARTY_NOTICES.txt` | NiiVue's licence must ship with the site; its npm package has none |
| `configs/export.yaml`, `configs/parity_cases.json` | Precision and parity limits; the parity and sample cases, read by Python and by the parity page |
| `web/parity.html`, `web/src/parity.js`, `scripts/serve_web.py` | Development only: run the parity cases in a real browser and save the masks |
| `scripts/setup_env.sh` to `setup_pod.sh`; `train_teacher.sh` to `train_baseline.sh` | Match the agreed script names; no teacher is trained |

**Tests**, synthetic data only: mapping failures, channel order, label conversion, patient-disjoint splits, every row of the empty-region table, KL equals zero for identical logits, baseline equals KD with α = 0, model shapes, resume, ONNX parity.

### SwinSSM port ([commit fd6dd60](https://github.com/Yok4ai/SwinSSM/tree/fd6dd6065dba19fc2e7345d98cb11b9d63e6da71))

| Source | Goes to | Change, and problems found |
|---|---|---|
| `convert_labels.py` | `data/transforms.py` | Same mapping as MONAI 1.6.2's `ConvertToMultiChannelBasedOnBratsClassesd(et_label=3)` (default 4), so call that. Add a label-value check; neither has one |
| `augmentations.py` | `data/transforms.py` | Split deterministic and random. **Bug:** elastic deformation interpolates labels bilinearly, giving fractional labels. Its reorientation, respacing and percentile scaling do not match the teacher. Drop all of these |
| `dataset_setup.py` | `data/dataset.py` | **Wrong channel order for this teacher** (t1c, t1n, t2f, t2w). Silently skips incomplete cases; must raise |
| `validation.py` | `engine/inference.py`, `metrics/brats.py` | **Bugs:** an absent region becomes Dice 0 in its region mean; infinite HD95 values are dropped, hiding missed regions; outlier filtering can misalign cases once NaNs are removed. Drop the volume thresholds (250/150/100), tuned on its own validation set, and its random case-level split |
| `visualizations.py` | `xai/saliency.py` | Loads weights with `strict=False`, squeezes the whole brain to 96³, uses 4 integration steps and sums every voxel. All replaced as in section 5 |
| `efficiency_metrics.py` | `utils/efficiency.py` | Keep parameters and latency; add MPS synchronisation |
| `statistical_tests.py` | `metrics/stats.py` | **Bug:** the test uses A - B but the reported difference is B - A, so one-sided results read backwards. Bootstrap is unseeded and NaNs are unhandled. Add Holm correction and patient grouping |

## 9. Owner decisions (14 December 2026)

1. **Test fold:** scoring the teacher on it in M1b is accepted, with both exceptions in section 3 disclosed in the README.
2. **Shared patients:** train/val cases that share a patient with a test case are dropped and counted.
3. **Targets:** 20 MB covers the model only. Latency is reported for the named MacBook, plus a lower-spec device if available.
4. **Too slow at width 8:** the MatMul rewrite may be tried before 2.5D is discussed.
5. **Prior-work scope:** test-time augmentation and plain saliency are left out.
6. **Sample and weights:** one real BraTS case, with licence notice and citation beside it. Student weights are CC BY-NC 4.0. Users can also upload their own NIfTI files.
7. **Seeds:** one per arm, with per-case paired tests and the single seed listed as a limitation. The code stays ready for more.
8. **Student width:** 16, confirmed after the M2 speed test (16.0 s for 8 windows, fp16 on WebGPU, on the named MacBook).
