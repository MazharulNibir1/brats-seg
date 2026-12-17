# Brain tumour segmentation in the browser

A 4.7 M-parameter 3D network segments glioma from four MRI scans **inside your web browser**: no server, no upload, no installation. It was trained by distilling a 62 M-parameter SwinUNETR teacher on BraTS 2023, tested once on a leakage-free held-out set, and checked voxel by voxel against PyTorch in Chrome.

**[Open the live demo](https://mazharulnibir1.github.io/brats-seg/)** · by [Md. Mazharul Islam Nibir](https://personalportfoliowebsite-iota.vercel.app/)

> Research demo only, not for clinical use.

[![The demo page: the title, six sample cases with their Dice scores, the Segment button, and axial, coronal and sagittal MRI slices on a black band](docs/assets/demo.jpg)](https://mazharulnibir1.github.io/brats-seg/)

## Results at a glance

Test set: 251 BraTS 2023 glioma cases from 246 patients that no model trained or was tuned on ([full results](docs/results/results.md)).

| Model | Parameters | Mean Dice | Tumour core | Whole tumour | Enhancing tumour |
|---|---|---|---|---|---|
| Teacher, MONAI SwinUNETR | 62.19 M | 0.8786 | 0.8835 | 0.9139 | 0.8385 |
| Student, baseline | 4.70 M | **0.8954** | 0.9054 | 0.9262 | 0.8547 |
| Student, distilled from the teacher | 4.70 M | **0.8955** | 0.9033 | 0.9268 | 0.8563 |

Dice under a strict rule: a region absent from the ground truth scores 1 if the model also predicts nothing, else 0.

**What the project found**

1. **Distillation had no measurable effect.** Distilled minus baseline mean Dice is +0.0000, 95% patient-bootstrap interval [−0.0042, +0.0043], Wilcoxon p = 0.496. No secondary comparison is significant after Holm correction. The test was fixed in [the design](reports/design.md) before any test result was seen.
2. **Both small students scored above the teacher** at 1/13 of its size (0.895 against 0.879). Why was not tested: the students were trained on the 2023 labels with a newer recipe, the teacher on BraTS 2021.
3. **The browser gives the same answer as PyTorch.** On 10 test cases in Chrome (WebGPU, fp16 model), 1 − Dice between the browser's and PyTorch's masks is 0.0004 / 0.0002 / 0.0001 (core / whole / enhancing) against a target of 0.002 ([parity](reports/design.md)).
4. **Half precision costs nothing.** On the 94 validation cases, the fp16 model's Dice equals fp32's to four decimals in every region ([precision check](docs/results/precision.md)), so the shipped model is 9.4 MB.
5. **It runs in seconds on a laptop:** about 4.5–17 s per case on a MacBook Pro (M3 Pro, Chrome, WebGPU), depending on brain size.

## The demo

Pick one of six real BraTS test cases or load your own four scans (`.nii` or `.nii.gz`: T1, T1 with contrast, T2, FLAIR, skull-stripped and co-registered as in BraTS). The page then:

- **segments** the brain with ONNX Runtime Web in a Web Worker, on the GPU through WebGPU, or on the CPU through WebAssembly where WebGPU is missing or fails;
- **shows** the result in three slice views side by side and in a separate 3D view you can rotate and zoom ([NiiVue](https://github.com/niivue/niivue));
- **explains** it: Grad-CAM maps precomputed for the sample cases, and a live test on any case that blanks out one scan at a time and measures how much each region's probability drops.

Your scans never leave your device: they are read and processed in the page itself.

The six samples were chosen by hand from 11 test cases drawn at random, to show each scan type, the smallest tumour (BraTS has no healthy brains) and one clear failure: on BraTS-GLI-00033-000 the model finds the whole tumour but misses most of its core.

## How it was built

**Data and split.** BraTS 2023 GLI, 1,251 cases. The teacher was trained on BraTS 2021 folds 1–4, so its fold 0 (251 cases) is the test set; cases are matched to their 2021 names through the official mapping workbook, never by number (the numbers differ for 118 cases). 44 training cases that share a patient with a test case were dropped. That leaves 862 training and 94 validation cases, with no patient in more than one set ([split](configs/splits.json)).

**Teacher check.** The published MONAI fold-0 checkpoint was loaded strictly and reproduced its published Dice before any student was trained: 0.8865 against the published 0.8854. Two traps were found on the way: MONAI 1.5 changed SwinUNETR's patch-merging layer, so the old weights load without error into a different network (fixed by restoring the original layer), and the original evaluation's threshold argument had no effect, so the published figure is Dice on raw probabilities.

**Students.** MONAI SegResNet at width 16, chosen by a speed test in the browser **before** any training ([speed test](docs/browser_speed.md)). Both arms train identically for 22,500 steps (batch 4 of 128³ crops, AdamW, cosine schedule, bf16) on one A100. The distilled arm adds one term, a temperature-scaled binary KL divergence between the student's and the frozen teacher's sigmoid outputs; teacher outputs are computed on the fly, never stored.

**Evaluation.** One run on the test set, after training and after every evaluation choice was written down. Dice and HD95 per region, a paired Wilcoxon signed-rank test with a patient-level bootstrap, Holm correction for six secondary comparisons. Before scoring, the teacher's test Dice had to match its earlier check within 0.001, or the run stopped; it matched (largest change in one case and region: 0.0006).

**Browser.** The student is exported to ONNX (opset 18) in fp16. The page reproduces the PyTorch pipeline exactly: per-scan normalisation over the brain, a crop to the brain box, 128³ windows with 50% overlap, averaging, sigmoid, threshold 0.5. Parity was measured on 10 test cases in Chrome before the demo was built.

**Explanations.** Grad-CAM at the deepest decoder level passed a weight-randomisation sanity check (its maps change when the weights are randomised). Integrated gradients failed it and are not shown; the result is recorded in [the design](reports/design.md).

## Limitations

- **One training run per arm.** The test compares these two trained models; it cannot show whether distillation would win on retraining.
- **The teacher was selected on fold 0**, the test fold, by its authors. Its test score is descriptive only. In 44 test cases it had trained on another scan of the same patient.
- **Glioma in BraTS-style preprocessing only.** Other tumours, raw clinical scans and unregistered inputs are out of scope; BraTS contains no healthy brains.
- **One test case fails completely** for both students (BraTS-GLI-00753-001, Dice 0): its inputs and pipeline were checked and are ordinary, so the model itself misses it.
- **The CPU fallback is less exact.** On WebAssembly the tumour-core mask differs from PyTorch by 0.0047 (1 − Dice), from one case; WebGPU meets the 0.002 target.
- **HD95 uses MONAI's surface definition**, not the BraTS challenge toolkit, so it is not directly comparable with leaderboard numbers.
- **Speed was measured on one machine.** Other laptops may be much slower.
- **Explanations describe the model, not the disease,** and no clinician has reviewed them.

## Reproduce

Python 3.12. Everything below runs from the repository root.

```bash
python -m venv .venv && source .venv/bin/activate
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-dev.txt -e .
pytest -q && node --test web/test/*.test.js
```

The data must be downloaded from [Synapse (BraTS 2023 GLI)](https://www.synapse.org/Synapse:syn51156910) after accepting its terms. Training and evaluation need a CUDA GPU; [scripts/setup_pod.sh](scripts/setup_pod.sh) installs the extra packages on a JupyterHub GPU server without touching its PyTorch.

```bash
export DATA_ROOT=/path/to/brats2023 OUT_ROOT=/path/to/outputs
python -m brats_seg.cli inspect                          # check every case, the mapping and the folds
python -m brats_seg.cli evaluate                         # reproduce the teacher's fold-0 Dice
python -m brats_seg.cli split                            # build the leakage-free split
scripts/train_students.sh                                # baseline, then distilled; resumes after a stop
scripts/evaluate.sh                                      # the one test-set evaluation
scripts/export_onnx.sh "$OUT_ROOT/runs/seed0/baseline/best.ckpt"   # the browser model
python -m brats_seg.cli explain --checkpoint <best.ckpt> # Grad-CAM for a sample case
python scripts/serve_web.py                              # the demo at http://127.0.0.1:8000/web/
```

Every number in this README comes from a file the code writes: [results](docs/results/results.md), [per-case scores](docs/results/per_case.csv), [precision check](docs/results/precision.md), [speed test](docs/browser_speed.md), and the measurements recorded in [the design](reports/design.md).

## Repository

| Path | Contents |
|---|---|
| [src/brats_seg/](src/brats_seg/) | Data, models, training, evaluation, statistics, export and explanations |
| [configs/](configs/) | Every setting, and the split |
| [tests/](tests/) | Python tests, run on synthetic volumes |
| [web/](web/) | The demo: NIfTI reader, sliding window, ONNX worker, viewer, page |
| [docs/results/](docs/results/) | Test results, per-case scores, precision check |
| [reports/design.md](reports/design.md) | The design, every decision and every measurement, in order |

## Licences and credits

- **Code:** MIT ([LICENSE](LICENSE)). **Model weights:** CC BY-NC 4.0, as they are trained on BraTS data. Third-party notices are in [NOTICE](NOTICE).
- **Data:** BraTS 2023, CC BY-NC 4.0, non-commercial use only. Sample cases are shared unchanged through a [release](https://github.com/MazharulNibir1/brats-seg/releases). Data used in this publication were obtained as part of the Brain Tumor Segmentation (BraTS) Challenge project through Synapse ID: syn51156910. Please cite:
  - U. Baid, et al., The RSNA-ASNR-MICCAI BraTS 2021 Benchmark on Brain Tumor Segmentation and Radiogenomic Classification, arXiv:2107.02314, 2021.
  - B. H. Menze, et al., "The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS)", IEEE Transactions on Medical Imaging 34(10), 1993–2024 (2015). DOI: 10.1109/TMI.2014.2377694
  - S. Bakas, et al., "Advancing The Cancer Genome Atlas glioma MRI collections with expert segmentation labels and radiomic features", Nature Scientific Data, 4:170117 (2017). DOI: 10.1038/sdata.2017.117
  - S. Bakas, et al., "Segmentation Labels and Radiomic Features for the Pre-operative Scans of the TCGA-GBM collection", The Cancer Imaging Archive, 2017. DOI: 10.7937/K9/TCIA.2017.KLXWJJ1Q
  - S. Bakas, et al., "Segmentation Labels and Radiomic Features for the Pre-operative Scans of the TCGA-LGG collection", The Cancer Imaging Archive, 2017. DOI: 10.7937/K9/TCIA.2017.GJQ7R0EF
  - A. Karargyris, et al., "Federated benchmarking of medical artificial intelligence with MedPerf", Nature Machine Intelligence 5:799–810 (2023). DOI: 10.1038/s42256-023-00652-2
- **Teacher:** the MONAI SwinUNETR BraTS 2021 fold-0 checkpoint from [MONAI-extra-test-data](https://github.com/Project-MONAI/MONAI-extra-test-data) (Apache-2.0); it is downloaded and checked by hash, never re-hosted.
- **Earlier code:** some modules started from [SwinSSM](https://github.com/Yok4ai/SwinSSM) (MIT, © 2026 Imroz Eshan) and were rewritten; the changes and the bugs found are listed in [the design](reports/design.md).
- **Libraries:** [MONAI](https://monai.io), [PyTorch](https://pytorch.org), [ONNX Runtime Web](https://onnxruntime.ai), [NiiVue](https://github.com/niivue/niivue) (BSD-2-Clause), [coi-serviceworker](https://github.com/gzuidhof/coi-serviceworker) (MIT).

## Creator

**[Md. Mazharul Islam Nibir](https://personalportfoliowebsite-iota.vercel.app/)**, ML engineer in medical imaging, London ·
[GitHub](https://github.com/MazharulNibir1) · [Google Scholar](https://scholar.google.com/citations?user=eqYIQXoAAAAJ&hl=en) · [LinkedIn](https://www.linkedin.com/in/mazharul-islam-nibir-497480211/)

Also by the creator: [Spectral tissue](https://hyperspectral-imaging-tissue-segmen.vercel.app/), per-pixel organ classification from hyperspectral images in the browser ([code](https://github.com/MazharulNibir1/realtime-hsi-tissue-segmentation)).
