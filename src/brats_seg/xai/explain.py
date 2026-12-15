"""Precompute the explanations the demo page shows for its sample case, with the sanity check
that they change when the student's weights are randomised (reports/design.md, section 5)."""

import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import torch
from monai.networks.nets import SegResNet
from scipy import stats

from brats_seg.config import ExplanationSettings, Protocol
from brats_seg.data.dataset import Case
from brats_seg.data.inspection import REGIONS, SCANS
from brats_seg.engine.checkpoint import file_sha256, load_student
from brats_seg.export.parity import load_case, segmenter
from brats_seg.models.student import build_student
from brats_seg.xai.saliency import grad_cam, integrated_gradients, region_target

WT = list(REGIONS).index("WT")


def tumour_window(mask: torch.Tensor, roi: int) -> tuple[int, int, int]:
    """Start of the roi³ window centred on the box around `mask`, kept inside the volume.
    The same rule as tumourWindow in web/src/occlusion.js."""
    found = mask.nonzero()
    if not len(found):
        raise ValueError("the model predicts no tumour, so there is nothing to explain")
    low, high = found.min(0).values.tolist(), found.max(0).values.tolist()
    starts = [
        min(max((lo + hi + 1) // 2 - roi // 2, 0), size - roi)
        for lo, hi, size in zip(low, high, mask.shape, strict=True)
    ]
    return starts[0], starts[1], starts[2]


def _maps(
    model: SegResNet, window: torch.Tensor, masks: torch.Tensor, steps: int
) -> dict[str, tuple[torch.Tensor, torch.Tensor, float]]:
    """Per region with predicted voxels: integrated gradients, Grad-CAM at the deepest decoder
    level and the completeness gap."""
    model.requires_grad_(False)  # gradients for the input and activations only
    maps = {}
    for r, region in enumerate(REGIONS):
        if not masks[r].any():
            continue
        start = time.perf_counter()
        target = region_target(model, r, masks[r].float())
        attribution, gap = integrated_gradients(target, window, steps)
        cam = grad_cam(target, model.up_layers[0], window)
        maps[region] = (attribution.cpu(), cam.cpu(), gap)
        print(f"{region}: gap {gap:.4f}, {time.perf_counter() - start:.0f} s", flush=True)
    return maps


def _spearman(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(stats.spearmanr(a.flatten().numpy(), b.flatten().numpy()).statistic)


def _save(path: Path, window: np.ndarray, start: tuple[int, int, int], like: Any) -> None:
    """`window` placed in a zero volume on the case's grid, as uint8."""
    volume = np.zeros(like.shape, np.uint8)
    volume[tuple(slice(s, s + n) for s, n in zip(start, window.shape, strict=True))] = window
    nib.save(nib.Nifti1Image(volume, like.affine), path)


def explain_case(
    checkpoint: Path, folder: Path, out: Path, settings: ExplanationSettings, device: torch.device
) -> tuple[dict[str, Any], bool]:
    """Writes one uint8 NIfTI per map on the case's grid and explain.json to `out`. Returns that
    summary and whether every map passed the randomisation check."""
    model, run = load_student(checkpoint)
    protocol = replace(Protocol(**run["protocol"]), window_batch=1)  # one 128³ pass at a time
    image, _ = load_case(Case(folder, fold=0))
    masks = segmenter(model.to(device), protocol, torch.float32)(image.to(device)).cpu()
    start = tumour_window(masks[WT], protocol.roi)
    box = tuple(slice(s, s + protocol.roi) for s in start)
    window = image[:, *box][None].to(device)
    in_window = masks[:, *box].to(device)

    print("== trained weights")
    trained = _maps(model, window, in_window, settings.steps)
    print("== randomised weights")
    torch.manual_seed(settings.random_seed)
    randomised = _maps(
        build_student(run["student"]["width"]).to(device).eval(), window, in_window, settings.steps
    )

    out.mkdir(parents=True, exist_ok=True)
    like = nib.load(Case(folder, fold=0).images[0])
    regions: dict[str, Any] = {}
    for region, (attribution, cam, gap) in trained.items():
        positive = attribution.clamp_min(0).numpy()
        scale = float(np.percentile(positive[positive > 0], settings.percentile))
        for c, scan in enumerate(SCANS):
            shown = np.round(np.clip(positive[c] / scale, 0, 1) * 255).astype(np.uint8)
            _save(out / f"ig-{region}-{scan}.nii.gz", shown, start, like)
        _save(
            out / f"gradcam-{region}.nii.gz",
            np.round(cam.numpy() * 255).astype(np.uint8),
            start,
            like,
        )
        random_attribution, random_cam, _ = randomised[region]
        regions[region] = {
            "predicted_voxels": int(in_window[list(REGIONS).index(region)].sum()),
            "completeness_gap": gap,
            "scale_255": scale,
            "rank_correlation_randomised": {
                "integrated_gradients": _spearman(attribution.abs(), random_attribution.abs()),
                "grad_cam": _spearman(cam, random_cam),
            },
        }
    # A NaN correlation (a constant map) counts as changed.
    passed = not any(
        value >= settings.max_rank_correlation
        for region in regions.values()
        for value in region["rank_correlation_randomised"].values()
    )
    summary = {
        "case": folder.name,
        "checkpoint_sha256": file_sha256(checkpoint),
        "window_start": start,
        "roi": protocol.roi,
        "steps": settings.steps,
        "percentile": settings.percentile,
        "max_rank_correlation": settings.max_rank_correlation,
        "sanity_passed": passed,
        "regions": regions,
    }
    (out / "explain.json").write_text(json.dumps(summary, indent=1))
    return summary, passed
