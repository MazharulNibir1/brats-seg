"""Download the teacher checkpoint and fold file, then check that both are usable.

This does not prove the preprocessing is right; only the fold-0 Dice check does.
"""

import hashlib
import json
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

import torch

from brats_seg.models.teacher import load_teacher

RELEASE = "https://github.com/Project-MONAI/MONAI-extra-test-data/releases/download/0.8.1"
OUT = Path("outputs/teacher")
MODALITIES = ["flair", "t1ce", "t1", "t2"]


def check(ok: bool, message: str) -> None:
    print("PASS" if ok else "FAIL", message)
    if not ok:
        raise SystemExit(1)


def fetch(name: str) -> Path:
    path = OUT / name
    if not path.exists():
        partial = path.with_name(name + ".part")
        urllib.request.urlretrieve(f"{RELEASE}/{name}", partial)
        partial.rename(path)
    print(f"sha256 {hashlib.sha256(path.read_bytes()).hexdigest()}  {name}")
    return path


def check_folds(path: Path) -> None:
    cases = json.loads(path.read_text())["training"]
    folds = Counter(c["fold"] for c in cases)
    check(len({c["label"] for c in cases}) == len(cases) == 1251, f"{len(cases)} unique cases")
    check(folds == {0: 251, 1: 250, 2: 250, 3: 250, 4: 250}, f"fold sizes {dict(folds)}")
    ordered = all(
        [i.removesuffix(".nii.gz").split("_")[-1] for i in c["image"]] == MODALITIES for c in cases
    )
    check(ordered, f"channel order {MODALITIES}")


def extract_checkpoint(archive: Path) -> Path:
    with zipfile.ZipFile(archive) as z:
        weights = [n for n in z.namelist() if n.endswith(".pt") and "__MACOSX" not in n]
        check(len(weights) == 1, f"one checkpoint in archive: {weights}")
        return Path(z.extract(weights[0], OUT))


def check_model(checkpoint: Path) -> None:
    model = load_teacher(checkpoint)
    print("PASS strict checkpoint load")
    params = sum(p.numel() for p in model.parameters()) / 1e6
    check(61.5 < params < 62.7, f"{params:.2f} M parameters")
    # 64^3 keeps this within laptop memory; real inference uses the teacher's 128^3 ROI.
    with torch.inference_mode():
        out = model(torch.randn(1, 4, 64, 64, 64))
    check(out.shape == (1, 3, 64, 64, 64) and bool(out.isfinite().all()), f"forward {tuple(out.shape)}")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    check_folds(fetch("brats21_folds.json"))
    check_model(extract_checkpoint(fetch("fold0_f48_ep300_4gpu_dice0_8854.zip")))
