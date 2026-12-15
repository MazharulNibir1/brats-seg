"""The demo page's slice pictures, rendered from a tiny synthetic case."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from brats_seg.data import synthetic

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "render_slices.py"
spec = importlib.util.spec_from_file_location("render_slices", SCRIPT)
assert spec and spec.loader
render_slices = importlib.util.module_from_spec(spec)
spec.loader.exec_module(render_slices)


def test_renders_every_scan_and_plane_cropped_to_the_brain(tmp_path: Path) -> None:
    folder = tmp_path / "BraTS-GLI-00001-000"
    synthetic.write_case(folder)
    written = render_slices.render_case(folder, tmp_path / "out")
    assert len(written) == 12
    brain = np.array(synthetic.SHAPE) - 2  # the synthetic brain leaves a one-voxel border
    sizes = {
        "axial": (brain[0], brain[1]),
        "coronal": (brain[0], brain[2]),
        "sagittal": (brain[1], brain[2]),
    }
    for path in written:
        picture = Image.open(path)
        assert picture.size == tuple(2 * n for n in sizes[path.stem.split("-")[1]])
    # t2f is bright over the whole tumour, which the slice passes through
    assert np.asarray(Image.open(tmp_path / "out" / "t2f-axial.webp").convert("L")).max() > 200


def test_refuses_a_case_without_tumour(tmp_path: Path) -> None:
    folder = tmp_path / "BraTS-GLI-00001-000"
    synthetic.write_case(folder)
    seg = folder / f"{folder.name}-seg.nii.gz"
    synthetic.save_volume(seg, np.zeros(synthetic.SHAPE, np.uint8))
    with pytest.raises(ValueError, match="no tumour"):
        render_slices.render_case(folder, tmp_path / "out")
