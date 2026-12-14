from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch

from brats_seg.export.onnx_export import INPUT_SHAPE, OPSET, export_onnx
from brats_seg.models.student import build_student

MAX_IR_VERSION = 13  # the newest that ONNX Runtime Web 1.31 is reported to read


@pytest.mark.parametrize(("fp16", "tolerance", "max_mb"), [(False, 1e-3, 4.8), (True, 1e-2, 2.4)])
def test_export_matches_pytorch(
    tmp_path: Path, fp16: bool, tolerance: float, max_mb: float
) -> None:
    torch.manual_seed(0)
    model = build_student(8).eval()
    path = tmp_path / "student.onnx"
    export_onnx(model, path, fp16=fp16)

    assert path.stat().st_size / 1e6 < max_mb
    assert b"site-packages" not in path.read_bytes()
    proto = onnx.load(path)
    assert proto.ir_version <= MAX_IR_VERSION
    assert proto.opset_import[0].version == OPSET

    image = torch.randn(INPUT_SHAPE)
    with torch.inference_mode():
        expected = model(image).numpy()
    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    (actual,) = session.run(["logits"], {"image": image.numpy()})
    assert actual.dtype == np.float32
    assert np.abs(expected).max() > 0.1
    np.testing.assert_allclose(actual, expected, rtol=0, atol=tolerance)
