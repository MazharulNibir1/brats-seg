from pathlib import Path

import onnx
import pytest
import torch

from brats_seg.export.onnx_export import OPSET, TOLERANCE, export_onnx, relative_error
from brats_seg.models.student import build_student

MAX_IR_VERSION = 13  # the newest that ONNX Runtime Web 1.31 is reported to read


@pytest.mark.parametrize(("precision", "max_mb"), [("fp32", 4.8), ("fp16", 2.4)])
def test_export_matches_pytorch(tmp_path: Path, precision: str, max_mb: float) -> None:
    torch.manual_seed(0)
    model = build_student(8).eval()
    path = tmp_path / "student.onnx"
    export_onnx(model, path, fp16=precision == "fp16")

    assert path.stat().st_size / 1e6 < max_mb
    assert b"site-packages" not in path.read_bytes()
    proto = onnx.load(path)
    assert proto.ir_version <= MAX_IR_VERSION
    assert proto.opset_import[0].version == OPSET
    for value in (*proto.graph.input, *proto.graph.output):
        assert value.type.tensor_type.elem_type == onnx.TensorProto.FLOAT
    assert relative_error(model, path) < TOLERANCE[precision]
