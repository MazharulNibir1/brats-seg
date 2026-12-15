"""Export a student to ONNX for the browser, and check the files against PyTorch."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx_ir.passes.common import ClearMetadataAndDocStringPass
from onnxruntime.transformers.float16 import convert_float_to_float16
from onnxruntime.transformers.onnx_model import OnnxModel

from brats_seg.data.inspection import REGIONS, SCANS
from brats_seg.engine.checkpoint import file_sha256, load_student

INPUT_SHAPE = (1, 4, 128, 128, 128)
OPSET = 18
# Largest logit error on a fixed input, relative to the largest logit: rounding, not a wrong graph.
TOLERANCE = {"fp32": 1e-3, "fp16": 1e-2}


def export_onnx(model: torch.nn.Module, path: Path, *, fp16: bool = False) -> None:
    """Write one self-contained file. Inputs and outputs stay fp32 when `fp16` is set."""
    program = torch.onnx.export(
        model.cpu().eval(),
        (torch.zeros(INPUT_SHAPE),),
        input_names=["image"],
        output_names=["logits"],
        opset_version=OPSET,
        dynamo=True,
        verbose=False,
    )
    assert program is not None  # only None when exporting through the legacy path
    ClearMetadataAndDocStringPass()(program.model)  # it records local source paths
    proto = program.model_proto
    if fp16:
        # Type entries for constants make the converter cast the shared Resize scales repeatedly.
        del proto.graph.value_info[:]
        proto = convert_float_to_float16(proto, keep_io_types=True)
        # The converter appends its input cast after the nodes that use it.
        OnnxModel(proto).topological_sort()
    onnx.checker.check_model(proto, full_check=True)
    onnx.save(proto, path)


def relative_error(model: torch.nn.Module, path: Path) -> float:
    """Largest difference between PyTorch and ONNX Runtime (CPU) logits on one fixed input,
    divided by the largest PyTorch logit."""
    image = torch.randn(INPUT_SHAPE, generator=torch.Generator().manual_seed(0))
    with torch.inference_mode():
        expected = model.cpu().eval()(image).numpy()
    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    (actual,) = session.run(["logits"], {"image": image.numpy()})
    return float(np.abs(actual - expected).max() / np.abs(expected).max())


def export_checkpoint(checkpoint: Path, folder: Path) -> dict[str, Any]:
    """Write student_fp32.onnx, student_fp16.onnx and student.json, which tells the page how to
    run them. Raises if a file disagrees with PyTorch beyond `TOLERANCE`."""
    model, settings = load_student(checkpoint)
    protocol = settings["protocol"]
    folder.mkdir(parents=True, exist_ok=True)
    models = {}
    for precision, tolerance in TOLERANCE.items():
        path = folder / f"student_{precision}.onnx"
        export_onnx(model, path, fp16=precision == "fp16")
        error = relative_error(model, path)
        if error > tolerance:
            raise ValueError(f"{path} differs from PyTorch by {error:.1e} of the largest logit")
        models[precision] = {
            "file": path.name,
            "sha256": file_sha256(path),
            "relative_error": error,
        }
    description = {
        "checkpoint_sha256": file_sha256(checkpoint),
        "input_shape": INPUT_SHAPE,
        "channels": SCANS,
        "regions": list(REGIONS),
        "roi": protocol["roi"],
        "overlap": protocol["overlap"],
        "blending": protocol["blending"],
        "threshold": protocol["threshold"],
        "models": models,
    }
    (folder / "student.json").write_text(json.dumps(description, indent=1) + "\n")
    return description
