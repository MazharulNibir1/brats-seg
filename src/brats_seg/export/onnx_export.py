"""Export a student to ONNX for the browser."""

from pathlib import Path

import onnx
import torch
from onnx_ir.passes.common import ClearMetadataAndDocStringPass
from onnxruntime.transformers.float16 import convert_float_to_float16
from onnxruntime.transformers.onnx_model import OnnxModel

INPUT_SHAPE = (1, 4, 128, 128, 128)
OPSET = 18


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
