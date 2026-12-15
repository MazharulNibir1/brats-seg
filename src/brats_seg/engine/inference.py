"""Run a model over a whole volume."""

from collections.abc import Callable

import torch
from monai.inferers import sliding_window_inference

from brats_seg.config import Protocol
from brats_seg.data.transforms import brain_box

MIN_GPU_GIB = 16


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def report_device(device: torch.device) -> None:
    print(f"device: {device.type}")
    if device.type == "cuda":
        free, total = (size / 2**30 for size in torch.cuda.mem_get_info())
        print(f"{torch.cuda.get_device_name()}: {free:.1f} of {total:.1f} GiB free")
        if free < MIN_GPU_GIB:
            print(f"WARNING less than {MIN_GPU_GIB} GiB free: is another process using the GPU?")
    else:
        print("WARNING no CUDA GPU: the full run needs one")


@torch.inference_mode()
def predict_logits(
    model: Callable[[torch.Tensor], torch.Tensor], image: torch.Tensor, protocol: Protocol
) -> torch.Tensor:
    """(channel, x, y, z) scans to (region, x, y, z) logits, in the model's own precision."""
    logits = sliding_window_inference(
        image[None],
        roi_size=(protocol.roi,) * 3,
        sw_batch_size=protocol.window_batch,
        predictor=model,
        overlap=protocol.overlap,
        mode=protocol.blending,
    )[0]
    if not logits.isfinite().all():
        raise ValueError("the model returned NaN or infinite logits")
    return logits


def predict_in_brain_box(
    model: Callable[[torch.Tensor], torch.Tensor], image: torch.Tensor, protocol: Protocol
) -> torch.Tensor:
    """As `predict_logits`, on the brain box only, as the browser does. Outside it: -inf."""
    box = brain_box(image, protocol.roi)
    logits = torch.full((3, *image.shape[1:]), -torch.inf, device=image.device)
    logits[:, *box] = predict_logits(model, image[:, *box], protocol)
    return logits
