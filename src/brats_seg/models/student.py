"""Student network: a small SegResNet built only from operators that run on WebGPU."""

from monai.networks.nets import SegResNet


def build_student(width: int) -> SegResNet:
    """Input: four scans. Output logits: TC, WT, ET. `width` is the first layer's channel count."""
    return SegResNet(
        in_channels=4,
        out_channels=3,
        init_filters=width,
        norm=("INSTANCE", {"affine": True}),
        blocks_down=(1, 2, 2, 4),
        blocks_up=(1, 1, 1),
        upsample_mode="nontrainable",
    )
