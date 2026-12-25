"""Graphics memory for a picture on the card that drives the display, which on a one-card machine also computes.

Measured on an RTX A6000 with 48 GB: a picture of 1280 x 960 takes 150 MB for a moment with 8 samples a pixel and 81 MB with
none, one of 4096 x 4096 takes 1.6 GB and 0.66 GB. Beside a running matrix product a picture of 1280 x 960 took 0.256 s in
place of 0.245 s, so time is not limited here. Memory is what a solve that fills the card runs short of, so a picture then
takes fewer samples. That only makes it cheaper: with none left to give up it is drawn all the same, whatever is free.

NVML is asked, never CUDA: the render helper may not open the card for computing. Neither NumPy nor VTK is imported here.
"""

from __future__ import annotations

import logging

log = logging.getLogger(__name__)

# ------------------------------------------------------------ defaults the owner may change
#: Largest share of the free graphics memory that one picture may take.
FREE_SHARE = 0.5
#: Memory of a picture (bytes), fitted to the measurements above: a fixed part, a part per pixel, a part per pixel and sample.
FIXED_BYTES, PIXEL_BYTES, SAMPLE_BYTES = 20e6, 40.0, 8.0


def free_bytes() -> int | None:
    """Free memory of the card that drives a display (the fullest, when several do); None when no NVIDIA card says so."""
    try:
        import pynvml

        pynvml.nvmlInit()
    except Exception as exc:  # no driver, no package: another maker's card draws, and nothing is known about it
        log.debug("graphics memory is not known: %s", exc)
        return None
    try:
        free = []
        for i in range(pynvml.nvmlDeviceGetCount()):
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            if pynvml.nvmlDeviceGetDisplayActive(handle):
                free.append(int(pynvml.nvmlDeviceGetMemoryInfo(handle, pynvml.nvmlMemory_v2).free))
        return min(free, default=None)
    except pynvml.NVMLError as exc:
        log.debug("graphics memory is not known: %s", exc)
        return None
    finally:
        pynvml.nvmlShutdown()


def picture_bytes(width: int, height: int, samples: int) -> float:
    """About how much graphics memory a picture takes while it is drawn."""
    return FIXED_BYTES + width * height * (PIXEL_BYTES + SAMPLE_BYTES * samples)


def samples_that_fit(width: int, height: int, wanted: int, free: int | None) -> int:
    """``wanted`` samples a pixel, or fewer (halved, at last none) so that the picture takes at most ``FREE_SHARE`` of ``free`` bytes."""
    samples = wanted
    while free is not None and samples and picture_bytes(width, height, samples) > FREE_SHARE * free:
        samples = samples // 2 if samples > 2 else 0
    return samples
