"""Graphics memory for a picture on the card that drives the display, which on a one-card machine also computes.

Measured on an RTX A6000 with 48 GB: a picture of 1280 x 960 takes 150 MB for a moment with 8 samples a pixel and 81 MB with
none, one of 4096 x 4096 takes 1.6 GB and 0.66 GB. Beside a running matrix product a picture of 1280 x 960 took 0.256 s in
place of 0.245 s, so time is not limited here. Memory is what a solve that fills the card runs short of, so a picture then
takes fewer samples. One that takes too much even with none is refused by name (``render_out_of_memory``) before a window is
opened: the card also draws the desktop, and it may be computing. When nothing says how much is free, a picture is drawn.

NVML is asked, never CUDA: the render helper may not open the card for computing. Neither NumPy nor VTK is imported here.
"""

from __future__ import annotations

import logging
import math

from fea.core.errors import ToolMissingError

log = logging.getLogger(__name__)

# ------------------------------------------------------------ defaults the owner may change
#: Largest share of the free graphics memory that one picture may take.
FREE_SHARE = 0.5
#: Memory of a picture (bytes), fitted to the measurements above: a fixed part, a part per pixel, a part per pixel and sample.
FIXED_BYTES, PIXEL_BYTES, SAMPLE_BYTES = 20e6, 40.0, 8.0
#: The shortest side (pixels) that the commands take for a picture of a result, of numbered faces or a study's set-up, and of a mesh.
#: A smaller size is not offered, because the same command would refuse it.
SMALLEST_SIDE, SMALLEST_FACES, SMALLEST_MESH = 64, 320, 480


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


def require_room(width: int, height: int, free: int | None, *, asked: tuple[int, int] | None = None, smallest: int = SMALLEST_SIDE,
                 resizable: bool = True) -> None:
    """Refuse a window that takes more than ``FREE_SHARE`` of ``free`` bytes even without edge smoothing.

    The hint says how much smaller the picture has to be, unless its shorter side then falls below ``smallest`` or the caller
    cannot choose the size (``resizable``). ``asked``: the size of the whole picture, where the window is only a part of it or
    is drawn with more pixels; default: the window's own.
    """
    needed = picture_bytes(width, height, 0)
    if free is None or needed <= FREE_SHARE * free:
        return
    scale = math.sqrt(max(0.0, FREE_SHARE * free - FIXED_BYTES) / (width * height * PIXEL_BYTES))
    percent = math.floor(100.0 * scale)
    wait = "ask again when the solve that fills the card has ended"
    side = percent * min(asked or (width, height)) // 100
    smaller = f"ask for a smaller picture, at most {percent} % of this width and height, or {wait}"
    raise ToolMissingError(
        f"the picture was not drawn: it needs about {needed / 1e6:.0f} MB of graphics memory, and it may take at most {FREE_SHARE:.0%} of the "
        f"{free / 1e6:.0f} MB that are free on the card of the display",
        code="render_out_of_memory", hint=smaller if resizable and side >= smallest else wait,
        details={"needed_bytes": int(needed), "free_bytes": int(free), "largest_share": FREE_SHARE})


def samples_for(width: int, height: int, wanted: int) -> int:
    """The samples a pixel for a window of this size on the card as it is now; refuses one that does not fit with none."""
    free = free_bytes()
    require_room(width, height, free)
    return samples_that_fit(width, height, wanted, free)
