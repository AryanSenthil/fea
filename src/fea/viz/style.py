"""How every rendered picture looks: fonts, colours, sizes, colour maps and legend numbers (units: ``fea.viz.units``).

Sizes are pixels for a picture ``REFERENCE_HEIGHT`` pixels tall; ``px(size, height)`` scales them.
Every default here is a suggestion the owner may change.

Colour maps are baked 256-entry tables, so the engine, the desktop app and Claude's pictures can
share identical colours (review-06 s3.4). Sources: viridis and cividis as shipped in matplotlib
(viridis is CC0; cividis, Nunez et al. 2018), coolwarm (K. Moreland 2009, as shipped in matplotlib),
turbo (Google, Apache-2.0). ``tests/viz`` checks the tables against matplotlib.
"""

from __future__ import annotations

import importlib.util
import math
import os
import shutil
from functools import lru_cache
from pathlib import Path

import numpy as np

from fea.core.errors import InputError
from fea.viz.units import (  # noqa: F401 - part of this module's surface
    CELSIUS,
    DisplayUnit,
    canonical_unit,
    display_unit,
    format_number,
    format_value,
    format_vector,
)

# ------------------------------------------------------------------------------------------ fonts
#: DejaVu Sans ships with matplotlib (a declared dependency) and covers Greek, degree, micro, superscripts.
FONT_REGULAR_FILE = "DejaVuSans.ttf"
FONT_BOLD_FILE = "DejaVuSans-Bold.ttf"


@lru_cache(maxsize=2)
def font_file(bold: bool = False) -> Path | None:
    """Path of the DejaVu Sans font file, or None when matplotlib's fonts are not installed."""
    spec = importlib.util.find_spec("matplotlib")
    if spec is None or not spec.submodule_search_locations:
        return None
    path = Path(spec.submodule_search_locations[0]) / "mpl-data" / "fonts" / "ttf"
    path = path / (FONT_BOLD_FILE if bold else FONT_REGULAR_FILE)
    return path if path.is_file() else None


# ---------------------------------------------------------------------------- colours (RGB 0..1)
BACKGROUND = (1.0, 1.0, 1.0)
TEXT = (0.08, 0.08, 0.10)
TEXT_MUTED = (0.36, 0.36, 0.40)
SURFACE_PLAIN = (0.80, 0.81, 0.83)  # the part when it carries no field (vector pictures)
NAN_COLOR = (0.45, 0.45, 0.45)  # nodes with no value
CAD_EDGE = (0.10, 0.10, 0.12)  # boundaries between CAD faces
MESH_EDGE = (0.22, 0.22, 0.25)  # element edges when asked for
UNDEFORMED_EDGE = (0.60, 0.60, 0.64)  # the outline of the undeformed shape
CUT_EDGE = (0.10, 0.10, 0.12)
MARKER = (0.0, 0.0, 0.0)
MARKER_HALO = (1.0, 1.0, 1.0)
LABEL_BOX = (1.0, 1.0, 1.0)
LABEL_BOX_OPACITY = 0.92
LABEL_FRAME = (0.15, 0.15, 0.18)
LEGEND_FRAME = (0.25, 0.25, 0.28)
AXIS_COLORS = ((0.80, 0.12, 0.14), (0.10, 0.55, 0.15), (0.10, 0.35, 0.80))  # x, y, z; labels carry identity

# --------------------------------------------------------------------- sizes (px at 960 tall)
REFERENCE_HEIGHT = 960
TITLE_PX = 26
SUBTITLE_PX = 17
NOTE_PX = 14
LEGEND_TITLE_PX = 17
LEGEND_LABEL_PX = 16
LEGEND_BAR_WIDTH_PX = 30
LEGEND_HEIGHT_FRACTION = 0.62  # of the picture height
MARKER_LABEL_PX = 16
PANEL_CAPTION_PX = 17
MARKER_RADIUS_PX = 9
LABEL_OFFSET_PX = 34  # from an extreme's marker to its label
CAD_EDGE_WIDTH_PX = 1.6
MESH_EDGE_WIDTH_PX = 1.0
UNDEFORMED_EDGE_WIDTH_PX = 1.3
TRIAD_PX = 64  # length of an axis in the orientation triad
MARGIN_PX = 18
LINE_SPACING = 1.35
PANEL_GAP_PX = 6

# ------------------------------------------------------------------------------------- lighting
#: High ambient light keeps colours close to the legend on faces turned away from the light.
AMBIENT = 0.48
DIFFUSE = 0.52
SPECULAR = 0.0
#: Lights fixed to the camera: (position in camera coordinates, intensity): a head light, a key light
#: from the upper left and a weaker fill from the right. A face seen square-on is lit to about 1.0;
#: the three faces of a box in the iso view to 0.75-0.83.
LIGHTS = (((0.0, 0.0, 1.0), 0.55), ((-0.5, 0.6, 1.0), 0.32), ((0.6, -0.1, 1.0), 0.22))
#: Hardware multisampling; deterministic on one machine and driver.
MULTISAMPLES = 8
#: PNG zlib level: 1 is fast and only slightly larger than 6.
PNG_COMPRESS_LEVEL = 4

# ---------------------------------------------------------------------------------- colour maps
#: Equal colour bands in the legend and on the part; None draws a continuous gradient.
DEFAULT_BANDS = 10
SEQUENTIAL = "viridis"  # magnitudes: perceptually uniform, colour-blind safe, lightness rises with value
DIVERGING = "coolwarm"  # signed fields: blue-grey-red, grey at zero; built for shaded 3D surfaces
COLORMAP_KIND = {"viridis": "sequential", "cividis": "sequential", "coolwarm": "diverging", "turbo": "rainbow"}
#: Most bands a picture takes: more cannot be told apart, and None draws a continuous scale.
MAX_BANDS = 64
#: The map for safety factors has fixed limits, so the eye goes to what fails and not to large numbers: bands of 0.5 from 0
#: to 3, red below 1, orange from 1 to 1.5, then greys that get lighter. Values above 3 take the last colour.
SAFETY = "safety_factor"
SAFETY_RANGE = (0.0, 3.0)
SAFETY_COLORS = ((0.60, 0.02, 0.10), (0.84, 0.15, 0.16), (0.98, 0.65, 0.15), (0.66, 0.66, 0.68), (0.78, 0.78, 0.80), (0.89, 0.89, 0.91))
SAFETY_NOTE = "Safety factor colours: red below 1, orange from 1 to 1.5, grey above."
#: Every name a picture takes.
COLORMAPS = (*COLORMAP_KIND, SAFETY)

_LUT_HEX: dict[str, str] = {}  # filled below: 256 RGB entries per map, 6 hex digits each


@lru_cache(maxsize=1)
def vtk_messages_to_stderr() -> None:
    """VTK on Windows shows its warnings in a window of its own; send them to standard error (once per process)."""
    from vtkmodules.vtkCommonCore import vtkOutputWindow

    vtkOutputWindow.GetInstance().SetDisplayModeToAlwaysStdErr()


def save_png(image, path: str | Path, *, compress_level: int = PNG_COMPRESS_LEVEL) -> Path:
    """Write a Pillow image as PNG under a temporary name, then put it in place: a reader never sees half a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        image.save(tmp, format="PNG", compress_level=compress_level)
        try:
            os.replace(tmp, path)
        except PermissionError:  # Windows: somebody reads the old picture right now; write over it instead
            shutil.copyfile(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def px(size: float, height: int) -> int:
    """Scale a reference pixel size to a picture ``height`` pixels tall."""
    return max(1, round(size * height / REFERENCE_HEIGHT))


@lru_cache(maxsize=8)
def colormap_rgb(name: str) -> np.ndarray:
    """The 256-entry table of a colour map as (256, 3) floats in 0..1."""
    if name not in _LUT_HEX:
        raise InputError(f"unknown colour map '{name}'", code="unknown_colormap", hint=f"use one of: {', '.join(COLORMAPS)}")
    raw = bytes.fromhex(_LUT_HEX[name])
    table = np.frombuffer(raw, dtype=np.uint8).reshape(256, 3).astype(np.float64) / 255.0
    table.setflags(write=False)
    return table


def pick_colormap(lo: float, hi: float, name: str | None = None) -> str:
    """The colour map to use: ``name`` if given, diverging for fields that change sign, else sequential."""
    if name is not None:
        colormap_rgb(name)  # validates
        return name
    return DIVERGING if lo < 0.0 < hi else SEQUENTIAL


def band_colors(name: str, lo: float, hi: float, n: int) -> np.ndarray:
    """Colours of ``n`` equal bands from ``lo`` to ``hi`` as (n, 3) floats.

    A diverging map is centred on zero (grey there) even when the range is not symmetric, so the
    legend can span exactly the data range.
    """
    table = colormap_rgb(name)
    centres = lo + (np.arange(n) + 0.5) * (hi - lo) / n
    if COLORMAP_KIND[name] == "diverging" and lo < 0.0 < hi:
        half = max(-lo, hi)
        t = 0.5 + 0.5 * centres / half
    elif COLORMAP_KIND[name] == "diverging" and hi <= 0.0:
        t = 0.5 + 0.5 * centres / max(-lo, 1e-300)
    elif COLORMAP_KIND[name] == "diverging":
        t = 0.5 + 0.5 * centres / max(hi, 1e-300)
    else:
        t = (np.arange(n) + 0.5) / n
    t = np.clip(t, 0.0, 1.0) * 255.0
    i0 = np.floor(t).astype(int).clip(0, 254)
    w = (t - i0)[:, None]
    return (1.0 - w) * table[i0] + w * table[i0 + 1]


# ---------------------------------------------------------------------------- legend numbers
def label_decimals(lo: float, hi: float, n_intervals: int) -> int | None:
    """Decimals that tell evenly spaced legend labels apart, or None for e-notation."""
    big = max(abs(lo), abs(hi))
    if big >= 1e6 or (0.0 < big < 1e-3):
        return None
    step = (hi - lo) / max(1, n_intervals)
    if step <= 0.0:
        return 3
    return int(min(6, max(0, 1 - math.floor(math.log10(step)))))


def format_label(x: float, decimals: int | None) -> str:
    """One legend label with the decimals from ``label_decimals``."""
    if decimals is None:
        return f"{x:.2e}"
    text = f"{x:.{decimals}f}"
    return text[1:] if text.startswith("-") and float(text) == 0.0 else text


def round_down_nice(x: float) -> float:
    """The largest 1, 2 or 5 x 10^k not above ``x`` (x > 0)."""
    e = math.floor(math.log10(x))
    for m in (5.0, 2.0, 1.0):
        if m * 10.0**e <= x * (1 + 1e-12):
            return m * 10.0**e
    return 10.0 ** (e - 1) * 5.0


# ------------------------------------------------------------------------- baked colour tables
_LUT_HEX["viridis"] = (
    "44015444025645045745055946075a46085c460a5d460b5e470d60470e61471063471164471365481467481668481769"
    "48186a481a6c481b6d481c6e481d6f481f70482071482173482374482475482576482677482878482979472a7a472c7a"
    "472d7b472e7c472f7d46307e46327e46337f463480453581453781453882443983443a83443b84433d84433e85423f85"
    "4240864241864142874144874045884046883f47883f48893e49893e4a893e4c8a3d4d8a3d4e8a3c4f8a3c508b3b518b"
    "3b528b3a538b3a548c39558c39568c38588c38598c375a8c375b8d365c8d365d8d355e8d355f8d34608d34618d33628d"
    "33638d32648e32658e31668e31678e31688e30698e306a8e2f6b8e2f6c8e2e6d8e2e6e8e2e6f8e2d708e2d718e2c718e"
    "2c728e2c738e2b748e2b758e2a768e2a778e2a788e29798e297a8e297b8e287c8e287d8e277e8e277f8e27808e26818e"
    "26828e26828e25838e25848e25858e24868e24878e23888e23898e238a8d228b8d228c8d228d8d218e8d218f8d21908d"
    "21918c20928c20928c20938c1f948c1f958b1f968b1f978b1f988b1f998a1f9a8a1e9b8a1e9c891e9d891f9e891f9f88"
    "1fa0881fa1881fa1871fa28720a38620a48621a58521a68522a78522a88423a98324aa8325ab8225ac8226ad8127ad81"
    "28ae8029af7f2ab07f2cb17e2db27d2eb37c2fb47c31b57b32b67a34b67935b77937b87838b9773aba763bbb753dbc74"
    "3fbc7340bd7242be7144bf7046c06f48c16e4ac16d4cc26c4ec36b50c46a52c56954c56856c66758c7655ac8645cc863"
    "5ec96260ca6063cb5f65cb5e67cc5c69cd5b6ccd5a6ece5870cf5773d05675d05477d1537ad1517cd2507fd34e81d34d"
    "84d44b86d54989d5488bd6468ed64590d74393d74195d84098d83e9bd93c9dd93ba0da39a2da37a5db36a8db34aadc32"
    "addc30b0dd2fb2dd2db5de2bb8de29bade28bddf26c0df25c2df23c5e021c8e020cae11fcde11dd0e11cd2e21bd5e21a"
    "d8e219dae319dde318dfe318e2e418e5e419e7e419eae51aece51befe51cf1e51df4e61ef6e620f8e621fbe723fde725"
)
_LUT_HEX["cividis"] = (
    "00224e00234f00245100255300255400265600275800285900285b00295d002a5f002a61002b62002c64002c66002d68"
    "002e6a002e6c002f6d00306f0030700031700031710132710533710833700c34700f357012357014367016377018376f"
    "1a386f1c396f1e3a6f203a6f213b6e233c6e243c6e263d6e273e6e293f6e2a3f6d2b406d2d416d2e416d2f426d31436d"
    "32436d33446d34456c35456c36466c38476c39486c3a486c3b496c3c4a6c3d4a6c3e4b6c3f4c6c404c6c414d6c424e6c"
    "434e6c444f6c45506c46516c47516c48526c49536c4a536c4b546c4c556c4d556c4e566c4f576c50576c51586d52596d"
    "535a6d545a6d555b6d555c6d565c6d575d6d585e6d595e6e5a5f6e5b606e5c616e5d616e5e626e5e636f5f636f60646f"
    "61656f62656f636670646770656870656870666970676a71686a71696b716a6c716b6d726c6d726c6e726d6f726e6f73"
    "6f70737071737172747272747273747374757474757575757676767777767777777878777979777a7a787b7a787c7b78"
    "7d7c787e7c787e7d787f7e78807f78817f788280798381798482798582798683798784788885788985788a86788b8778"
    "8c88788d88788e89788f8a78908b78918b78928c78928d78938e78948e77958f779690779791779892779992779a9376"
    "9b94769c95769d95769e96769f9775a09875a19975a29975a39a74a49b74a59c74a69c74a79d73a89e73a99f73aaa073"
    "aba072aca172ada272aea371afa471b0a571b1a570b3a670b4a76fb5a86fb6a96fb7a96eb8aa6eb9ab6dbaac6dbbad6d"
    "bcae6cbdae6cbeaf6bbfb06bc0b16ac1b26ac2b369c3b369c4b468c5b568c6b667c7b767c8b866c9b965cbb965ccba64"
    "cdbb63cebc63cfbd62d0be62d1bf61d2c060d3c05fd4c15fd5c25ed6c35dd7c45cd9c55cdac65bdbc75adcc859ddc858"
    "dec958dfca57e0cb56e1cc55e2cd54e4ce53e5cf52e6d051e7d150e8d24fe9d34eead34cebd44bedd54aeed649efd748"
    "f0d846f1d945f2da44f3db42f5dc41f6dd3ff7de3ef8df3cf9e03afbe138fce236fde334fee434fee535fee636fee838"
)
_LUT_HEX["coolwarm"] = (
    "3b4cc03c4ec23d50c33e51c53f53c64055c84257c94358cb445acc455cce465ecf485fd14961d24a63d34b64d54c66d6"
    "4e68d84f69d9506bda516ddb536edd5470de5572df5673e05875e15977e35a78e45b7ae55d7ce65e7de75f7fe86180e9"
    "6282ea6384eb6485ec6687ed6788ee688aef6a8bef6b8df06c8ff16e90f26f92f37093f37295f47396f57597f67699f6"
    "779af7799cf87a9df87b9ff97da0f97ea1fa80a3fa81a4fb82a6fb84a7fc85a8fc86a9fc88abfd89acfd8badfd8caffe"
    "8db0fe8fb1fe90b2fe92b4fe93b5fe94b6ff96b7ff97b8ff98b9ff9abbff9bbcff9dbdff9ebeff9fbfffa1c0ffa2c1ff"
    "a3c2fea5c3fea6c4fea7c5fea9c6fdaac7fdabc8fdadc9fdaec9fcafcafcb1cbfcb2ccfbb3cdfbb5cdfab6cefab7cff9"
    "b9d0f9bad0f8bbd1f8bcd2f7bed2f6bfd3f6c0d4f5c1d4f4c3d5f4c4d5f3c5d6f2c6d6f1c7d7f0c9d7f0cad8efcbd8ee"
    "ccd9edcdd9eccedaebcfdaead1dae9d2dbe8d3dbe7d4dbe6d5dbe5d6dce4d7dce3d8dce2d9dce1dadce0dbdcdedcdddd"
    "dddcdcdedcdbdfdbd9e0dbd8e1dad6e2dad5e3d9d3e4d9d2e5d8d1e6d7cfe7d7cee8d6cce9d5cbead5c9ead4c8ebd3c6"
    "ecd3c5edd2c3edd1c2eed0c0efcfbfefcebdf0cdbbf1cdbaf1ccb8f2cbb7f2cab5f2c9b4f3c8b2f3c7b1f4c6aff4c5ad"
    "f5c4acf5c2aaf5c1a9f5c0a7f6bfa6f6bea4f6bda2f7bca1f7ba9ff7b99ef7b89cf7b79bf7b599f7b497f7b396f7b194"
    "f7b093f7af91f7ad90f7ac8ef7aa8cf7a98bf7a889f7a688f6a586f6a385f6a283f5a081f59f80f59d7ef59c7df49a7b"
    "f4987af39778f39577f39475f29274f29072f18f71f18d6ff08b6ef08a6cef886bee8669ee8468ed8366ec8165ec7f63"
    "eb7d62ea7b60e97a5fe9785de8765ce7745be67259e57058e46e56e36c55e36b54e26952e16751e0654fdf634ede614d"
    "dd5f4bdc5d4ada5a49d95847d85646d75445d65244d55042d44e41d24b40d1493fd0473dcf453ccd423bcc403acb3e38"
    "ca3b37c83836c73635c53334c43032c32e31c12b30c0282fbe242ebd1f2dbb1b2cba162bb8122ab70d28b50927b40426"
)
_LUT_HEX["turbo"] = (
    "30123b32154333184a341b51351e5836215f37246638276d392a733a2d793b2f803c32863d358b3e38913f3b973f3e9c"
    "4040a24143a74146ac4249b1424bb5434eba4451bf4454c34456c74559cb455ccf455ed34661d64664da4666dd4669e0"
    "466be3476ee64771e94773eb4776ee4778f0477bf2467df44680f64682f84685fa4687fb458afc458cfd448ffe4391fe"
    "4294ff4196ff4099ff3e9bfe3d9efe3ba0fd3aa3fc38a5fb37a8fa35abf833adf731aff52fb2f42eb4f22cb7f02ab9ee"
    "28bceb27bee925c0e723c3e422c5e220c7df1fc9dd1ecbda1ccdd81bd0d51ad2d21ad4d019d5cd18d7ca18d9c818dbc5"
    "18ddc218dec018e0bd19e2bb19e3b91ae4b61ce6b41de7b21fe9af20eaac22ebaa25eca727eea42aefa12cf09e2ff19b"
    "32f29835f39438f4913cf58e3ff68a43f78746f8844af8804ef97d52fa7a55fa7659fb735dfc6f61fc6c65fd6969fd66"
    "6dfe6271fe5f75fe5c79fe597dff5680ff5384ff5188ff4e8bff4b8fff4992ff4796fe4499fe429cfe409ffd3fa1fd3d"
    "a4fc3ca7fc3aa9fb39acfb38affa37b1f936b4f836b7f735b9f635bcf534bef434c1f334c3f134c6f034c8ef34cbed34"
    "cdec34d0ea34d2e935d4e735d7e535d9e436dbe236dde037dfdf37e1dd37e3db38e5d938e7d739e9d539ebd339ecd13a"
    "eecf3aefcd3af1cb3af2c93af4c73af5c53af6c33af7c13af8be39f9bc39faba39fbb838fbb637fcb336fcb136fdae35"
    "fdac34fea933fea732fea431fea130fe9e2ffe9b2dfe992cfe962bfe932afe9029fd8d27fd8a26fc8725fc8423fb8122"
    "fb7e21fa7b1ff9781ef9751df8721cf76f1af66c19f56918f46617f36315f26014f15d13f05b12ef5811ed5510ec530f"
    "eb500eea4e0de84b0ce7490ce5470be4450ae2430ae14109df3f08dd3d08dc3b07da3907d83706d63506d43305d23105"
    "d02f05ce2d04cc2b04ca2a04c82803c52603c32503c12302be2102bc2002b91e02b71d02b41b01b21a01af1801ac1701"
    "a91601a71401a41301a112019e10019b0f01980e01950d01920b018e0a018b09028808028507028106027e05027a0403"
)
