"""Dimension-order (layout) handling.

A *layout* is a string with one letter per source axis, in source order:

* ``H`` - image rows (lines, y)
* ``W`` - image columns (samples, x)
* ``C`` - spectral bands (channels)
* ``N`` - any extra axis (batch, time, z...), shown one index at a time

e.g. ``"HWC"`` (Indian Pines .mat), ``"CHW"`` (PyTorch, GeoTIFF/rasterio,
FITS), ``"HCW"`` (ENVI BIL, PRISMA), ``"NCHW"`` (a batch of patches).
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

COMMON_LAYOUTS = {
    2: ["HW"],
    3: ["HWC", "CHW", "HCW", "WHC", "CWH", "WCH"],
    4: ["NHWC", "NCHW", "HWCN", "CHWN", "NHCW"],
    5: ["NNHWC", "NNCHW"],
}


def validate_layout(layout: str, ndim: int) -> str:
    lay = (layout or "").strip().upper()
    if len(lay) != ndim:
        raise ValueError(f"Layout '{layout}' has {len(lay)} letters but the data has {ndim} dimensions")
    if set(lay) - set("HWCN"):
        raise ValueError(f"Layout '{layout}' may only contain H, W, C and N")
    if lay.count("H") != 1 or lay.count("W") != 1 or lay.count("C") > 1:
        raise ValueError(f"Layout '{layout}' needs exactly one H, one W and at most one C")
    return lay


def layout_to_axes(layout: str, extra_index: Sequence[int] = ()) -> Tuple[Tuple[int, int, Optional[int]], Dict[int, int]]:
    """Return ``((h_axis, w_axis, c_axis), fixed)`` for :class:`~hsipreview.cube.AxisView`."""
    h = layout.index("H")
    w = layout.index("W")
    c = layout.index("C") if "C" in layout else None
    n_axes = [i for i, ch in enumerate(layout) if ch == "N"]
    extra = list(extra_index) + [0] * (len(n_axes) - len(extra_index))
    fixed = {ax: int(extra[k]) for k, ax in enumerate(n_axes)}
    return (h, w, c), fixed


def guess_layout(shape: Sequence[int], n_bands_hint: Optional[int] = None) -> Tuple[str, str]:
    """Guess the layout of an array of ``shape``.

    Returns ``(layout, reason)``. The heuristic is right for every standard
    benchmark scene we tested (Indian Pines, Pavia, Salinas, KSC, Botswana,
    Houston, Urban, Samson, Jasper Ridge, Cuprite, CAVE, ICVL, Harvard,
    HSI-Drive, EMIT, PRISMA, Chikusei, WHU-Hi...). Small square patches where
    the band count is *smaller* than the spatial size in the middle axis are
    inherently ambiguous; the UI always lets the user override.
    """
    shape = tuple(int(s) for s in shape)
    nd = len(shape)
    if nd == 2:
        return "HW", "2-D array shown as a single band"
    if nd not in (3, 4, 5):
        raise ValueError(f"Cannot display a {nd}-D array (expected 2-5 dimensions)")
    prefix = ""
    core = shape
    if nd >= 4:
        # extra leading axes are batch/time/etc. unless they are clearly spatial
        n_extra = nd - 3
        prefix = "N" * n_extra
        core = shape[n_extra:]
    lay, reason = _guess3(core, n_bands_hint)
    return prefix + lay, reason + (f"; leading {len(prefix)} axis treated as sample index" if prefix else "")


def _guess3(s: Tuple[int, int, int], hint: Optional[int]) -> Tuple[str, str]:
    if hint:
        matches = [i for i in range(3) if s[i] == hint]
        if len(matches) == 1:
            return _fill(matches[0]), f"axis {matches[0]} matches the {hint} wavelengths in the metadata"
    a, b, c = s
    if a == b and c != a:
        return _fill(2), "two equal spatial axes; last axis is spectral"
    if b == c and a != b:
        return _fill(0), "two equal spatial axes; first axis is spectral"
    if a == c and b != a:
        return _fill(1), "two equal spatial axes; middle axis is spectral (band-interleaved-by-line)"
    if b < 0.5 * min(a, c):
        return _fill(1), "middle axis much smaller than the others (band-interleaved-by-line)"
    ci = 0 if a <= c else 2
    alt = 2 - ci
    # a very elongated image with few bands, while the other reading gives a compact
    # image with a plausible band count, is almost always the wrong reading
    sp = [s[i] for i in range(3) if i != ci]
    sp_alt = [s[i] for i in range(3) if i != alt]
    if max(sp) / min(sp) > 8 and max(sp_alt) / min(sp_alt) < 3 and s[alt] <= 1000:
        return _fill(alt), ("compact image with many bands preferred over an elongated strip "
                            f"({'last' if alt == 2 else 'first'} axis is spectral)")
    if ci == 0:
        return _fill(0), "first axis is smaller than the last (channels-first)"
    return _fill(2), "last axis is smaller than the first (channels-last)"


def _fill(ci: int) -> str:
    out = []
    spatial = iter("HW")
    for i in range(3):
        out.append("C" if i == ci else next(spatial))
    return "".join(out)


def describe(layout: str) -> str:
    names = {"H": "rows", "W": "cols", "C": "bands", "N": "index"}
    return " × ".join(names[ch] for ch in layout)
