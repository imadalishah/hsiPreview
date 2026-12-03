"""Core data model: a lazily indexed hyperspectral cube in (rows, cols, bands) order.

Every reader in :mod:`hsipreview.io` produces an :class:`HSICube`. The cube never
assumes the whole array fits in memory: it wraps any *array-like* source that
supports numpy-style basic slicing (``numpy.ndarray``, ``numpy.memmap``,
``h5py.Dataset``, ``astropy`` HDU data, ...) and exposes a logical
``(H, W, C)`` view through an axis mapping. Only the pixels that are actually
needed (one band, one spectrum, a decimated preview) are read from disk.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

LAYOUTS_3D = ("HWC", "WHC", "CHW", "CWH", "HCW", "WCH")


def _as_slice(index, size: int) -> slice:
    if index is None:
        return slice(0, size, 1)
    if isinstance(index, slice):
        start, stop, step = index.indices(size)
        return slice(start, stop, step)
    raise TypeError(f"Unsupported index {index!r}")


class AxisView:
    """Present an N-d array-like as a logical (H, W, C) array.

    Parameters
    ----------
    source:
        Object with ``.shape`` and numpy-style ``__getitem__`` (basic slicing
        with positive steps -- this is all h5py/astropy/memmap guarantee).
    axes:
        ``(h_axis, w_axis, c_axis)``: the source axis for each logical axis.
        ``c_axis`` may be ``None`` for single-band (2-D) data.
    fixed:
        ``{source_axis: index}`` for any remaining axes (e.g. the sample index
        of a 4-D batch).
    flips:
        Logical axes (``"row"``, ``"col"``) that are stored mirrored.
    """

    def __init__(self, source, axes, fixed=None, flips=()):
        self.source = source
        self.axes = tuple(axes)
        self.fixed = {int(k): int(v) for k, v in dict(fixed or {}).items()}
        self.flips = set(flips)
        ndim = len(source.shape)
        used = [a for a in self.axes if a is not None] + list(self.fixed)
        if sorted(used) != list(range(ndim)):
            raise ValueError(f"Axis mapping {self.axes} + fixed {self.fixed} does not cover source shape {tuple(source.shape)}")
        h, w, c = self.axes
        self.shape = (
            int(source.shape[h]),
            int(source.shape[w]),
            int(source.shape[c]) if c is not None else 1,
        )
        self.dtype = np.dtype(getattr(source, "dtype", np.float32))

    def read(self, rows=None, cols=None, bands=None) -> np.ndarray:
        """Read a sub-block in logical (row, col, band) order.

        ``rows``/``cols``: slice, int or None. ``bands``: slice, int, list of
        ints or None. Integer indices drop that axis, as in numpy.
        """
        names = ("row", "col", "band")
        sels = [rows, cols, bands]
        idx: Dict[int, Any] = dict(self.fixed)
        kept: List[str] = []
        post_flip: List[str] = []
        band_list = None
        for name, ax, sel, size in zip(names, self.axes, sels, self.shape):
            if ax is None:  # single-band data has no source band axis
                continue
            if name == "band" and isinstance(sel, (list, tuple, np.ndarray)):
                band_list = [int(b) for b in sel]
                idx[ax] = 0  # placeholder, replaced per band below
                continue
            flip = name in self.flips
            if isinstance(sel, (int, np.integer)):
                i = int(sel) + (size if int(sel) < 0 else 0)
                if not 0 <= i < size:
                    raise IndexError(f"{name} index {sel} out of range 0..{size - 1}")
                idx[ax] = size - 1 - i if flip else i
            else:
                s = _as_slice(sel, size)
                if s.step < 1:
                    raise ValueError("Only positive slice steps are supported")
                if flip:
                    n = len(range(s.start, s.stop, s.step))
                    if n == 0:
                        s = slice(0, 0, 1)
                    else:
                        last = s.start + (n - 1) * s.step
                        s = slice(size - 1 - last, size - s.start, s.step)
                        post_flip.append(name)
                idx[ax] = s
                kept.append(name)

        ndim = len(self.source.shape)
        if band_list is not None:
            c_ax = self.axes[2]
            parts = []
            for b in band_list:
                k = dict(idx)
                k[c_ax] = b
                parts.append(np.asarray(self.source[tuple(k[a] for a in range(ndim))]))
            arr = np.stack(parts, axis=-1)
            src_names = [n for n in sorted(kept, key=lambda n: self.axes[names.index(n)])] + ["band"]
        else:
            arr = np.asarray(self.source[tuple(idx[a] for a in range(ndim))])
            src_names = sorted(kept, key=lambda n: self.axes[names.index(n)])
        if self.axes[2] is None and not isinstance(bands, (int, np.integer)):
            arr = arr[..., None]
            src_names.append("band")
            if isinstance(bands, (list, tuple, np.ndarray)) and len(bands) > 1:
                arr = np.repeat(arr, len(bands), axis=-1)
        target = [n for n in names if n in src_names]
        perm = [src_names.index(n) for n in target]
        if perm != list(range(len(perm))):
            arr = np.transpose(arr, perm)
        for name in post_flip:
            arr = np.flip(arr, axis=target.index(name))
        return arr


@dataclass
class HSICube:
    """A hyperspectral (or multispectral) image cube.

    Attributes
    ----------
    view:
        :class:`AxisView` giving lazy (H, W, C) access.
    wavelengths:
        Band centres (``None`` if unknown), in ``wavelength_units``.
    """

    view: AxisView
    path: str = ""
    reader: str = ""
    variable: Optional[str] = None
    layout: str = "HWC"
    layout_source: str = "assumed"  # 'metadata' | 'heuristic' | 'user' | 'assumed'
    wavelengths: Optional[np.ndarray] = None
    wavelength_units: str = ""
    fwhm: Optional[np.ndarray] = None
    band_names: Optional[List[str]] = None
    bad_bands: Optional[np.ndarray] = None  # boolean mask, True = bad
    nodata: Optional[float] = None
    scale_factor: Optional[float] = None
    default_rgb: Optional[Tuple[int, int, int]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    original_shape: Tuple[int, ...] = ()
    notes: List[str] = field(default_factory=list)
    _keepalive: List[Any] = field(default_factory=list, repr=False)

    # ------------------------------------------------------------------ shape
    @property
    def shape(self) -> Tuple[int, int, int]:
        return self.view.shape

    @property
    def height(self) -> int:
        return self.shape[0]

    @property
    def width(self) -> int:
        return self.shape[1]

    @property
    def bands(self) -> int:
        return self.shape[2]

    @property
    def dtype(self) -> np.dtype:
        return self.view.dtype

    @property
    def nbytes(self) -> int:
        return int(np.prod(self.shape)) * self.dtype.itemsize

    # ------------------------------------------------------------ wavelengths
    @property
    def wavelengths_nm(self) -> Optional[np.ndarray]:
        """Wavelengths converted to nanometres when the unit is known/inferable."""
        from .wavelengths import to_nanometers

        if self.wavelengths is None:
            return None
        return to_nanometers(self.wavelengths, self.wavelength_units)

    def band_axis(self) -> Tuple[np.ndarray, str]:
        """Values and label for a spectral x-axis."""
        if self.wavelengths is not None:
            unit = self.wavelength_units or ""
            return np.asarray(self.wavelengths, dtype=float), f"Wavelength ({unit})" if unit else "Wavelength"
        return np.arange(self.bands, dtype=float), "Band index"

    def band_label(self, b: int) -> str:
        b = int(b)
        s = f"Band {b + 1}/{self.bands}"
        if self.wavelengths is not None:
            s += f" · {self.wavelengths[b]:.4g} {self.wavelength_units}".rstrip()
        elif self.band_names is not None and b < len(self.band_names):
            s += f" · {self.band_names[b]}"
        if self.bad_bands is not None and self.bad_bands[b]:
            s += " (flagged bad)"
        return s

    def nearest_band(self, wavelength_nm: float) -> Optional[int]:
        wl = self.wavelengths_nm
        if wl is None:
            return None
        return int(np.nanargmin(np.abs(wl - wavelength_nm)))

    # ------------------------------------------------------------------ reads
    def _clean(self, arr: np.ndarray) -> np.ndarray:
        """Convert raw values to float32 for analysis, masking no-data."""
        if np.iscomplexobj(arr):
            arr = np.abs(arr)
        if arr.dtype == bool:
            arr = arr.astype(np.uint8)
        out = arr.astype(np.float32, copy=True)
        if self.nodata is not None and np.isfinite(self.nodata):
            out[arr == self.nodata] = np.nan
        if self.scale_factor not in (None, 0, 1):
            out /= np.float32(self.scale_factor)
        return out

    def band(self, b: int, step: int = 1, rows=None, cols=None) -> np.ndarray:
        """One band as float32 (NaN where no-data), optionally decimated by ``step``."""
        r = rows if rows is not None else slice(0, self.height, step)
        c = cols if cols is not None else slice(0, self.width, step)
        return self._clean(self.view.read(r, c, int(b)))

    def bands_stack(self, band_idx: Sequence[int], step: int = 1) -> np.ndarray:
        return self._clean(self.view.read(slice(0, self.height, step), slice(0, self.width, step), list(band_idx)))

    def spectrum(self, row: int, col: int) -> np.ndarray:
        return self._clean(self.view.read(int(row), int(col), None)).reshape(-1)

    def region(self, r0: int, r1: int, c0: int, c1: int, max_pixels: int = 250_000) -> np.ndarray:
        """Spectra inside a rectangle as (n_pixels, C); decimated if very large."""
        r0, r1 = sorted((max(0, int(r0)), min(self.height, int(r1))))
        c0, c1 = sorted((max(0, int(c0)), min(self.width, int(c1))))
        n = max(1, (r1 - r0) * (c1 - c0))
        step = int(np.ceil(np.sqrt(n / max_pixels))) if n > max_pixels else 1
        block = self.view.read(slice(r0, max(r1, r0 + 1), step), slice(c0, max(c1, c0 + 1), step), None)
        return self._clean(block).reshape(-1, self.bands)

    def decimated(self, step: int) -> np.ndarray:
        """Whole cube at a spatial stride, as float32 (h, w, C). Cached."""
        cache = self.__dict__.setdefault("_dec_cache", {})
        if step not in cache:
            cache.clear()
            cache[step] = self._clean(self.view.read(slice(0, self.height, step), slice(0, self.width, step), None))
        return cache[step]

    def to_numpy(self, dtype=None) -> np.ndarray:
        """Materialise the full cube as an (H, W, C) numpy array (raw values)."""
        arr = self.view.read(None, None, None)
        return arr.astype(dtype) if dtype is not None else np.ascontiguousarray(arr)

    # --------------------------------------------------------------- summary
    def summary(self) -> Dict[str, Any]:
        wl = self.wavelengths
        return {
            "file": self.path,
            "reader": self.reader,
            "variable": self.variable,
            "original_shape": tuple(self.original_shape),
            "layout": self.layout,
            "layout_source": self.layout_source,
            "shape_HWC": self.shape,
            "dtype": str(self.dtype),
            "size_MB": round(self.nbytes / 1e6, 2),
            "wavelength_range": None if wl is None else (float(np.nanmin(wl)), float(np.nanmax(wl)), self.wavelength_units),
            "bad_bands": None if self.bad_bands is None else int(np.sum(self.bad_bands)),
            "nodata": self.nodata,
            "scale_factor": self.scale_factor,
            "notes": list(self.notes),
        }

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        s = self.summary()
        return (
            f"HSICube({s['shape_HWC'][0]}x{s['shape_HWC'][1]} px, {s['shape_HWC'][2]} bands, {s['dtype']}, "
            f"layout={s['layout']} [{s['layout_source']}], reader={s['reader']}, wl={s['wavelength_range']})"
        )
