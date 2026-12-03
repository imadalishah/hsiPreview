"""Wavelength parsing, unit handling and sidecar discovery."""
from __future__ import annotations

import os
import re
from typing import Optional, Sequence, Tuple

import numpy as np

_UNIT_ALIASES = {
    "nm": "nm", "nanometer": "nm", "nanometers": "nm", "nanometre": "nm", "nanometres": "nm",
    "um": "µm", "µm": "µm", "μm": "µm", "micron": "µm", "microns": "µm", "micrometer": "µm",
    "micrometers": "µm", "micrometre": "µm", "micrometres": "µm",
    "mm": "mm", "millimeters": "mm", "m": "m", "meters": "m", "metres": "m",
    "angstrom": "Å", "angstroms": "Å", "a": "Å", "å": "Å", "0.1 nm": "Å",
    "cm-1": "cm⁻¹", "1/cm": "cm⁻¹", "wavenumber": "cm⁻¹", "cm^-1": "cm⁻¹", "cm**-1": "cm⁻¹",
    "ghz": "GHz", "mhz": "MHz", "hz": "Hz", "ev": "eV", "index": "", "unknown": "",
}
_TO_NM = {"nm": 1.0, "µm": 1e3, "mm": 1e6, "m": 1e9, "Å": 0.1}

WAVELENGTH_KEY = re.compile(
    r"(^|[^a-z])(wavelengths?|wave_?lengths?|wavelength_?centers?|center_?wavelengths?|wl|wls|wvl|wavl|lambdas?|"
    r"band_?centers?|bands_?centers?|cw|cws|list_cw\w*|spectral_?axis|wavenumbers?|frequenc(y|ies))($|[^a-z])",
    re.I,
)
FWHM_KEY = re.compile(r"(^|[^a-z])(fwhm|bandwidths?|list_fwhm\w*)($|[^a-z])", re.I)


def normalize_unit(unit: Optional[str]) -> str:
    if unit is None:
        return ""
    u = str(unit).strip().strip("{}").strip()
    key = u.lower()
    return _UNIT_ALIASES.get(key, u)


def infer_unit(values: np.ndarray) -> str:
    """Best guess at the unit of a wavelength vector with no declared unit."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return ""
    mx = float(np.max(v))
    if mx <= 0:
        return ""
    if mx < 30:  # 0.35 .. 25 -> micrometres (VNIR..LWIR)
        return "µm"
    if mx < 100_000:
        if np.all(np.diff(v) == 1) and v[0] in (0, 1):  # just indices
            return ""
        return "nm"
    return ""


def to_nanometers(values, unit: str) -> Optional[np.ndarray]:
    v = np.asarray(values, dtype=float)
    u = normalize_unit(unit) or infer_unit(v)
    if u in _TO_NM:
        return v * _TO_NM[u]
    if u == "cm⁻¹":
        with np.errstate(divide="ignore"):
            return 1e7 / v
    return None


def parse_number_list(text) -> Optional[np.ndarray]:
    """Parse '{400.1, 410.2}', '400 410 420', a list of strings, ... into floats."""
    if text is None:
        return None
    if isinstance(text, (list, tuple, np.ndarray)):
        out = []
        for t in np.ravel(np.asarray(text, dtype=object)):
            try:
                out.append(float(t))
            except (TypeError, ValueError):
                m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", str(t))
                if not m:
                    return None
                out.append(float(m.group()))
        return np.asarray(out, dtype=float)
    nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", str(text))
    return np.asarray([float(n) for n in nums], dtype=float) if nums else None


def numbers_from_labels(labels: Sequence[str]) -> Optional[np.ndarray]:
    """Extract one wavelength per band from labels like 'Band 3 (450.5 nm)' or '450.5'.

    Returns ``None`` unless every label yields a number and the result is not
    simply a band counter.
    """
    vals = []
    for lab in labels:
        if lab is None:
            return None
        s = str(lab)
        m = re.search(r"([-+]?\d+(?:\.\d+)?)\s*(nm|µm|um|μm|micro)", s, re.I)
        if not m:
            m = re.search(r"\(([-+]?\d+(?:\.\d+)?)\)", s) or re.fullmatch(r"\s*([-+]?\d+(?:\.\d+)?)\s*", s)
        if not m:
            return None
        vals.append(float(m.group(1)))
    v = np.asarray(vals, dtype=float)
    if v.size > 1 and np.all(np.diff(v) == 1) and v[0] in (0.0, 1.0):
        return None
    return v


def read_wavelength_file(path: str, n_bands: Optional[int] = None) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], str]:
    """Read wavelengths (and FWHM if present) from a text/CSV/ENVI-header/AVIRIS .spc file.

    Returns ``(wavelengths, fwhm, unit)``.
    """
    ext = os.path.splitext(path)[1].lower()
    if ext == ".hdr":
        from spectral.io.envi import read_envi_header

        h = read_envi_header(path)
        wl = parse_number_list(h.get("wavelength"))
        fw = parse_number_list(h.get("fwhm"))
        return wl, fw, normalize_unit(h.get("wavelength units"))
    if ext in (".npy",):
        a = np.load(path, allow_pickle=False)
        return np.asarray(a, dtype=float).ravel(), None, ""
    rows = []
    unit = ""
    with open(path, "r", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            if s[0] in "#;%" or not re.match(r"^[-+]?\d", s):
                m = re.search(r"\b(nm|nanomet\w*|µm|um|micro\w*)\b", s, re.I)
                if m and not unit:
                    unit = normalize_unit(m.group(1))
                continue
            nums = parse_number_list(s.replace(",", " ").replace(";", " ").replace("\t", " "))
            if nums is not None and nums.size:
                rows.append(nums)
    if not rows:
        return None, None, unit
    widths = {r.size for r in rows}
    if len(rows) == 1 and rows[0].size > 1:  # everything on one line
        return rows[0], None, unit
    w = min(widths)
    table = np.asarray([r[:w] for r in rows])
    wl = table[:, 0]
    # a leading band-index column (1..N or 0..N-1) followed by wavelengths
    if w >= 2 and np.all(np.diff(wl) == 1) and wl[0] in (0, 1):
        table = table[:, 1:]
        wl = table[:, 0]
    fw = table[:, 1] if table.shape[1] >= 2 else None
    if fw is not None and (np.any(fw <= 0) or np.nanmedian(fw) > np.nanmedian(np.abs(np.diff(wl))) * 20 + 1):
        fw = None
    if n_bands is not None and wl.size != n_bands:
        return None, None, unit
    return wl, fw, unit


SIDECAR_SUFFIXES = (".spc", ".wvl", ".wl", ".wavelengths", ".wavelength", "_wavelengths.txt", "_wavelength.txt",
                    "_wl.txt", ".wavelengths.txt", "_wavelengths.csv", ".csv", ".txt")
GENERIC_SIDECARS = ("wavelengths.txt", "wavelength.txt", "wavelengths.csv", "wavelength.csv", "wl.txt", "bands.txt",
                    "wavelengths.npy")


def find_sidecar(path: str, n_bands: int):
    """Look for a wavelength file next to ``path``. Returns (wl, fwhm, unit, sidecar_path) or Nones."""
    base, _ = os.path.splitext(path)
    folder = os.path.dirname(os.path.abspath(path)) if not os.path.isdir(path) else path
    candidates = [base + s for s in SIDECAR_SUFFIXES] + [os.path.join(folder, g) for g in GENERIC_SIDECARS]
    seen = set()
    for c in candidates:
        if c in seen or c == path or not os.path.isfile(c):
            continue
        seen.add(c)
        try:
            if os.path.getsize(c) > 5_000_000:
                continue
            wl, fw, unit = read_wavelength_file(c, n_bands)
        except Exception:
            continue
        if wl is not None and wl.size == n_bands and np.all(np.isfinite(wl)):
            return wl, fw, unit or infer_unit(wl), c
    return None, None, "", None


def linear_wavelengths(start: float, end: float, n: int) -> np.ndarray:
    return np.linspace(float(start), float(end), int(n))
