"""Display and analysis helpers that work on any :class:`~hsipreview.cube.HSICube`."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .cube import HSICube

TRUE_COLOR_NM = (640.0, 550.0, 460.0)
CIR_NM = (860.0, 650.0, 550.0)  # colour-infrared (vegetation red)
SWIR_NM = (2200.0, 1600.0, 860.0)


def display_step(height: int, width: int, max_size: int) -> int:
    """Integer stride so that the longest side is at most ``max_size`` pixels."""
    if not max_size or max_size <= 0:
        return 1
    return max(1, int(np.ceil(max(height, width) / float(max_size))))


def robust_limits(arr: np.ndarray, low: float = 2.0, high: float = 98.0) -> Tuple[float, float]:
    """Percentile limits ignoring NaN/inf; never returns an empty range."""
    a = np.asarray(arr, dtype=np.float64)
    finite = a[np.isfinite(a)]
    if finite.size == 0:
        return 0.0, 1.0
    if finite.size > 2_000_000:
        finite = finite[:: finite.size // 1_000_000]
    lo, hi = np.percentile(finite, [low, high])
    if not hi > lo:
        lo, hi = float(finite.min()), float(finite.max())
    if not hi > lo:
        hi = lo + (abs(lo) * 1e-6 or 1.0)
    return float(lo), float(hi)


def stretch(arr: np.ndarray, lo: float, hi: float, gamma: float = 1.0) -> np.ndarray:
    """Scale to 0..1 with clipping and optional gamma; NaN stays NaN."""
    out = (np.asarray(arr, dtype=np.float32) - lo) / np.float32(hi - lo if hi != lo else 1.0)
    out = np.clip(out, 0, 1)
    if gamma and gamma != 1.0:
        out = np.power(out, 1.0 / gamma, where=np.isfinite(out), out=out)
    return out


def to_uint8_rgb(stack: np.ndarray, low=2.0, high=98.0, gamma=1.0, per_channel=True) -> np.ndarray:
    """(h, w, 3) float -> (h, w, 3) uint8 with a per-channel percentile stretch. NaN -> black."""
    out = np.zeros(stack.shape[:2] + (3,), dtype=np.uint8)
    if not per_channel:
        lo, hi = robust_limits(stack, low, high)
    for k in range(3):
        ch = stack[..., k]
        if per_channel:
            lo, hi = robust_limits(ch, low, high)
        s = stretch(ch, lo, hi, gamma)
        out[..., k] = np.nan_to_num(s * 255, nan=0).astype(np.uint8)
    return out


def default_rgb_bands(cube: HSICube, preset: str = "true") -> Tuple[Tuple[int, int, int], str]:
    """Pick three bands for a colour composite.

    ``preset``: ``true`` (≈640/550/460 nm), ``cir`` (colour-infrared),
    ``swir``, ``header`` (file's default bands), or ``spread`` (25/50/75 %).
    Falls back gracefully when the sensor does not cover the requested range.
    """
    C = cube.bands
    if C == 1:
        return (0, 0, 0), "single band"
    if C == 2:
        return (1, 0, 0), "two bands"
    if C == 3 and cube.wavelengths is None:
        return (0, 1, 2), "3-channel image (as stored)"
    if preset == "header" and cube.default_rgb:
        return tuple(cube.default_rgb), "default bands from file header"
    wl = cube.wavelengths_nm
    targets = {"true": TRUE_COLOR_NM, "cir": CIR_NM, "swir": SWIR_NM}.get(preset)
    if wl is not None and targets is not None:
        lo, hi = np.nanmin(wl), np.nanmax(wl)
        tol = 0.15 * (hi - lo) + 20
        if all(lo - tol <= t <= hi + tol for t in targets):
            idx = tuple(int(np.nanargmin(np.abs(wl - t))) for t in targets)
            if len(set(idx)) == 3:
                name = {"true": "true colour", "cir": "colour infrared", "swir": "SWIR false colour"}[preset]
                return idx, f"{name} ({', '.join(f'{wl[i]:.0f}' for i in idx)} nm)"
    if preset in ("true", "header") and cube.default_rgb and preset != "spread":
        return tuple(cube.default_rgb), "default bands from file header"
    idx = (int(round(0.75 * (C - 1))), int(round(0.5 * (C - 1))), int(round(0.25 * (C - 1))))
    why = "false colour from bands at 75/50/25 % of the range"
    if preset == "true" and wl is None:
        why += " (no wavelengths known)"
    elif preset in ("true", "cir", "swir"):
        why += " (sensor does not cover the preset)"
    return idx, why


def normalized_difference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        d = (a - b) / (a + b)
    d[~np.isfinite(d)] = np.nan
    return d


INDEX_PRESETS = {
    "NDVI (vegetation)": (860.0, 660.0),
    "NDWI (water, McFeeters)": (560.0, 860.0),
    "NDRE (red-edge)": (790.0, 720.0),
    "NBR (burn)": (860.0, 2200.0),
    "NDSI (snow)": (560.0, 1600.0),
}


def pca_image(cube: HSICube, step: int, n_components: int = 3, max_fit: int = 50_000, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """First principal components at stride ``step``. Returns (h, w, k) scores and explained-variance ratios."""
    X = cube.decimated(step)
    h, w, C = X.shape
    flat = X.reshape(-1, C).astype(np.float64)
    good_bands = np.all(np.isfinite(flat), axis=0) | (np.mean(np.isfinite(flat), axis=0) > 0.5)
    if cube.bad_bands is not None:
        good_bands &= ~cube.bad_bands
    flat = flat[:, good_bands]
    valid = np.all(np.isfinite(flat), axis=1)
    if valid.sum() < 3 or flat.shape[1] < 2:
        k = min(n_components, max(1, flat.shape[1]))
        return np.full((h, w, n_components), np.nan, dtype=np.float32), np.zeros(n_components)
    rng = np.random.default_rng(seed)
    fit_idx = np.flatnonzero(valid)
    if fit_idx.size > max_fit:
        fit_idx = rng.choice(fit_idx, max_fit, replace=False)
    Y = flat[fit_idx]
    mu = Y.mean(0)
    sd = Y.std(0)
    sd[sd == 0] = 1
    Z = (Y - mu) / sd
    _, S, Vt = np.linalg.svd(Z, full_matrices=False)
    k = min(n_components, Vt.shape[0])
    ev = (S ** 2) / np.sum(S ** 2)
    scores = np.full((flat.shape[0], n_components), np.nan, dtype=np.float32)
    scores[valid, :k] = (((flat[valid] - mu) / sd) @ Vt[:k].T).astype(np.float32)
    ratios = np.zeros(n_components)
    ratios[:k] = ev[:k]
    return scores.reshape(h, w, n_components), ratios


def region_stats(spectra: np.ndarray) -> Dict[str, np.ndarray]:
    valid = np.isfinite(spectra).all(axis=1)
    s = spectra[valid] if valid.any() else spectra
    with np.errstate(invalid="ignore"):
        return {
            "mean": np.nanmean(s, axis=0),
            "std": np.nanstd(s, axis=0),
            "min": np.nanmin(s, axis=0),
            "max": np.nanmax(s, axis=0),
            "n": np.array(int(s.shape[0])),
        }


def class_mean_spectra(cube: HSICube, labels: np.ndarray, step: int, max_classes: int = 30) -> Dict[int, Dict[str, np.ndarray]]:
    """Mean ± std spectrum per label value (0 treated as background) using the decimated cube."""
    X = cube.decimated(step)
    lab = labels[::step, ::step][: X.shape[0], : X.shape[1]]
    out = {}
    for v in np.unique(lab):
        if v == 0 or len(out) >= max_classes:
            continue
        sel = X[lab == v]
        if sel.size:
            out[int(v)] = region_stats(sel)
    return out


def band_statistics(cube: HSICube, step: int) -> Dict[str, np.ndarray]:
    X = cube.decimated(step).reshape(-1, cube.bands)
    with np.errstate(invalid="ignore"):
        return {
            "mean": np.nanmean(X, axis=0),
            "p2": np.nanpercentile(X, 2, axis=0),
            "p98": np.nanpercentile(X, 98, axis=0),
            "nan_fraction": np.mean(~np.isfinite(X), axis=0),
        }


def label_colors(n: int) -> List[str]:
    """Distinct colours for class overlays (tab20-like, cycling)."""
    base = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22",
            "#17becf", "#aec7e8", "#ffbb78", "#98df8a", "#ff9896", "#c5b0d5", "#c49c94", "#f7b6d2", "#c7c7c7",
            "#dbdb8d", "#9edae5"]
    return [base[i % len(base)] for i in range(n)]
