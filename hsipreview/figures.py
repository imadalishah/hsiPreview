"""Plotly figure builders, independent of Dash so they can be tested and reused in notebooks."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import plotly.graph_objects as go

from . import processing as P
from .cube import HSICube

GRAY = [[0.0, "#000000"], [1.0, "#ffffff"]]
COLORMAPS = ["gray", "Viridis", "Inferno", "Magma", "Cividis", "Turbo", "Jet", "Hot", "RdYlGn", "RdBu", "Spectral"]
TRACE_COLORS = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4", "#f032e6", "#bfef45", "#469990",
                "#9a6324", "#800000", "#808000", "#000075", "#a9a9a9", "#fabed4", "#ffd8b1", "#aaffc3", "#dcbeff"]


def color_for(i: int) -> str:
    return TRACE_COLORS[i % len(TRACE_COLORS)]


def _template(theme: str) -> str:
    return "plotly_dark" if theme == "dark" else "plotly_white"


def empty_figure(message: str = "", theme: str = "light") -> go.Figure:
    fig = go.Figure()
    fig.update_layout(template=_template(theme), xaxis_visible=False, yaxis_visible=False,
                      margin=dict(l=10, r=10, t=10, b=10))
    if message:
        fig.add_annotation(text=message, showarrow=False, x=0.5, y=0.5, xref="paper", yref="paper",
                           font=dict(size=14))
    return fig


def orient(arr: np.ndarray, transpose: bool) -> np.ndarray:
    if not transpose:
        return arr
    return np.swapaxes(arr, 0, 1)


def image_figure(
    cube: HSICube,
    mode: str = "band",
    band: int = 0,
    rgb: Sequence[int] = (0, 0, 0),
    nd_bands: Sequence[int] = (0, 0),
    colormap: str = "auto",
    percentiles: Sequence[float] = (2, 98),
    gamma: float = 1.0,
    max_size: int = 800,
    orientation: Optional[Dict[str, bool]] = None,
    labels: Optional[np.ndarray] = None,
    label_opacity: float = 0.0,
    label_names: Optional[Dict[int, str]] = None,
    theme: str = "light",
    spectra: Optional[List[Dict[str, Any]]] = None,
    revision: str = "",
) -> go.Figure:
    o = orientation or {}
    T = bool(o.get("transpose"))
    step = P.display_step(cube.height, cube.width, max_size)
    rows = np.arange(0, cube.height, step)
    cols = np.arange(0, cube.width, step)
    low, high = (list(percentiles) + [2, 98])[:2]
    fig = go.Figure()
    title = ""
    if mode in ("rgb", "pca"):
        if mode == "rgb":
            stack = cube.bands_stack(list(rgb), step=step)
            title = "R/G/B = " + " / ".join(cube.band_label(b).split(" · ", 1)[-1] if cube.wavelengths is not None else f"band {b + 1}" for b in rgb)
        else:
            stack, ev = _pca_cached(cube, step)
            title = "PCA false colour · explained variance " + " / ".join(f"{100 * e:.1f}%" for e in ev)
        rgb8 = P.to_uint8_rgb(stack, low, high, gamma)
        z = orient(rgb8, T)
        x0, y0 = (rows[0], cols[0]) if T else (cols[0], rows[0])
        fig.add_trace(go.Image(z=z, x0=x0, y0=y0, dx=step, dy=step, colormodel="rgb",
                               hovertemplate=("row %{x}<br>col %{y}" if T else "row %{y}<br>col %{x}") + "<extra></extra>"))
    else:
        if mode == "nd":
            a = cube.band(nd_bands[0], step=step)
            b = cube.band(nd_bands[1], step=step)
            img = P.normalized_difference(a, b)
            cmap = "RdYlGn" if colormap in (None, "auto") else colormap
            lo, hi = P.robust_limits(img, low, high)
            title = f"(b{nd_bands[0] + 1} − b{nd_bands[1] + 1}) / (b{nd_bands[0] + 1} + b{nd_bands[1] + 1})"
            label = "index"
        else:
            img = cube.band(band, step=step)
            cmap = "gray" if colormap in (None, "auto") else colormap
            lo, hi = P.robust_limits(img, low, high)
            title = cube.band_label(band)
            label = "value"
        if gamma and gamma != 1.0:
            img = P.stretch(img, lo, hi, gamma)
            lo, hi = 0.0, 1.0
            label = "stretched"
        z = orient(img, T)
        x, y = (rows, cols) if T else (cols, rows)
        fig.add_trace(go.Heatmap(
            z=z, x=x, y=y, zmin=lo, zmax=hi, colorscale=GRAY if cmap == "gray" else cmap,
            colorbar=dict(title=dict(text=label, side="right"), thickness=12, len=0.9),
            hovertemplate=("row %{x}<br>col %{y}" if T else "row %{y}<br>col %{x}") + "<br>" + label + " %{z:.5g}<extra></extra>",
            hoverongaps=False,
        ))
    if labels is not None and label_opacity > 0:
        lab = labels[::step, ::step][: len(rows), : len(cols)].astype(float)
        lab[lab <= 0] = np.nan
        K = int(np.nanmax(lab)) if np.isfinite(lab).any() else 0
        if K > 0:
            colors = P.label_colors(K)
            cs = []
            for i, c in enumerate(colors):
                cs += [[i / K, c], [(i + 1) / K, c]]
            names = label_names or {}
            text = None
            if names:
                text = np.vectorize(lambda v: names.get(int(v), str(int(v))) if np.isfinite(v) else "")(lab)
                text = orient(text, T)
            x, y = (rows, cols) if T else (cols, rows)
            fig.add_trace(go.Heatmap(z=orient(lab, T), x=x, y=y, zmin=0.5, zmax=K + 0.5, colorscale=cs, showscale=False,
                                     opacity=label_opacity, hoverongaps=False, text=text,
                                     hovertemplate=("class %{text}" if names else "class %{z}") + "<extra></extra>",
                                     name="labels"))
    _style_image_axes(fig, o, theme, revision)
    fig.update_layout(shapes=overlay_shapes(spectra or [], T), title=dict(text=title, x=0.01, y=0.99, font=dict(size=13)))
    return fig


def _pca_cached(cube: HSICube, step: int):
    cache = cube.__dict__.setdefault("_pca_cache", {})
    if step not in cache:
        cache.clear()
        cache[step] = P.pca_image(cube, step)
    return cache[step]


def _style_image_axes(fig: go.Figure, o: Dict[str, bool], theme: str, revision: str):
    T = bool(o.get("transpose"))
    fig.update_layout(
        template=_template(theme),
        margin=dict(l=50, r=10, t=30, b=40),
        dragmode="pan",
        uirevision=revision,
        newshape=dict(line=dict(color="#ffcc00", width=2), fillcolor="rgba(255,204,0,0.15)"),
        xaxis=dict(title="row" if T else "col", autorange="reversed" if o.get("flip_x") else True,
                   constrain="domain", showgrid=False, zeroline=False),
        yaxis=dict(title="col" if T else "row", autorange=True if o.get("flip_y") else "reversed",
                   scaleanchor="x", scaleratio=1, constrain="domain", showgrid=False, zeroline=False),
    )


def overlay_shapes(spectra: List[Dict[str, Any]], transpose: bool) -> List[Dict[str, Any]]:
    shapes = []
    for i, s in enumerate(spectra):
        col = s.get("color") or color_for(i)
        if s["kind"] == "pixel":
            r, c = s["row"], s["col"]
            x, y = (r, c) if transpose else (c, r)
            shapes.append(dict(type="circle", xref="x", yref="y", x0=x - 2, x1=x + 2, y0=y - 2, y1=y + 2,
                               line=dict(color=col, width=2), name=f"hsi-{i}", editable=False))
        elif s["kind"] == "roi":
            r0, r1, c0, c1 = s["r0"], s["r1"], s["c0"], s["c1"]
            if transpose:
                x0, x1, y0, y1 = r0, r1, c0, c1
            else:
                x0, x1, y0, y1 = c0, c1, r0, r1
            shapes.append(dict(type="rect", xref="x", yref="y", x0=x0, x1=x1, y0=y0, y1=y1,
                               line=dict(color=col, width=2), fillcolor="rgba(0,0,0,0)", name=f"hsi-{i}",
                               editable=False))
    return shapes


def _normalize(y: np.ndarray, how: str) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    if how == "minmax":
        lo, hi = np.nanmin(y), np.nanmax(y)
        return (y - lo) / (hi - lo) if hi > lo else y * 0
    if how == "l2":
        n = np.sqrt(np.nansum(y ** 2))
        return y / n if n > 0 else y
    if how == "snv":
        sd = np.nanstd(y)
        return (y - np.nanmean(y)) / sd if sd > 0 else y * 0
    return y


def spectra_figure(
    cube: Optional[HSICube],
    spectra: List[Dict[str, Any]],
    band: Optional[int] = None,
    x_mode: str = "auto",
    norm: str = "raw",
    theme: str = "light",
    hide_bad: bool = True,
    show_std: bool = True,
) -> go.Figure:
    if cube is None:
        return empty_figure("", theme)
    if x_mode == "band" or cube.wavelengths is None:
        x = np.arange(1, cube.bands + 1, dtype=float)
        xlabel = "Band number"
    else:
        x = np.asarray(cube.wavelengths, dtype=float)
        xlabel = f"Wavelength ({cube.wavelength_units})" if cube.wavelength_units else "Wavelength"
    order = np.argsort(x, kind="stable")
    xs = x[order]
    bad = cube.bad_bands if (hide_bad and cube.bad_bands is not None) else None
    fig = go.Figure()
    for i, s in enumerate(spectra):
        col = s.get("color") or color_for(i)
        y = np.asarray(s["mean"], dtype=float)
        if y.size != cube.bands:
            continue
        sd = np.asarray(s["std"], dtype=float) if s.get("std") is not None else None
        if norm != "raw":
            if sd is not None and norm in ("minmax", "l2", "snv"):
                scale = np.nanmax(y) - np.nanmin(y) if norm == "minmax" else (np.sqrt(np.nansum(y ** 2)) if norm == "l2" else np.nanstd(y))
                sd = sd / scale if scale else sd
            y = _normalize(y, norm)
        if bad is not None:
            y = y.copy()
            y[bad] = np.nan
            if sd is not None:
                sd = sd.copy()
                sd[bad] = np.nan
        y = y[order]
        if sd is not None and show_std:
            sd = sd[order]
            fig.add_trace(go.Scatter(x=xs, y=y + sd, mode="lines", line=dict(width=0), hoverinfo="skip",
                                     showlegend=False, legendgroup=str(i)))
            fig.add_trace(go.Scatter(x=xs, y=y - sd, mode="lines", line=dict(width=0), fill="tonexty",
                                     fillcolor=_rgba(col, 0.18), hoverinfo="skip", showlegend=False, legendgroup=str(i)))
        fig.add_trace(go.Scatter(x=xs, y=y, mode="lines", name=s["label"], line=dict(color=col, width=1.8),
                                 legendgroup=str(i), connectgaps=False,
                                 hovertemplate=f"{s['label']}<br>%{{x:.5g}}: %{{y:.5g}}<extra></extra>"))
    shapes = []
    if band is not None and 0 <= band < cube.bands:
        xb = x[band]
        shapes.append(dict(type="line", xref="x", yref="paper", x0=xb, x1=xb, y0=0, y1=1,
                           line=dict(color="#888", width=1, dash="dot")))
    if bad is not None and bad.any():
        # shade flagged bands
        for start, stop in _runs(bad[order]):
            shapes.append(dict(type="rect", xref="x", yref="paper", x0=xs[start], x1=xs[stop - 1], y0=0, y1=1,
                               fillcolor="rgba(128,128,128,0.15)", line=dict(width=0), layer="below"))
    ylab = {"raw": "Value" + (f" (÷{cube.scale_factor:g})" if cube.scale_factor else ""), "minmax": "Min-max normalised",
            "l2": "L2-normalised", "snv": "SNV (standard normal variate)"}.get(norm, "Value")
    fig.update_layout(
        template=_template(theme), xaxis_title=xlabel, yaxis_title=ylab, shapes=shapes,
        margin=dict(l=60, r=10, t=10, b=45), legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0),
        hovermode="closest", uirevision="spectra",
    )
    if not spectra:
        fig.add_annotation(text="Click the image for a pixel spectrum, or draw a rectangle (toolbar ▭) for a region mean ± std",
                           showarrow=False, x=0.5, y=0.5, xref="paper", yref="paper", font=dict(size=12, color="#888"))
    return fig


def _runs(mask: np.ndarray):
    out, start = [], None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append((start, i))
            start = None
    if start is not None:
        out.append((start, len(mask)))
    return out


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"
