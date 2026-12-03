"""hsiPreview Dash application.

Pixels never travel through the browser as JSON: cubes live server-side in
``CUBES`` (keyed by a random id) and only decimated display images, spectra
and small metadata are sent to the page.
"""
from __future__ import annotations

import base64
import io
import json
import os
import tempfile
import threading
import traceback
import uuid
from collections import OrderedDict
from typing import Any, Dict, List, Optional

import numpy as np
import dash
from dash import ALL, Input, Output, Patch, State, ctx, dcc, html, no_update

from . import __version__
from . import figures as F
from . import processing as P
from .io import FORMATS, HSIReadError, inspect, load, load_labels, suggest_label_files
from .layout import COMMON_LAYOUTS, describe

MAX_CUBES = int(os.environ.get("HSIPREVIEW_MAX_CUBES", "3"))
UPLOAD_DIR = os.environ.get("HSIPREVIEW_UPLOAD_DIR", os.path.join(tempfile.gettempdir(), "hsipreview_uploads"))
BROWSE_EXTS = (".npy", ".npz", ".mat", ".hdr", ".sli", ".lan", ".gis", ".tif", ".tiff", ".h5", ".hdf5", ".he5", ".hdf",
               ".nc", ".nc4", ".fits", ".fit", ".fts", ".png", ".jpg", ".jpeg", ".bmp", ".pt", ".pth", ".dat", ".raw",
               ".img", ".bsq", ".bil", ".bip", ".bin", ".jp2", ".vrt", ".zarr")


class _Store:
    """Small thread-safe LRU of server-side objects."""

    def __init__(self, size: int):
        self.size = size
        self.data: "OrderedDict[str, Any]" = OrderedDict()
        self.lock = threading.Lock()

    def put(self, obj) -> str:
        key = uuid.uuid4().hex
        with self.lock:
            self.data[key] = obj
            while len(self.data) > self.size:
                self.data.popitem(last=False)
        return key

    def get(self, key):
        if not key:
            return None
        with self.lock:
            obj = self.data.get(key)
            if obj is not None:
                self.data.move_to_end(key)
            return obj


CUBES = _Store(MAX_CUBES)
LABELS = _Store(MAX_CUBES * 2)


# ------------------------------------------------------------------ helpers
def _num(v, default=None):
    try:
        if v is None or v == "":
            return default
        return float(v)
    except (TypeError, ValueError):
        return default


def _int(v, default=None):
    f = _num(v, None)
    return default if f is None else int(f)


def _card(title, children, id=None, open_=True):
    return html.Details(open=open_, className="card", id=id or f"card-{title}", children=[
        html.Summary(title, className="card-title"), html.Div(children, className="card-body")])


def _field(label, comp, hint=None):
    return html.Div(className="field", children=[html.Label(label), comp] + ([html.Div(hint, className="hint")] if hint else []))


def _list_dir(folder: str) -> List[Dict[str, str]]:
    try:
        entries = sorted(os.listdir(folder), key=str.lower)
    except OSError as e:
        return [{"label": f"⚠ {e.strerror}", "value": "", "disabled": True}]
    parent = os.path.dirname(folder.rstrip(os.sep)) or folder
    opts = [{"label": "⬆  ..", "value": parent}]
    dirs, files = [], []
    for e in entries:
        if e.startswith("."):
            continue
        full = os.path.join(folder, e)
        if os.path.isdir(full):
            dirs.append({"label": f"📁  {e}", "value": full})
        elif e.lower().endswith(BROWSE_EXTS) or "." not in e:
            try:
                size = os.path.getsize(full)
            except OSError:
                size = 0
            files.append({"label": f"📄  {e}   ({_human(size)})", "value": full})
    return opts + dirs + files[:2000]


def _human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PB"


def _info_children(cube) -> List:
    s = cube.summary()
    wl = s["wavelength_range"]
    items = [
        ("File", os.path.basename(s["file"]) + (f"  ›  {s['variable']}" if s["variable"] and s["variable"] != os.path.basename(s["file"]) else "")),
        ("Reader", FORMATS.get(s["reader"], s["reader"])),
        ("Stored shape", f"{s['original_shape']}  as  {s['layout']} ({describe(s['layout']) if s['layout'] not in ('PC', 'CP') else 'pixels × bands' if s['layout'] == 'PC' else 'bands × pixels'})"),
        ("Cube", f"{cube.height} rows × {cube.width} cols × {cube.bands} bands · {s['dtype']} · {_human(cube.nbytes)}"),
        ("Layout from", f"{s['layout_source']} — {cube.metadata.get('layout_reason', '')}"),
        ("Wavelengths", "none (band numbers shown)" if wl is None else
         f"{wl[0]:.5g} – {wl[1]:.5g} {wl[2]}  ·  from {cube.metadata.get('wavelength_source', '?')}"),
    ]
    if cube.bad_bands is not None:
        items.append(("Bad bands", f"{int(cube.bad_bands.sum())} flagged"))
    if cube.nodata is not None:
        items.append(("No-data", f"{cube.nodata:g}"))
    if cube.scale_factor:
        items.append(("Scale", f"values divided by {cube.scale_factor:g}"))
    if cube.metadata.get("crs"):
        items.append(("CRS", str(cube.metadata["crs"])[:80]))
    out = [html.Div(className="info-row", children=[html.Span(k, className="info-k"), html.Span(v, className="info-v")]) for k, v in items]
    for n in s["notes"]:
        out.append(html.Div("ℹ " + n, className="info-note"))
    return out


def _spectrum_entry(kind, label, mean, std=None, **kw):
    e = {"kind": kind, "label": label, "mean": [None if not np.isfinite(v) else float(v) for v in np.asarray(mean, float)]}
    if std is not None:
        e["std"] = [None if not np.isfinite(v) else float(v) for v in np.asarray(std, float)]
    e.update(kw)
    return e


def _decode(entries):
    for e in entries or []:
        e = dict(e)
        e["mean"] = np.array([np.nan if v is None else v for v in e["mean"]], float)
        if e.get("std") is not None:
            e["std"] = np.array([np.nan if v is None else v for v in e["std"]], float)
        yield e


# ------------------------------------------------------------------ layout
def build_layout(initial_path: str = "", start_dir: str = "") -> html.Div:
    start_dir = start_dir or (os.path.dirname(os.path.abspath(initial_path)) if initial_path else os.getcwd())
    layout_opts = [{"label": "Auto-detect", "value": "auto"}]
    for nd, lays in COMMON_LAYOUTS.items():
        for lay in lays:
            layout_opts.append({"label": f"{lay}  ({describe(lay)})", "value": lay})
    layout_opts += [{"label": "PC  (2-D table: pixels × bands)", "value": "PC"},
                    {"label": "CP  (2-D table: bands × pixels)", "value": "CP"}]

    open_card = _card("1 · Open data", [
        _field("Path to a file or image folder",
               dcc.Input(id="path", type="text", value=initial_path, debounce=True, placeholder="/data/Indian_pines_corrected.mat",
                         className="text-input", persistence=True, persistence_type="local")),
        dcc.Dropdown(id="browser", options=_list_dir(start_dir), placeholder=f"Browse {start_dir}", className="browser",
                     optionHeight=28, maxHeight=320),
        dcc.Upload(id="upload", multiple=True, className="upload", children=html.Div([
            "or drop / ", html.A("choose files"), html.Div("ENVI: drop the .hdr together with its data file. "
                                                         "For files > ~500 MB, type the path instead.", className="hint")])),
        html.Details(className="advanced", children=[
            html.Summary("Advanced: variable, layout, wavelengths, raw binary"),
            _field("Reader", dcc.Dropdown(id="reader", value="auto", clearable=False,
                                          options=[{"label": "Auto-detect", "value": "auto"}] + [{"label": v, "value": k} for k, v in FORMATS.items()])),
            _field("Variable / dataset", dcc.Dropdown(id="variable", placeholder="(largest cube, chosen automatically)"),
                   "For .mat, .npz, .h5/.nc, FITS and TIFF containers."),
            _field("Dimension order of the stored array", dcc.Dropdown(id="layout", value="auto", clearable=False, options=layout_opts),
                   "H = rows, W = cols, C = bands, N = sample/time index. Free text also works, e.g. NCHW."),
            html.Div(className="row2", children=[
                _field("Sample index (N axis)", dcc.Input(id="extra-index", type="number", min=0, value=0, className="num")),
                _field("2-D table rows × cols", html.Div([dcc.Input(id="table-rows", type="number", min=1, className="num", placeholder="rows"),
                                                         dcc.Input(id="table-cols", type="number", min=1, className="num", placeholder="cols")], className="inline")),
            ]),
            _field("2-D table pixel order", dcc.RadioItems(id="pixel-order", value="auto", inline=True, options=[
                {"label": "auto", "value": "auto"}, {"label": "row-major (Python)", "value": "C"},
                {"label": "column-major (MATLAB)", "value": "F"}])),
            _field("Wavelengths (if the file has none)", html.Div([
                dcc.Input(id="wl-start", type="number", placeholder="first", className="num"),
                dcc.Input(id="wl-end", type="number", placeholder="last", className="num"),
                dcc.Dropdown(id="wl-unit", value="nm", clearable=False, className="unit",
                             options=[{"label": u, "value": u} for u in ("nm", "µm", "cm⁻¹", "")])], className="inline"),
                "Linear spacing from first to last band centre."),
            _field("…or a wavelength file", dcc.Input(id="wl-file", type="text", debounce=True, className="text-input",
                                                      placeholder="wavelengths.txt / .csv / .hdr / .spc")),
            _field("No-data value", dcc.Input(id="nodata", type="number", className="num", placeholder="e.g. -9999")),
            html.Fieldset(className="raw", children=[
                html.Legend("Headerless raw binary"),
                html.Div(className="inline", children=[
                    dcc.Input(id="raw-rows", type="number", placeholder="rows", className="num"),
                    dcc.Input(id="raw-cols", type="number", placeholder="cols", className="num"),
                    dcc.Input(id="raw-bands", type="number", placeholder="bands", className="num")]),
                html.Div(className="inline", children=[
                    dcc.Dropdown(id="raw-dtype", value="uint16", clearable=False, className="unit",
                                 options=[{"label": d, "value": d} for d in ("uint8", "int8", "uint16", "int16", "uint32", "int32", "float32", "float64", "complex64")]),
                    dcc.Dropdown(id="raw-interleave", value="bil", clearable=False, className="unit",
                                 options=[{"label": d.upper(), "value": d} for d in ("bsq", "bil", "bip")]),
                    dcc.Dropdown(id="raw-byteorder", value="<", clearable=False, className="unit",
                                 options=[{"label": "little-endian", "value": "<"}, {"label": "big-endian", "value": ">"}]),
                    dcc.Input(id="raw-offset", type="number", value=0, min=0, className="num", placeholder="offset")]),
                html.Div("Only used when rows, cols and bands are all filled in.", className="hint")]),
        ]),
        html.Div(id="inspect-info", className="hint"),
        html.Button("Load", id="load-btn", className="btn primary wide"),
        dcc.Loading(html.Div(id="load-status"), type="dot"),
    ])

    display_card = _card("2 · Display", [
        dcc.RadioItems(id="mode", value="band", className="mode", inline=True, options=[
            {"label": "Single band", "value": "band"}, {"label": "RGB composite", "value": "rgb"},
            {"label": "Band ratio / index", "value": "nd"}, {"label": "PCA", "value": "pca"}]),
        html.Div(id="band-controls", children=[
            html.Div(className="inline", children=[
                html.Button("◀", id="band-prev", className="btn small"),
                html.Div(dcc.Slider(id="band", min=0, max=1, step=1, value=0, marks=None, updatemode="mouseup",
                                    tooltip={"always_visible": False, "placement": "bottom"}), className="grow"),
                html.Button("▶", id="band-next", className="btn small")]),
            html.Div(id="band-label", className="band-label"),
            html.Div(className="inline", children=[
                dcc.Input(id="goto-wl", type="number", placeholder="λ", className="num wide-num", debounce=True),
                dcc.Input(id="goto-band", type="number", placeholder="band #", className="num wide-num", debounce=True, min=1)]),
        ]),
        html.Div(id="rgb-controls", style={"display": "none"}, children=[
            _field("Preset", dcc.Dropdown(id="rgb-preset", value="true", clearable=False, options=[
                {"label": "True colour (≈640/550/460 nm)", "value": "true"},
                {"label": "Colour infrared (≈860/650/550 nm)", "value": "cir"},
                {"label": "SWIR (≈2200/1600/860 nm)", "value": "swir"},
                {"label": "File default bands", "value": "header"},
                {"label": "Spread across range", "value": "spread"}])),
            html.Div(className="inline", children=[
                html.Span("R", className="chan r"), dcc.Input(id="rgb-r", type="number", min=1, className="num"),
                html.Span("G", className="chan g"), dcc.Input(id="rgb-g", type="number", min=1, className="num"),
                html.Span("B", className="chan b"), dcc.Input(id="rgb-b", type="number", min=1, className="num")]),
            html.Div(id="rgb-why", className="hint"),
        ]),
        html.Div(id="nd-controls", style={"display": "none"}, children=[
            _field("Preset", dcc.Dropdown(id="nd-preset", placeholder="custom", options=[{"label": k, "value": k} for k in P.INDEX_PRESETS])),
            html.Div(className="inline", children=[
                html.Span("(A − B) / (A + B):  A"), dcc.Input(id="nd-a", type="number", min=1, className="num"),
                html.Span("B"), dcc.Input(id="nd-b", type="number", min=1, className="num")]),
            html.Div(id="nd-why", className="hint"),
        ]),
        _field("Contrast stretch (percentiles)", dcc.RangeSlider(id="pct", min=0, max=100, step=0.5, value=[2, 98],
                                                                marks={0: "0", 2: "", 50: "50", 98: "", 100: "100"},
                                                                tooltip={"placement": "bottom"})),
        _field("Gamma", dcc.Slider(id="gamma", min=0.3, max=3, step=0.1, value=1.0, marks={0.5: "0.5", 1: "1", 2: "2", 3: "3"})),
        html.Div(className="row2", children=[
            _field("Colour map", dcc.Dropdown(id="cmap", value="auto", clearable=False,
                                              options=[{"label": "auto", "value": "auto"}] + [{"label": c, "value": c} for c in F.COLORMAPS])),
            _field("Display size", dcc.Dropdown(id="max-size", value=800, clearable=False, options=[
                {"label": f"{n} px", "value": n} for n in (400, 600, 800, 1200, 2000)] + [{"label": "full resolution", "value": 0}])),
        ]),
        html.Div(className="inline", children=[
            html.Button("⇅ Flip V", id="flip-v", className="btn small"),
            html.Button("⇆ Flip H", id="flip-h", className="btn small"),
            html.Button("↻ Rotate 90°", id="rot", className="btn small"),
            html.Button("Reset", id="orient-reset", className="btn small ghost")]),
    ], id="display-card")

    labels_card = _card("3 · Labels / mask (optional)", [
        dcc.Dropdown(id="label-suggest", placeholder="Suggested ground-truth files", className="browser"),
        _field("Label map path", dcc.Input(id="label-path", type="text", debounce=True, className="text-input",
                                           placeholder="Indian_pines_gt.mat, mask.png, labels.tif …")),
        html.Div(className="inline", children=[html.Button("Load labels", id="label-btn", className="btn small"),
                                               html.Button("Class mean spectra", id="class-means", className="btn small")]),
        _field("Overlay opacity", dcc.Slider(id="label-opacity", min=0, max=1, step=0.05, value=0.45, marks={0: "0", 0.5: "0.5", 1: "1"})),
        html.Div(id="label-status", className="hint"),
    ], open_=False)

    sidebar = html.Div(className="sidebar", children=[open_card, display_card, labels_card])

    main = html.Div(className="main", children=[
        html.Div(id="info", className="info", children=html.Div(
            "Open a hyperspectral file to begin — .mat, .npy/.npz, ENVI .hdr, GeoTIFF/TIFF, HDF5/NetCDF, FITS, "
            "ERDAS .lan, image folders and more.", className="hint")),
        dcc.Loading(type="circle", children=dcc.Graph(
            id="image", className="image-graph", figure=F.empty_figure(),
            config={"scrollZoom": True, "displaylogo": False, "modeBarButtonsToAdd": ["drawrect", "eraseshape"],
                    "modeBarButtonsToRemove": ["sendDataToCloud", "lasso2d", "select2d"], "showSendToCloud": False,
                    "showEditInChartStudio": False, "showLink": False,
                    "toImageButtonOptions": {"format": "png", "filename": "hsipreview", "scale": 2}})),
        html.Div(className="spectra-bar", children=[
            html.Div(className="inline", children=[
                dcc.RadioItems(id="norm", value="raw", inline=True, options=[
                    {"label": "raw", "value": "raw"}, {"label": "min-max", "value": "minmax"},
                    {"label": "L2", "value": "l2"}, {"label": "SNV", "value": "snv"}]),
                dcc.RadioItems(id="x-mode", value="auto", inline=True, options=[
                    {"label": "wavelength", "value": "auto"}, {"label": "band #", "value": "band"}]),
                dcc.Checklist(id="spec-opts", value=["std", "bad"], inline=True, options=[
                    {"label": "± std", "value": "std"}, {"label": "hide bad bands", "value": "bad"}]),
            ]),
            html.Div(className="inline", children=[
                html.Button("Scene mean", id="scene-mean", className="btn small"),
                html.Button("Undo", id="undo", className="btn small"),
                html.Button("Clear", id="clear", className="btn small"),
                html.Button("Export CSV", id="export", className="btn small primary"),
            ]),
        ]),
        dcc.Graph(id="spectra", className="spectra-graph", figure=F.empty_figure(),
                  config={"displaylogo": False, "showLink": False, "modeBarButtonsToRemove": ["sendDataToCloud", "lasso2d", "select2d"],
                          "toImageButtonOptions": {"format": "png", "filename": "spectra", "scale": 2}}),
        html.Div(id="click-info", className="hint"),
    ])

    return html.Div(id="root", className="theme-light", children=[
        html.Header(className="topbar", children=[
            html.Div([html.Span("hsiPreview", className="brand"), html.Span(f"v{__version__}", className="ver"),
                      html.Span("hyperspectral cube viewer", className="tagline")]),
            html.Button("◐ Theme", id="theme-btn", className="btn small ghost"),
        ]),
        html.Div(className="body", children=[sidebar, main]),
        dcc.Store(id="cube-id"), dcc.Store(id="labels-id"), dcc.Store(id="spectra-store", data=[]),
        dcc.Store(id="orientation", data={"transpose": False, "flip_x": False, "flip_y": False}),
        dcc.Store(id="theme", data="light", storage_type="local"),
        dcc.Store(id="autoload", data=initial_path or None),
        dcc.Download(id="download"),
    ])


# --------------------------------------------------------------- callbacks
def register_callbacks(app: dash.Dash):

    @app.callback(Output("path", "value"), Output("browser", "options"), Output("browser", "value"),
                  Output("browser", "placeholder"),
                  Input("browser", "value"), Input("path", "value"), Input("upload", "contents"),
                  State("upload", "filename"), prevent_initial_call=True)
    def browse(choice, path, contents, filenames):
        trig = ctx.triggered_id
        if trig == "upload" and contents:
            folder = os.path.join(UPLOAD_DIR, uuid.uuid4().hex[:12])
            os.makedirs(folder, exist_ok=True)
            saved = []
            for c, name in zip(contents, filenames):
                name = os.path.basename(name)
                _, b64 = c.split(",", 1)
                with open(os.path.join(folder, name), "wb") as fh:
                    fh.write(base64.b64decode(b64))
                saved.append(os.path.join(folder, name))
            hdrs = [s for s in saved if s.lower().endswith(".hdr")]
            target = hdrs[0] if hdrs else (folder if len(saved) > 1 and all(s.lower().endswith(F_IMG) for s in saved) else saved[0])
            return target, _list_dir(folder), None, f"Uploaded to {folder}"
        if trig == "browser":
            if not choice:
                return no_update, no_update, None, no_update
            folder = choice if os.path.isdir(choice) else os.path.dirname(choice)
            return choice, _list_dir(folder), None, f"Browse {folder}"
        p = os.path.expanduser(path or "")
        folder = p if os.path.isdir(p) else os.path.dirname(p)
        if folder and os.path.isdir(folder):
            return no_update, _list_dir(folder), None, f"Browse {folder}"
        return no_update, no_update, None, no_update

    @app.callback(Output("variable", "options"), Output("variable", "value"), Output("inspect-info", "children"),
                  Output("label-suggest", "options"),
                  Input("path", "value"), State("reader", "value"), prevent_initial_call=False)
    def on_path(path, reader):
        if not path:
            return [], None, "", []
        p = os.path.expanduser(path)
        if not os.path.exists(p):
            return [], None, html.Span(f"Not found: {p}", className="err"), []
        sugg = [{"label": os.path.basename(s), "value": s} for s in suggest_label_files(p)]
        if os.path.isdir(p):
            return [], None, "Folder: will be read as a stack of single-band images (one file per band).", sugg
        try:
            info = inspect(p, None if reader == "auto" else reader)
        except Exception as e:
            msg = ("Format not recognised automatically. If this is a headerless binary cube, enter its geometry under "
                   "Advanced › Headerless raw binary, then Load." if "not recognised" in str(e) or "not recognized" in str(e)
                   else f"Could not inspect: {e}")
            return [], None, html.Span(msg, className="warn"), sugg
        opts = [{"label": f"{v['name']}  {tuple(v['shape'])}  {v['dtype']}", "value": v["name"]} for v in info["variables"]]
        msg = f"Detected: {FORMATS.get(info['reader'], info['reader'])} · array {tuple(info['shape'])}"
        if len(opts) > 1:
            msg += f" · {len(opts)} arrays (picked '{info['variable']}')"
        return opts, (info["variable"] if len(opts) > 1 else None), msg, sugg

    @app.callback(
        Output("cube-id", "data"), Output("load-status", "children"), Output("info", "children"),
        Output("band", "max"), Output("band", "value"), Output("spectra-store", "data"),
        Output("rgb-preset", "value"), Output("layout", "value"),
        Input("load-btn", "n_clicks"), Input("autoload", "data"),
        State("path", "value"), State("reader", "value"), State("variable", "value"), State("layout", "value"),
        State("extra-index", "value"), State("table-rows", "value"), State("table-cols", "value"),
        State("pixel-order", "value"), State("wl-start", "value"), State("wl-end", "value"), State("wl-unit", "value"),
        State("wl-file", "value"), State("nodata", "value"), State("raw-rows", "value"), State("raw-cols", "value"),
        State("raw-bands", "value"), State("raw-dtype", "value"), State("raw-interleave", "value"),
        State("raw-byteorder", "value"), State("raw-offset", "value"),
    )
    def do_load(n, autoload, path, reader, variable, layout, extra, trows, tcols, porder, wl0, wl1, wlu, wlfile,
                nodata, rr, rc, rb, rdt, ril, rbo, roff):
        if ctx.triggered_id is None and not autoload:
            raise dash.exceptions.PreventUpdate
        if not path:
            return no_update, html.Div("Enter a path, browse, or drop a file first.", className="err"), *[no_update] * 6
        raw = None
        if rr and rc and rb:
            raw = dict(rows=rr, cols=rc, bands=rb, dtype=rdt, interleave=ril, byteorder=rbo, offset=roff or 0)
        kwargs = dict(
            variable=variable or None, layout=None if layout in (None, "auto") else layout,
            extra_index=[_int(extra, 0)], reader=None if reader in (None, "auto") else reader,
            spatial_shape=(int(trows), int(tcols)) if trows and tcols else None,
            pixel_order=None if porder == "auto" else porder,
            wavelength_range=(wl0, wl1) if wl0 is not None and wl1 is not None else None,
            wavelength_units=wlu if (wl0 is not None and wl1 is not None) else None,
            wavelength_file=wlfile or None, raw=raw, nodata=_num(nodata),
        )
        try:
            cube = load(os.path.expanduser(path), **kwargs)
        except HSIReadError as e:
            return no_update, html.Div(f"Could not load: {e}", className="err"), *[no_update] * 6
        except Exception as e:  # unexpected - show the trace to help bug reports
            tb = traceback.format_exc(limit=4)
            return no_update, html.Div([html.Div(f"Unexpected error: {type(e).__name__}: {e}", className="err"),
                                        html.Pre(tb, className="trace")]), *[no_update] * 6
        cid = CUBES.put(cube)
        status = html.Div(f"Loaded {cube.height}×{cube.width}×{cube.bands}", className="ok")
        preset = "true" if cube.wavelengths is not None else ("header" if cube.default_rgb else "spread")
        lay_value = cube.layout if cube.layout in [o for v in COMMON_LAYOUTS.values() for o in v] + ["PC", "CP"] else "auto"
        return (cid, status, _info_children(cube), max(cube.bands - 1, 0), cube.bands // 2, [], preset,
                "auto" if cube.layout_source != "user" else lay_value)

    @app.callback(Output("band-controls", "style"), Output("rgb-controls", "style"), Output("nd-controls", "style"),
                  Input("mode", "value"))
    def mode_controls(mode):
        show, hide = {}, {"display": "none"}
        return (show if mode == "band" else hide, show if mode == "rgb" else hide, show if mode == "nd" else hide)

    @app.callback(Output("rgb-r", "value"), Output("rgb-g", "value"), Output("rgb-b", "value"), Output("rgb-why", "children"),
                  Input("rgb-preset", "value"), Input("cube-id", "data"))
    def rgb_preset(preset, cid):
        cube = CUBES.get(cid)
        if cube is None:
            return no_update, no_update, no_update, ""
        (r, g, b), why = P.default_rgb_bands(cube, preset or "true")
        return r + 1, g + 1, b + 1, why

    @app.callback(Output("nd-a", "value"), Output("nd-b", "value"), Output("nd-why", "children"),
                  Input("nd-preset", "value"), Input("cube-id", "data"))
    def nd_preset(preset, cid):
        cube = CUBES.get(cid)
        if cube is None:
            return no_update, no_update, ""
        if preset and cube.wavelengths_nm is not None:
            a_nm, b_nm = P.INDEX_PRESETS[preset]
            a, b = cube.nearest_band(a_nm), cube.nearest_band(b_nm)
            wl = cube.wavelengths_nm
            off = max(abs(wl[a] - a_nm), abs(wl[b] - b_nm))
            why = f"A = band {a + 1} ({wl[a]:.0f} nm), B = band {b + 1} ({wl[b]:.0f} nm)"
            if off > 50:
                why += " — ⚠ sensor does not cover this index well"
            return a + 1, b + 1, why
        if preset:
            return no_update, no_update, "This preset needs wavelengths; set them under Advanced."
        C = cube.bands
        return int(0.75 * C), int(0.5 * C), "Pick any two bands."

    @app.callback(Output("band", "value", allow_duplicate=True), Output("goto-wl", "value"), Output("goto-band", "value"),
                  Input("band-prev", "n_clicks"), Input("band-next", "n_clicks"), Input("goto-wl", "value"),
                  Input("goto-band", "value"), Input("spectra", "clickData"),
                  State("band", "value"), State("cube-id", "data"), State("x-mode", "value"), prevent_initial_call=True)
    def move_band(_p, _n, wl, bnum, sclick, band, cid, xmode):
        cube = CUBES.get(cid)
        if cube is None:
            raise dash.exceptions.PreventUpdate
        trig = ctx.triggered_id
        band = band or 0
        if trig == "band-prev":
            return max(band - 1, 0), no_update, no_update
        if trig == "band-next":
            return min(band + 1, cube.bands - 1), no_update, no_update
        if trig == "goto-wl" and wl is not None:
            if cube.wavelengths is None:
                return no_update, None, no_update
            return int(np.nanargmin(np.abs(cube.wavelengths - float(wl)))), None, no_update
        if trig == "goto-band" and bnum is not None:
            return int(min(max(int(bnum) - 1, 0), cube.bands - 1)), no_update, None
        if trig == "spectra" and sclick:
            x = sclick["points"][0]["x"]
            if xmode == "band" or cube.wavelengths is None:
                return int(min(max(round(x) - 1, 0), cube.bands - 1)), no_update, no_update
            return int(np.nanargmin(np.abs(cube.wavelengths - float(x)))), no_update, no_update
        raise dash.exceptions.PreventUpdate

    @app.callback(Output("band-label", "children"), Input("band", "value"), Input("cube-id", "data"))
    def band_label(band, cid):
        cube = CUBES.get(cid)
        if cube is None:
            return ""
        return cube.band_label(band or 0)

    @app.callback(Output("orientation", "data"),
                  Input("flip-v", "n_clicks"), Input("flip-h", "n_clicks"), Input("rot", "n_clicks"),
                  Input("orient-reset", "n_clicks"), State("orientation", "data"), prevent_initial_call=True)
    def orientation(_v, _h, _r, _reset, o):
        o = dict(o or {})
        t = ctx.triggered_id
        if t == "flip-v":
            o["flip_y"] = not o.get("flip_y")
        elif t == "flip-h":
            o["flip_x"] = not o.get("flip_x")
        elif t == "rot":  # clockwise: transpose, swap flags, then mirror horizontally
            o = {"transpose": not o.get("transpose"), "flip_x": not o.get("flip_y"), "flip_y": o.get("flip_x", False)}
        else:
            o = {"transpose": False, "flip_x": False, "flip_y": False}
        return o

    @app.callback(Output("theme", "data"), Input("theme-btn", "n_clicks"), State("theme", "data"), prevent_initial_call=True)
    def toggle_theme(_n, theme):
        return "dark" if theme != "dark" else "light"

    @app.callback(Output("root", "className"), Input("theme", "data"))
    def apply_theme(theme):
        return f"theme-{theme or 'light'}"

    @app.callback(
        Output("image", "figure"),
        Input("cube-id", "data"), Input("mode", "value"), Input("band", "value"),
        Input("rgb-r", "value"), Input("rgb-g", "value"), Input("rgb-b", "value"),
        Input("nd-a", "value"), Input("nd-b", "value"), Input("cmap", "value"), Input("pct", "value"),
        Input("gamma", "value"), Input("max-size", "value"), Input("orientation", "data"), Input("theme", "data"),
        Input("labels-id", "data"), Input("label-opacity", "value"),
        State("spectra-store", "data"),
    )
    def render_image(cid, mode, band, r, g, b, nda, ndb, cmap, pct, gamma, max_size, orient, theme, lid, lop, spectra):
        cube = CUBES.get(cid)
        if cube is None:
            return F.empty_figure("No data loaded", theme)
        C = cube.bands

        def clamp(v, d):
            v = _int(v, d)
            return int(min(max(v, 0), C - 1))

        lab = LABELS.get(lid) if lid else None
        try:
            return F.image_figure(
                cube, mode=mode, band=clamp(band, C // 2), rgb=(clamp((r or 1) - 1, 0), clamp((g or 1) - 1, 0), clamp((b or 1) - 1, 0)),
                nd_bands=(clamp((nda or 1) - 1, 0), clamp((ndb or 1) - 1, 0)), colormap=cmap, percentiles=pct or (2, 98),
                gamma=gamma or 1.0, max_size=max_size, orientation=orient,
                labels=lab["array"] if lab else None, label_opacity=lop or 0, theme=theme,
                spectra=spectra, revision=f"{cid}-{json.dumps(orient, sort_keys=True)}",
            )
        except Exception as e:
            return F.empty_figure(f"Render error: {type(e).__name__}: {e}", theme)

    @app.callback(
        Output("spectra-store", "data", allow_duplicate=True), Output("click-info", "children"),
        Input("image", "clickData"), Input("image", "relayoutData"), Input("undo", "n_clicks"), Input("clear", "n_clicks"),
        Input("scene-mean", "n_clicks"), Input("class-means", "n_clicks"),
        State("spectra-store", "data"), State("cube-id", "data"), State("orientation", "data"), State("labels-id", "data"),
        State("max-size", "value"), prevent_initial_call=True,
    )
    def collect_spectra(click, relayout, _u, _c, _sm, _cm, store, cid, orient, lid, max_size):
        cube = CUBES.get(cid)
        if cube is None:
            raise dash.exceptions.PreventUpdate
        store = list(store or [])
        T = bool((orient or {}).get("transpose"))
        trig = ctx.triggered_id
        msg = no_update
        if trig == "clear":
            return [], ""
        if trig == "undo":
            return store[:-1], ""
        if trig == "image" and ctx.triggered[0]["prop_id"].endswith("clickData") and click:
            pt = click["points"][0]
            x, y = pt["x"], pt["y"]
            row, col = (int(round(x)), int(round(y))) if T else (int(round(y)), int(round(x)))
            row, col = min(max(row, 0), cube.height - 1), min(max(col, 0), cube.width - 1)
            spec = cube.spectrum(row, col)
            store.append(_spectrum_entry("pixel", f"px ({row}, {col})", spec, row=row, col=col))
            finite = spec[np.isfinite(spec)]
            msg = f"Pixel row {row}, col {col}: min {finite.min():.4g}, max {finite.max():.4g}" if finite.size else f"Pixel ({row}, {col}) has no valid data"
        elif trig == "image" and relayout and "shapes" in relayout:
            new = [s for s in relayout["shapes"] if not str(s.get("name", "")).startswith("hsi-") and s.get("type") == "rect"]
            if not new:
                raise dash.exceptions.PreventUpdate
            s = new[-1]
            x0, x1 = sorted((s["x0"], s["x1"]))
            y0, y1 = sorted((s["y0"], s["y1"]))
            (r0, r1, c0, c1) = (x0, x1, y0, y1) if T else (y0, y1, x0, x1)
            r0, c0 = int(np.floor(max(r0, 0))), int(np.floor(max(c0, 0)))
            r1, c1 = int(np.ceil(min(r1, cube.height))), int(np.ceil(min(c1, cube.width)))
            if r1 <= r0 or c1 <= c0:
                raise dash.exceptions.PreventUpdate
            st = P.region_stats(cube.region(r0, r1, c0, c1))
            n_roi = sum(1 for e in store if e["kind"] == "roi") + 1
            store.append(_spectrum_entry("roi", f"ROI {n_roi} rows {r0}-{r1}, cols {c0}-{c1} (n={int(st['n'])})",
                                         st["mean"], st["std"], r0=r0, r1=r1, c0=c0, c1=c1))
            msg = f"Region rows {r0}–{r1}, cols {c0}–{c1}: {int(st['n'])} pixels averaged"
        elif trig == "scene-mean":
            step = P.display_step(cube.height, cube.width, 400)
            st = P.region_stats(cube.decimated(step).reshape(-1, cube.bands))
            store.append(_spectrum_entry("scene", f"scene mean (1:{step} sample)", st["mean"], st["std"]))
        elif trig == "class-means":
            lab = LABELS.get(lid)
            if not lab:
                return no_update, "Load a label map first (section 3)."
            step = P.display_step(cube.height, cube.width, 600)
            stats = P.class_mean_spectra(cube, lab["array"], step)
            colors = P.label_colors(int(lab["array"].max()))
            for v, st in stats.items():
                store.append(_spectrum_entry("class", f"class {v} (n={int(st['n'])})", st["mean"], st["std"],
                                             color=colors[v - 1] if v - 1 < len(colors) else None))
            msg = f"Added {len(stats)} class mean spectra"
        else:
            raise dash.exceptions.PreventUpdate
        return store, msg

    @app.callback(Output("image", "figure", allow_duplicate=True), Input("spectra-store", "data"),
                  State("orientation", "data"), prevent_initial_call=True)
    def update_overlays(store, orient):
        patch = Patch()
        patch["layout"]["shapes"] = F.overlay_shapes(store or [], bool((orient or {}).get("transpose")))
        return patch

    @app.callback(Output("spectra", "figure"),
                  Input("spectra-store", "data"), Input("cube-id", "data"), Input("band", "value"), Input("mode", "value"),
                  Input("x-mode", "value"), Input("norm", "value"), Input("spec-opts", "value"), Input("theme", "data"))
    def render_spectra(store, cid, band, mode, xmode, norm, opts, theme):
        cube = CUBES.get(cid)
        if cube is None:
            return F.empty_figure("", theme)
        opts = opts or []
        return F.spectra_figure(cube, list(_decode(store)), band=band if mode == "band" else None, x_mode=xmode,
                                norm=norm, theme=theme, hide_bad="bad" in opts, show_std="std" in opts)

    @app.callback(Output("download", "data"), Input("export", "n_clicks"), State("spectra-store", "data"),
                  State("cube-id", "data"), prevent_initial_call=True)
    def export(_n, store, cid):
        cube = CUBES.get(cid)
        if cube is None or not store:
            raise dash.exceptions.PreventUpdate
        import pandas as pd

        cols = {"band": np.arange(1, cube.bands + 1)}
        if cube.wavelengths is not None:
            cols[f"wavelength_{cube.wavelength_units or 'unit'}"] = cube.wavelengths
        if cube.fwhm is not None:
            cols["fwhm"] = cube.fwhm
        if cube.bad_bands is not None:
            cols["bad_band"] = cube.bad_bands.astype(int)
        for e in _decode(store):
            cols[e["label"]] = e["mean"]
            if e.get("std") is not None:
                cols[e["label"] + " std"] = e["std"]
        df = pd.DataFrame(cols)
        base = os.path.splitext(os.path.basename(cube.path))[0] or "spectra"
        return dcc.send_data_frame(df.to_csv, f"{base}_spectra.csv", index=False)

    @app.callback(Output("label-path", "value"), Input("label-suggest", "value"), prevent_initial_call=True)
    def pick_label(v):
        return v or no_update

    @app.callback(Output("labels-id", "data"), Output("label-status", "children"),
                  Input("label-btn", "n_clicks"), State("label-path", "value"), State("cube-id", "data"),
                  prevent_initial_call=True)
    def do_labels(_n, path, cid):
        cube = CUBES.get(cid)
        if cube is None:
            return no_update, html.Span("Load an image first.", className="err")
        if not path:
            return None, "Label overlay cleared."
        try:
            arr, desc = load_labels(os.path.expanduser(path), (cube.height, cube.width))
        except Exception as e:
            return no_update, html.Span(f"Could not load labels: {e}", className="err")
        arr = np.asarray(arr)
        if arr.dtype.kind == "f":
            arr = np.nan_to_num(arr).astype(np.int64)
        vals = np.unique(arr)
        lid = LABELS.put({"array": arr.astype(np.int64), "desc": desc})
        return lid, f"{desc}: {len(vals[vals > 0])} classes (0 = background/unlabelled)"


F_IMG = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def create_app(initial_path: str = "", start_dir: str = "") -> dash.Dash:
    here = os.path.dirname(__file__)
    app = dash.Dash(__name__, title="hsiPreview", assets_folder=os.path.join(here, "assets"),
                    suppress_callback_exceptions=True)
    app.layout = lambda: build_layout(initial_path, start_dir)
    register_callbacks(app)
    return app
