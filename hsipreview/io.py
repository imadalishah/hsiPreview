"""Universal hyperspectral readers.

``load(path)`` opens almost any hyperspectral / multispectral / spectral-cube
file and returns an :class:`~hsipreview.cube.HSICube` with lazy (H, W, C)
access, wavelengths, no-data, bad-band and scale metadata where the format
provides them.

Supported (see ``FORMATS``): NumPy ``.npy``/``.npz``; MATLAB ``.mat`` v4-v7 and
v7.3 (HDF5); ENVI (``.hdr`` + ``.raw/.img/.dat/.bsq/.bil/.bip/...``, all
interleaves, both byte orders, spectral libraries ``.sli``, gzip-compressed);
ERDAS ``.lan``/``.gis``; (Geo)TIFF, multi-page TIFF, OME-TIFF, ImageJ stacks;
HDF5 / HDF-EOS5 / NetCDF-4 (EMIT, PRISMA, NEON AOP, ...); NetCDF-3; FITS
spectral cubes; folders of single-band images (CAVE-style PNG stacks); single
PNG/JPEG/BMP images; TIVITA ``.dat`` medical cubes; PyTorch ``.pt``; headerless
raw binary (with user-supplied geometry); and anything else GDAL can open
(when rasterio is installed).
"""
from __future__ import annotations

import glob
import gzip
import os
import re
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .cube import AxisView, HSICube
from .layout import guess_layout, layout_to_axes, validate_layout
from .wavelengths import (
    FWHM_KEY,
    WAVELENGTH_KEY,
    find_sidecar,
    infer_unit,
    linear_wavelengths,
    normalize_unit,
    numbers_from_labels,
    parse_number_list,
    read_wavelength_file,
)

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".jp2", ".pgm", ".ppm", ".webp")
ENVI_DATA_EXTS = ("", ".raw", ".img", ".dat", ".bsq", ".bil", ".bip", ".sli", ".hyspex", ".cub", ".bin", ".rfl", ".data")

FORMATS = {
    "npy": "NumPy array (.npy)",
    "npz": "NumPy archive (.npz)",
    "mat": "MATLAB v4-v7 (.mat)",
    "mat73": "MATLAB v7.3 / HDF5 (.mat)",
    "envi": "ENVI (.hdr + binary)",
    "spectral": "ERDAS LAN/GIS, AVIRIS (via Spectral Python)",
    "tiff": "TIFF / multi-page / OME-TIFF (tifffile)",
    "geotiff": "GeoTIFF and other GDAL rasters (rasterio)",
    "hdf5": "HDF5 / HDF-EOS5 / NetCDF-4 (.h5 .he5 .nc ...)",
    "netcdf3": "NetCDF-3 classic (.nc)",
    "fits": "FITS spectral cube (.fits)",
    "image": "Single image (.png .jpg .bmp)",
    "imagestack": "Folder of single-band images",
    "tivita": "TIVITA medical HSI (.dat)",
    "torch": "PyTorch tensor (.pt .pth)",
    "raw": "Headerless raw binary (manual geometry)",
}

LABEL_HINT = re.compile(r"(^|[^a-z])(gt|ground_?truth|labels?|mask|classes|class_?map|annotations?|tr|te|train|test)($|[^a-z])", re.I)
ROWS_KEY = re.compile(r"^(n_?rows?|nrow|rows|lines|n_?lines|height|nr|h)$", re.I)
COLS_KEY = re.compile(r"^(n_?cols?|ncol|cols|samples|n_?samples|width|nc|w)$", re.I)
DIM_NAME_C = re.compile(r"(band|wave|wl|lambda|chan|spectr|freq|energy|velo|wavenumber)", re.I)
DIM_NAME_H = re.compile(r"(^y$|lat|line|row|down_?track|along_?track|height|^nrows?$|^ydim)", re.I)
DIM_NAME_W = re.compile(r"(^x$|lon|sample|col|cross_?track|width|^ncols?$|^xdim)", re.I)
NODATA_ATTRS = ("_FillValue", "missing_value", "Data_Ignore_Value", "data ignore value", "data_ignore_value",
                "nodata", "NoData", "no_data_value", "NoDataValue", "fill_value", "FillValue")
SCALE_ATTRS = ("Scale_Factor", "scale_factor", "reflectance scale factor", "reflectance_scale_factor", "ScaleFactor")


class HSIReadError(Exception):
    pass


@dataclass
class Opened:
    """What a format reader hands to the common finaliser."""

    source: Any
    reader: str
    variable: Optional[str] = None
    layout_hint: Optional[str] = None
    layout_reason: str = ""
    reversed_axes: bool = False  # MATLAB v7.3: h5py sees dims reversed
    flips: Tuple[str, ...] = ()
    wavelengths: Optional[np.ndarray] = None
    wavelength_units: str = ""
    fwhm: Optional[np.ndarray] = None
    band_names: Optional[List[str]] = None
    bad_bands: Optional[np.ndarray] = None
    nodata: Optional[float] = None
    scale_factor: Optional[float] = None
    default_rgb: Optional[Tuple[int, int, int]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    keepalive: List[Any] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    spatial_shape: Optional[Tuple[int, int]] = None  # for 2-D pixel tables
    pixel_order: str = "C"
    variables: List[Dict[str, Any]] = field(default_factory=list)
    siblings: Dict[str, Any] = field(default_factory=dict)  # small 1-D arrays from the same container


# ============================================================== utilities
def _is_numeric(dtype) -> bool:
    try:
        dt = np.dtype(dtype)
    except TypeError:
        return False
    return dt.kind in "biufc"


def _sniff(path: str, n: int = 1024) -> bytes:
    try:
        with open(path, "rb") as fh:
            return fh.read(n)
    except (IsADirectoryError, PermissionError):
        return b""


def _is_hdf5(path: str) -> bool:
    head = _sniff(path, 2048)
    sig = b"\x89HDF\r\n\x1a\n"
    return any(head[o:o + 8] == sig for o in (0, 512, 1024))


def _scalar(v) -> Optional[float]:
    try:
        a = np.asarray(v).ravel()
        if a.size == 1 and _is_numeric(a.dtype):
            return float(a[0])
    except Exception:
        pass
    return None


def _clean_scale(attr_name: str, value: Optional[float]) -> Optional[float]:
    """Return a *divide-by* factor."""
    if value is None or not np.isfinite(value) or value in (0.0, 1.0):
        return None
    return 1.0 / value if value < 1 else value


def _pick_variable(variables: List[Dict[str, Any]], requested: Optional[str]) -> Dict[str, Any]:
    if not variables:
        raise HSIReadError("No numeric array with 2 or more dimensions was found in this file")
    if requested is not None:
        for v in variables:
            if v["name"] == requested:
                return v
        raise HSIReadError(f"Variable '{requested}' not found. Available: {[v['name'] for v in variables]}")

    def score(v):
        nd = len(v["shape"])
        size = int(np.prod(v["shape"]))
        is_label = bool(LABEL_HINT.search(v["name"].split("/")[-1]))
        return (nd >= 3, not is_label, size)

    return max(variables, key=score)


def _match_wavelength_arrays(arrays: Dict[str, np.ndarray], n_options: Sequence[int], var_name: str = ""):
    """Among small 1-D arrays, find wavelength / fwhm / bad-band vectors."""
    wl = fw = bbl = None
    wl_name = ""
    best = -1
    var_tokens = set(re.split(r"[^a-z0-9]+", var_name.lower())) - {""}
    for name, arr in arrays.items():
        a = np.asarray(arr)
        if not _is_numeric(a.dtype):
            continue
        a = a.ravel().astype(float)
        if a.size < 2 or a.size not in n_options:
            continue
        leaf = name.split("/")[-1]
        tokens = set(re.split(r"[^a-z0-9]+", name.lower())) - {""}
        affinity = len(tokens & var_tokens)
        if re.search(r"(bbl|bad_?bands?|good_?(wavelengths|bands)|band_?mask)", leaf, re.I):
            vals = set(np.unique(a).tolist())
            if vals <= {0.0, 1.0}:
                bbl = a == 0  # ENVI bbl / EMIT good_wavelengths: 1 = good
        elif FWHM_KEY.search(leaf):
            fw = a
        elif WAVELENGTH_KEY.search(leaf) and np.all(np.isfinite(a)) and not np.all(a == a[0]):
            sc = 10 + affinity
            if sc > best:
                wl, wl_name, best = a, name, sc
    return wl, fw, bbl, wl_name


def _small_1d(container_items) -> Dict[str, np.ndarray]:
    out = {}
    for name, arr in container_items:
        try:
            shape = tuple(arr.shape)
        except Exception:
            continue
        if len(shape) == 0:
            continue
        squeezed = [s for s in shape if s != 1]
        if len(squeezed) <= 1 and int(np.prod(shape)) <= 100_000 and _is_numeric(getattr(arr, "dtype", None)):
            out[name] = np.asarray(arr[()]).ravel() if hasattr(arr, "__getitem__") else np.asarray(arr).ravel()
    return out


def _find_spatial_dims(scalars: Dict[str, float]) -> Optional[Tuple[int, int]]:
    rows = cols = None
    for k, v in scalars.items():
        leaf = k.split("/")[-1]
        if v is None or v <= 0 or v != int(v):
            continue
        if ROWS_KEY.match(leaf):
            rows = int(v)
        elif COLS_KEY.match(leaf):
            cols = int(v)
    if rows and cols:
        return rows, cols
    return None


def _dims_to_layout(dim_names: Sequence[str]) -> Optional[str]:
    lay = []
    for n in dim_names:
        n = (n or "").split("/")[-1]
        if DIM_NAME_C.search(n):
            lay.append("C")
        elif DIM_NAME_H.search(n):
            lay.append("H")
        elif DIM_NAME_W.search(n):
            lay.append("W")
        else:
            lay.append("N")
    s = "".join(lay)
    if s.count("H") == 1 and s.count("W") == 1 and s.count("C") <= 1:
        return s
    return None


# ================================================================ readers
def _read_npy(path, variable=None, **_):
    pickled = HSIReadError("This .npy contains Python objects (pickled data). For safety, only plain numeric "
                           "arrays are loaded; re-save it with np.save(path, np.asarray(cube, dtype=np.float32)).")
    try:
        arr = np.load(path, mmap_mode="r", allow_pickle=False)
    except ValueError as e:
        if "allow_pickle" in str(e) or "Object arrays" in str(e) or "Python objects" in str(e):
            raise pickled
        try:
            arr = np.load(path, allow_pickle=False)
        except ValueError as e2:
            if "allow_pickle" in str(e2) or "Object arrays" in str(e2):
                raise pickled
            raise
    if not _is_numeric(arr.dtype):
        raise HSIReadError(f".npy dtype {arr.dtype} is not numeric")
    return Opened(source=arr, reader="npy", variables=[{"name": "array", "shape": arr.shape, "dtype": str(arr.dtype)}])


def _read_npz(path, variable=None, **_):
    z = np.load(path, allow_pickle=False)
    variables, small = [], {}
    for k in z.files:
        try:
            a = z[k]
        except ValueError:
            continue
        if not _is_numeric(a.dtype):
            continue
        if a.ndim >= 2 and min(a.shape) > 1 or (a.ndim >= 2 and int(np.prod(a.shape)) > 100_000):
            variables.append({"name": k, "shape": a.shape, "dtype": str(a.dtype)})
        else:
            small[k] = a.ravel()
    v = _pick_variable(variables, variable)
    return Opened(source=z[v["name"]], reader="npz", variable=v["name"], variables=variables, siblings=small)


def _read_mat(path, variable=None, **_):
    head = _sniff(path, 128)
    if b"MATLAB 7.3" in head or _is_hdf5(path):
        op = _read_hdf5(path, variable, matlab=True)
        op.reader = "mat73"
        return op
    import scipy.io

    try:
        mat = scipy.io.loadmat(path, squeeze_me=False, struct_as_record=True, mat_dtype=False)
    except NotImplementedError:
        op = _read_hdf5(path, variable, matlab=True)
        op.reader = "mat73"
        return op
    variables, small, scalars = [], {}, {}
    flat: Dict[str, np.ndarray] = {}

    def walk(prefix, obj, depth=0):
        if depth > 3:
            return
        if isinstance(obj, np.ndarray) and obj.dtype.names:
            if obj.size == 1:
                for n in obj.dtype.names:
                    walk(f"{prefix}.{n}", obj[n].ravel()[0], depth + 1)
            return
        if isinstance(obj, np.ndarray) and obj.dtype == object:
            if obj.size == 1:
                walk(prefix, obj.ravel()[0], depth + 1)
            return
        if isinstance(obj, np.ndarray) and _is_numeric(obj.dtype):
            flat[prefix] = obj

    for k, v in mat.items():
        if not k.startswith("__"):
            walk(k, v)
    for k, a in flat.items():
        sq = [s for s in a.shape if s != 1]
        if a.size == 1:
            scalars[k] = _scalar(a)
        elif len(sq) >= 2:
            variables.append({"name": k, "shape": tuple(sq), "dtype": str(a.dtype)})
        else:
            small[k] = a.ravel()
    v = _pick_variable(variables, variable)
    arr = flat[v["name"]]
    arr = arr.reshape(v["shape"])
    op = Opened(source=arr, reader="mat", variable=v["name"], variables=variables, siblings=small,
                metadata={"mat_header": mat.get("__header__", b"").decode("latin1", "replace")})
    if arr.ndim == 2:
        dims = _find_spatial_dims(scalars)
        if dims and dims[0] * dims[1] in arr.shape:
            op.spatial_shape = dims
            op.pixel_order = "F"  # MATLAB column-major pixel order
            op.layout_hint = "PC" if arr.shape[0] == dims[0] * dims[1] else "CP"
            op.layout_reason = f"2-D pixel table reshaped using {dims[0]}×{dims[1]} from nRow/nCol variables"
    # selected-band index vectors (e.g. SlectBands) are not wavelengths but are useful metadata
    for k, a in small.items():
        if re.search(r"sle?ct_?bands|selected_?bands", k, re.I):
            op.metadata["selected_bands"] = a.astype(int).tolist()
    return op


def _h5_walk(f):
    import h5py

    out = []

    def visit(name, obj):
        if isinstance(obj, h5py.Dataset):
            out.append((name, obj))

    f.visititems(visit)
    return out


def _read_hdf5(path, variable=None, matlab=False, **_):
    import h5py

    f = h5py.File(path, "r")
    items = _h5_walk(f)
    variables, small, scalars = [], {}, {}
    for name, ds in items:
        if not _is_numeric(ds.dtype) or ds.dtype.kind == "V":
            continue
        if matlab and ds.attrs.get("MATLAB_class", b"") in (b"char", b"cell", b"logical") and ds.ndim < 2:
            continue
        sq = [s for s in ds.shape if s != 1]
        if ds.size == 1:
            try:
                scalars[name] = _scalar(ds[()])
            except Exception:
                pass
        elif len(sq) >= 2:
            variables.append({"name": name, "shape": tuple(ds.shape), "dtype": str(ds.dtype)})
        elif ds.size <= 100_000:
            small[name] = ds
    v = _pick_variable(variables, variable)
    ds = f[v["name"]]
    src = ds
    # drop singleton dimensions lazily via a squeezing view
    if any(s == 1 for s in ds.shape) and len([s for s in ds.shape if s != 1]) >= 2:
        src = _Squeeze(ds)
    op = Opened(source=src, reader="hdf5", variable=v["name"], variables=variables, keepalive=[f],
                reversed_axes=matlab)
    op.siblings = {k: d[()] for k, d in small.items()}
    # attributes: root, parents and the dataset itself
    attr_arrays = {}
    for obj_name in ["/"] + _parents(v["name"]) + [v["name"]]:
        try:
            attrs = f[obj_name].attrs
        except Exception:
            continue
        for k, val in attrs.items():
            a = np.asarray(val)
            if _is_numeric(a.dtype) and a.size > 1 and a.ndim <= 2:
                attr_arrays[f"{obj_name}@{k}"] = a.ravel()
            elif k in NODATA_ATTRS and _scalar(a) is not None and obj_name == v["name"]:
                op.nodata = _scalar(a)
            elif k in SCALE_ATTRS and _scalar(a) is not None and obj_name in (v["name"],) + tuple(_parents(v["name"])):
                op.scale_factor = _clean_scale(k, _scalar(a))
            elif isinstance(val, (bytes, str)) and k.lower() in ("units", "wavelength_units", "wavelength units"):
                op.metadata[f"{obj_name}@{k}"] = val.decode() if isinstance(val, bytes) else val
    op.siblings.update(attr_arrays)
    # NetCDF-4 / HDF5 dimension scales -> layout hint
    try:
        names = []
        for d in ds.dims:
            keys = list(d.keys())
            names.append(keys[0] if keys else (d.label or ""))
        if any(names) and not matlab:
            hint = _dims_to_layout(names)
            if hint and (src is ds):
                op.layout_hint = hint
                op.layout_reason = f"dimension names {tuple(names)}"
    except Exception:
        pass
    # unit attribute on a wavelength dataset
    for k, d in small.items():
        if WAVELENGTH_KEY.search(k.split("/")[-1]):
            u = d.attrs.get("units", d.attrs.get("Units", d.attrs.get("unit", None)))
            if u is not None:
                op.metadata["wavelength_units"] = u.decode() if isinstance(u, bytes) else str(u)
    if ds.ndim == 2 or isinstance(src, _Squeeze) and len(src.shape) == 2:
        dims = _find_spatial_dims(scalars)
        shp = src.shape
        if dims and dims[0] * dims[1] in shp:
            op.spatial_shape = dims
            op.pixel_order = "F" if matlab else "C"
            logical = shp[::-1] if matlab else shp  # MATLAB dims are reversed in HDF5
            op.layout_hint = "PC" if logical[0] == dims[0] * dims[1] else "CP"
            op.layout_reason = f"2-D pixel table reshaped using {dims[0]}×{dims[1]} from row/col variables"
    return op


def _parents(name: str) -> List[str]:
    parts = name.strip("/").split("/")[:-1]
    return ["/".join(parts[: i + 1]) for i in range(len(parts))]


class _Squeeze:
    """Lazy view of an array-like with its singleton axes removed."""

    def __init__(self, src):
        self.src = src
        self.keep = [i for i, s in enumerate(src.shape) if s != 1]
        self.shape = tuple(src.shape[i] for i in self.keep)
        self.dtype = src.dtype

    def __getitem__(self, key):
        if not isinstance(key, tuple):
            key = (key,)
        full = [0] * len(self.src.shape)
        for k, ax in zip(key, self.keep):
            full[ax] = k
        return np.asarray(self.src[tuple(full)])


def _read_netcdf3(path, variable=None, **_):
    import scipy.io

    nc = scipy.io.netcdf_file(path, "r", mmap=True)
    variables, small = [], {}
    for k, var in nc.variables.items():
        if not _is_numeric(var.data.dtype):
            continue
        if var.data.ndim >= 2:
            variables.append({"name": k, "shape": var.data.shape, "dtype": str(var.data.dtype)})
        elif var.data.size > 1:
            small[k] = np.array(var.data)
    v = _pick_variable(variables, variable)
    var = nc.variables[v["name"]]
    op = Opened(source=var.data, reader="netcdf3", variable=v["name"], variables=variables, siblings=small,
                keepalive=[nc])
    hint = _dims_to_layout(var.dimensions)
    if hint:
        op.layout_hint, op.layout_reason = hint, f"dimension names {var.dimensions}"
    attrs = var._attributes
    for k in NODATA_ATTRS:
        if k in attrs:
            op.nodata = _scalar(attrs[k])
    for k in SCALE_ATTRS:
        if k in attrs:
            op.scale_factor = _clean_scale(k, _scalar(attrs[k]))
    return op


ENVI_DTYPES = {1: "u1", 2: "i2", 3: "i4", 4: "f4", 5: "f8", 6: "c8", 9: "c16", 12: "u2", 13: "u4", 14: "i8", 15: "u8"}


def _find_envi_pair(path: str) -> Tuple[str, str]:
    """Return (header, data) paths for an ENVI file given either one."""
    p = path
    if p.lower().endswith(".hdr"):
        hdr = p
        stem = p[:-4]
        cands = [stem + e for e in ENVI_DATA_EXTS] + [stem + e.upper() for e in ENVI_DATA_EXTS if e]
        data = next((c for c in cands if os.path.isfile(c) and not c.lower().endswith(".hdr")), None)
        if data is None:
            others = [g for g in glob.glob(glob.escape(stem) + ".*") if not g.lower().endswith((".hdr", ".aux.xml", ".xml", ".txt", ".png", ".jpg"))]
            data = others[0] if len(others) == 1 else None
        if data is None:
            raise HSIReadError(f"Found header {os.path.basename(hdr)} but no matching binary data file next to it")
        return hdr, data
    stem, _ = os.path.splitext(p)
    for h in (p + ".hdr", stem + ".hdr", p + ".HDR", stem + ".HDR"):
        if os.path.isfile(h):
            return h, p
    raise HSIReadError("No ENVI .hdr header found next to this file")


def _read_envi(path, variable=None, **_):
    from spectral.io.envi import read_envi_header

    hdr, data = _find_envi_pair(path)
    h = read_envi_header(hdr)
    lines, samples, bands = int(h["lines"]), int(h["samples"]), int(h.get("bands", 1))
    dt_code = int(h.get("data type", 4))
    if dt_code not in ENVI_DTYPES:
        raise HSIReadError(f"Unsupported ENVI data type {dt_code}")
    order = ">" if int(h.get("byte order", 0)) == 1 else "<"
    dtype = np.dtype(order + ENVI_DTYPES[dt_code]) if np.dtype(ENVI_DTYPES[dt_code]).itemsize > 1 else np.dtype(ENVI_DTYPES[dt_code])
    offset = int(h.get("header offset", 0))
    interleave = str(h.get("interleave", "bsq")).strip().lower()
    file_type = str(h.get("file type", "")).lower()
    if "library" in file_type:
        # spectral library: 'lines' spectra x 'samples' bands
        shape, layout = (lines, samples), "PC"
    elif interleave == "bil":
        shape, layout = (lines, bands, samples), "HCW"
    elif interleave == "bip":
        shape, layout = (lines, samples, bands), "HWC"
    else:
        shape, layout = (bands, lines, samples), "CHW"
    n_expected = int(np.prod(shape)) * dtype.itemsize
    keep = []
    if str(h.get("file compression", "0")).strip() == "1":
        with gzip.open(data, "rb") as fh:
            buf = fh.read()
        arr = np.frombuffer(buf, dtype=dtype, count=int(np.prod(shape)), offset=offset).reshape(shape)
    else:
        size = os.path.getsize(data)
        if size < offset + n_expected:
            raise HSIReadError(f"ENVI data file is {size} bytes but the header implies {offset + n_expected} bytes "
                               f"({lines} lines × {samples} samples × {bands} bands × {dtype.itemsize} B + {offset} offset)")
        arr = np.memmap(data, dtype=dtype, mode="r", offset=offset, shape=shape)
    op = Opened(source=arr, reader="envi", variable=os.path.basename(data), layout_hint=layout,
                layout_reason=f"ENVI interleave = {interleave}" if layout != "PC" else "ENVI spectral library",
                metadata={k: v for k, v in h.items() if not isinstance(v, list) or len(v) < 50})
    wl = parse_number_list(h.get("wavelength"))
    n_c = samples if layout == "PC" else bands
    if wl is not None and wl.size == n_c:
        op.wavelengths = wl
        op.wavelength_units = normalize_unit(h.get("wavelength units"))
    fw = parse_number_list(h.get("fwhm"))
    if fw is not None and fw.size == n_c:
        op.fwhm = fw
    bbl = parse_number_list(h.get("bbl"))
    if bbl is not None and bbl.size == n_c:
        op.bad_bands = bbl == 0
    names = h.get("band names")
    if isinstance(names, list) and len(names) == n_c:
        op.band_names = [str(n) for n in names]
        if op.wavelengths is None:
            op.wavelengths = numbers_from_labels(op.band_names)
    if layout == "PC":
        sn = h.get("spectra names")
        if isinstance(sn, list):
            op.metadata["spectra names"] = sn
        op.spatial_shape = (lines, 1)
    div = h.get("data ignore value")
    if div is not None:
        op.nodata = _scalar(float(div))
    sf = h.get("reflectance scale factor")
    if sf is not None:
        try:
            op.scale_factor = _clean_scale("reflectance scale factor", float(sf))
        except ValueError:
            pass
    db = parse_number_list(h.get("default bands"))
    if db is not None and db.size == 3:
        rgb = tuple(int(min(max(b - 1, 0), n_c - 1)) for b in db)
        op.default_rgb = rgb  # ENVI default bands are 1-based
    return op


def _read_spectral(path, variable=None, **_):
    import spectral

    img = spectral.open_image(path)
    arr = img.open_memmap(interleave="bip") if hasattr(img, "open_memmap") else img.load()
    op = Opened(source=arr, reader="spectral", variable=os.path.basename(path), layout_hint="HWC",
                layout_reason=f"{type(img).__name__} opened by Spectral Python", keepalive=[img])
    md = getattr(img, "metadata", {}) or {}
    bands = getattr(img, "bands", None)
    if bands is not None and getattr(bands, "centers", None):
        op.wavelengths = np.asarray(bands.centers, dtype=float)
        op.wavelength_units = normalize_unit(getattr(bands, "band_unit", "") or "")
        if getattr(bands, "bandwidths", None):
            op.fwhm = np.asarray(bands.bandwidths, dtype=float)
    op.metadata.update({k: v for k, v in md.items() if not isinstance(v, list) or len(v) < 50})
    return op


class _RasterioSource:
    """Array-like (C, H, W) wrapper around an open rasterio dataset."""

    def __init__(self, ds):
        self.ds = ds
        self.shape = (ds.count, ds.height, ds.width)
        self.dtype = np.dtype(ds.dtypes[0])

    def __getitem__(self, key):
        from rasterio.windows import Window

        cs, hs, ws = key
        squeeze_c = isinstance(cs, (int, np.integer))
        band_ids = [int(cs) + 1] if squeeze_c else [i + 1 for i in range(*cs.indices(self.shape[0]))]
        r = hs if isinstance(hs, slice) else slice(int(hs), int(hs) + 1, 1)
        c = ws if isinstance(ws, slice) else slice(int(ws), int(ws) + 1, 1)
        r0, r1, rs = r.indices(self.shape[1])
        c0, c1, cst = c.indices(self.shape[2])
        win = Window(c0, r0, max(c1 - c0, 0), max(r1 - r0, 0))
        nr, ncc = len(range(r0, r1, rs)), len(range(c0, c1, cst))
        if rs == 1 and cst == 1:
            out = self.ds.read(band_ids, window=win)
        else:
            full = self.ds.read(band_ids, window=win) if (r1 - r0) * (c1 - c0) <= 4_000_000 else None
            out = full[:, ::rs, ::cst] if full is not None else self.ds.read(band_ids, window=win, out_shape=(len(band_ids), nr, ncc))
        if squeeze_c:
            out = out[0]
        if not isinstance(ws, slice):
            out = out[..., 0]
        if not isinstance(hs, slice):
            out = out[..., 0, :] if isinstance(ws, slice) else out[..., 0]
        return out


def _read_rasterio(path, variable=None, **_):
    import rasterio

    ds = rasterio.open(path)
    if ds.subdatasets and ds.count == 0:
        subs = list(ds.subdatasets)
        variables = []
        for s in subs:
            try:
                with rasterio.open(s) as sd:
                    variables.append({"name": s, "shape": (sd.count, sd.height, sd.width), "dtype": sd.dtypes[0]})
            except Exception:
                pass
        v = _pick_variable(variables, variable)
        ds.close()
        ds = rasterio.open(v["name"])
    if ds.count == 0:
        raise HSIReadError("GDAL opened the file but found no raster bands")
    src = _RasterioSource(ds)
    op = Opened(source=src, reader="geotiff" if path.lower().endswith((".tif", ".tiff")) else "gdal",
                variable=os.path.basename(path), layout_hint="CHW", layout_reason="GDAL band-sequential raster",
                keepalive=[ds])
    op.nodata = ds.nodata
    op.metadata.update({"driver": ds.driver, "crs": str(ds.crs) if ds.crs else None,
                        "transform": tuple(ds.transform) if ds.transform else None})
    n = ds.count
    tags = ds.tags()
    # GDAL >= 3.10 IMAGERY domain, ENVI domain, plain tags, band descriptions
    wl = None
    try:
        per_band = [ds.tags(i + 1, ns="IMAGERY") for i in range(n)]
        if all("CENTRAL_WAVELENGTH_UM" in t for t in per_band):
            wl = np.array([float(t["CENTRAL_WAVELENGTH_UM"]) for t in per_band])
            op.wavelength_units = "µm"
            if all("FWHM_UM" in t for t in per_band):
                op.fwhm = np.array([float(t["FWHM_UM"]) for t in per_band])
    except Exception:
        pass
    if wl is None:
        try:
            envi = ds.tags(ns="ENVI")
        except Exception:
            envi = {}
        for d in (envi, tags):
            for k, v in d.items():
                if k.lower() in ("wavelength", "wavelengths") and wl is None:
                    cand = parse_number_list(v)
                    if cand is not None and cand.size == n:
                        wl = cand
                if k.lower() in ("wavelength_units", "wavelength units", "wavelength_unit"):
                    op.wavelength_units = normalize_unit(v)
                if k.lower() == "fwhm":
                    cand = parse_number_list(v)
                    if cand is not None and cand.size == n:
                        op.fwhm = cand
                if k.lower() in ("bbl",):
                    cand = parse_number_list(v)
                    if cand is not None and cand.size == n:
                        op.bad_bands = cand == 0
    if wl is None:
        try:
            per_band = [ds.tags(i + 1) for i in range(n)]
            keys = [next((k for k in t if k.lower() in ("wavelength", "center_wavelength", "wavelength_nm")), None) for t in per_band]
            if all(keys):
                wl = np.array([float(re.findall(r"[-+]?\d*\.?\d+", t[k])[0]) for t, k in zip(per_band, keys)])
                u = next((t.get(kk) for t in per_band for kk in t if kk.lower() in ("wavelength_units", "units")), None)
                if u:
                    op.wavelength_units = normalize_unit(u)
        except Exception:
            pass
    desc = list(ds.descriptions)
    if any(desc):
        op.band_names = [d or f"Band {i + 1}" for i, d in enumerate(desc)]
        if wl is None:
            wl = numbers_from_labels(desc)
    op.wavelengths = wl
    return op


def _tiff_wavelengths_from_ome(tf, n) -> Optional[np.ndarray]:
    try:
        xml = tf.ome_metadata
    except Exception:
        xml = None
    if not xml:
        return None
    for attr in ("EmissionWavelength", "ExcitationWavelength"):
        vals = re.findall(attr + r'="([-+]?\d*\.?\d+)"', xml)
        if len(vals) == n:
            return np.array([float(v) for v in vals])
    return None


def _read_tifffile(path, variable=None, **_):
    import tifffile

    tf = tifffile.TiffFile(path)
    series = tf.series
    variables = [{"name": f"series{i}", "shape": s.shape, "dtype": str(s.dtype), "axes": s.axes} for i, s in enumerate(series)
                 if len([d for d in s.shape if d > 1]) >= 2]
    v = _pick_variable(variables, variable)
    idx = int(v["name"][6:])
    s = series[idx]
    try:
        arr = tifffile.memmap(path, series=idx, mode="r")
    except Exception:
        arr = s.asarray()
    tf_axes = s.axes
    if arr.shape != s.shape:
        arr = arr.reshape(s.shape)
    keep = [i for i, d in enumerate(arr.shape) if d > 1]
    if len(keep) != arr.ndim:
        arr = arr.reshape([arr.shape[i] for i in keep])
        tf_axes = "".join(tf_axes[i] for i in keep)
    op = Opened(source=arr, reader="tiff", variable=v["name"], variables=variables, keepalive=[tf])
    lay = []
    n_spec = 0
    for ch in tf_axes:
        if ch == "Y":
            lay.append("H")
        elif ch == "X":
            lay.append("W")
        elif n_spec == 0 and ch in "SCQIZEP" + "λ":
            lay.append("C")
            n_spec += 1
        else:
            lay.append("N")
    hint = "".join(lay)
    if hint.count("H") == 1 and hint.count("W") == 1 and len(hint) == arr.ndim:
        op.layout_hint, op.layout_reason = hint, f"TIFF axes '{tf_axes}'"
    if "C" in hint:
        n = arr.shape[hint.index("C")]
        op.wavelengths = _tiff_wavelengths_from_ome(tf, n)
        if op.wavelengths is not None:
            op.wavelength_units = "nm"
    return op


def _read_tiff(path, variable=None, **kw):
    """Prefer tifffile for multi-page/OME/ImageJ stacks, rasterio for GeoTIFF band metadata."""
    tif_err = None
    try:
        import tifffile

        with tifffile.TiffFile(path) as tf:
            is_geo = any(t in tf.pages[0].tags for t in (33550, 33922, 34264, 42112, 42113))
            multi = len([d for d in tf.series[0].shape if d > 1]) >= 3
            pages = len(tf.pages)
    except Exception as e:  # not a TIFF tifffile understands
        tif_err, is_geo, multi, pages = e, True, False, 1
    if is_geo:
        try:
            op = _read_rasterio(path, variable)
            if op.source.shape[0] > 1 or not multi:
                return op
        except ImportError:
            pass
        except Exception:
            if tif_err is not None:
                raise
    if tif_err is not None:
        raise HSIReadError(f"Could not read TIFF: {tif_err}")
    try:
        op = _read_tifffile(path, variable)
        # make sure the pixels are decodable (compression codecs are optional in tifffile)
        src = op.source
        np.asarray(src[(0,) * (len(src.shape) - 2) + (slice(0, 1), slice(0, 1))])
        return op
    except Exception as e:
        try:
            return _read_rasterio(path, variable)
        except ImportError:
            pass
        except Exception:
            pass
        if "imagecodecs" in str(e):
            raise HSIReadError(f"{e}. Install it with: pip install imagecodecs (or install rasterio)") from e
        raise


def _read_fits(path, variable=None, **_):
    try:
        from astropy.io import fits
    except ImportError:
        raise HSIReadError("Reading FITS needs astropy: pip install astropy")
    hdul = fits.open(path, memmap=True)
    variables = []
    for i, hdu in enumerate(hdul):
        if getattr(hdu, "is_image", False) and hdu.header.get("NAXIS", 0) >= 2:
            shp = tuple(hdu.header[f"NAXIS{k}"] for k in range(hdu.header["NAXIS"], 0, -1))
            if len([s for s in shp if s > 1]) >= 2:
                variables.append({"name": f"HDU{i}:{hdu.name or ''}", "shape": shp, "dtype": "fits"})
    v = _pick_variable(variables, variable)
    hdu = hdul[int(v["name"].split(":")[0][3:])]
    data = hdu.data
    hd = hdu.header
    nd = data.ndim
    op = Opened(source=data, reader="fits", variable=v["name"], variables=variables, keepalive=[hdul],
                flips=("row",), notes=["FITS images are stored bottom-up; rows are flipped so north/up is at the top."])
    spec_axis = None
    for k in range(1, nd + 1):
        ctype = str(hd.get(f"CTYPE{k}", "")).upper()
        if ctype[:4] in ("WAVE", "AWAV", "FREQ", "WAVN", "VRAD", "VOPT", "VELO", "ENER", "ZOPT", "BETA") or "LAMBDA" in ctype:
            spec_axis = k
    if spec_axis is None and nd >= 3:
        spec_axis = 3
    lay = ["N"] * nd
    lay[nd - 1] = "W"
    lay[nd - 2] = "H"
    if spec_axis is not None and nd >= 3:
        lay[nd - spec_axis] = "C"
        n = data.shape[nd - spec_axis]
        crval = hd.get(f"CRVAL{spec_axis}")
        cdelt = hd.get(f"CDELT{spec_axis}", hd.get(f"CD{spec_axis}_{spec_axis}"))
        crpix = hd.get(f"CRPIX{spec_axis}", 1.0)
        if crval is not None and cdelt is not None:
            op.wavelengths = crval + (np.arange(n) + 1 - crpix) * cdelt
            unit = str(hd.get(f"CUNIT{spec_axis}", "")).strip()
            ctype = str(hd.get(f"CTYPE{spec_axis}", "")).upper()
            if not unit and ctype.startswith(("WAVE", "AWAV")):
                unit = "m"
            op.wavelength_units = normalize_unit(unit)
            if op.wavelength_units == "m":
                op.wavelengths = op.wavelengths * 1e9
                op.wavelength_units = "nm"
    hint = "".join(lay)
    if hint.count("H") == 1 and hint.count("W") == 1:
        op.layout_hint, op.layout_reason = hint, "FITS axis order (NAXIS1 = x, NAXIS2 = y, spectral axis from CTYPE)"
    blank = hd.get("BLANK")
    if blank is not None:
        op.nodata = float(blank)
    return op


def _read_image(path, variable=None, **_):
    from PIL import Image

    im = Image.open(path)
    frames = getattr(im, "n_frames", 1)
    if frames > 1:
        stack = []
        for i in range(frames):
            im.seek(i)
            stack.append(np.asarray(im))
        arr = np.stack(stack, 0)
        return Opened(source=arr, reader="image", variable=os.path.basename(path), layout_hint="CHW",
                      layout_reason=f"{frames} image frames")
    arr = np.asarray(im)
    return Opened(source=arr, reader="image", variable=os.path.basename(path),
                  layout_hint="HWC" if arr.ndim == 3 else "HW", layout_reason="image pixels (rows, cols, channels)",
                  wavelengths=None)


_NUM = re.compile(r"\d+(?:\.\d+)?")


def _natural_key(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


class _ImageStack:
    """Lazy (C, H, W) stack of single-band images, decoded on demand and cached."""

    def __init__(self, files, shape, dtype, budget_bytes=2_000_000_000):
        self.files = files
        self.shape = (len(files),) + tuple(shape)
        self.dtype = np.dtype(dtype)
        self._cache: Dict[int, np.ndarray] = {}
        self._budget = budget_bytes

    def _band(self, i):
        if i not in self._cache:
            arr = _imread_single(self.files[i])
            if arr.ndim == 3:
                arr = arr[..., 0]
            per = arr.nbytes
            if per * (len(self._cache) + 1) > self._budget:
                self._cache.pop(next(iter(self._cache)))
            self._cache[i] = arr
        return self._cache[i]

    def __getitem__(self, key):
        cs, hs, ws = key
        if isinstance(cs, (int, np.integer)):
            return self._band(int(cs))[hs, ws]
        idx = range(*cs.indices(self.shape[0]))
        return np.stack([self._band(i)[hs, ws] for i in idx], 0)


def _imread_single(f):
    if f.lower().endswith((".tif", ".tiff")):
        import tifffile

        return tifffile.imread(f)
    from PIL import Image

    return np.asarray(Image.open(f))


def _read_imagestack(path, variable=None, **_):
    files = sorted([os.path.join(path, f) for f in os.listdir(path) if f.lower().endswith(IMAGE_EXTS)], key=_natural_key)
    if not files:
        raise HSIReadError(f"Folder contains no images ({', '.join(IMAGE_EXTS)})")
    groups: Dict[Tuple, List[str]] = {}
    for f in files:
        try:
            if f.lower().endswith((".tif", ".tiff")):
                import tifffile

                with tifffile.TiffFile(f) as t:
                    shp, dt = t.series[0].shape, t.series[0].dtype
            else:
                from PIL import Image

                with Image.open(f) as im:
                    shp = (im.height, im.width) if im.mode in ("L", "I", "I;16", "I;16B", "I;16L", "F", "1", "P") else (im.height, im.width, len(im.getbands()))
                    dt = {"1": "u1", "L": "u1", "P": "u1", "I": "i4", "F": "f4"}.get(im.mode, "u2" if im.mode.startswith("I;16") else "u1")
        except Exception:
            continue
        if len(shp) == 2:
            groups.setdefault((tuple(shp), str(dt)), []).append(f)
    if not groups:
        raise HSIReadError("No single-band images found in folder (multi-channel images such as RGB previews are skipped)")
    (shape, dt), members = max(groups.items(), key=lambda kv: len(kv[1]))
    if len(members) < 2:
        raise HSIReadError("Folder has only one single-band image; open the file directly instead")
    src = _ImageStack(members, shape, dt)
    op = Opened(source=src, reader="imagestack", variable=f"{len(members)} images", layout_hint="CHW",
                layout_reason="one image file per band, natural filename order")
    op.band_names = [os.path.basename(m) for m in members]
    skipped = len(files) - len(members)
    if skipped:
        op.notes.append(f"{skipped} image(s) with a different size/type were ignored (e.g. RGB previews)")
    # wavelengths encoded in filenames: find the numeric token that varies
    toks = [_NUM.findall(os.path.splitext(os.path.basename(m))[0]) for m in members]
    if len({len(t) for t in toks}) == 1 and toks[0]:
        for j in range(len(toks[0])):
            vals = np.array([float(t[j]) for t in toks])
            if len(set(vals)) == len(vals):
                if np.all(np.diff(vals) == 1) and vals[0] in (0, 1):
                    continue
                if np.all((vals >= 200) & (vals <= 20000)) or np.all((vals > 0.2) & (vals < 25)):
                    op.wavelengths = vals
                    op.wavelength_units = infer_unit(vals)
                    op.layout_reason += "; wavelengths parsed from filenames"
                break
    return op


def _tivita_shape(path) -> Optional[Tuple[int, int, int]]:
    try:
        head = np.fromfile(path, dtype=">i4", count=3)
    except Exception:
        return None
    if head.size != 3 or np.any(head <= 0) or np.any(head > 100_000):
        return None
    if os.path.getsize(path) == 12 + int(np.prod(head.astype(np.int64))) * 4:
        return tuple(int(x) for x in head)
    return None


def _read_tivita(path, variable=None, **_):
    shape = _tivita_shape(path)
    if shape is None:
        raise HSIReadError("Not a TIVITA cube (.dat with a 12-byte big-endian shape header)")
    arr = np.memmap(path, dtype=">f4", mode="r", offset=12, shape=shape)
    # stored (x, y, bands) with y mirrored -> logical rows = stored axis 1 flipped
    op = Opened(source=arr, reader="tivita", variable=os.path.basename(path), layout_hint="WHC",
                layout_reason="TIVITA cube header", flips=("row",))
    if shape[2] == 100:
        op.wavelengths = np.arange(500, 1000, 5, dtype=float)
        op.wavelength_units = "nm"
        op.notes.append("TIVITA wavelengths assumed 500-995 nm in 5 nm steps (camera specification)")
    return op


def _read_torch(path, variable=None, **_):
    try:
        import torch
    except ImportError:
        raise HSIReadError("Reading .pt/.pth needs PyTorch: pip install torch")
    obj = torch.load(path, map_location="cpu", weights_only=True)
    tensors = {}
    if hasattr(obj, "numpy"):
        tensors["tensor"] = obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if hasattr(v, "numpy"):
                tensors[str(k)] = v
    variables = [{"name": k, "shape": tuple(v.shape), "dtype": str(v.dtype)} for k, v in tensors.items() if v.ndim >= 2]
    small = {k: v.numpy().ravel() for k, v in tensors.items() if v.ndim == 1}
    v = _pick_variable(variables, variable)
    t = tensors[v["name"]].detach()
    if t.dtype == torch.bfloat16:
        t = t.float()
    return Opened(source=t.numpy(), reader="torch", variable=v["name"], variables=variables, siblings=small)


def _read_raw(path, raw: Optional[Dict[str, Any]] = None, **_):
    if not raw:
        raise HSIReadError("Headerless binary: provide its geometry (rows, cols, bands, dtype, interleave, "
                           "byte order, header offset), or add an ENVI .hdr next to it")
    H, W, C = int(raw["rows"]), int(raw["cols"]), int(raw["bands"])
    dtype = np.dtype(raw.get("dtype", "float32")).newbyteorder(raw.get("byteorder", "<"))
    inter = str(raw.get("interleave", "bsq")).lower()
    offset = int(raw.get("offset", 0))
    shape, lay = {"bsq": ((C, H, W), "CHW"), "bil": ((H, C, W), "HCW"), "bip": ((H, W, C), "HWC")}[inter]
    need = offset + int(np.prod(shape)) * dtype.itemsize
    if os.path.getsize(path) < need:
        raise HSIReadError(f"File is {os.path.getsize(path)} bytes but the geometry needs {need} bytes")
    arr = np.memmap(path, dtype=dtype, mode="r", offset=offset, shape=shape)
    return Opened(source=arr, reader="raw", variable=os.path.basename(path), layout_hint=lay,
                  layout_reason=f"user geometry, interleave {inter}")


# ============================================================ dispatching
def detect_reader(path: str) -> str:
    if os.path.isdir(path):
        if any(f.lower().endswith(".hdr") for f in os.listdir(path)) and not any(
                f.lower().endswith(IMAGE_EXTS) for f in os.listdir(path)):
            raise HSIReadError("This folder contains ENVI headers - choose the .hdr file itself")
        return "imagestack"
    if not os.path.isfile(path):
        raise HSIReadError(f"File not found: {path}")
    low = path.lower()
    ext = os.path.splitext(low)[1]
    if ext == ".npy":
        return "npy"
    if ext == ".npz":
        return "npz"
    if ext == ".mat":
        return "mat"
    if ext in (".hdr", ".sli"):
        return "envi"
    if ext in (".lan", ".gis"):
        return "spectral"
    if ext in (".fits", ".fit", ".fts", ".fz") or low.endswith((".fits.gz",)):
        return "fits"
    if ext in (".pt", ".pth"):
        return "torch"
    if ext in (".tif", ".tiff", ".gtif", ".btf", ".tf8"):
        return "tiff"
    if ext in (".png", ".jpg", ".jpeg", ".bmp", ".pgm", ".ppm", ".webp", ".gif"):
        return "image"
    head = _sniff(path, 8)
    if ext in (".h5", ".hdf5", ".he5", ".hdf", ".nc", ".nc4", ".cdf", ".h5py", ".hdfeos", ".l2", ".l1b") or _is_hdf5(path):
        if _is_hdf5(path):
            return "hdf5"
        if head[:3] == b"CDF":
            return "netcdf3"
        return "gdal"
    if head[:3] == b"CDF":
        return "netcdf3"
    if head[:6] == b"SIMPLE":
        return "fits"
    if head[:4] in (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+"):
        return "tiff"
    # ENVI data file with a sibling header?
    try:
        _find_envi_pair(path)
        return "envi"
    except HSIReadError:
        pass
    if ext == ".dat" and _tivita_shape(path):
        return "tivita"
    if head[:6] == b"HEADER" or head[:6] == b"HEAD74":
        return "spectral"
    try:
        import rasterio  # noqa: F401
    except ImportError:
        if ext in (".raw", ".bin", ".dat", ".img", ".bsq", ".bil", ".bip", ".data", ""):
            return "raw"
        raise HSIReadError(f"File type '{ext or os.path.basename(path)}' was not recognised. If it is a GDAL-readable "
                           "raster (e.g. ERDAS .img, JPEG2000, VRT), install rasterio; if it is a headerless binary cube, "
                           "enter its geometry under 'Raw binary'.")
    return "gdal"


READERS = {
    "npy": _read_npy, "npz": _read_npz, "mat": _read_mat, "mat73": _read_mat, "envi": _read_envi,
    "spectral": _read_spectral, "tiff": _read_tiff, "geotiff": _read_rasterio, "gdal": _read_rasterio,
    "hdf5": _read_hdf5, "netcdf3": _read_netcdf3, "fits": _read_fits, "image": _read_image,
    "imagestack": _read_imagestack, "tivita": _read_tivita, "torch": _read_torch, "raw": _read_raw,
}


_OPEN_CACHE: "Dict[tuple, Opened]" = {}


def clear_cache():
    """Forget parsed files (closes handles held only by the cache)."""
    _OPEN_CACHE.clear()


import atexit  # noqa: E402

atexit.register(clear_cache)


def _cache_key(path, reader, variable, raw):
    try:
        st = os.stat(path)
        stamp = (st.st_mtime_ns, st.st_size)
    except OSError:
        return None
    return (os.path.abspath(path), stamp, reader, variable, repr(sorted((raw or {}).items())))


def _open(path: str, reader: Optional[str], variable: Optional[str], raw) -> Opened:
    path = os.path.expanduser(str(path))
    key = _cache_key(path, reader, variable, raw)
    if key is not None and key in _OPEN_CACHE:
        return _OPEN_CACHE[key]
    op = _open_uncached(path, reader, variable, raw)
    if key is not None:
        if len(_OPEN_CACHE) >= 4:
            _OPEN_CACHE.pop(next(iter(_OPEN_CACHE)))
        _OPEN_CACHE[key] = op
        if variable is None and op.variable is not None:
            _OPEN_CACHE[key[:3] + (op.variable,) + key[4:]] = op
    return op


def _open_uncached(path: str, reader: Optional[str], variable: Optional[str], raw) -> Opened:
    name = reader or detect_reader(path)
    if raw:
        name = "raw"
    if name not in READERS:
        raise HSIReadError(f"Unknown reader '{name}'. Choose from {sorted(READERS)}")
    fn = READERS[name]
    try:
        return fn(path, variable=variable, raw=raw)
    except HSIReadError:
        raise
    except ImportError as e:
        raise HSIReadError(f"Missing optional dependency for {FORMATS.get(name, name)}: {e}") from e
    except Exception as e:
        if name == "gdal":
            hint = (" This file type was not recognised. If it is a headerless binary cube, enter its geometry under"
                    " 'Raw binary'; if it is ENVI, make sure the .hdr sits next to it.")
            raise HSIReadError(f"Could not open file: {str(e).rstrip('.')}.{hint}") from e
        raise HSIReadError(f"{FORMATS.get(name, name)} reader failed: {type(e).__name__}: {e}") from e


def inspect(path: str, reader: Optional[str] = None, variable: Optional[str] = None) -> Dict[str, Any]:
    """Describe a file without reading the pixels: reader, candidate variables and default choice."""
    op = _open(path, reader, variable, None)
    return {"reader": op.reader, "variable": op.variable, "variables": op.variables,
            "shape": tuple(op.source.shape), "layout_hint": op.layout_hint}


def load(
    path: str,
    *,
    variable: Optional[str] = None,
    layout: Optional[str] = None,
    extra_index: Sequence[int] = (),
    reader: Optional[str] = None,
    wavelengths: Optional[Sequence[float]] = None,
    wavelength_range: Optional[Tuple[float, float]] = None,
    wavelength_units: Optional[str] = None,
    wavelength_file: Optional[str] = None,
    spatial_shape: Optional[Tuple[int, int]] = None,
    pixel_order: Optional[str] = None,
    raw: Optional[Dict[str, Any]] = None,
    nodata: Optional[float] = None,
) -> HSICube:
    """Open a hyperspectral file and return an :class:`HSICube`.

    Parameters
    ----------
    path: file (or folder of single-band images).
    variable: array name inside .mat/.npz/.h5/.nc/FITS/TIFF containers (default: largest cube).
    layout: dimension order of the stored array, e.g. ``"HWC"``, ``"CHW"``, ``"HCW"``, ``"NCHW"``;
        ``"PC"``/``"CP"`` for 2-D pixel×band tables. Default: metadata, then heuristic.
    extra_index: index along ``N`` axes (e.g. which sample of a batch).
    wavelengths / wavelength_range / wavelength_file: override or supply band centres.
    spatial_shape: (rows, cols) used to reshape 2-D pixel tables.
    pixel_order: 'C' (row-major) or 'F' (MATLAB column-major) pixel order for 2-D tables.
    raw: geometry for headerless binaries: dict(rows, cols, bands, dtype, interleave, byteorder, offset).
    nodata: value to treat as missing.
    """
    op = _open(path, reader, variable, raw)
    src = op.source
    original_shape = tuple(int(s) for s in src.shape)
    notes = list(op.notes)

    # ---------------------------------------------------------- layout
    ndim = len(original_shape)
    hint_len = len(np.ravel(wavelengths)) if wavelengths is not None else (op.wavelengths.size if op.wavelengths is not None else None)
    layout_source = "metadata"
    lay = None
    if layout and layout.strip().lower() != "auto":
        lay = layout.strip().upper()
        layout_source = "user"
    elif op.layout_hint:
        lay = op.layout_hint
        reason = op.layout_reason
    if lay is None and hint_len is None and op.siblings:
        cand, _, _, _ = _match_wavelength_arrays(op.siblings, set(original_shape), op.variable or "")
        if cand is not None and list(original_shape).count(cand.size) == 1:
            hint_len = cand.size
    if lay is None:
        guess_shape = original_shape[::-1] if op.reversed_axes else original_shape
        g, reason = guess_layout(guess_shape, hint_len)
        lay = g[::-1] if op.reversed_axes else g
        layout_source = "heuristic"
        if op.reversed_axes:
            reason += " (MATLAB v7.3 stores arrays transposed; axes reversed)"
    elif layout_source == "metadata":
        pass
    else:
        reason = "chosen by user"

    if lay in ("PC", "CP"):
        if ndim != 2:
            raise HSIReadError(f"Layout {lay} needs a 2-D array, got shape {original_shape}")
        table = np.asarray(src[tuple(slice(None) for _ in src.shape)])
        if op.reversed_axes:
            table = table.T
            lay_eff = lay
        else:
            lay_eff = lay
        table = table if lay_eff == "PC" else table.T  # -> (pixels, bands)
        P, C = table.shape
        shp = spatial_shape or op.spatial_shape
        order = (pixel_order or op.pixel_order or "C").upper()
        if not shp:
            shp = (P, 1)
            notes.append("2-D table shown as one column of spectra (no spatial size given)")
        if shp[0] * shp[1] != P:
            raise HSIReadError(f"Spatial size {shp[0]}×{shp[1]} = {shp[0] * shp[1]} does not match {P} pixels")
        cube_arr = table.reshape(shp[0], shp[1], C, order=order) if order == "F" else table.reshape(shp[0], shp[1], C)
        view = AxisView(cube_arr, (0, 1, 2))
        lay_str = lay
    else:
        if lay == "HW" and ndim == 2 and op.reversed_axes:
            lay = "WH"
        try:
            lay = validate_layout(lay, ndim)
        except ValueError as e:
            raise HSIReadError(str(e))
        axes, fixed = layout_to_axes(lay, extra_index)
        for ax, i in fixed.items():
            if not 0 <= i < original_shape[ax]:
                raise HSIReadError(f"Index {i} out of range for axis {ax} (size {original_shape[ax]})")
        view = AxisView(src, axes, fixed, flips=op.flips)
        lay_str = lay

    cube = HSICube(view=view, path=os.path.abspath(path), reader=op.reader, variable=op.variable,
                   layout=lay_str, layout_source=layout_source, original_shape=original_shape,
                   metadata=dict(op.metadata), notes=notes, _keepalive=op.keepalive)
    cube.metadata["layout_reason"] = reason
    C = cube.bands

    # ----------------------------------------------------- wavelengths
    def accept(wl, unit, fw=None, origin=""):
        if wl is None:
            return False
        wl = np.asarray(wl, dtype=float).ravel()
        if wl.size != C:
            notes.append(f"Ignored {origin} wavelengths: {wl.size} values for {C} bands")
            return False
        cube.wavelengths = wl
        cube.wavelength_units = normalize_unit(unit) or infer_unit(wl)
        if fw is not None and np.size(fw) == C:
            cube.fwhm = np.asarray(fw, dtype=float).ravel()
        cube.metadata["wavelength_source"] = origin
        return True

    done = False
    if wavelengths is not None:
        done = accept(wavelengths, wavelength_units or "", None, "user-supplied")
    elif wavelength_range is not None and None not in wavelength_range:
        done = accept(linear_wavelengths(wavelength_range[0], wavelength_range[1], C), wavelength_units or "nm",
                      None, "user range (linear)")
    elif wavelength_file:
        wl, fw, unit = read_wavelength_file(wavelength_file, C)
        done = accept(wl, wavelength_units or unit, fw, f"file {os.path.basename(wavelength_file)}")
        if not done:
            raise HSIReadError(f"Wavelength file did not contain {C} values")
    if not done and op.wavelengths is not None:
        done = accept(op.wavelengths, wavelength_units or op.wavelength_units or op.metadata.get("wavelength_units", ""),
                      op.fwhm, "file metadata")
    if not done and op.siblings:
        wl, fw, bbl, name = _match_wavelength_arrays(op.siblings, (C,), op.variable or "")
        if wl is not None:
            done = accept(wl, wavelength_units or op.metadata.get("wavelength_units", ""), fw, f"array '{name}'")
            if bbl is not None and op.bad_bands is None:
                op.bad_bands = bbl
        elif bbl is not None and op.bad_bands is None:
            op.bad_bands = bbl
    if not done and os.path.exists(path):
        wl, fw, unit, side = find_sidecar(path, C)
        if wl is not None:
            done = accept(wl, wavelength_units or unit, fw, f"sidecar {os.path.basename(side)}")
    if op.fwhm is not None and cube.fwhm is None and np.size(op.fwhm) == C:
        cube.fwhm = np.asarray(op.fwhm, dtype=float)
    if op.bad_bands is not None and np.size(op.bad_bands) == C:
        cube.bad_bands = np.asarray(op.bad_bands, dtype=bool)
    if op.band_names is not None and len(op.band_names) == C:
        cube.band_names = op.band_names
    cube.nodata = nodata if nodata is not None else op.nodata
    cube.scale_factor = op.scale_factor
    if op.default_rgb and all(0 <= b < C for b in op.default_rgb):
        cube.default_rgb = op.default_rgb
    sel = cube.metadata.get("selected_bands")
    if sel is not None and len(sel) == C and cube.band_names is None:
        cube.band_names = [f"orig. band {int(b)}" for b in sel]
        notes.append(f"File keeps {C} selected bands of the original sensor (indices in 'SlectBands'); "
                     "gaps in the spectra are removed bands")
    if cube.wavelengths is not None and np.any(np.diff(cube.wavelengths) < 0) and not np.all(np.diff(cube.wavelengths) < 0):
        notes.append("Wavelengths are not monotonic (e.g. stitched VNIR+SWIR detectors)")
    return cube


def load_labels(path: str, shape: Tuple[int, int], variable: Optional[str] = None) -> Tuple[np.ndarray, str]:
    """Load a 2-D label / ground-truth / mask map matching ``shape`` (rows, cols).

    Returns ``(labels, description)``. Accepts any format :func:`load` reads;
    the first 2-D array whose size matches (directly or transposed) is used.
    """
    op = _open(path, None, variable, None)
    candidates = [v["name"] for v in op.variables] if op.variables else [op.variable]
    if variable is None and op.variables:
        # prefer arrays whose size matches
        ordered = sorted(op.variables, key=lambda v: (tuple(sorted(v["shape"])) != tuple(sorted(shape)), -bool(LABEL_HINT.search(v["name"]))))
        candidates = [v["name"] for v in ordered]
    last_err = None
    for name in candidates:
        try:
            cube = load(path, variable=name if op.variables else None, layout="HW" if len(op.source.shape) == 2 else None)
        except Exception as e:  # noqa: PERF203
            last_err = e
            continue
        arr = cube.to_numpy()
        if arr.ndim == 3 and arr.shape[2] == 1:
            arr = arr[..., 0]
        elif arr.ndim == 3:
            # RGB-encoded or one-hot label image
            if arr.shape[2] in (3, 4):
                rgb = arr[..., :3].astype(np.int64)
                packed = (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]
                _, arr = np.unique(packed, return_inverse=True)
                arr = arr.reshape(rgb.shape[:2])
            else:
                arr = np.argmax(arr, axis=2) + (np.max(arr, axis=2) > 0)
        desc = os.path.basename(path) + (f" › {name}" if name and name != os.path.basename(path) else "")
        if arr.shape == tuple(shape):
            return arr, desc
        if arr.shape[::-1] == tuple(shape):
            return arr.T, desc + " (transposed)"
        last_err = HSIReadError(f"Label map {arr.shape} does not match image {shape}")
    raise HSIReadError(str(last_err) if last_err else "No 2-D label array found")


def suggest_label_files(path: str) -> List[str]:
    """Find likely ground-truth / mask files next to ``path`` (e.g. Indian_pines_gt.mat)."""
    folder = path if os.path.isdir(path) else os.path.dirname(os.path.abspath(path))
    stem = os.path.splitext(os.path.basename(path))[0].lower()
    first = re.split(r"[_\-\s.]+", stem)[0]
    out = []
    try:
        entries = sorted(os.listdir(folder))
    except OSError:
        return []
    for f in entries:
        full = os.path.join(folder, f)
        if full == os.path.abspath(path) or not os.path.isfile(full):
            continue
        low = f.lower()
        if not low.endswith((".mat", ".npy", ".npz", ".tif", ".tiff", ".png", ".gis", ".hdr", ".h5", ".bmp")):
            continue
        name = os.path.splitext(low)[0]
        if LABEL_HINT.search(name) and (low.startswith(first) or first in name):
            out.append(full)
    return out
