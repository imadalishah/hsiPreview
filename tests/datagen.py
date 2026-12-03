"""Generate a matrix of hyperspectral test files with known ground truth.

Every case stores the same kind of synthetic scene in a different container,
layout, dtype, byte order, interleave or size, and records what a correct
reader must return: the (H, W, C) array, the wavelengths and the layout.
"""
from __future__ import annotations

import gzip
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import numpy as np


@dataclass
class Case:
    name: str
    path: str
    truth: np.ndarray  # (H, W, C) raw values as a correct reader returns them
    wavelengths: Optional[np.ndarray] = None
    wl_unit: str = ""
    load_kwargs: Dict[str, Any] = field(default_factory=dict)
    layout: Optional[str] = None  # expected detected layout (None: don't check)
    bad_bands: Optional[np.ndarray] = None
    nodata: Optional[float] = None
    scale: Optional[float] = None
    requires: tuple = ()
    exact: bool = True


def scene(H=23, W=17, C=11, dtype=np.float32, seed=0):
    """Asymmetric, band-dependent scene: any transposition or band shuffle changes values."""
    r = np.arange(H)[:, None, None]
    c = np.arange(W)[None, :, None]
    b = np.arange(C)[None, None, :]
    x = 1000 + 37 * r + 11 * c + 3 * b + ((r * 5 + c * 2) % 7) * (b % 4)
    x = x.astype(np.float64)
    dt = np.dtype(dtype)
    if dt.kind == "u" and dt.itemsize == 1:
        x = x % 251
    elif dt.kind == "i" and dt.itemsize == 1:
        x = (x % 251) - 125
    elif dt.kind == "b":
        x = (x % 2) > 0
    elif dt.kind == "c":
        return (x + 1j * (x / 2)).astype(dt)
    return x.astype(dt)


def wl_nm(C, start=400.0, end=1000.0):
    return np.round(np.linspace(start, end, C), 3)


ENVI_CODES = {np.dtype("u1"): 1, np.dtype("i2"): 2, np.dtype("i4"): 3, np.dtype("f4"): 4, np.dtype("f8"): 5,
              np.dtype("c8"): 6, np.dtype("u2"): 12, np.dtype("u4"): 13, np.dtype("i8"): 14, np.dtype("u8"): 15}


def write_envi(base, X, interleave="bsq", byteorder=0, offset=0, data_ext=".raw", wl=None, wl_units="Nanometers",
               extra="", hdr_name=None, compress=False, file_type="ENVI Standard"):
    H, W, C = X.shape
    dt = X.dtype.newbyteorder(">" if byteorder else "<") if X.dtype.itemsize > 1 else X.dtype
    if interleave == "bsq":
        arr = np.transpose(X, (2, 0, 1))
    elif interleave == "bil":
        arr = np.transpose(X, (0, 2, 1))
    else:
        arr = X
    payload = b"\0" * offset + np.ascontiguousarray(arr).astype(dt).tobytes()
    data_path = base + data_ext
    if compress:
        with gzip.open(data_path, "wb") as fh:
            fh.write(payload)
    else:
        with open(data_path, "wb") as fh:
            fh.write(payload)
    lines = ["ENVI", f"samples = {W}", f"lines = {H}", f"bands = {C}", f"header offset = {offset}",
             f"file type = {file_type}", f"data type = {ENVI_CODES[np.dtype(X.dtype.str.lstrip('<>|='))]}",
             f"interleave = {interleave}", f"byte order = {byteorder}"]
    if compress:
        lines.append("file compression = 1")
    if wl is not None:
        lines.append("wavelength units = " + wl_units)
        lines.append("wavelength = {" + ", ".join(f"{v:g}" for v in wl) + "}")
    if extra:
        lines.append(extra)
    hdr = hdr_name or (base + ".hdr")
    with open(hdr, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return hdr, data_path


def build_cases(root: str, big: bool = False) -> List[Case]:
    os.makedirs(root, exist_ok=True)
    cases: List[Case] = []
    J = lambda *p: os.path.join(root, *p)  # noqa: E731

    # ------------------------------------------------------------- NumPy
    X = scene()
    for lay, perm in {"HWC": (0, 1, 2), "CHW": (2, 0, 1), "HCW": (0, 2, 1), "WHC": (1, 0, 2), "CWH": (2, 1, 0), "WCH": (1, 2, 0)}.items():
        p = J(f"npy_{lay}.npy")
        np.save(p, np.transpose(X, perm))
        cases.append(Case(f"npy {lay} (explicit layout)", p, X, load_kwargs={"layout": lay}, layout=lay))
    # heuristic auto-detection on realistic shapes
    for lay, shape in {"HWC": (60, 45, 20), "CHW": (20, 60, 45), "HCW": (60, 20, 45)}.items():
        Y = scene(*{"HWC": (60, 45, 20), "CHW": (60, 45, 20), "HCW": (60, 45, 20)}[lay])
        perm = {"HWC": (0, 1, 2), "CHW": (2, 0, 1), "HCW": (0, 2, 1)}[lay]
        p = J(f"npy_auto_{lay}.npy")
        np.save(p, np.transpose(Y, perm))
        cases.append(Case(f"npy {lay} auto-detected", p, Y, layout=lay))
    for dt in ["uint8", "int8", "uint16", "int16", "uint32", "int32", "int64", "float16", "float32", "float64", ">f4", ">u2", "complex64", "bool"]:
        Y = scene(dtype=np.dtype(dt))
        p = J(f"npy_dtype_{dt.replace('>', 'be_')}.npy")
        np.save(p, Y)
        cases.append(Case(f"npy dtype {dt}", p, Y, load_kwargs={"layout": "HWC"}))
    p = J("npy_fortran.npy")
    np.save(p, np.asfortranarray(X))
    cases.append(Case("npy Fortran-ordered", p, X, load_kwargs={"layout": "HWC"}))
    Y = X.copy()
    Y[3, 4, :] = np.nan
    Y[5, 6, 2] = np.inf
    p = J("npy_nan.npy")
    np.save(p, Y)
    cases.append(Case("npy with NaN/inf", p, Y, load_kwargs={"layout": "HWC"}))
    B = np.stack([scene(seed=k) + k for k in range(4)])  # N, H, W, C
    p = J("npy_NHWC.npy")
    np.save(p, B)
    cases.append(Case("npy 4-D batch NHWC, sample 2", p, B[2], load_kwargs={"extra_index": [2], "layout": "NHWC"}))
    p = J("npy_NCHW.npy")
    np.save(p, np.transpose(B, (0, 3, 1, 2)))
    cases.append(Case("npy 4-D batch NCHW auto", p, B[0], layout="NCHW"))
    G = scene(C=1)[..., 0]
    p = J("npy_2d.npy")
    np.save(p, G)
    cases.append(Case("npy 2-D single band", p, G[..., None], layout="HW"))
    p = J("npy_3band.npy")
    np.save(p, scene(C=3, dtype=np.uint8))
    cases.append(Case("npy 3-band uint8 (RGB-like)", p, scene(C=3, dtype=np.uint8), layout="HWC"))
    p = J("npy_manybands.npy")
    M = scene(40, 30, 600)
    np.save(p, M)
    cases.append(Case("npy 600 bands", p, M, layout="HWC"))
    p = J("npy_line.npy")
    L = scene(1, 384, 50)
    np.save(p, L)
    cases.append(Case("npy single line (1 row)", p, L, load_kwargs={"layout": "HWC"}))
    T2 = scene(23, 17, 11).reshape(-1, 11)
    p = J("npy_pixels_x_bands.npy")
    np.save(p, T2)
    cases.append(Case("npy 2-D pixels×bands reshaped", p, X, load_kwargs={"layout": "PC", "spatial_shape": (23, 17)}))

    # --------------------------------------------------------------- NPZ
    p = J("archive.npz")
    np.savez_compressed(p, data=X, wavelengths=wl_nm(11), gt=np.zeros((23, 17), np.uint8))
    cases.append(Case("npz compressed + wavelengths key", p, X, wl_nm(11), "nm", layout="HWC"))

    # ------------------------------------------------------------ MATLAB
    import scipy.io

    U = scene(dtype=np.uint16)
    p = J("mat_v5.mat")
    scipy.io.savemat(p, {"indian_pines": U, "wavelength": wl_nm(11)[None, :], "gt": np.ones((23, 17), np.uint8)})
    cases.append(Case("mat v5 HWC + wavelength var", p, U, wl_nm(11), "nm", layout="HWC"))
    p = J("mat_v5_compressed.mat")
    scipy.io.savemat(p, {"cube": X}, do_compression=True)
    cases.append(Case("mat v5 compressed", p, X, layout="HWC"))
    p = J("mat_v4.mat")
    scipy.io.savemat(p, {"Y": X.reshape(23, -1).astype(np.float64)}, format="4")
    cases.append(Case("mat v4 (2-D only format)", p, X.reshape(23, -1).astype(np.float64)[..., None], layout="HW"))
    p = J("mat_struct.mat")
    scipy.io.savemat(p, {"S": {"data": X, "info": "x"}})
    cases.append(Case("mat struct field", p, X, layout="HWC"))
    Ymat = X.reshape(-1, 11, order="F").T.copy()  # bands x pixels, MATLAB pixel order
    p = J("mat_unmixing.mat")
    scipy.io.savemat(p, {"Y": Ymat, "nRow": np.array([[23]]), "nCol": np.array([[17]]), "nBand": np.array([[11]])})
    cases.append(Case("mat 2-D bands×pixels + nRow/nCol (unmixing style)", p, X, layout="CP"))
    try:
        import hdf5storage

        p = J("mat_v73.mat")
        hdf5storage.savemat(p, {"cube": U, "wavelength": wl_nm(11)}, format="7.3", matlab_compatible=True,
                            store_python_metadata=False)
        cases.append(Case("mat v7.3 (HDF5, real MATLAB layout)", p, U, wl_nm(11), "nm", layout="CWH"))
        p = J("mat_v73_unmix.mat")
        hdf5storage.savemat(p, {"Y": Ymat, "nRow": np.array([[23.0]]), "nCol": np.array([[17.0]])}, format="7.3",
                            matlab_compatible=True, store_python_metadata=False)
        cases.append(Case("mat v7.3 2-D bands×pixels + nRow/nCol", p, X, layout="CP"))
    except ImportError:
        pass

    # --------------------------------------------------------------- ENVI
    for inter in ("bsq", "bil", "bip"):
        for dt in ("uint8", "int16", "uint16", "int32", "float32", "float64"):
            for bo in (0, 1):
                if dt == "uint8" and bo:
                    continue
                Y = scene(dtype=np.dtype(dt))
                hdr, _ = write_envi(J(f"envi_{inter}_{dt}_bo{bo}"), Y, inter, bo, wl=wl_nm(11))
                cases.append(Case(f"ENVI {inter} {dt} byteorder={bo}", hdr, Y, wl_nm(11), "nm",
                                  layout={"bsq": "CHW", "bil": "HCW", "bip": "HWC"}[inter]))
    for ext in ("", ".img", ".dat", ".bil"):
        hdr, data = write_envi(J(f"envi_ext{ext.replace('.', '_') or '_none'}"), X, "bil", data_ext=ext, wl=wl_nm(11))
        cases.append(Case(f"ENVI data extension '{ext or '(none)'}' opened via header", hdr, X, wl_nm(11), "nm"))
        if ext:
            cases.append(Case(f"ENVI data file '{ext}' opened directly", data, X, wl_nm(11), "nm"))
    hdr, data = write_envi(J("envi_dotted.raw"), X, "bsq", data_ext="", wl=wl_nm(11), hdr_name=J("envi_dotted.raw.hdr"))
    cases.append(Case("ENVI file.raw + file.raw.hdr", data, X, wl_nm(11), "nm"))
    hdr, _ = write_envi(J("envi_offset"), X, "bip", offset=128, wl=wl_nm(11))
    cases.append(Case("ENVI header offset 128", hdr, X, wl_nm(11), "nm"))
    wl_um = wl_nm(11) / 1000
    hdr, _ = write_envi(J("envi_micrometers"), X, "bsq", wl=wl_um, wl_units="Micrometers")
    cases.append(Case("ENVI wavelengths in micrometers", hdr, X, wl_um, "µm"))
    I = scene(dtype=np.int16)
    I[2, 3, :] = -9999
    bbl = np.ones(11, int)
    bbl[[0, 10]] = 0
    hdr, _ = write_envi(J("envi_meta"), I, "bil", wl=wl_nm(11),
                        extra="data ignore value = -9999\nreflectance scale factor = 10000\n"
                              "bbl = {" + ", ".join(map(str, bbl)) + "}\ndefault bands = {9, 5, 2}\n"
                              "fwhm = {" + ", ".join(["10"] * 11) + "}\nband names = {" + ", ".join(f"B{i}" for i in range(11)) + "}")
    cases.append(Case("ENVI with nodata, scale factor, bbl, default bands, fwhm", hdr, I, wl_nm(11), "nm",
                      bad_bands=bbl == 0, nodata=-9999.0, scale=10000.0))
    hdr, _ = write_envi(J("envi_noWL"), X, "bsq", wl=None,
                        extra="band names = {" + ", ".join(f"Band {i + 1} ({w:g} nm)" for i, w in enumerate(wl_nm(11))) + "}")
    cases.append(Case("ENVI wavelengths only in band names", hdr, X, wl_nm(11), ""))
    hdr, _ = write_envi(J("envi_gz"), X, "bsq", wl=wl_nm(11), compress=True)
    cases.append(Case("ENVI gzip-compressed data", hdr, X, wl_nm(11), "nm"))
    lib = scene(9, 1, 40)[:, 0, :]  # 9 spectra x 40 bands
    hdr, _ = write_envi(J("speclib"), lib[:, None, :], "bsq", data_ext=".sli", file_type="ENVI Spectral Library")
    # rewrite header in spectral-library geometry: lines = spectra, samples = bands, bands = 1
    with open(hdr) as fh:
        txt = fh.read()
    txt = txt.replace("samples = 1", "samples = 40").replace("bands = 40", "bands = 1")
    with open(hdr, "w") as fh:
        fh.write(txt)
    with open(J("speclib.sli"), "wb") as fh:
        fh.write(lib.astype("<f4").tobytes())
    cases.append(Case("ENVI spectral library (.sli)", hdr, lib[:, None, :].astype(np.float32)))
    if big:
        Bg = np.memmap(J("envi_big.raw"), dtype="<u2", mode="w+", shape=(3000, 64, 2500))  # BIL
        for i in range(0, 3000, 500):
            rr = np.arange(i, i + 500)[:, None, None]
            Bg[i:i + 500] = ((rr * 3 + np.arange(2500)[None, None, :] + np.arange(64)[None, :, None] * 7) % 4000).astype(np.uint16)
        Bg.flush()
        del Bg
        with open(J("envi_big.hdr"), "w") as fh:
            fh.write("ENVI\nsamples = 2500\nlines = 3000\nbands = 64\nheader offset = 0\ndata type = 12\n"
                     "interleave = bil\nbyte order = 0\n")
        cases.append(Case("ENVI large 3000×2500×64 BIL (915 MB)", J("envi_big.hdr"), None, exact=False))

    # -------------------------------------------------------------- TIFF
    import tifffile

    p = J("tiff_multipage.tif")
    tifffile.imwrite(p, np.transpose(U, (2, 0, 1)))  # one page per band
    cases.append(Case("TIFF multi-page (page per band)", p, U, layout="CHW"))
    p = J("tiff_contig.tif")
    tifffile.imwrite(p, U, planarconfig="contig", photometric="minisblack")
    cases.append(Case("TIFF contiguous samples (YXS)", p, U, layout="HWC"))
    p = J("tiff_compressed.tif")
    tifffile.imwrite(p, np.transpose(X, (2, 0, 1)), compression="zlib", tile=(16, 16))
    cases.append(Case("TIFF zlib + tiled", p, X))
    p = J("ome.ome.tif")
    tifffile.imwrite(p, np.transpose(U, (2, 0, 1)), metadata={"axes": "CYX",
                     "Channel": {"Name": [f"ch{i}" for i in range(11)], "EmissionWavelength": list(wl_nm(11))}}, ome=True)
    cases.append(Case("OME-TIFF with EmissionWavelength", p, U, wl_nm(11), "nm"))
    p = J("imagej.tif")
    tifffile.imwrite(p, np.transpose(U, (2, 0, 1))[:, None].astype(np.uint16), imagej=True, metadata={"axes": "ZCYX"})
    cases.append(Case("ImageJ hyperstack (Z = bands)", p, U))
    try:
        import rasterio
        from rasterio.transform import from_origin

        p = J("geotiff.tif")
        with rasterio.open(p, "w", driver="GTiff", height=23, width=17, count=11, dtype="float32",
                           crs="EPSG:32633", transform=from_origin(500000, 4000000, 30, 30), nodata=-1,
                           compress="deflate", tiled=True, blockxsize=16, blockysize=16) as ds:
            ds.write(np.transpose(X, (2, 0, 1)))
            for i, w in enumerate(wl_nm(11)):
                ds.set_band_description(i + 1, f"Band {i + 1} ({w:g} nm)")
        cases.append(Case("GeoTIFF deflate/tiled + wavelengths in band descriptions", p, X, wl_nm(11), "", nodata=-1.0,
                          layout="CHW", requires=("rasterio",)))
        p = J("geotiff_envitags.tif")
        with rasterio.open(p, "w", driver="GTiff", height=23, width=17, count=11, dtype="uint16") as ds:
            ds.write(np.transpose(U, (2, 0, 1)))
            ds.update_tags(ns="ENVI", wavelength="{" + ",".join(f"{w:g}" for w in wl_um) + "}", wavelength_units="Micrometers")
        cases.append(Case("GeoTIFF with ENVI-domain wavelength metadata", p, U, wl_um, "µm", requires=("rasterio",)))
        p = J("erdas.img")
        with rasterio.open(p, "w", driver="HFA", height=23, width=17, count=11, dtype="float32") as ds:
            ds.write(np.transpose(X, (2, 0, 1)))
        cases.append(Case("ERDAS Imagine .img via GDAL", p, X, requires=("rasterio",)))
    except ImportError:
        pass

    # --------------------------------------------------------- HDF5 / NetCDF
    import h5py

    p = J("generic_chw.h5")
    with h5py.File(p, "w") as f:
        f.create_dataset("data/cube", data=np.transpose(X, (2, 0, 1)), chunks=(1, 23, 17), compression="gzip")
        f.create_dataset("data/wavelengths", data=wl_nm(11))
    cases.append(Case("HDF5 gzip-chunked CHW + wavelengths dataset", p, X, wl_nm(11), "nm", layout="CHW"))
    p = J("emit_like.nc")
    try:
        import netCDF4

        with netCDF4.Dataset(p, "w") as nc:
            nc.createDimension("downtrack", 23)
            nc.createDimension("crosstrack", 17)
            nc.createDimension("bands", 11)
            v = nc.createVariable("reflectance", "f4", ("downtrack", "crosstrack", "bands"), fill_value=-9999.0)
            Xe = X.copy()
            Xe[0, 0, :] = -9999.0
            v[:] = Xe
            g = nc.createGroup("sensor_band_parameters")
            w = g.createVariable("wavelengths", "f4", ("bands",))
            w[:] = wl_nm(11)
            w.units = "nm"
            gw = g.createVariable("good_wavelengths", "f4", ("bands",))
            good = np.ones(11)
            good[5] = 0
            gw[:] = good
        cases.append(Case("NetCDF-4 EMIT-style (dims, groups, fill, good_wavelengths)", p, Xe, wl_nm(11).astype(np.float32),
                          "nm", layout="HWC", nodata=-9999.0, bad_bands=good == 0, exact=True))
    except ImportError:
        pass
    p = J("prisma_like.he5")
    with h5py.File(p, "w") as f:
        f.attrs["List_Cw_Vnir"] = wl_nm(11).astype(np.float32)
        f.attrs["List_Cw_Swir"] = np.linspace(1000, 2500, 7).astype(np.float32)
        f.create_dataset("HDFEOS/SWATHS/PRS_L2D_HCO/Data Fields/VNIR_Cube", data=np.transpose(U, (0, 2, 1)))
    cases.append(Case("HDF-EOS5 PRISMA-style BIL + root wavelength attrs", p, U, wl_nm(11).astype(np.float32), "nm", layout="HCW"))
    p = J("neon_like.h5")
    with h5py.File(p, "w") as f:
        d = f.create_dataset("SITE/Reflectance/Reflectance_Data", data=I)
        d.attrs["Data_Ignore_Value"] = -9999.0
        d.attrs["Scale_Factor"] = 10000.0
        w = f.create_dataset("SITE/Reflectance/Metadata/Spectral_Data/Wavelength", data=wl_nm(11))
        w.attrs["Units"] = "nanometers"
        f.create_dataset("SITE/Reflectance/Metadata/Spectral_Data/FWHM", data=np.full(11, 5.0))
    cases.append(Case("HDF5 NEON AOP-style (ignore value, scale factor)", p, I, wl_nm(11), "nm", nodata=-9999.0, scale=10000.0,
                      layout="HWC"))
    import scipy.io

    p = J("netcdf3.nc")
    with scipy.io.netcdf_file(p, "w") as nc:
        nc.createDimension("band", 11)
        nc.createDimension("y", 23)
        nc.createDimension("x", 17)
        v = nc.createVariable("radiance", "f", ("band", "y", "x"))
        v[:] = np.transpose(X, (2, 0, 1))
        w = nc.createVariable("wavelength", "f", ("band",))
        w[:] = wl_nm(11)
    cases.append(Case("NetCDF-3 classic (band, y, x)", p, X, wl_nm(11).astype(np.float32), "", layout="CHW"))

    # -------------------------------------------------------------- FITS
    try:
        from astropy.io import fits

        p = J("cube.fits")
        hdu = fits.PrimaryHDU(np.transpose(X, (2, 0, 1)))
        hdu.header["CTYPE3"] = "WAVE"
        hdu.header["CUNIT3"] = "Angstrom"
        hdu.header["CRVAL3"] = 4000.0
        hdu.header["CDELT3"] = 600.0
        hdu.header["CRPIX3"] = 1.0
        hdu.writeto(p, overwrite=True)
        cases.append(Case("FITS spectral cube with WCS (Angstrom)", p, X[::-1], np.arange(11) * 600.0 + 4000.0, "Å",
                          layout="CHW", requires=("astropy",)))
    except ImportError:
        pass

    # ------------------------------------------------------ images & stacks
    from PIL import Image

    d = J("stack_wl")
    os.makedirs(d, exist_ok=True)
    for i, w in enumerate(wl_nm(11)):
        Image.fromarray(U[..., i]).save(os.path.join(d, f"scene_{int(w)}nm.png"))
    Image.fromarray(np.zeros((23, 17, 3), np.uint8)).save(os.path.join(d, "preview_rgb.png"))
    cases.append(Case("Folder of 16-bit PNGs (wavelength in filename) + RGB preview ignored", d, U,
                      np.array([int(w) for w in wl_nm(11)], float), "nm"))
    d = J("stack_cave")
    os.makedirs(d, exist_ok=True)
    for i in range(11):
        Image.fromarray(U[..., i]).save(os.path.join(d, f"balloons_ms_{i + 1:02d}.png"))
    cases.append(Case("CAVE-style folder (indexed names, natural sort)", d, U))
    d = J("stack_tif")
    os.makedirs(d, exist_ok=True)
    for i in range(11):
        tifffile.imwrite(os.path.join(d, f"band{i + 1}.tif"), X[..., i])
    cases.append(Case("Folder of float TIFFs band1..band11 (natural sort)", d, X))
    p = J("rgb.png")
    rgb = scene(C=3, dtype=np.uint8)
    Image.fromarray(rgb).save(p)
    cases.append(Case("PNG RGB image", p, rgb, layout="HWC"))
    p = J("gray16.png")
    Image.fromarray(U[..., 0]).save(p)
    cases.append(Case("PNG 16-bit grayscale", p, U[..., :1], layout="HW"))
    p = J("photo.jpg")
    Image.fromarray(rgb).save(p, quality=95)
    cases.append(Case("JPEG RGB", p, rgb, layout="HWC", exact=False))

    # --------------------------------------------- medical & raw binaries
    tv = scene(48, 64, 100).astype(np.float32)  # (rows, cols, bands) as htc returns it
    stored = np.swapaxes(tv, 0, 1)[:, ::-1, :]  # invert htc: swap back, un-flip
    p = J("cube_SpecCube.dat")
    with open(p, "wb") as fh:
        fh.write(np.array(stored.shape, ">i4").tobytes())
        fh.write(np.ascontiguousarray(stored).astype(">f4").tobytes())
    cases.append(Case("TIVITA .dat (medical, big-endian, flipped)", p, tv, np.arange(500, 1000, 5.0), "nm"))
    p = J("headerless.raw")
    with open(p, "wb") as fh:
        fh.write(b"\0" * 64 + np.ascontiguousarray(np.transpose(U, (0, 2, 1))).astype(">u2").tobytes())
    cases.append(Case("Headerless raw (manual geometry, BIL, big-endian, offset)", p, U,
                      load_kwargs={"raw": dict(rows=23, cols=17, bands=11, dtype="uint16", interleave="bil", byteorder=">", offset=64)}))
    p = J("with_sidecar.npy")
    np.save(p, X)
    with open(J("with_sidecar.wavelengths.txt"), "w") as fh:
        fh.write("# band  wavelength(nm)  fwhm\n" + "\n".join(f"{i + 1} {w} 5.0" for i, w in enumerate(wl_nm(11))))
    cases.append(Case("npy + sidecar wavelength text file", p, X, wl_nm(11), "nm"))
    return cases
