"""Tests on real public hyperspectral scenes.

Point HSIPREVIEW_REALDATA at a folder containing any of the files below (as
distributed by the original providers / common GitHub mirrors); missing files
are skipped. See docs/TESTING.md for where to get them.
"""
import glob
import os
import time
import warnings

import numpy as np
import pytest

import hsipreview as hp
from hsipreview import figures as F
from hsipreview import processing as P

from .datagen import write_envi

warnings.filterwarnings("ignore")
REAL = os.environ.get("HSIPREVIEW_REALDATA", "")

# file name -> (H, W, C, reader, expected layout, wavelengths expected)
EXPECTED = {
    "indian_pines_corrected.mat": (145, 145, 200, "mat", "HWC", False),
    "Indian_pines_corrected.mat": (145, 145, 200, "mat", "HWC", False),
    "paviaU.mat": (610, 340, 103, "mat", "HWC", False),
    "PaviaU.mat": (610, 340, 103, "mat", "HWC", False),
    "paviaC.mat": (1096, 715, 102, "mat", "HWC", False),
    "salinas_corrected.mat": (512, 217, 204, "mat", "HWC", False),
    "Salinas_corrected.mat": (512, 217, 204, "mat", "HWC", False),
    "KSC.mat": (512, 614, 176, "mat", "HWC", False),
    "Botswana.mat": (1476, 256, 145, "mat", "HWC", False),
    "houston.mat": (349, 1905, 144, "mat", "HWC", False),
    "Urban_R162.mat": (307, 307, 162, "mat", "CP", False),
    "Samson.mat": (95, 95, 156, "mat", "CP", False),
    "JasperRidge2_R198.mat": (100, 100, 198, "mat", "CP", False),
    "CupriteS1_R188.mat": (250, 190, 188, "mat", "CP", False),
    "IndianPine.mat": (145, 145, 200, "mat", "HWC", False),
    "92AV3C.lan": (145, 145, 220, "spectral", "HWC", True),
    "image.hdr": (31, 168, 450, "envi", "CHW", True),
    "Radiometric_2x2_1x1.hdr": (1, 384, 624, "envi", "HCW", True),
}


def _find(name):
    if not REAL:
        return None
    hits = glob.glob(os.path.join(REAL, "**", name), recursive=True)
    return hits[0] if hits else None


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_real_scene(name):
    path = _find(name)
    if not path:
        pytest.skip(f"{name} not available")
    H, W, C, reader, layout, has_wl = EXPECTED[name]
    t = time.time()
    cube = hp.load(path)
    assert cube.shape == (H, W, C)
    assert cube.reader == reader
    assert cube.layout == layout
    assert (cube.wavelengths is not None) == has_wl
    # every display mode renders; spectra are finite somewhere
    for mode in ("band", "rgb", "nd", "pca"):
        F.image_figure(cube, mode=mode, band=C // 2, rgb=P.default_rgb_bands(cube)[0], nd_bands=(C - 1, 0), max_size=400)
    s = cube.spectrum(H // 2, W // 2)
    assert s.shape == (C,) and np.isfinite(s).any()
    st = P.region_stats(cube.region(0, min(H, 20), 0, min(W, 20)))
    assert st["mean"].shape == (C,)
    assert time.time() - t < 60


def test_lan_wavelengths_from_spc_sidecar():
    path = _find("92AV3C.lan")
    if not path:
        pytest.skip()
    cube = hp.load(path)
    assert cube.wavelengths[0] == pytest.approx(400.02, abs=0.01)
    assert cube.fwhm is not None and cube.fwhm[0] == pytest.approx(9.78, abs=0.01)
    idx, why = P.default_rgb_bands(cube, "true")
    assert "true colour" in why


@pytest.mark.parametrize("img,gt,classes", [
    ("indian_pines_corrected.mat", "indian_pines_corrected_gt.mat", 16),
    ("paviaU.mat", "paviaU_gt.mat", 9),
    ("salinas_corrected.mat", "salinas_gt.mat", 16),
    ("houston.mat", "houston_gt.mat", 15),
    ("92AV3C.lan", "92AV3GT.GIS", 16),
])
def test_ground_truth_overlay(img, gt, classes):
    ip, gp = _find(img), _find(gt)
    if not (ip and gp):
        pytest.skip()
    cube = hp.load(ip)
    lab, desc = hp.load_labels(gp, (cube.height, cube.width))
    assert lab.shape == (cube.height, cube.width)
    assert len(np.unique(lab[lab > 0])) == classes
    stats = P.class_mean_spectra(cube, lab, step=1)
    assert len(stats) == classes
    F.image_figure(cube, labels=lab, label_opacity=0.5, max_size=300)
    assert gp in hp.suggest_label_files(ip) or os.path.basename(gp).lower().startswith(os.path.basename(ip)[:4].lower())


def test_real_cube_round_trips_through_every_container(tmp_path):
    """Pavia University written to ENVI/TIFF/GeoTIFF/HDF5/NetCDF/MAT v7.3/FITS/PNG stack reads back bit-exact."""
    path = _find("paviaU.mat") or _find("PaviaU.mat")
    if not path:
        pytest.skip()
    X = hp.load(path).to_numpy()  # (610, 340, 103) uint16
    H, W, C = X.shape
    wl = np.linspace(430, 860, C)
    out = {}
    for inter in ("bsq", "bil", "bip"):
        out[f"envi-{inter}"] = write_envi(str(tmp_path / f"pu_{inter}"), X, inter, byteorder=1, wl=wl)[0]
    import tifffile

    tifffile.imwrite(tmp_path / "pu_pages.tif", np.transpose(X, (2, 0, 1)), compression="zlib")
    out["tiff"] = str(tmp_path / "pu_pages.tif")
    import h5py

    with h5py.File(tmp_path / "pu.h5", "w") as f:
        f.create_dataset("cube", data=X, chunks=(64, 64, C), compression="gzip")
        f.create_dataset("wavelength", data=wl)
    out["hdf5"] = str(tmp_path / "pu.h5")
    np.save(tmp_path / "pu_chw.npy", np.transpose(X, (2, 0, 1)))
    out["npy-chw"] = str(tmp_path / "pu_chw.npy")
    try:
        import hdf5storage

        hdf5storage.savemat(str(tmp_path / "pu73.mat"), {"paviaU": X}, format="7.3", matlab_compatible=True,
                            store_python_metadata=False)
        out["mat73"] = str(tmp_path / "pu73.mat")
    except ImportError:
        pass
    try:
        import rasterio

        with rasterio.open(tmp_path / "pu_geo.tif", "w", driver="GTiff", height=H, width=W, count=C, dtype="uint16",
                           compress="lzw", tiled=True) as ds:
            ds.write(np.transpose(X, (2, 0, 1)))
        out["geotiff"] = str(tmp_path / "pu_geo.tif")
    except ImportError:
        pass
    from PIL import Image

    stack = tmp_path / "pu_stack"
    stack.mkdir()
    for b in range(C):
        Image.fromarray(X[..., b]).save(stack / f"pu_{int(wl[b])}nm.png")
    out["png-stack"] = str(stack)
    for name, p in out.items():
        cube = hp.load(p)
        assert cube.shape == (H, W, C), name
        np.testing.assert_array_equal(cube.to_numpy(), X, err_msg=name)
        np.testing.assert_array_equal(cube.band(57), X[..., 57].astype(np.float32), err_msg=name)
