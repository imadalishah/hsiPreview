"""Format x layout x dtype matrix: every reader must return exactly the ground-truth cube."""
import importlib
import os
import warnings

import numpy as np
import pytest

import hsipreview as hp
from hsipreview import figures as F
from hsipreview import processing as P

from .datagen import build_cases

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = os.environ.get("HSIPREVIEW_TESTDATA", os.path.join(os.path.dirname(__file__), "_data"))
BIG = os.environ.get("HSIPREVIEW_BIG", "0") == "1"
CASES = build_cases(ROOT, big=BIG)


def _available(mods):
    for m in mods:
        try:
            importlib.import_module(m)
        except ImportError:
            return False
    return True


@pytest.mark.parametrize("case", CASES, ids=[c.name for c in CASES])
def test_reader_matrix(case):
    if not _available(case.requires):
        pytest.skip(f"needs {case.requires}")
    cube = hp.load(case.path, **case.load_kwargs)
    H, W, C = cube.shape
    if case.truth is not None:
        truth = case.truth
        assert cube.shape == truth.shape, f"shape {cube.shape} != {truth.shape}"
        got = cube.to_numpy()
        if case.exact:
            np.testing.assert_array_equal(got, truth)
        else:
            assert np.mean(np.abs(got.astype(float) - truth.astype(float))) < 20  # lossy JPEG
        # lazy accessors agree with the full read
        b = C // 2
        np.testing.assert_array_equal(cube.view.read(None, None, b), got[:, :, b])
        np.testing.assert_array_equal(cube.view.read(H // 2, W // 3, None), got[H // 2, W // 3, :])
        np.testing.assert_array_equal(cube.view.read(slice(0, H, 3), slice(1, W, 2), [0, C - 1]),
                                      got[0:H:3, 1:W:2][:, :, [0, C - 1]])
    if case.layout:
        assert cube.layout == case.layout, f"layout {cube.layout} ({cube.metadata.get('layout_reason')})"
    if case.wavelengths is not None:
        assert cube.wavelengths is not None, "wavelengths not found"
        np.testing.assert_allclose(cube.wavelengths, case.wavelengths, rtol=1e-5)
        if case.wl_unit:
            assert cube.wavelength_units == case.wl_unit
    if case.bad_bands is not None:
        np.testing.assert_array_equal(cube.bad_bands, case.bad_bands)
    if case.nodata is not None:
        assert cube.nodata == case.nodata
        band = cube.band(0)
        if case.truth is not None:
            assert np.isnan(band[case.truth[..., 0] == case.nodata]).all()
    if case.scale is not None:
        assert cube.scale_factor == case.scale


@pytest.mark.parametrize("case", [c for c in CASES if c.truth is not None][::3], ids=lambda c: c.name)
def test_all_display_modes_render(case):
    if not _available(case.requires):
        pytest.skip()
    cube = hp.load(case.path, **case.load_kwargs)
    C = cube.bands
    for mode in ("band", "rgb", "nd", "pca"):
        for orient in ({}, {"transpose": True, "flip_x": True}):
            fig = F.image_figure(cube, mode=mode, band=C - 1, rgb=P.default_rgb_bands(cube)[0], nd_bands=(C - 1, 0),
                                 orientation=orient, max_size=16)
            assert len(fig.data) >= 1
    spectra = [{"kind": "pixel", "label": "p", "mean": cube.spectrum(0, 0), "row": 0, "col": 0},
               {"kind": "roi", "label": "r", **P.region_stats(cube.region(0, cube.height, 0, cube.width)),
                "r0": 0, "r1": 2, "c0": 0, "c1": 2}]
    for norm in ("raw", "minmax", "l2", "snv"):
        F.spectra_figure(cube, spectra, band=0, norm=norm)


def test_big_envi_is_lazy_and_fast():
    if not BIG:
        pytest.skip("set HSIPREVIEW_BIG=1")
    import time

    cube = hp.load(os.path.join(ROOT, "envi_big.hdr"))
    assert cube.shape == (3000, 2500, 64)
    t = time.time()
    fig = F.image_figure(cube, mode="band", band=10, max_size=800)
    spec = cube.spectrum(2999, 2499)
    assert time.time() - t < 10
    assert spec.shape == (64,)
    assert isinstance(cube.view.source, np.memmap)
