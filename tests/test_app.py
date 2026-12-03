"""Smoke tests for the Dash app, CLI and processing helpers (no browser needed)."""
import json
import os

import numpy as np
import pytest

import hsipreview as hp
from hsipreview import processing as P
from hsipreview.cli import main as cli_main

from .test_formats import ROOT


def test_app_serves_layout_and_dependencies():
    from hsipreview.app import create_app

    app = create_app(initial_path=os.path.join(ROOT, "mat_v5.mat"))
    client = app.server.test_client()
    assert client.get("/").status_code == 200
    lay = client.get("/_dash-layout")
    assert lay.status_code == 200 and b"load-btn" in lay.data
    deps = client.get("/_dash-dependencies").get_json()
    outputs = {d["output"] for d in deps}
    assert any("image.figure" in o for o in outputs)


def test_load_callback_over_http():
    """Drive the real load + render callbacks through Dash's HTTP endpoint."""
    from hsipreview.app import CUBES, create_app

    app = create_app()
    client = app.server.test_client()
    deps = client.get("/_dash-dependencies").get_json()
    dep = next(d for d in deps if "cube-id.data" in d["output"] and d["inputs"][0]["id"] == "load-btn")
    path = os.path.join(ROOT, "envi_bil_uint16_bo1.hdr")
    state_vals = {"path": path, "reader": "auto", "layout": "auto", "extra-index": 0, "pixel-order": "auto",
                  "wl-unit": "nm", "raw-dtype": "uint16", "raw-interleave": "bil", "raw-byteorder": "<", "raw-offset": 0}
    payload = {
        "output": dep["output"], "outputs": [{"id": o.split(".")[0].lstrip("."), "property": o.split(".")[-1]} for o in dep["output"].strip(".").split("...")],
        "inputs": [{"id": i["id"], "property": i["property"], "value": 1 if i["id"] == "load-btn" else None} for i in dep["inputs"]],
        "state": [{"id": s["id"], "property": s["property"], "value": state_vals.get(s["id"])} for s in dep["state"]],
        "changedPropIds": ["load-btn.n_clicks"],
    }
    r = client.post("/_dash-update-component", json=payload)
    assert r.status_code == 200, r.data[:500]
    resp = r.get_json()["response"]
    cid = resp["cube-id"]["data"]
    cube = CUBES.get(cid)
    assert cube is not None and cube.shape == (23, 17, 11)
    assert resp["band"]["max"] == 10


def test_cli_info_json(capsys):
    assert cli_main(["info", os.path.join(ROOT, "envi_meta.hdr"), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["shape_HWC"] == [23, 17, 11] and out["bad_bands"] == 2


def test_robust_limits_edge_cases():
    assert P.robust_limits(np.full((4, 4), np.nan)) == (0.0, 1.0)
    lo, hi = P.robust_limits(np.ones((4, 4)))
    assert hi > lo
    lo, hi = P.robust_limits(np.array([0, 1, 2, 1e9]), 0, 100)
    assert hi == 1e9


def test_rgb_presets_follow_wavelengths():
    cube = hp.load(os.path.join(ROOT, "mat_v5.mat"))  # 400..1000 nm, 11 bands
    (r, g, b), why = P.default_rgb_bands(cube, "true")
    wl = cube.wavelengths
    assert abs(wl[r] - 640) <= 30 and abs(wl[g] - 550) <= 30 and abs(wl[b] - 460) <= 30
    (r, g, b), why = P.default_rgb_bands(cube, "swir")
    assert "does not cover" in why
    cube2 = hp.load(os.path.join(ROOT, "envi_meta.hdr"))
    assert P.default_rgb_bands(cube2, "header")[0] == (8, 4, 1)  # ENVI default bands are 1-based


def test_nodata_and_scale_applied_on_read():
    cube = hp.load(os.path.join(ROOT, "envi_meta.hdr"))
    raw = cube.to_numpy()
    band = cube.band(3)
    assert np.isnan(band[2, 3])
    np.testing.assert_allclose(band[0, 0], raw[0, 0, 3] / 10000.0, rtol=1e-6)


def test_region_is_decimated_for_huge_rois():
    cube = hp.load(os.path.join(ROOT, "npy_manybands.npy"))
    spectra = cube.region(0, 40, 0, 30, max_pixels=100)
    assert spectra.shape[1] == 600 and spectra.shape[0] <= 200


def test_pca_handles_nan_pixels():
    cube = hp.load(os.path.join(ROOT, "npy_nan.npy"), layout="HWC")
    scores, ev = P.pca_image(cube, 1)
    assert scores.shape[:2] == cube.shape[:2] and np.isnan(scores[3, 4]).all() and ev[0] > 0


def test_errors_are_friendly(tmp_path):
    p = tmp_path / "notes.txt"
    p.write_text("hello")
    with pytest.raises(hp.HSIReadError):
        hp.load(str(p))
    with pytest.raises(hp.HSIReadError, match="not found"):
        hp.load(str(tmp_path / "missing.mat"))
    obj = tmp_path / "obj.npy"
    np.save(obj, np.array([{"a": 1}], dtype=object), allow_pickle=True)
    with pytest.raises(hp.HSIReadError, match="pickled"):
        hp.load(str(obj))
    with pytest.raises(hp.HSIReadError, match="layout|letters"):
        hp.load(os.path.join(ROOT, "npy_HWC.npy"), layout="HWCN")
