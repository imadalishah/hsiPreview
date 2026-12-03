# Testing hsiPreview

```bash
pip install -e ".[all,test]"
pytest                       # ~200 tests, < 15 s
```

| Test file | What it checks |
|---|---|
| `tests/test_formats.py` | 110 generated files (see `tests/datagen.py`) covering every reader × layout × dtype × byte order × interleave, NaN/inf, no-data, scale factors, bad bands, sidecars, batches, 2-D tables, single lines and 600-band cubes. Each must read back **bit-exact** (except lossy JPEG), with the expected layout and wavelengths, and every display mode must render. |
| `tests/test_layout.py` | Layout auto-detection on 41 reference shapes (published benchmark scenes, tensors, patches, strips). |
| `tests/test_real_data.py` | Real public scenes (skipped unless `HSIPREVIEW_REALDATA` is set), ground-truth overlays and class statistics, and a round trip of real Pavia University data through ten containers. |
| `tests/test_app.py` | Dash layout and dependency endpoints, the load callback over HTTP, the CLI, and processing edge cases. |

Optional:

```bash
HSIPREVIEW_BIG=1 pytest -k big           # writes a 915 MB ENVI cube and checks lazy reads stay fast
python scripts/compat_report.py --real /path/to/scenes   # regenerates docs/COMPATIBILITY.md
```

## Getting the real scenes

These GitHub mirrors contain the files used by `tests/test_real_data.py`:

```bash
mkdir realdata && cd realdata
git clone --depth 1 https://github.com/spectralpython/sample-data              # Indian Pines (ERDAS .lan + .spc + GT .GIS)
git clone --depth 1 https://github.com/gokriznastic/HybridSN                   # Indian Pines, Pavia U, Salinas (.mat + GT)
git clone --depth 1 https://github.com/mhaut/HSI-datasets                      # + KSC, Botswana, Houston 2013, Pavia C, unmixing scenes
(cd HSI-datasets/Classification && python join_dsets.py)                     # re-assembles the split KSC/Houston/Pavia C files
git clone --depth 1 https://github.com/hifexplo/hylite                         # ENVI test image + FENIX calibration frame
cd .. && HSIPREVIEW_REALDATA=$PWD/realdata pytest tests/test_real_data.py
```

Please cite the original data providers when you use these scenes.

## Manual UI check

`hsipreview --no-browser` then open http://127.0.0.1:8050. A quick tour: load a scene, step through bands, switch to
RGB / index / PCA, click pixels, draw a rectangle, load the matching `_gt` file, press *Class mean spectra*, export CSV,
rotate, toggle the theme.
