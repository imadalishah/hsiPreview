#  Hyperspectral Imaging (HSI) Preview - open and inspect any hyperspectral cube

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![tests](https://github.com/imadalishah/hsiPreview/actions/workflows/tests.yml/badge.svg)](https://github.com/imadalishah/hsiPreview/actions/workflows/tests.yml)
![Visitors](https://komarev.com/ghpvc/?username=imadalishah-HSI-Preview&label=Views&color=blue)



hsiPreview is a quick, browser-based viewer for hyperspectral and multispectral images. Point it at a file and it
works out the format, the dimension order and the wavelengths, then lets you browse bands, build colour
composites, compare pixel and region spectra and overlay ground-truth labels. It is built for researchers in
any HSI domain — remote sensing, agriculture and food, medical imaging, microscopy, art and heritage, astronomy, and
deep-learning benchmarks — and it also gives you a one-line Python loader for the same formats.

![Indian Pines with ground-truth overlay, class mean spectra and a region of interest](docs/images/overview_labels.png)

## Install

```bash
pip install "hsipreview[all] @ git+https://github.com/imadalishah/hsiPreview"
```

or from a clone:

```bash
git clone https://github.com/imadalishah/hsiPreview.git
cd hsiPreview
pip install -e ".[all]"        # or: pip install -r requirements.txt
```

`[all]` adds rasterio (GeoTIFF/GDAL formats), astropy (FITS) and imagecodecs (compressed TIFF). The core install
(`pip install .`) already reads MATLAB, NumPy, ENVI, ERDAS, TIFF, HDF5/NetCDF and image folders.

## Run

```bash
hsipreview                                   # opens the viewer in your browser
hsipreview /data/Indian_pines_corrected.mat  # ...and loads a file straight away
python dashboard.py /data/scene.hdr          # same thing, from a clone
```

On a **remote server / HPC node**, start it with `hsipreview --no-browser --port 8050` and connect with an SSH
tunnel (`ssh -L 8050:localhost:8050 user@server`), then open <http://localhost:8050>. Use `--host 0.0.0.0` only on a
trusted network: anyone who can reach the port can read files the server can read.

Command-line helpers:

```bash
hsipreview info scene.hdr          # what the reader sees: shape, layout and why, wavelengths, no-data...
hsipreview info cube.mat --json
hsipreview formats                 # list supported formats
```

## Supported formats

| Format | Extensions | What is read besides pixels |
|---|---|---|
| MATLAB v4–v7 | `.mat` | picks the largest cube; wavelength vectors (`wavelength`, `wl`, `lambda`…); structs; 2-D *bands × pixels* tables reshaped with `nRow`/`nCol` (unmixing datasets) |
| MATLAB v7.3 | `.mat` (HDF5) | read lazily; MATLAB's transposed storage handled automatically |
| NumPy | `.npy`, `.npz` | memory-mapped `.npy`; arrays named like wavelengths inside `.npz` |
| ENVI | `.hdr` + `.raw .img .dat .bsq .bil .bip .sli …` or no extension | BSQ/BIL/BIP, both byte orders, header offset, gzip, spectral libraries; `wavelength`, `fwhm`, `wavelength units`, `bbl`, `data ignore value`, `reflectance scale factor`, `default bands`, `band names` |
| ERDAS / AVIRIS | `.lan`, `.gis` (+ `.spc`) | band calibration from `.spc` sidecar |
| TIFF family | `.tif .tiff` | multi-page stacks, contiguous samples, tiled/compressed, OME-TIFF (emission wavelengths), ImageJ hyperstacks |
| GeoTIFF & GDAL | `.tif`, `.img`, `.jp2`, `.vrt`, … | CRS, no-data, wavelengths from band descriptions, ENVI or GDAL `IMAGERY` metadata (needs `rasterio`) |
| HDF5 / HDF-EOS5 / NetCDF-4 | `.h5 .hdf5 .he5 .nc` | dataset picker; dimension names → layout; wavelength / FWHM / good-band datasets or attributes; `_FillValue`, `Data_Ignore_Value`, `Scale_Factor` (EMIT-, PRISMA- and NEON-AOP-style files) |
| NetCDF-3 | `.nc` | dimension names, fill and scale attributes |
| FITS | `.fits .fit .fts` | spectral WCS (`CTYPE/CRVAL/CDELT/CUNIT`), `BLANK`; north-up orientation (needs `astropy`) |
| Image folders | a directory | one single-band image per band (PNG/TIFF/JPG, 8/16-bit/float), natural sort, wavelengths parsed from names like `scene_550nm.png`; RGB previews ignored (CAVE-style) |
| Single images | `.png .jpg .bmp` | treated as 1- or 3-band cubes |
| TIVITA (medical) | `.dat` | big-endian cube with shape header, 500–995 nm |
| PyTorch | `.pt .pth` | tensors or dicts of tensors, loaded with `weights_only=True` (needs `torch`) |
| Raw binary | anything | enter rows, cols, bands, data type, interleave, byte order and offset under **Advanced** |

Wavelengths can also come from a sidecar file next to the data (`<name>.wavelengths.txt`, `.spc`, `.wvl`,
`wavelengths.csv`, …), a file you choose, or a first/last value you type in.

## Dimension order (layout)

Cubes are stored as `(rows, cols, bands)`, `(bands, rows, cols)`, `(rows, bands, cols)`, with a leading batch axis,
or as a 2-D pixel table. hsiPreview takes the layout from the file's metadata when it has any (ENVI interleave,
NetCDF dimension names, TIFF axes, FITS WCS, a wavelength vector whose length matches one axis). Otherwise it uses a
shape heuristic that gets all 41 reference shapes in [`tests/test_layout.py`](tests/test_layout.py) right: the
published benchmark scenes (Indian Pines, Pavia, Salinas, KSC, Botswana, Houston, Chikusei, WHU-Hi, CAVE, Harvard,
KAUST, ARAD, HSI-Drive, PRISMA …) plus PyTorch tensors, patch batches and push-broom strips. The info bar always says *which* layout was used and *why*; if it is wrong, pick
another under **Advanced › Dimension order** (letters: `H` rows, `W` cols, `C` bands, `N` sample index).

## What you can do in the viewer

* **Single band** with colour map, percentile stretch and gamma; step with ◀ ▶, the slider, a band number or a wavelength, or click the spectrum plot.
* **RGB composites**: true colour (≈640/550/460 nm), colour-infrared, SWIR, the file's default bands, or any three bands.
* **Band ratio / index**: any normalized difference, with NDVI, NDWI, NDRE, NBR and NDSI presets placed by wavelength.
* **PCA false colour** for a quick look at structure in any cube, with explained variance.
* **Spectra**: click pixels; draw rectangles (toolbar ▭) for region mean ± std; whole-scene mean; per-class mean ± std from a label map. View them raw, min-max, L2 or SNV normalised, against wavelength or band number, with bad bands hidden.
* **Labels / masks**: overlay any ground-truth map (`.mat`, `.png`, `.tif`, ERDAS `.gis`, …); matching files such as `Indian_pines_gt.mat` are suggested automatically.
* **Orientation**: flip and rotate views; coordinates stay those of the stored data.
* **Export** spectra to CSV (with wavelength, FWHM and bad-band columns) and any view to PNG.
* **Large files**: pixels stay on the server and are read lazily (memory maps / HDF5 slicing). Only a decimated view goes to the browser, so a 915 MB ENVI cube opens in milliseconds and renders a band in about 0.15 s.
* Light and dark themes, file browser, drag-and-drop upload, no-data masking, scale factors.

| PCA view, rotated, dark theme | ENVI cube with SWIR spectra |
|---|---|
| ![](docs/images/pca_dark.png) | ![](docs/images/envi_rgb.png) |

## Python API

```python
import hsipreview as hp

cube = hp.load("Indian_pines_corrected.mat")      # any supported format
print(cube)                                        # shape, layout (and why), reader, wavelength range
cube.shape                                         # (rows, cols, bands)
cube.wavelengths, cube.wavelength_units, cube.fwhm, cube.bad_bands
band = cube.band(50)                               # float32, no-data -> NaN, scale factor applied
spec = cube.spectrum(70, 80)                       # one pixel
roi = cube.region(10, 40, 20, 60)                  # (n_pixels, bands)
arr = cube.to_numpy()                              # full (H, W, C) array, raw dtype

hp.load("cube.npy", layout="CHW")                  # override the dimension order
hp.load("batch.npy", layout="NCHW", extra_index=[7])
hp.load("Urban.mat")                               # 2-D bands x pixels + nRow/nCol -> 307 x 307 x 162
hp.load("frame.raw", raw=dict(rows=512, cols=640, bands=224, dtype="uint16", interleave="bil"))
hp.load("scene.npy", wavelength_range=(400, 1000)) # or wavelengths=[...], wavelength_file="wl.txt"
labels, desc = hp.load_labels("Indian_pines_gt.mat", cube.shape[:2])
```

The figure builders in `hsipreview.figures` return ordinary Plotly figures, so you can use them in notebooks.
You can also run the whole app inside Jupyter: `from hsipreview.app import create_app; create_app("cube.mat").run(jupyter_mode="inline")`.

## Testing

Every reader is checked against ground truth across formats, layouts, data types, byte orders, interleaves and
sizes (110 synthetic cases, all **bit-exact**), on 41 reference dataset shapes, and on 18 real public scenes,
including a round trip of real Pavia University data through ten containers. See [docs/COMPATIBILITY.md](docs/COMPATIBILITY.md) for the full results table and
[docs/TESTING.md](docs/TESTING.md) to run it yourself.

```bash
pip install -e ".[all,test]"
pytest                                             # synthetic matrix + layout + app tests
HSIPREVIEW_REALDATA=/path/to/scenes pytest tests/test_real_data.py
HSIPREVIEW_BIG=1 pytest -k big                     # ~1 GB lazy-loading test
```

## Troubleshooting

* **Image looks scrambled or striped** → wrong dimension order: choose another under *Advanced › Dimension order*.
* **No wavelengths** → put a `<name>.wavelengths.txt` (one value per line, or `index wavelength fwhm`) next to the file, choose a wavelength file, or type the first/last wavelength.
* **“requires the 'imagecodecs' package”** → `pip install imagecodecs` or `pip install rasterio`.
* **Unknown binary file** → if it has a header, keep the `.hdr` next to it; otherwise fill in *Advanced › Headerless raw binary*.
* **Very large uploads** → drag-and-drop sends the file through the browser; for big files type the path or use the file browser.

## Contributing

Bug reports with a sample file (or `hsipreview info file --json` output) are very welcome. To add a format, write a
reader returning an `Opened` record in `hsipreview/io.py`, register it in `READERS`, and add a case to
`tests/datagen.py`.

## Acknowledgements

Screenshots use the AVIRIS Indian Pines scene (Baumgardner, Biehl & Landgrebe, Purdue University Research Repository,
doi:10.4231/R7RX991C, via the Spectral Python sample data), the ROSIS Pavia University scene (courtesy of P. Gamba,
University of Pavia), and the rock-sample ENVI test image distributed with [hylite](https://github.com/hifexplo/hylite).

