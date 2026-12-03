# Changelog

## 2.0.0 — full rewrite for any hyperspectral dataset

### Fixed (problems in 1.x)
* The app did not start on current Dash: `dash.long_callback` and `app.run_server` were removed in Dash 3.
* The app did not start without tkinter (servers, Docker, WSL, Colab, many conda envs); the native folder dialog is replaced by a path box, a server-side file browser and drag-and-drop upload.
* The whole cube was serialised to JSON (`.tolist()`) and sent through the browser on every interaction, which made real scenes (e.g. Houston 2013, 766 MB) unusable. Pixels now stay on the server and are read lazily.
* A folder was selected and the *first* file with the extension was opened silently; you now choose the file.
* `.npy` files were loaded with `allow_pickle=True` (arbitrary code execution from untrusted files); pickles are now refused.
* MATLAB v7.3 (HDF5) files could not be opened.
* ENVI wavelengths were never parsed: the header was only searched for the word "wavelength" and the typed range was used instead.
* "HSD" and "RAW" were offered as formats but not implemented.
* Min–max normalisation: a single NaN blanked the image and one hot pixel crushed the contrast; percentile stretching with NaN handling replaces it.
* Rotation and flips rewrote and re-sent the whole cube, and earlier clicked points no longer matched the image; they are now view transforms.
* The layout had to be chosen by hand for every file; it is now detected from metadata or a tested heuristic.

### Added
* Readers: NPZ, MATLAB v4/v5/v7/v7.3 (structs, 2-D unmixing tables), ENVI (all interleaves, byte orders, offsets, gzip, spectral libraries, full metadata), ERDAS LAN/GIS, TIFF/multi-page/OME/ImageJ, GeoTIFF and any GDAL raster, HDF5/HDF-EOS5/NetCDF-4/NetCDF-3, FITS, image-folder stacks, single images, TIVITA, PyTorch, headerless raw.
* Wavelengths, FWHM, bad bands, no-data and scale factors from metadata, sibling arrays, attributes or sidecar files.
* RGB presets, band-ratio indices, PCA view, region-of-interest statistics, scene and class mean spectra, label overlays, spectrum normalisations, CSV export.
* `hsipreview` command, `hsipreview info`, `python -m hsipreview`, a Python API (`hsipreview.load`), packaging with optional extras.
* Test suite: synthetic format matrix, published-shape layout table, real-data tests, HTTP-level app tests, GitHub Actions on Linux/macOS/Windows.
