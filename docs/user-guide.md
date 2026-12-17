# User guide

## 3D RSM features

```mermaid
flowchart LR
    D["📂 Data<br/>load · crop · beam center"] --> B["🧮 Build<br/>Q / HKL per pixel"]
    B --> R["🧊 Regrid<br/>uniform 3D grid"]
    R --> V["🎨 View<br/>volume rendering"]
    V --> A["🔬 Analyze<br/>slices · cylinder · sphere"]
    V --> E["💾 Export<br/>.vtr · .tiff · .npz"]
```

The left panel is a four-tab accordion that follows the pipeline:

- **Data** — load and prepare
  - Loaders: **CMS** (TIFF directory + angle step) or **ISR** (SPEC file + TIFF frames);
    **CSX** (Bluesky runs from tiled, see [CSX data](csx.md));
    **CDI** (Eiger `*_master.h5` files, see [below](#cdi-eiger-hdf5-data))
  - Server-side file browser (confine it with `VOXEL_DATA_ROOT`)
  - Editable experimental setup (distance, pixel pitch, detector size, beam
    center, energy/wavelength kept in sync), populated from a YAML setup file
  - **View Intensity** to scrub raw detector frames, with a draggable/rotatable
    **ROI** box and a draggable **beam-center** cross
  - **Crop from ROI** re-crops the loaded frames and shifts the beam center;
    the beam center may lie on or outside the cropped edge
![Data tab with the experimental setup](images/rsm-data.jpg)

- **Build** — **Build RSM** computes Q/HKL per pixel, then **Regrid** bins it onto
  a uniform 3D grid (nearest-bin or fuzzy gridder, mean or sum)
  - **Corrections** (optional, off by default; tick to apply per pixel during Build):
    polarization (horizontal fraction, e.g. 0.99) and Lorentz (`rotation`
    1/|e·(s0×s1)| about a chosen lab axis, or `1/sin 2θ`)
  - **Full space**: optional symmetry fill at Regrid (`mirror Qy → −Qy` or
    `Friedel Q → −Q`) to reconstruct the unmeasured half
- **View** — render in Q (Å⁻¹) or HKL with colormap, log intensity, contrast,
  rendering mode (MIP / attenuated MIP / translucent), an editable opacity
  transfer function, and a high-quality attenuated-MIP snapshot; export to
  `.vtr`, grid `.tiff`, or grid + axes `.npz`
- **Analyze** — orthogonal X/Y/Z slices plus cylindrical and spherical sampling
  with position, tilt, opacity and colormap; world axes, outline box, corner
  coordinates and a φ = 0 reference plane

![Orthogonal slices through the RSM volume](images/rsm-slices.jpg)

Each step is its own button; **Stop** cancels a running load/build/regrid.
3D view: left-drag rotate, wheel/right-drag zoom, middle-drag pan.

## CDI (Eiger HDF5) data

Choose **CDI (Eiger HDF5)** as the loader and pick the directory holding the
Dectris Eiger NeXus files (`<run-uid>_<seq>_master.h5` + `_data_00000N.h5`).
The scan range is the master-file sequence number `<seq>`; choosing the
directory pre-selects the first 40.

- Each master file is one rocking point. Its frames (repeated exposures) are
  summed; pixels in the detector pixel mask, or stored as the overflow value
  2³²−1, are set to 0.
- Detector distance, pixel size, beam center, detector size and energy are read
  from the first selected master file; no YAML setup file is needed.
- The goniometer fields in these files are not populated, so enter the rocking
  angle: `th = start + (seq − first selected seq) × step`. Gaps in the sequence
  keep their angular spacing.
- Build defaults: sample axes `z-, y+, x+`, detector axis `z-`, 0-based beam
  center, Q space (identity UB). Change them in the Build tab if your rocking
  axis differs.

```python
from voxel.services.backend import RSMDataLoader_CDI

setup, UB, df = RSMDataLoader_CDI(
    "path/to/raw_data/13", selected_scans=range(415, 455), angle_start=0.0, angle_step=0.01
).load()  # df: scan_number, intensity, th, tth/chi/phi = 0, run, nframes
```

Reading the LZ4/bitshuffle-compressed Eiger data needs `hdf5plugin` (installed
with the environment).

## Tomography

Start the standalone tomography app with `pixi run tomo`. It loads projections,
tilt series or volumes (with angle range), runs a TomoPy pipeline of transforms,
filters and reconstruction operators, and shows the result in 3D and as slices.
The [AI assistant](ai-assistant.md) works there too.

## Command-line options

Options (`pixi run python -m voxel --help`): `--port PORT` (default: auto),
`--host HOST` (default: localhost), `--no-browser`.

## Beam-center estimation

`voxel.services.beam_center.estimate_beam_center(img, mask=None, guess=None, search_radius=None)`
finds the center of the scattering rings by maximizing the share of pixel
variance explained by a purely radial model I(r): coarse grid search on a
downsampled log image, then sub-pixel Nelder-Mead refinement on a band-passed
image with sub-pixel radius binning. Gaps, beam stop, saturation and a user mask
are excluded; partial rings, textured arcs and centers outside the detector are
supported. It returns row/col, a reliability flag, uncertainty and ring radii
(synthetic tests: < 0.2 px error).


---

[← Documentation index](README.md) · [Project README](../README.md)
