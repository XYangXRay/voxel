# Voxel

A browser-based tool for reconstructing and exploring 3D reciprocal-space maps
(RSMs) and tomography data. Built with [Trame](https://kitware.github.io/trame/)
and VTK, with a native Rust core for reciprocal-space conversion and gridding,
and an optional AI assistant (any OpenAI-compatible LLM server, e.g. Qwen on
vLLM) that can drive the workflow and analyze the data.

- **Voxel → 3D RSM**: `pixi run start`
- **Voxel → Tomography**: `pixi run tomo`

## 3D RSM features

The left panel is a four-tab accordion that follows the pipeline:

- **Data** — load and prepare
  - Loaders: **CMS** (TIFF directory + angle step) or **ISR** (SPEC file + TIFF frames);
    **CSX** (`RSMDataLoader_CSX`, Python API): Bluesky runs from tiled, see below
  - Server-side file browser (confine it with `VOXEL_DATA_ROOT`)
  - Editable experimental setup (distance, pixel pitch, detector size, beam
    center, energy/wavelength kept in sync), populated from a YAML setup file
  - **View Intensity** to scrub raw detector frames, with a draggable/rotatable
    **ROI** box and a draggable **beam-center** cross
  - **Crop from ROI** re-crops the loaded frames and shifts the beam center;
    the beam center may lie on or outside the cropped edge
- **Build** — **Build RSM** computes Q/HKL per pixel, then **Regrid** bins it onto
  a uniform 3D grid (nearest-bin or fuzzy gridder, mean or sum)
  - **Corrections** applied per pixel during Build: polarization (horizontal
    fraction, e.g. 0.99) and Lorentz (`rotation` 1/|e·(s0×s1)| about a chosen
    lab axis, or `1/sin 2θ`)
  - **Full space**: optional symmetry fill at Regrid (`mirror Qy → −Qy` or
    `Friedel Q → −Q`) to reconstruct the unmeasured half
- **View** — render in Q (Å⁻¹) or HKL with colormap, log intensity, contrast,
  rendering mode (MIP / attenuated MIP / translucent), an editable opacity
  transfer function, and a high-quality attenuated-MIP snapshot; export to
  `.vtr`, grid `.tiff`, or grid + axes `.npz`
- **Analyze** — orthogonal X/Y/Z slices plus cylindrical and spherical sampling
  with position, tilt, opacity and colormap; world axes, outline box, corner
  coordinates and a φ = 0 reference plane

Each step is its own button; **Stop** cancels a running load/build/regrid.
3D view: left-drag rotate, wheel/right-drag zoom, middle-drag pan.

## AI assistant

Click **💬 Ask Assistant** (top right) to open a draggable, resizable chat panel.
Replies render as Markdown. The assistant can:

- **Run the workflow** — set any UI parameter, load / build / regrid / view /
  crop / export, toggle layers, and browse directories
  (e.g. *"load CMS data from ~/data/run5 scans 10-40, build, regrid 200 and show it"*)
- **Look at the data** (`view_image`) — a snapshot of the current view, a detector
  frame, or the max over all frames is sent to a vision-capable model and shown in the chat
- **Measure the data** (`analyze_data`) — exact statistics, saturation hint, the
  brightest peaks with centroid, FWHM and integrated intensity (pixels for frames,
  Qx/Qy/Qz or H/K/L for the volume), and box integration
- **Find the beam center** (`find_beam_center`) — fits the center of the SAXS/WAXS
  rings (see below) and applies it only when the result is reliable
- **Run Python** (`run_python`, or type `/py <code>` yourself) in an **OS sandbox**
  (see below)

The same assistant is available in **Tomography** (`pixi run tomo`). There it can
open data (projections, tilt series, volumes, with angle range), list and add
pipeline operations (transforms, filters, reconstruction), edit their
parameters, enable/disable, reorder or remove them, run the pipeline or
reconstruction, adjust the 3D/slice display, and use `view_image` /
`analyze_data` / `run_python` on the projections and reconstructed volume
(e.g. *"load ~/data/prj.npy over 0-180°, add a gridrec reconstruction, run it and
show me the middle slice"*).

### Connecting the LLM

The assistant talks to an OpenAI-compatible endpoint, by default
`http://localhost:8000/v1`. For a remote server, forward the port:

```bash
ssh -N -L 8000:localhost:8000 user@remote-host
```

For tool calling and image analysis with vLLM, start the server with e.g.
`--enable-auto-tool-choice --tool-call-parser <parser> --limit-mm-per-prompt '{"image": 4}'`.
Without native tool calling, Voxel falls back to parsing tool calls from text;
without image input, image tools degrade to text.

| Variable | Default | Purpose |
|---|---|---|
| `VOXEL_LLM_BASE_URL` | `http://localhost:8000/v1` | LLM endpoint |
| `VOXEL_LLM_MODEL` | first model from `/models` | Model id |
| `VOXEL_LLM_API_KEY` | `EMPTY` | Bearer token |
| `VOXEL_LLM_THINKING` | `0` | `1` enables Qwen thinking mode (slower) |
| `VOXEL_LLM_TIMEOUT` | `600` | Request timeout (s) |

### Sandboxed Python

Code from the chat runs in a fresh interpreter from the project environment,
confined by the OS (`sandbox-exec` on macOS, `bwrap` on Linux; execution is
refused if neither is available):

- Allowed: the Python runtime and the `voxel` package (read-only), and a private
  scratch directory (cwd, HOME, TMPDIR; read-write)
- Blocked: every other file, the network, and launching other programs; the
  environment is scrubbed; CPU-time and file-size limits apply
- File access needs permission: the assistant must request paths and you
  approve each run (**Deny / Run once / Allow for session**). You can also
  manage grants yourself: `/allow <path> [rw]`, `/revoke <path>`, `/grants`.
  Granting `/` or your whole home directory is refused.

| Variable | Default | Purpose |
|---|---|---|
| `VOXEL_CHAT_PY_TIMEOUT` | `120` | Per-run time limit (s) |
| `VOXEL_CHAT_PY_AUTORUN` | `0` | `1` skips approval for runs that need no new file access |

Only expose the app on `localhost` while code execution is available.

## Beam-center estimation

`voxel.services.beam_center.estimate_beam_center(img, mask=None, guess=None, search_radius=None)`
finds the center of the scattering rings by maximizing the share of pixel
variance explained by a purely radial model I(r): coarse grid search on a
downsampled log image, then sub-pixel Nelder-Mead refinement on a band-passed
image with sub-pixel radius binning. Gaps, beam stop, saturation and a user mask
are excluded; partial rings, textured arcs and centers outside the detector are
supported. It returns row/col, a reliability flag, uncertainty and ring radii
(synthetic tests: < 0.2 px error).

## CSX (NSLS-II 23-ID-1) data from tiled

```python
from voxel.services.backend import RSMBuilder, RSMDataLoader_CSX

loader = RSMDataLoader_CSX(
    [149291],                      # scan_id(s); one frame per scan point
    energy_offset_eV=4, harmonic=3,  # LAMBDA = 3 x (pgm_energy_setpoint + 4 eV)
    dark_scans=(d8, d2, d1),       # optional dark runs for gain 8/2/1
)                                  # or catalog=<connected tiled node>
setup, UB, df = loader.load()
builder = RSMBuilder(setup, UB, df, **RSMDataLoader_CSX.BUILDER_KWARGS)
```

FastCCD frames are gain-decoded/dark-subtracted like csxtools (beamline view),
then reoriented for the builder. The beam center defaults to the start
document's `fccd_intersection` (V, H); distance 0.33 m, pixel 30 µm; UB from
`tardis_UB`. `tardis` theta/delta/gamma (hklpy E6C) map to sample `z+` and
detector `z+`, `x+` (two detector circles: `tth`, `tth2`); a per-frame
`wavelength` column supports fixed-Q energy scans.

## Requirements and install

- [Pixi](https://pixi.sh) (installs Python 3.11, Rust and all dependencies from conda-forge)

```bash
pixi install
pixi run start            # builds the Rust core if needed, then starts the app
```

Options (`pixi run python -m voxel --help`): `--port PORT` (default: auto),
`--host HOST` (default: localhost), `--no-browser`.

## Native Rust core (`voxel_core`)

`voxel_core/` (PyO3 + maturin) replaces the xrayutilities calls used by the RSM
builder: per-pixel Q conversion for an area detector (`QConversion.area`
semantics, multi-threaded) and the 3D nearest-bin / fuzzy gridders. The
xrayutilities-compatible wrapper is [voxel/rsm3d/qspace.py](voxel/rsm3d/qspace.py).

- `pixi run build-core` compiles it (cached; `pixi run start` runs it automatically)
- `VOXEL_RSM_ENGINE=xu` forces xrayutilities instead (used as the test reference
  and as an automatic fallback if the extension is not built)

## Tests

```bash
pixi run test-core          # Rust engine vs xrayutilities (Q, HKL, gridders, end-to-end)
pixi run test-beam-center   # beam-center accuracy on synthetic SAXS/WAXS frames
pixi run test-csx           # CSX loader + builder vs an hklpy E6C/tardis model (mock tiled runs)
pixi run test-imports       # import-isolation guard for the shared modules
```

## Architecture

`python -m voxel` → [voxel/cli.py](voxel/cli.py) → `run_server()` in
[voxel/app/server.py](voxel/app/server.py).

- `voxel/app/server.py` — Trame server, VTK scene, per-step controllers, layout
- `voxel/app/assistant.py` — chat panel, tool-calling loop, tools, Markdown rendering
- `voxel/app/analysis.py` — statistics, peak finding, image encoding for the assistant
- `voxel/app/sandbox.py` — OS sandbox for chat-run Python
- `voxel/services` — `backend.py` (headless bridge to `rsm3d`), `parsing.py`
  (state coercion, crop helpers), `llm.py` (OpenAI-compatible client),
  `beam_center.py`
- `voxel/rsm3d` — loaders, `RSMBuilder` (corrections, symmetry fill), VTR export
- `voxel/features` — feature contract; `rsm/` (tabs, pipeline) and `tomo/`
  (`tomo/assistant.py`: tomography assistant profile and pipeline tools)
  (standalone tomography app and TomoPy pipeline)
- `voxel/visualization` — colormaps and transfer functions
- `voxel/ui` — assets (logo/favicon), panel styles, and `web/voxel.css`
- `voxel_core/` — Rust extension

The backend is imported headlessly (a lightweight `rsm3d` namespace), so no
Napari/Qt dependency is needed to run the web app.

## Troubleshooting

- **Won't start**: `pixi install`, then
  `pixi run python -c "from voxel.app.server import create_server; print('OK')"`.
- **"voxel_core not built" warning**: run `pixi run build-core`.
- **Load fails**: use absolute paths; ensure the YAML has an `ExperimentSetup`
  section and the TIFF directory has `.tif`/`.tiff` files; for ISR check the SPEC file.
- **Assistant can't connect**: check `curl http://localhost:8000/v1/models`
  (SSH tunnel up, vLLM finished loading).
- **"At most 0 image(s)"**: the vLLM server was started with image input
  disabled; restart it with `--limit-mm-per-prompt '{"image": 4}'`.
- **Sandbox blocked a file**: grant it with `/allow <path>` (add `rw` to write).
- **Rendering issues**: keep grid sizes reasonable (16–256 per axis).

## References

- [Trame](https://trame.readthedocs.io/) · [VTK Python](https://vtk.org/doc/nightly/html/python/)
- [xrayutilities](https://xrayutilities.sourceforge.io/) · [PyO3](https://pyo3.rs/) / [maturin](https://www.maturin.rs/)
- [vLLM](https://docs.vllm.ai/) · [TomoPy](https://tomopy.readthedocs.io/)
