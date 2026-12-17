# Voxel

A browser-based tool for reconstructing and exploring 3D reciprocal-space maps
(RSMs) and tomography data. Built with [Trame](https://kitware.github.io/trame/)
and VTK, with a native Rust core for reciprocal-space conversion and gridding,
and an optional AI assistant (the irmo model server, NVIDIA Nemotron 3.5 Super VL
on llama.cpp, or GPT / Llama / Claude through the NSLS-II AI Foundry gateway) that
can drive the workflow and analyze the data.

- **Voxel → 3D RSM**: `pixi run start`
- **Voxel → Tomography**: `pixi run tomo`

## 3D RSM features

The left panel is a four-tab accordion that follows the pipeline:

- **Data** — load and prepare
  - Loaders: **CMS** (TIFF directory + angle step) or **ISR** (SPEC file + TIFF frames);
    **CSX** (Bluesky runs from tiled, see below)
  - Server-side file browser (confine it with `VOXEL_DATA_ROOT`)
  - Editable experimental setup (distance, pixel pitch, detector size, beam
    center, energy/wavelength kept in sync), populated from a YAML setup file
  - **View Intensity** to scrub raw detector frames, with a draggable/rotatable
    **ROI** box and a draggable **beam-center** cross
  - **Crop from ROI** re-crops the loaded frames and shifts the beam center;
    the beam center may lie on or outside the cropped edge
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

Settings are in [voxel/metadata.toml](voxel/metadata.toml) `[assistant.llm]`.
Pick a provider with `provider = ...` there or `VOXEL_LLM_PROVIDER`:

| Provider | API | Default model | Key |
|---|---|---|---|
| `irmo` | OpenAI Chat Completions, via SSH tunnel | `nemotron-3.5-super-vl` | `~/.irmo-agent/vllm_api_key` |
| `nsls2` | NSLS-II AI Foundry gateway, OpenAI Responses (GPT, Llama) | `gpt-5.5` | `$AIFAPIM_API_KEY`, else `~/.config/voxel/aifapim_api_key` |
| `nsls2-claude` (default) | NSLS-II AI Foundry gateway, Anthropic Messages (Claude) | `claude-opus-4-8` | same |

**irmo** (Nemotron 3.5 Super VL, tool calling and images):

1. On the GPU node: `irmo start`, then `irmo connect --api` and paste the printed
   `Host irmo` block into `~/.ssh/config` on this computer.
2. Copy the API key (once): `mkdir -p ~/.irmo-agent && chmod 700 ~/.irmo-agent &&
   scp <node>:.irmo-agent/vllm_api_key ~/.irmo-agent/ && chmod 600 ~/.irmo-agent/vllm_api_key`
3. On this computer: `ssh -N irmo` (keep it running; forwards the API to `localhost:8000`).

In VS Code Remote-SSH set `"remote.autoForwardPorts": false`, otherwise VS Code may
grab port 8000 and the tunnel fails with `Address already in use`.

**NSLS-II AI Foundry gateway** (`hermes.nsls2.bnl.gov`, reachable from any network;
request a subscription key from DSSI). Store the key once in an owner-only file
(pasted at a hidden prompt, so it stays out of the shell history; never put it in the repo):

```bash
mkdir -p ~/.config/voxel && chmod 700 ~/.config/voxel
(umask 077; read -rs "k?API key: " && printf '%s\n' "$k" > ~/.config/voxel/aifapim_api_key; unset k)
VOXEL_LLM_PROVIDER=nsls2 pixi run start   # GPT (default provider is nsls2-claude)
VOXEL_LLM_PROVIDER=irmo pixi run start    # local Nemotron via irmo
```

`$AIFAPIM_API_KEY`, if set, takes precedence over the file. A key file readable by
other users is refused (`chmod 600` it).

**Switching models**: pick one from the menu under *Assistant* in the chat header,
or type `/model` (list) / `/model <name>` (switch, e.g. `/model claude-sonnet-4-6`).
The conversation is kept. The menu lists each provider's `models` in
[voxel/metadata.toml](voxel/metadata.toml); add names from the gateway's list there.
`VOXEL_LLM_MODEL` sets the model at startup.

Environment variables override the file:

| Variable | Default | Purpose |
|---|---|---|
| `VOXEL_LLM_PROVIDER` | `nsls2-claude` | Provider section to use |
| `VOXEL_LLM_BASE_URL` | provider's `base_url` | LLM endpoint |
| `VOXEL_LLM_MODEL` | provider's `model` | Model id |
| `VOXEL_LLM_API_KEY` | provider's `api_key_env`, then `api_key_file` | API key |
| `VOXEL_LLM_API_KEY_FILE` | provider's `api_key_file` | File holding the key |
| `VOXEL_LLM_THINKING` | `0` | `1` enables reasoning (slower; irmo and `nsls2` reasoning models) |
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

In the app choose **CSX (tiled)** as the loader, check the tiled URL and click
**Connect**. If no cached login exists, the sign-in link and device code are
shown in the Data tab (the login is cached for later sessions; an API key can be
used instead). Then enter the scan_id(s) or a whole series (e.g. `149289-149318`);
everything else is read from the run metadata (blank fields = automatic) and
the Build axes are set for the CSX diffractometer. From Python:

```python
from voxel.services.backend import RSMBuilder, RSMDataLoader_CSX

loader = RSMDataLoader_CSX(range(149289, 149319))  # one frame per scan point
setup, UB, df = loader.load()          # df.attrs["csx"]: metadata that was used
builder = RSMBuilder(setup, UB, df, **RSMDataLoader_CSX.BUILDER_KWARGS)
```

In a series, dark runs and the flatfield run are recognized from the metadata
and not loaded as frames; every data run gets the darks recorded with its own
exposure, a flatfield run in the series becomes the flat field, and frames are
divided by the exposure time (ADU/s) so different counting times can be merged.

Taken from tiled (overridable via keyword arguments):

| Item | Source |
|---|---|
| Run | search `scan_id` in `csx/raw` |
| theta, delta, gamma | primary stream per point, else baseline |
| UB (includes 2π) | `tardis_UB` in the primary/baseline configuration |
| Energy | `harmonic × (pgm_energy_setpoint + energy_shift)`; `energy_shift` from the start document, harmonic from `purpose` (e.g. "110 lam/3" → 3) |
| Beam center | start document `fccd_intersection` (V, H) |
| Darks (gain auto/x2/x1) | nearest successful dark runs (`fccd.image == "dark"`) with the same exposure |
| Flat field | flatfield run (`purpose == "flatfield"`) in the series, csxtools `calculate_flatfield` (dead detector half masked) |
| Exposure | `fccd_cam_acquire_time` |
| FastCCD layout | `fccd_fccd1_rows` / `row_offset` |

Distance (0.33 m) and pixel size (30 µm) are not recorded at CSX. FastCCD
frames are gain-decoded/dark-subtracted like csxtools, averaged per point and
reoriented for the builder. `tardis` theta/delta/gamma (hklpy E6C) map to sample
`z+` and detector `z+`, `x+` (two detector circles); a per-frame `wavelength`
column supports fixed-Q energy scans. Verified on scan 149300: HKL at the beam
center matches hklpy's `tardis_h/k/l` for all points (< 1e-7).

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
- **Assistant can't connect**: check
  `curl -H "Authorization: Bearer $(cat ~/.irmo-agent/vllm_api_key)" http://localhost:8000/v1/models`
  (`irmo status` on the node, `ssh -N irmo` running here).
- **HTTP 401**: the API key file is missing or stale; copy it again from the node
  (gateway: `AIFAPIM_API_KEY` unset or wrong).
- **HTTP 406** (gateway): the web application firewall blocked the request; start a
  new chat and rephrase.
- **HTTP 404 from a Claude model** (gateway): transient regional failover; retry in a
  few minutes.
- **HTTP 404 `model ... does not exist`**: `[assistant.llm].model` differs from the
  model irmo serves; set it (or leave it empty to use the served one).
- **Sandbox blocked a file**: grant it with `/allow <path>` (add `rw` to write).
- **Rendering issues**: keep grid sizes reasonable (16–256 per axis).

## References

- [Trame](https://trame.readthedocs.io/) · [VTK Python](https://vtk.org/doc/nightly/html/python/)
- [xrayutilities](https://xrayutilities.sourceforge.io/) · [PyO3](https://pyo3.rs/) / [maturin](https://www.maturin.rs/)
- [vLLM](https://docs.vllm.ai/) · [TomoPy](https://tomopy.readthedocs.io/)
