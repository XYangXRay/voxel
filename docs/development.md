# Development

## Native Rust core (`voxel_core`)

`voxel_core/` (PyO3 + maturin) replaces the xrayutilities calls used by the RSM
builder: per-pixel Q conversion for an area detector (`QConversion.area`
semantics, multi-threaded) and the 3D nearest-bin / fuzzy gridders. The
xrayutilities-compatible wrapper is [voxel/rsm3d/qspace.py](../voxel/rsm3d/qspace.py).

- `pixi run build-core` compiles it (cached; `pixi run start` runs it automatically)
- `VOXEL_RSM_ENGINE=xu` forces xrayutilities instead (used as the test reference
  and as an automatic fallback if the extension is not built)

## Tests

```bash
pixi run test-core          # Rust engine vs xrayutilities (Q, HKL, gridders, end-to-end)
pixi run test-beam-center   # beam-center accuracy on synthetic SAXS/WAXS frames
pixi run test-cdi           # CDI Eiger loader on synthetic master/data files
pixi run test-csx           # CSX loader + builder vs an hklpy E6C/tardis model (mock tiled runs)
pixi run test-imports       # import-isolation guard for the shared modules
```

## Architecture

```mermaid
flowchart TB
    CLI["python -m voxel<br/>voxel/cli.py"] --> SRV["voxel/app/server.py<br/>Trame server · VTK scene"]
    SRV --> FEAT["voxel/features<br/>rsm/ · tomo/"]
    SRV --> AST["voxel/app/assistant.py<br/>chat · tools"]
    AST --> SBX["voxel/app/sandbox.py"]
    AST --> LLM["voxel/services/llm.py"]
    FEAT --> BE["voxel/services/backend.py"]
    BE --> RSM["voxel/rsm3d<br/>loaders · RSMBuilder"]
    RSM --> CORE["voxel_core (Rust)<br/>Q conversion · gridders"]
```

`python -m voxel` → [voxel/cli.py](../voxel/cli.py) → `run_server()` in
[voxel/app/server.py](../voxel/app/server.py).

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


---

[← Documentation index](README.md) · [Project README](../README.md)
