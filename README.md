<div align="center">

<img src="docs/images/logo.svg" alt="Voxel logo" width="88"/>

# Voxel

**Reconstruct, explore and analyze 3D reciprocal-space maps and tomography data, in your browser.**

[Trame](https://kitware.github.io/trame/) + VTK web app · native Rust core · optional AI assistant

![Voxel showing a 3D reciprocal-space map in HKL](docs/images/rsm-volume.jpg)

</div>

## What it does

```mermaid
flowchart LR
    subgraph IN["📥 Detector data"]
        direction TB
        CMS["CMS · TIFF stack"]
        ISR["ISR · SPEC + TIFF"]
        CSX["CSX · Bluesky / tiled"]
        CDI["CDI · Eiger HDF5"]
    end
    subgraph APP["Voxel"]
        direction LR
        L["📂 Load<br/>crop · beam center"] --> B["🧮 Build<br/>Q / HKL per pixel"]
        B --> G["🧊 Regrid<br/>uniform 3D grid"]
        G --> V["🎨 View<br/>3D rendering"]
        V --> A["🔬 Analyze<br/>slices"]
    end
    IN --> L
    V --> X["💾 Export<br/>.vtr · .tiff · .npz"]
    AI(["🤖 AI assistant"]) -. "drives and inspects" .-> APP

    classDef data fill:#e8f1ff,stroke:#3a7bff,color:#0f2a4d
    classDef step fill:#fff6dd,stroke:#f5a623,color:#4a2f00
    classDef out fill:#e9f8ef,stroke:#2e9d5b,color:#0f3d22
    classDef ai fill:#f3e8ff,stroke:#8a4fff,color:#2d0f5c
    class CMS,ISR,CSX,CDI data
    class L,B,G,V,A step
    class X out
    class AI ai
```

| | |
|:---:|:---:|
| ![Orthogonal slices through the volume](docs/images/rsm-slices.jpg) | ![AI assistant panel](docs/images/assistant.jpg) |
| **Analyze** with orthogonal, cylindrical and spherical slices | **Ask the assistant** to run the workflow or analyze the data |

- **Voxel → 3D RSM**: load scans, build and regrid a reciprocal-space map, render it in Q or HKL
- **Voxel → Tomography**: run a TomoPy pipeline and view the reconstruction
- **AI assistant**: drives the workflow, looks at and measures the data, runs sandboxed Python

## Install

Requires [Pixi](https://pixi.sh) (it installs Python, Rust and all dependencies).

```bash
git clone git@github.com:XYangXRay/voxel.git
cd voxel
pixi install
```

## Run

```bash
pixi run start    # 3D RSM app (builds the Rust core the first time)
pixi run tomo     # Tomography app
```

The app opens in your browser. Options: `--port PORT`, `--host HOST`, `--no-browser`.

### On a remote machine

```mermaid
flowchart LR
    B["💻 Browser on your computer<br/>http://localhost:8765"] -->|SSH tunnel| V["🖥️ Voxel on the remote machine<br/>localhost:8765"]
```

1. On the remote machine: `pixi run start`. It prints a tunnel command.
2. On your computer, run that command, e.g.
   `ssh -N -L 8765:localhost:8765 <user>@<remote-host>`
3. Open <http://localhost:8765/>.

In a VS Code Remote-SSH terminal, VS Code can open and forward it for you. Details:
[docs/remote.md](docs/remote.md).

## Documentation

| | |
|---|---|
| 📘 [User guide](docs/user-guide.md) | Workflow, CDI (Eiger HDF5) data, tomography, beam-center estimation |
| 🤖 [AI assistant](docs/ai-assistant.md) | Connecting an LLM, switching models, sandboxed Python |
| 🔭 [CSX data from tiled](docs/csx.md) | NSLS-II 23-ID-1 Bluesky runs |
| 🖥️ [Remote machine (SSH)](docs/remote.md) | Viewing the app from your local browser |
| 🛠️ [Development](docs/development.md) | Rust core, tests, architecture |
| 🩺 [Troubleshooting](docs/troubleshooting.md) | Common errors and fixes |

## Authors

Originally developed at BNL by Stacy Zhang (Columbia University), based on
Napari-resview; maintained and extended with AI features by Xiaogang Yang (BNL),
with experimental testing and theoretical guidance from Ruipeng Li (BNL) and
software and theoretical guidance from Padraic Shafer (BNL). See [AUTHORS.md](AUTHORS.md).

## References

[Trame](https://trame.readthedocs.io/) · [VTK](https://vtk.org/) ·
[xrayutilities](https://xrayutilities.sourceforge.io/) · [PyO3](https://pyo3.rs/) ·
[TomoPy](https://tomopy.readthedocs.io/)
