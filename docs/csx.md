# CSX (NSLS-II 23-ID-1) data from tiled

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


---

[← Documentation index](README.md) · [Project README](../README.md)
