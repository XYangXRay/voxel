"""Regression tests: native ``voxel_core`` engine vs xrayutilities.

Run with ``pixi run test-core`` (after ``pixi run build-core``) or pytest.
xrayutilities is only needed here, as the reference implementation.
"""

import importlib
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
# Running as a script puts tests/ (not the repo root) on sys.path.
sys.path.insert(0, str(REPO_ROOT))
os.environ.setdefault("VOXEL_RSM_ENGINE", "rust")

import numpy as np
import xrayutilities as xu

import voxel.services.backend  # noqa: F401  (registers the headless ``rsm3d`` package)

qs = importlib.import_module("rsm3d.qspace")

RNG = np.random.default_rng(0)

GEOMETRIES = [
    # sample axes, detector axes, beam center (row, col)
    (["x+", "y+", "z-"], ["x+"], (20.0, 30.0)),
    (["z-", "y+", "x+"], ["z+"], (5.5, -12.0)),  # center outside the frame
    (["x+", "y+", "z-"], [], (39.0, 0.0)),  # center on the edge, no detector arm
]


def _pair(sample_axes, detector_axes, center, wl=0.9):
    ny, nx = 40, 60
    ref = xu.experiment.QConversion(sample_axes, detector_axes, (0, 1, 0), wl=wl)
    new = qs.QConversion(sample_axes, detector_axes, (0, 1, 0), wl=wl)
    for q in (ref, new):
        q.init_area("z-", "x+", cch1=center[0], cch2=center[1], Nch1=ny, Nch2=nx,
                    distance=0.35, pwidth1=172e-6, pwidth2=172e-6,
                    detrot=0.0, tiltazimuth=0.0, tilt=0.0)
    return ref, new


def _angles(n):
    return tuple(float(a) for a in RNG.uniform(-70, 70, n))


def test_area_q_matches_xrayutilities():
    for sample_axes, detector_axes, center in GEOMETRIES:
        ref, new = _pair(sample_axes, detector_axes, center)
        for _ in range(5):
            angs = _angles(len(sample_axes) + len(detector_axes))
            a = np.stack(ref.area(*angs, wl=ref.wavelength, deg=True), -1)
            b = np.stack(new.area(*angs, wl=new.wavelength, deg=True), -1)
            np.testing.assert_allclose(b, a, rtol=1e-9, atol=1e-12,
                                       err_msg=f"{sample_axes} {detector_axes} {angs}")


def test_area_hkl_matches_xrayutilities():
    UB = 2 * np.pi * np.array([[0.25, 0.01, 0.0], [0.0, 0.24, 0.02], [0.03, 0.0, 0.26]])
    for sample_axes, detector_axes, center in GEOMETRIES:
        ref, new = _pair(sample_axes, detector_axes, center)
        angs = _angles(len(sample_axes) + len(detector_axes))
        a = np.stack(ref.area(*angs, wl=ref.wavelength, deg=True, UB=UB), -1)
        b = np.stack(new.area(*angs, wl=new.wavelength, deg=True, UB=UB), -1)
        np.testing.assert_allclose(b, a, rtol=1e-8, atol=1e-10)


def _points(n=20000):
    x, y, z = RNG.normal(size=(3, n))
    w = RNG.uniform(0, 10, n)
    return x, y, z, w


def _grid_pair(cls_ref, cls_new, shape, rng, stream, **call_kw):
    out = []
    for cls in (cls_ref, cls_new):
        g = cls(*shape)
        g.KeepData(stream)
        g.dataRange(*rng, fixed=True)
        out.append(g)
    return out


def test_gridder3d_matches_xrayutilities():
    shape = (17, 23, 11)
    rng = (-2.0, 2.0, -1.5, 2.5, -3.0, 1.0)  # some points fall outside
    for normalize in (True, False):
        ref, new = _grid_pair(xu.Gridder3D, qs.Gridder3D, shape, rng, stream=True)
        for _ in range(3):  # streamed accumulation
            pts = _points()
            ref(*pts)
            new(*pts)
        ref.Normalize(normalize)
        new.Normalize(normalize)
        np.testing.assert_allclose(new.data, ref.data, rtol=1e-10, atol=1e-10)
        for ax in ("xaxis", "yaxis", "zaxis"):
            np.testing.assert_allclose(getattr(new, ax), getattr(ref, ax))


def test_fuzzy_gridder3d_matches_xrayutilities():
    shape = (15, 19, 13)
    rng = (-2.0, 2.0, -2.0, 2.0, -2.0, 2.0)
    for width in (None, 0.1, (0.3, 0.05, 0.2)):
        ref, new = _grid_pair(xu.FuzzyGridder3D, qs.FuzzyGridder3D, shape, rng, stream=False)
        pts = _points(5000)
        kw = {} if width is None else {"width": width}
        ref(*pts, **kw)
        new(*pts, **kw)
        np.testing.assert_allclose(new.data, ref.data, rtol=1e-8, atol=1e-8,
                                   err_msg=f"width={width}")


_E2E = r"""
import sys, time, numpy as np, pandas as pd
from types import SimpleNamespace
from voxel.services.backend import RSMBuilder
rng = np.random.default_rng(1)
ny, nx, nf = 64, 96, 24
setup = SimpleNamespace(wavelength=0.9, distance=0.3, pitch=172e-6, xcenter=-3, ycenter=30)
df = pd.DataFrame({
    "intensity": [rng.uniform(0, 100, (ny, nx)).astype(np.float32) for _ in range(nf)],
    "th": rng.uniform(5, 20, nf), "chi": rng.uniform(-5, 5, nf),
    "phi": np.linspace(0, 90, nf), "tth": rng.uniform(10, 30, nf),
})
UB = 2 * np.pi * np.diag([0.25, 0.25, 0.25])
t0 = time.perf_counter()
b = RSMBuilder(setup, UB, df, sample_axes=["x+", "y+", "z-"], detector_axes=["x+"],
               polarization=0.99, lorentz="rotation")
b.compute_full(verbose=False)
t1 = time.perf_counter()
out = {}
for space in ("q", "hkl"):
    for fuzzy in (False, True):
        g, axes = b.regrid_xu(space=space, grid_shape=(60, None, None), fuzzy=fuzzy,
                              stream=True, symmetry="mirror_y")
        out[f"{space}{fuzzy}"] = g
        out[f"{space}{fuzzy}_x"] = axes[0]
t2 = time.perf_counter()
np.savez(sys.argv[1], Q=b.Q_samp, H=b.hkl, I=b.intensity, t=[t1 - t0, t2 - t1], **out)
"""


def test_rsm_builder_end_to_end_matches_xrayutilities(tmp_path=None):
    import subprocess
    import sys
    import tempfile

    tmp = tempfile.mkdtemp() if tmp_path is None else str(tmp_path)
    results = {}
    for engine in ("xu", "rust"):
        path = os.path.join(tmp, f"{engine}.npz")
        env = {
            **os.environ,
            "VOXEL_RSM_ENGINE": engine,
            "PYTHONPATH": os.pathsep.join(filter(None, [str(REPO_ROOT), os.environ.get("PYTHONPATH")])),
        }
        proc = subprocess.run([sys.executable, "-c", _E2E, path], env=env,
                              capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr
        results[engine] = np.load(path)
    ref, new = results["xu"], results["rust"]
    for key in ref.files:
        if key == "t":
            continue
        np.testing.assert_allclose(new[key], ref[key], rtol=2e-5, atol=1e-4, err_msg=key)
    print(f"  compute_full: xu {ref['t'][0]:.2f}s  rust {new['t'][0]:.2f}s | "
          f"regrid x4: xu {ref['t'][1]:.2f}s  rust {new['t'][1]:.2f}s")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"OK: {name}")
