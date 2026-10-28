"""xrayutilities-compatible front end for the native ``voxel_core`` engine.

Exposes the subset of the xrayutilities API that :mod:`rsm3d` uses
(``QConversion`` with ``init_area``/``area``, ``Gridder3D``,
``FuzzyGridder3D``) backed by the Rust extension. Build it with
``pixi run build-core``.

Set ``VOXEL_RSM_ENGINE=xu`` to use xrayutilities instead (reference/testing);
it is also used automatically if the extension has not been built.
"""

from __future__ import annotations

import os
import warnings

import numpy as np

try:
    import voxel_core as _core
except ImportError:  # extension not built
    _core = None

ENGINE = os.environ.get("VOXEL_RSM_ENGINE", "").strip().lower() or (
    "rust" if _core is not None else "xu"
)
if ENGINE == "rust" and _core is None:
    raise ImportError("VOXEL_RSM_ENGINE=rust but voxel_core is not built; run `pixi run build-core`.")


def _axis(lo: float, hi: float, n: int) -> np.ndarray:
    if n == 1:
        return np.array([(lo + hi) / 2.0])
    return lo + (hi - lo) / (n - 1) * np.arange(n, dtype=np.double)


def _delta(lo: float, hi: float, n: int) -> float:
    return (hi - lo) / (n - 1) if n != 1 else np.inf


def _split_axes(axes) -> list[str]:
    if axes is None:
        return []
    if isinstance(axes, str):
        return [axes[i : i + 2] for i in range(0, len(axes), 2)]
    return list(axes)


class QConversion:
    """Angle -> momentum-space conversion for an area detector."""

    def __init__(self, sampleAxis, detectorAxis, r_i, wl=1.5406, **kwargs):
        if kwargs:
            raise TypeError(f"unsupported QConversion arguments: {sorted(kwargs)}")
        self.sampleAxis = _split_axes(sampleAxis)
        self.detectorAxis = _split_axes(detectorAxis)
        self.r_i = np.asarray(r_i, dtype=np.double)
        self.wavelength = float(wl)
        self._area = None

    def init_area(self, detectorDir1, detectorDir2, cch1, cch2, Nch1, Nch2,
                  distance=None, pwidth1=None, pwidth2=None,
                  detrot=0, tiltazimuth=0, tilt=0, **kwargs):
        if kwargs or detrot or tilt:
            raise NotImplementedError("voxel_core supports neither detrot/tilt nor roi/Nav.")
        if distance is None or pwidth1 is None or pwidth2 is None:
            raise ValueError("distance, pwidth1 and pwidth2 are required.")
        self._area = dict(
            dir1=detectorDir1, dir2=detectorDir2,
            cch1=float(cch1), cch2=float(cch2),
            nch1=int(Nch1), nch2=int(Nch2),
            distance=float(distance), pwidth1=float(pwidth1), pwidth2=float(pwidth2),
        )

    def area(self, *angles, wl=None, deg=True, UB=None):
        """Return (qx, qy, qz), each (Nch1, Nch2); (h, k, l) when ``UB`` is given."""
        if self._area is None:
            raise RuntimeError("call init_area() first")
        ns = len(self.sampleAxis)
        if len(angles) != ns + len(self.detectorAxis):
            raise ValueError(
                f"expected {ns + len(self.detectorAxis)} angles, got {len(angles)}"
            )
        q = _core.area_q(
            self.sampleAxis, self.detectorAxis,
            [float(a) for a in angles[:ns]], [float(a) for a in angles[ns:]],
            [float(v) for v in self.r_i],
            wavelength=float(wl if wl is not None else self.wavelength),
            deg=bool(deg),
            **self._area,
        )
        if UB is not None:
            # Q_sample = UB · hkl
            q = q @ np.linalg.inv(np.asarray(UB, dtype=np.double)).T
        return q[..., 0], q[..., 1], q[..., 2]


class Gridder3D:
    """Nearest-bin 3D gridder (xrayutilities ``Gridder3D`` semantics)."""

    _fuzzy = False

    def __init__(self, nx, ny, nz):
        if min(nx, ny, nz) <= 0:
            raise ValueError("None of nx, ny and nz can be smaller than 1!")
        self.nx, self.ny, self.nz = int(nx), int(ny), int(nz)
        self.xmin = self.xmax = self.ymin = self.ymax = self.zmin = self.zmax = 0.0
        self.fixed_range = False
        self.keep_data = False
        self.normalize = True
        self._grid = None

    def dataRange(self, xmin, xmax, ymin, ymax, zmin, zmax, fixed=True):
        self.fixed_range = bool(fixed)
        self.xmin, self.xmax = float(xmin), float(xmax)
        self.ymin, self.ymax = float(ymin), float(ymax)
        self.zmin, self.zmax = float(zmin), float(zmax)
        self._grid = None

    def KeepData(self, flag):
        self.keep_data = bool(flag)

    def Normalize(self, flag):
        self.normalize = bool(flag)

    def Clear(self):
        if self._grid is not None:
            self._grid.clear()

    def _prepare(self, x, y, z, data):
        arrs = [np.ascontiguousarray(np.ravel(a), dtype=np.double) for a in (x, y, z, data)]
        if not self.fixed_range:
            x, y, z = arrs[:3]
            self.dataRange(x.min(), x.max(), y.min(), y.max(), z.min(), z.max(), self.keep_data)
        if self._grid is None:
            self._grid = _core.Grid3(
                self.nx, self.ny, self.nz,
                self.xmin, self.xmax, self.ymin, self.ymax, self.zmin, self.zmax,
            )
        elif not self.keep_data:
            self._grid.clear()
        return arrs

    def __call__(self, x, y, z, data):
        arrs = self._prepare(x, y, z, data)
        self._grid.add(*arrs)

    @property
    def data(self):
        if self._grid is None:
            return np.zeros((self.nx, self.ny, self.nz))
        return self._grid.data(self.normalize)

    xaxis = property(lambda self: _axis(self.xmin, self.xmax, self.nx))
    yaxis = property(lambda self: _axis(self.ymin, self.ymax, self.ny))
    zaxis = property(lambda self: _axis(self.zmin, self.zmax, self.nz))


class FuzzyGridder3D(Gridder3D):
    """Box-spread 3D gridder (xrayutilities ``FuzzyGridder3D`` semantics)."""

    def __call__(self, x, y, z, data, width=None):
        arrs = self._prepare(x, y, z, data)
        if width is None:
            wx = _delta(self.xmin, self.xmax, self.nx) / 2.0
            wy = _delta(self.ymin, self.ymax, self.ny) / 2.0
            wz = _delta(self.zmin, self.zmax, self.nz) / 2.0
        elif np.ndim(width) == 0:
            wx = wy = wz = float(width)
        else:
            wx, wy, wz = (float(v) for v in width)
        self._grid.add_fuzzy(*arrs, wx, wy, wz)


if ENGINE == "xu":
    import xrayutilities as _xu

    if _core is None and not os.environ.get("VOXEL_RSM_ENGINE"):
        warnings.warn(
            "voxel_core extension not built; falling back to xrayutilities "
            "(run `pixi run build-core`).",
            RuntimeWarning,
            stacklevel=2,
        )
    QConversion = _xu.experiment.QConversion  # noqa: F811
    Gridder3D = _xu.Gridder3D  # noqa: F811
    FuzzyGridder3D = _xu.FuzzyGridder3D  # noqa: F811
